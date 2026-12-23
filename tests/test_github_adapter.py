"""Offline REST contract and GitHub CLI integration tests."""

import io
import json
import sys
import zipfile
from unittest.mock import Mock

import pytest

import cli
from diagnosis import github_adapter as gh
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import ToolCall

REPO = "Owner/ci-doctor"
ROOT = f"/repos/{REPO}"
URL = f"https://github.com/{REPO}/actions/runs/123"
SHA = "a" * 40
TOKEN = "test-credential"
NEXT = {"Link": '<https://elsewhere.invalid/page>; rel="next"'}
MARK = gh.COMMENT_MARKER
BOT = {"id": 41898282, "login": "github-actions[bot]"}


def run(*, linked=True, **fields):
    return {
        "id": 123,
        "html_url": URL,
        "repository": {"full_name": REPO},
        "name": "CI",
        "status": "completed",
        "conclusion": "failure",
        "run_attempt": 1,
        "event": "pull_request" if linked else "push",
        "head_sha": SHA,
        "head_branch": "feature",
        "head_repository": {"id": 42},
        "pull_requests": [{"number": 7, "head": {"sha": SHA}}] if linked else [],
        **fields,
    }


def pr(sha=SHA, number=7):
    return {
        "number": number,
        "state": "open",
        "base": {"repo": {"full_name": REPO}},
        "head": {"sha": sha, "repo": {"id": 42}, "ref": "feature"},
    }


def job(job_id=10):
    return {
        "id": job_id,
        "run_id": 123,
        "name": "unit",
        "status": "completed",
        "conclusion": "failure",
        "html_url": f"{URL}/job/{job_id}",
        "steps": [
            {
                "number": 1,
                "name": "setup",
                "status": "completed",
                "conclusion": "success",
            },
            {
                "number": 2,
                "name": "pytest",
                "status": "completed",
                "conclusion": "failure",
            },
        ],
    }


def archive(*texts):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, text in enumerate(texts):
            zf.writestr(f"../untrusted-{idx}.txt", text)
    return buf.getvalue()


class HTTP:
    """Queue HTTP responses at the socket boundary, including redirects and headers."""

    def __init__(self):
        self.pending = []
        self.calls = []

    def respond(self, data, status=200, headers=None):
        response = io.BytesIO(
            data if isinstance(data, bytes) else json.dumps(data).encode()
        )
        response.getheader = (headers or {}).get
        response.status = status
        self.pending.append(response)

    def connect(self, host, timeout):
        assert 0 < timeout <= 60
        conn = Mock()

        def request(method, target, body, headers):
            self.calls.append(
                (host, method, target, headers, json.loads(body) if body else None)
            )

        conn.request.side_effect = request
        conn.getresponse.side_effect = lambda: self.pending.pop(0)
        return conn

    def fixture(self):
        for item in (
            run(),
            pr(),
            {"jobs": [job()]},
            b"::error::unit failed",
            b"diff --git a b",
        ):
            self.respond(item)


@pytest.fixture
def http(monkeypatch, tmp_path):
    for key in (
        "GITHUB_ACTIONS",
        "CI_DOCTOR_ACTIONS_TOKEN",
        "GITHUB_TOKEN",
        "DASHSCOPE_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("LLM_API_KEY", "model-credential")
    monkeypatch.chdir(tmp_path)
    http = HTTP()
    monkeypatch.setattr(gh, "HTTPSConnection", http.connect)
    yield http
    assert not http.pending, "unused HTTP response"


def fetch(out, **options):
    return gh.fetch_github_run_fixture(
        "Owner", "ci-doctor", 123, out, token=TOKEN, **options
    )


def test_strict_run_url():
    assert gh.parse_run_url(URL) == ("Owner", "ci-doctor", 123)
    assert gh.parse_run_url("https://github.com/a-b/.project_1/actions/runs/5") == (
        "a-b",
        ".project_1",
        5,
    )
    for bad in (
        URL + "/",
        URL + "?x=y",
        URL + "#",
        URL + "\n",
        URL + "/jobs/2",
        " " + URL,
        URL.replace("https", "http"),
        URL.replace(".com", ".com.evil"),
        URL.replace("github.com", "evil@github.com"),
        URL.replace("Owner", "a%2Fb"),
        URL.replace("ci-doctor", ".."),
        URL.replace("123", "0"),
        URL.replace("123", "１２３"),
    ):
        with pytest.raises(ValueError):
            gh.parse_run_url(bad)


def test_failed_jobs_steps_logs_redirect_zip_and_pr_diff(http, tmp_path):
    http.respond(run())
    http.respond(pr())
    http.respond({"jobs": [{"conclusion": "success"}, job()]}, headers=NEXT)
    http.respond(
        b"", status=302, headers={"Location": "https://blob.example/log?sig=one"}
    )
    http.respond(
        b"\xef\xbb\xbf\x1b[31mfailed\x1b[0m\r\ntest-credential\nPASSWORD=hidden"
    )
    http.respond({"jobs": [job(11)], "total_count": 3})
    http.respond(archive("\x1b[34mfirst\x1b[m", "second"))
    http.respond(b"+model-credential\n+changed")
    out = tmp_path / "fixture"
    report = fetch(out, pr_number=7)
    assert report == json.loads((out / "test_report.json").read_text())
    assert (report["run_id"], report["commit"], report["html_url"]) == (123, SHA, URL)
    assert report["pr_number"] == 7 and report["status"] == "failed"
    assert [j["id"] for j in report["jobs"]] == [10, 11]
    assert report["jobs"][0]["steps"] == job()["steps"]
    assert report["failures"][0]["message"] == "pytest"
    log = (out / "ci.log").read_text()
    assert "failed" in log and "first\nsecond" in log
    assert all(s not in log for s in (TOKEN, "hidden", "\x1b", "\ufeff"))
    assert not list(tmp_path.rglob("untrusted*"))
    assert (out / "git.diff").read_text() == "+***\n+changed"
    assert http.calls[4][:3] == ("blob.example", "GET", "/log?sig=one")
    assert "Authorization" not in http.calls[4][3]
    assert http.calls[5][2] == f"{ROOT}/actions/runs/123/jobs?per_page=100&page=2"
    assert http.calls[-1][2] == f"{ROOT}/pulls/7"
    assert http.calls[-1][3]["Accept"] == "application/vnd.github.diff"
    for host, _, _, headers, _ in http.calls:
        if host != "blob.example":
            assert (
                host == "api.github.com"
                and headers["Authorization"] == f"Bearer {TOKEN}"
            )


def test_commit_diff_without_association_and_refresh(http, tmp_path):
    for log in (b"old", b"new"):
        for data in (run(linked=False), {"jobs": [job()]}, log, b"+actual diff"):
            http.respond(data)
        report = fetch(tmp_path / "fixture")
        assert report["pr_number"] is None
        assert http.calls[-1][2] == f"{ROOT}/commits/{SHA}"
        assert http.calls[-1][3]["Accept"] == "application/vnd.github.diff"
    assert (tmp_path / "fixture/ci.log").read_text().endswith("new")


@pytest.mark.parametrize(
    "invalid",
    [
        run(id=9),
        run(repository={"full_name": "other/repo"}),
        run(conclusion="success"),
        run(status="in_progress"),
        run(head_sha="../bad"),
        run(html_url=URL + "4"),
    ],
)
def test_reject_wrong_run(http, tmp_path, invalid):
    http.respond(invalid)
    with pytest.raises(gh.GitHubError):
        fetch(tmp_path / "fixture")
    assert not (tmp_path / "fixture").exists()


def test_explicit_wrong_pr_and_moved_head_rejected(http, tmp_path):
    http.respond(run())
    with pytest.raises(gh.GitHubError):
        fetch(tmp_path / "fixture", pr_number=8)
    http.respond(run())
    http.respond(pr("b" * 40))
    with pytest.raises(gh.GitHubError):
        fetch(tmp_path / "fixture", pr_number=7)


def test_fork_fallback_verifies_sha_repo_and_ambiguity(http, tmp_path):
    fork = run(pull_requests=[])
    other = pr(number=8)
    other["head"]["repo"]["id"] = 88
    http.respond(fork)
    http.respond([other, pr()])
    http.respond(pr())
    http.respond({"jobs": [job()]})
    http.respond(b"fail")
    http.respond(b"diff")
    assert fetch(tmp_path / "fixture")["pr_number"] == 7
    assert http.calls[1][2] == f"{ROOT}/commits/{SHA}/pulls?per_page=100&page=1"
    http.respond(fork)
    http.respond([pr(number=8), pr()])
    http.respond({"jobs": [job()]})
    http.respond(b"fail")
    http.respond(b"commit diff")
    assert fetch(tmp_path / "fixture")["pr_number"] is None


@pytest.mark.parametrize(
    "mode", ["bad_zip", "oversize", "count", "redirect", "short", "diff", "jobs"]
)
def test_incomplete_download_never_published(http, tmp_path, monkeypatch, mode):
    out = tmp_path / "fixture"
    out.mkdir()
    (out / "ci.log").write_text("previous")
    http.respond(run(linked=False))
    http.respond({"jobs": [job()], "total_count": 2 if mode == "jobs" else 1})
    if mode == "bad_zip":
        http.respond(b"PK\x03\x04broken")
    elif mode == "oversize":
        monkeypatch.setattr(gh, "_MAX_LOG_BYTES", 64)
        http.respond(archive("a" * 65))
    elif mode == "count":
        monkeypatch.setattr(gh, "_MAX_ARCHIVE_MEMBERS", 1)
        http.respond(archive("a", "b"))
    elif mode == "redirect":
        http.respond(b"", 302, {"Location": "http://example.invalid/?sig=hidden"})
    elif mode == "short":
        http.respond(b"short", headers={"Content-Length": "999"})
    else:
        http.respond(b"valid")
        if mode == "diff":
            http.respond(b"secret server details", 403)
    with pytest.raises(gh.GitHubError) as exc:
        fetch(out)
    assert "hidden" not in str(exc.value) and "secret" not in str(exc.value)
    assert {p.name: p.read_text() for p in out.iterdir()} == {"ci.log": "previous"}


def test_upsert_protects_others_and_paginates(http):
    other = {"id": 1, "user": BOT, "body": MARK}
    own = {"id": 2, "user": {"id": 123}, "body": f"{MARK}\nold"}

    http.respond(own["user"])
    http.respond([other, {**own, "body": f"quote\n{MARK}"}])
    http.respond({}, 201)
    text = gh.upsert_pr_comment("Owner", "ci-doctor", 7, "new", TOKEN)
    assert http.calls[0][2] == "/user"
    assert http.calls[-1][1:3] == ("POST", f"{ROOT}/issues/7/comments")
    assert http.calls[-1][4] == {"body": f"{MARK}\nnew"}

    http.respond(own["user"])
    http.respond([other], headers=NEXT)
    http.respond([own])
    http.respond({})
    gh.upsert_pr_comment("Owner", "ci-doctor", 7, text, TOKEN)
    assert http.calls[-2][2] == f"{ROOT}/issues/7/comments?per_page=100&page=2"
    assert http.calls[-1][1:3] == ("PATCH", f"{ROOT}/issues/comments/2")
    assert http.calls[-1][4] == {"body": text}

    http.respond(own["user"])
    http.respond([{**own, "body": text}])
    assert gh.upsert_pr_comment("Owner", "ci-doctor", 7, text, TOKEN) == text
    assert http.calls[-1][1] == "GET"


def test_dry_run_no_network_and_no_identity_fallback(http):
    result = gh.upsert_pr_comment(
        "Owner", "ci-doctor", 7, "preview", None, dry_run=True
    )
    assert result == f"{MARK}\npreview" and not http.calls
    http.respond(b"no user", 403)
    with pytest.raises(gh.GitHubError):
        gh.upsert_pr_comment("Owner", "ci-doctor", 7, "cannot identify", TOKEN)
    assert len(http.calls) == 1


def model(monkeypatch, *turns):
    provider = MockLLMProvider(list(turns))
    factory = Mock(return_value=provider)
    monkeypatch.setattr(cli, "OpenAICompatibleProvider", factory)
    return factory


def test_cli_dry_run_real_loop_four_tools(http, monkeypatch, capsys, tmp_path):
    http.fixture()
    calls = [
        ToolCall(id=str(idx), name=name, arguments=args)
        for idx, (name, args) in enumerate(
            [
                ("read_test_report", {}),
                ("search_log", {"pattern": "failed"}),
                ("read_log_slice", {"start_line": 1, "end_line": 2}),
                ("get_git_diff", {}),
            ]
        )
    ]
    factory = model(
        monkeypatch,
        ScriptedTurn(text_chunks=["intermediate"], tool_calls=calls),
        ScriptedTurn(text_chunks=["root cause", " ci.log:L2"]),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "--github-run-url",
            URL,
            "--repo",
            REPO.lower(),
            "--post-pr-comment",
            "7",
            "--dry-run",
            "--compact-threshold",
            "12000",
        ],
    )
    cli.main()
    output = capsys.readouterr().out
    assert MARK in output and "root cause ci.log:L2" in output and URL in output
    assert "intermediate" not in output
    tools = [m for m in factory.return_value.recorded_requests[1] if m.role == "tool"]
    assert [m.name for m in tools] == [call.name for call in calls]
    assert all(not m.is_error for m in tools)
    assert "L2:" in tools[1].content and tools[-1].content.startswith("diff --git")
    assert (tmp_path / "runs/123/fixture/git.diff").is_file()
    assert all(call[1] == "GET" for call in http.calls)


async def test_actions_bot_updates_safely_with_empty_model_vars(
    http, monkeypatch, capsys, tmp_path
):
    http.fixture()
    http.respond(run())
    http.respond(pr())
    http.respond([{"id": 55, "user": BOT, "body": MARK}])
    http.respond({})
    summary = tmp_path / "summary"
    for key, value in {
        "GITHUB_ACTIONS": "true",
        "CI_DOCTOR_ACTIONS_TOKEN": "1",
        "GITHUB_TOKEN": TOKEN,
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_STEP_SUMMARY": str(summary),
        "LLM_MODEL": "",
        "LLM_BASE_URL": "",
    }.items():
        monkeypatch.setenv(key, value)
    factory = model(
        monkeypatch,
        ScriptedTurn(
            text_chunks=[
                f"::warning::untrusted </pre>@owner <img> {TOKEN} model-credential",
            ]
        ),
    )
    await cli.run_cli(
        None, "task", 3, None, github_run_url=URL, comment_on_associated_pr=True
    )
    factory.assert_called_once_with(
        api_key="model-credential", model="qwen-plus", base_url=cli.DASHSCOPE_BASE_URL
    )
    assert http.calls[-1][1:3] == ("PATCH", f"{ROOT}/issues/comments/55")
    assert all(call[2] != "/user" for call in http.calls)
    body = http.calls[-1][4]["body"]
    assert body.startswith(MARK) and body == summary.read_text().strip()
    assert "&lt;img&gt;" in body and "@owner" not in body
    assert TOKEN not in body and "model-credential" not in body
    assert capsys.readouterr().out == "PR #7 评论已同步\n"
    assert not list(tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize("reason", ["length", "content_filter", "incomplete", "empty", "rerun", "moved"])
async def test_never_post_partial_or_stale_diagnosis(http, monkeypatch, reason):
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    http.fixture()
    if reason == "rerun":
        http.respond(run(run_attempt=2))
    if reason == "moved":
        http.respond(run())
        http.respond(pr("e" * 40))
    model(
        monkeypatch,
        ScriptedTurn(
            text_chunks=[] if reason == "empty" else ["diagnosis"],
            finish_reason=(
                reason if reason in ("length", "content_filter", "incomplete") else "stop"
            ),
        ),
    )
    with pytest.raises(gh.GitHubError):
        await cli.run_cli(None, "task", 1, None, github_run_url=URL, post_pr_comment=7)
    assert all(call[1] == "GET" for call in http.calls)


async def test_cli_blocks_cross_repo_or_unbound_writes_before_network(
    http, monkeypatch, tmp_path
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REPOSITORY", "other/repo")
    for kwargs in (
        {"repo": "other/repo", "github_run_url": URL},
        {"repo": REPO, "github_run_url": URL},
        {"post_pr_comment": 7},
        {"dry_run": True},
        {"github_run_url": URL, "resume_session": tmp_path / "session"},
        {"github_run_url": URL + "$(echo injected)"},
    ):
        with pytest.raises(gh.GitHubError):
            await cli.run_cli(None, "task", 1, None, **kwargs)
    assert not http.calls


async def test_cli_legacy_fixture_still_streams(http, tmp_path, monkeypatch, capsys):
    model(monkeypatch, ScriptedTurn(text_chunks=["legacy result"]))
    await cli.run_cli(tmp_path, "task", 1, None)
    assert "legacy result" in capsys.readouterr().out and not http.calls


async def test_actions_without_pr_only_writes_summary(
    http, tmp_path, monkeypatch, capsys
):
    for item in (run(linked=False), {"jobs": [job()]}, b"failure", b"+changed"):
        http.respond(item)
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    model(monkeypatch, ScriptedTurn(text_chunks=["pipeline failed"]))
    await cli.run_cli(
        None, "task", 3, None, github_run_url=URL, comment_on_associated_pr=True
    )
    assert "pipeline failed" in summary.read_text()
    assert "pipeline failed" not in capsys.readouterr().out
    assert all(call[1] == "GET" for call in http.calls)


def test_cli_failure_redacts_provider_errors(http, monkeypatch, capsys):
    http.fixture()
    monkeypatch.setattr(
        cli,
        "OpenAICompatibleProvider",
        Mock(side_effect=ValueError("sensitive payload")),
    )
    monkeypatch.setattr(sys, "argv", ["cli.py", "--github-run-url", URL])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert "sensitive payload" not in captured.out + captured.err
    assert all(call[1] == "GET" for call in http.calls)


def test_failed_publish_restores_previous_fixture(http, monkeypatch, tmp_path):
    out = tmp_path / "fixture"
    out.mkdir()
    (out / "ci.log").write_text("previous")
    http.fixture()
    rename = type(out).rename

    def fail_new_directory(path, target):
        if target == out and path.name == "fixture":
            raise OSError("rename failed")
        return rename(path, target)

    monkeypatch.setattr(type(out), "rename", fail_new_directory)
    with pytest.raises(OSError, match="rename failed"):
        fetch(out)
    assert {p.name: p.read_text() for p in out.iterdir()} == {"ci.log": "previous"}


async def test_turn_limited_diagnosis_is_posted_with_a_warning(http, monkeypatch, capsys):
    """回归：轮数用尽时仍输出诊断，并向读者说明证据可能不完整"""
    http.fixture()
    model(
        monkeypatch,
        ScriptedTurn(tool_calls=[ToolCall(id="1", name="read_test_report", arguments={})]),
        ScriptedTurn(text_chunks=["root cause"]),
    )
    await cli.run_cli(
        None, "task", 2, None, github_run_url=URL, post_pr_comment=7, dry_run=True
    )
    output = capsys.readouterr().out
    assert cli.TURN_LIMIT_NOTE in output and "root cause" in output
