"""GitHub REST boundary. Only validated IDs determine API paths and fixture names."""

import io
import json
import os
import re
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import closing
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

COMMENT_MARKER = "<!-- ci-doctor:pr-triage -->"
_API = "api.github.com"
_JSON = "application/vnd.github+json"
_DIFF = "application/vnd.github.diff"
_MIB = 1024 * 1024
_MAX_LOG_BYTES = 24 * _MIB
_MAX_ARCHIVE_MEMBERS = 128
_REDIRECTS = (301, 302, 303, 307, 308)
_RUN_URL = re.compile(
    r"https://github\.com/([A-Za-z0-9](?:-?[A-Za-z0-9])*)/"
    r"([A-Za-z0-9_.-]{1,100})/actions/runs/([1-9][0-9]{0,18})"
)
_ANSI = re.compile(
    r"\x1b\][^\a\x1b\r\n]*(?:\a|\x1b\\)|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
_CREDENTIAL = re.compile(
    r"(?i)\b(?:github_pat_|gh[opusr]_|sk-)[a-z0-9_-]{12,}"
    r"|\bBearer[ \t]+\S+|\b[\w-]{0,64}(?:api[_-]?key|token|password|secret)"
    r"[ \t]*[:=][ \t]*['\"]?[^\s'\"]+"
)


class GitHubError(RuntimeError):
    """Safe to display. Never include response bodies, signed URLs or credentials."""


def parse_run_url(url: str) -> tuple[str, str, int]:
    match = _RUN_URL.fullmatch(url)
    if not match or len(match[1]) > 39 or match[2] in (".", ".."):
        raise ValueError(
            "需要完整的 https://github.com/<owner>/<repo>/actions/runs/<run_id>"
        )
    return match[1], match[2], int(match[3])


def _positive_id(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise GitHubError("GitHub 标识必须是正整数。")
    return value


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def redact(text: str, token: str | None = None) -> str:
    text = strip_ansi(text)
    for secret in (token, os.getenv("DASHSCOPE_API_KEY"), os.getenv("LLM_API_KEY")):
        if secret:
            text = text.replace(secret, "***")
    return _CREDENTIAL.sub("***", text)


class _GitHub:
    def __init__(self, owner: str, repo: str, token: str | None):
        self.repo = f"{owner}/{repo}"
        parse_run_url(f"https://github.com/{self.repo}/actions/runs/1")
        self.token = token

    def request(
        self,
        path: str,
        *,
        accept: str = _JSON,
        method: str = "GET",
        body: str | None = None,
        limit: int = 12 * _MIB,
    ) -> tuple[bytes, bool]:
        host = _API
        target = "/user" if path == "/user" else f"/repos/{self.repo}/{path}"
        headers = {
            "User-Agent": "ci-doctor",
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if body is not None:
            headers["Content-Type"] = "application/json"
        payload = json.dumps({"body": body}).encode() if body is not None else None

        try:
            for _ in range(4):
                with closing(HTTPSConnection(host, timeout=30)) as conn:
                    conn.request(method, target, body=payload, headers=headers)
                    with conn.getresponse() as response:
                        if response.status in _REDIRECTS and path.endswith("/logs"):
                            # A signed log URL is sufficient. Never forward GitHub headers.
                            url = urlsplit(response.getheader("Location", ""))
                            if (
                                url.scheme != "https"
                                or not url.hostname
                                or url.username is not None
                            ):
                                raise GitHubError("非法的日志下载重定向。")
                            host = url.netloc
                            target = url.path + ("?" + url.query if url.query else "")
                            headers = {"User-Agent": "ci-doctor"}
                            continue
                        if response.status not in (200, 201):
                            raise GitHubError(
                                f"GitHub 请求失败（HTTP {response.status}）。"
                            )
                        length = response.getheader("Content-Length")
                        data = response.read(limit + 1)
                        if len(data) > limit or (
                            length is not None and len(data) != int(length)
                        ):
                            raise GitHubError("GitHub 响应过大或不完整。")
                        return data, 'rel="next"' in response.getheader("Link", "")
        except (HTTPException, OSError, ValueError) as exc:
            raise GitHubError(
                f"GitHub 网络请求异常（{type(exc).__name__}）。"
            ) from None
        raise GitHubError("日志重定向次数超限。")

    def json(self, path: str) -> dict:
        return json.loads(self.request(path)[0])

    def pages(self, path: str, key: str | None = None) -> Iterator[dict]:
        # Rebuild the next request locally instead of trusting a Link URL with credentials.
        count = 0
        for page in range(1, 101):
            data, more = self.request(f"{path}?per_page=100&page={page}")
            payload = json.loads(data)
            rows = payload[key] if key else payload
            if not isinstance(rows, list):
                raise GitHubError("GitHub 分页响应无效。")
            yield from rows
            count += len(rows)
            if not more:
                if key and count != payload.get("total_count", count):
                    raise GitHubError("GitHub 分页数据不完整。")
                return
        raise GitHubError("GitHub 分页超限。")


def _failed_run(api: _GitHub, run_id: int) -> dict:
    run = api.json(f"actions/runs/{_positive_id(run_id)}")
    url = f"https://github.com/{api.repo}/actions/runs/{run_id}"
    if (
        run["id"] != run_id
        or run["html_url"].lower() != url.lower()
        or run["repository"]["full_name"].lower() != api.repo.lower()
        or not re.fullmatch(r"[0-9a-f]{40}", run["head_sha"])
        or run["status"] != "completed"
        or run["conclusion"] != "failure"
    ):
        raise GitHubError("目标必须是指定仓库中已结束且失败的 Run。")
    return run


def _matches_head(api: _GitHub, run: dict, pr: dict) -> bool:
    head = pr["head"]
    return (
        pr["state"] == "open"
        and pr["base"]["repo"]["full_name"].lower() == api.repo.lower()
        and head["sha"] == run["head_sha"]
        and head["ref"] == run["head_branch"]
        and head["repo"] is not None
        and run["head_repository"] is not None
        and head["repo"]["id"] == run["head_repository"]["id"]
    )


def _associated_pr(api: _GitHub, run: dict, requested: int | None) -> int | None:
    if requested is not None:
        _positive_id(requested)
    linked = run["pull_requests"]
    if not linked and run["event"] == "pull_request" and run["head_repository"]:
        # Fork runs can have an empty pull_requests list. No branch-only matching.
        linked = [
            pr
            for pr in api.pages(f"commits/{run['head_sha']}/pulls")
            if _matches_head(api, run, pr)
        ]
    numbers = {
        _positive_id(pr["number"])
        for pr in linked
        if pr["head"]["sha"] == run["head_sha"]
    }
    if requested is not None and requested not in numbers:
        raise GitHubError("该 PR 与源 Run 不匹配。")
    if requested is None and len(numbers) != 1:
        return None
    number = requested or numbers.pop()
    pr = api.json(f"pulls/{number}")
    if pr["number"] == number and _matches_head(api, run, pr):
        return number
    if requested is not None:
        raise GitHubError("PR 已关闭或提交与源 Run 不匹配。")
    return None


def verify_comment_target(owner: str, repo: str, report: dict, token: str) -> None:
    """Reject a stale diagnosis after a rerun, new push, or closed PR."""
    api = _GitHub(owner, repo, token)
    run = _failed_run(api, report["run_id"])
    if (
        run["head_sha"] != report["commit"]
        or run["run_attempt"] != report["run_attempt"]
    ):
        raise GitHubError("Run 已更新，已阻止发布旧诊断。")
    _associated_pr(api, run, _positive_id(report["pr_number"]))


def _unpack_log(data: bytes, budget: int) -> bytes:
    if data.startswith((b"PK\x03\x04", b"PK\x05\x06")) or zipfile.is_zipfile(
        io.BytesIO(data)
    ):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if len(archive.infolist()) > _MAX_ARCHIVE_MEMBERS:
                    raise GitHubError("日志压缩包文件过多。")
                parts = []
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    if info.compress_type not in (
                        zipfile.ZIP_STORED,
                        zipfile.ZIP_DEFLATED,
                    ):
                        raise GitHubError("不支持该日志压缩格式。")
                    budget -= info.file_size + int(bool(parts))
                    if budget < 0:
                        raise GitHubError("解压后日志过大。")
                    # Bound the inflater even if a member lies about its size.
                    # Never extract archive paths to disk.
                    with archive.open(info) as stream:
                        part = stream.read(info.file_size + 1)
                    if len(part) != info.file_size:
                        raise GitHubError("压缩包内日志长度异常。")
                    parts.append(part)
                data = b"\n".join(parts)
        except GitHubError:
            raise
        except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
            raise GitHubError("无法读取完整的日志压缩包。") from exc
    elif len(data) > budget:
        raise GitHubError("日志过大。")
    if not data.strip():
        raise GitHubError("失败 Job 的日志为空。")
    return data


def _publish_fixture(out: Path, files: dict[str, str]) -> None:
    """Stage the complete fixture on the same filesystem. Restore on rename failure."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "fixture"
        stage.mkdir(mode=0o700)
        for name, text in files.items():
            (stage / name).write_text(text, encoding="utf-8")
        old = Path(tmp) / "previous"
        if out.is_symlink():
            raise GitHubError("拒绝写入符号链接样本目录。")
        if out.exists():
            if any(p.name not in files or not p.is_file() for p in out.iterdir()):
                raise GitHubError("样本目录包含其他文件，已取消更新。")
            out.rename(old)
        try:
            stage.rename(out)
        except OSError:
            if old.exists():
                old.rename(out)
            raise


def fetch_github_run_fixture(
    owner: str,
    repo: str,
    run_id: int,
    out_dir: Path,
    token: str | None = None,
    pr_number: int | None = None,
) -> dict:
    """Return the validated report only after all three read-only inputs are ready."""
    api = _GitHub(owner, repo, token)
    run = _failed_run(api, run_id)
    number = _associated_pr(api, run, pr_number)
    jobs, failures, logs = [], [], []
    remaining = _MAX_LOG_BYTES
    for job in api.pages(f"actions/runs/{run_id}/jobs", "jobs"):
        if job["conclusion"] not in (
            "failure",
            "timed_out",
            "startup_failure",
            "action_required",
        ):
            continue
        if (
            job["run_id"] != run_id
            or job.get("head_sha", run["head_sha"]) != run["head_sha"]
        ):
            raise GitHubError("Job 不属于指定 Run。")
        job_id = _positive_id(job["id"])
        name = redact(job["name"], token)
        steps = [
            {
                "number": step["number"],
                "name": redact(step["name"], token),
                "status": step["status"],
                "conclusion": step["conclusion"],
            }
            for step in job.get("steps", [])
        ]
        failed = [
            s["name"] for s in steps if s["conclusion"] in ("failure", "timed_out")
        ]
        failures.append(
            {
                "test": name,
                "error_type": job["conclusion"],
                "message": ", ".join(failed) or job["conclusion"],
            }
        )
        jobs.append(
            {
                "id": job_id,
                "name": name,
                "html_url": job["html_url"],
                "conclusion": job["conclusion"],
                "status": job["status"],
                "steps": steps,
            }
        )
        data, _ = api.request(f"actions/jobs/{job_id}/logs", limit=12 * _MIB)
        raw = _unpack_log(data, remaining)
        remaining -= len(raw)
        log = redact(raw.decode("utf-8-sig", errors="replace"), token)
        if not log.strip():
            raise GitHubError("失败 Job 的日志没有可读内容。")
        logs.append(f"=== Job {job_id}: {name} ===\n{log}")
    if not jobs:
        raise GitHubError("该 Run 没有可诊断的失败 Job。")

    diff_path = f"pulls/{number}" if number else f"commits/{run['head_sha']}"
    diff, _ = api.request(diff_path, accept=_DIFF, limit=4 * _MIB)
    report = {
        "run_id": run_id,
        "run_attempt": run["run_attempt"],
        "commit": run["head_sha"],
        "html_url": run["html_url"],
        "status": "failed",
        "conclusion": run["conclusion"],
        "workflow": redact(run["name"], token),
        "event": run["event"],
        "pr_number": number,
        "summary": {"failed": len(jobs), "unit": "jobs"},
        "failures": failures,
        "jobs": jobs,
    }
    _publish_fixture(
        Path(out_dir),
        {
            "test_report.json": json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            "ci.log": "\n".join(logs),
            "git.diff": redact(diff.decode("utf-8", errors="replace"), token),
        },
    )
    return report


def upsert_pr_comment(
    owner: str,
    repo: str,
    pr_number: int,
    body: str,
    token: str | None,
    dry_run: bool = False,
) -> str:
    """Create or edit only the authenticated author's marked PR comment."""
    path = f"issues/{_positive_id(pr_number)}/comments"
    content = redact(body.replace(COMMENT_MARKER, "").strip(), token)
    if not content:
        raise GitHubError("诊断为空，取消评论。")
    text = f"{COMMENT_MARKER}\n{content}"
    if dry_run:
        return text
    if not token:
        raise GitHubError("发布 PR 评论需要 GITHUB_TOKEN。")

    api = _GitHub(owner, repo, token)
    # Installation tokens cannot call /user. Only opt in for our workflow's
    # built-in token, never infer bot ownership from an authentication error.
    actions = (
        os.getenv("GITHUB_ACTIONS") == "true"
        and os.getenv("CI_DOCTOR_ACTIONS_TOKEN") == "1"
    )
    author_id = 41898282 if actions else _positive_id(api.json("/user")["id"])
    for comment in api.pages(path):
        user = comment.get("user") or {}
        if user.get("id") != author_id:
            continue
        if actions and user.get("login") != "github-actions[bot]":
            continue
        previous = comment.get("body") or ""
        if previous.splitlines()[:1] == [COMMENT_MARKER]:
            if previous != text:
                api.request(
                    f"issues/comments/{_positive_id(comment['id'])}",
                    method="PATCH",
                    body=text,
                )
            return text
    api.request(path, method="POST", body=text)
    return text
