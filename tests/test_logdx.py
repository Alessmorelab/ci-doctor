import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "evals") not in sys.path:
    sys.path.insert(0, str(ROOT / "evals"))

import logdx
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import TokenUsage, ToolCall

CASE = "lint-react-001"
ANSWER = {
    "summary": "prettier failed",
    "root_cause_category": "lint_failure",
    "root_cause": "File is not formatted",
    "confidence": 0.9,
    "relevant_files": ["a.js"],
    "evidence": [{"quote": "L2: error: not formatted", "reason": "says so"}],
}
SCORER = """
def score_case(*, diagnosis, ground_truth, context_text):
    ok = diagnosis["metadata"]["provider_error"] is None
    quotes = [e["quote"] in context_text for e in diagnosis["evidence"]]
    return {
        "diagnosis_score_v1_1": 0.8, "category_match_score_v1_1": float(ok),
        "critical_signal_mention_recall": float(ok),
        "valid_evidence_quote_rate": sum(quotes) / len(quotes) if quotes else None,
        "confident_error_v1_1": False, "forbidden_claim_violations": [],
    }
"""


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """离线的迷你数据集，结构与下载后的真实数据相同（CI 不联网下载基准）。"""

    def write(relative: str, text: str) -> None:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    case = logdx.case_directories()[CASE]
    write(f"{case}/ci.log", "setup\nerror: not formatted\nexit 1")
    write(
        f"{case}/case.json",
        json.dumps({"case_id": CASE, "job_name": "lint", "failure_category": "LEAK", "notes": "LEAK"}),
    )
    signal = {"importance": "critical", "evidence_lines": [[2, 2]]}
    write(f"{case}/ground_truth.json", json.dumps({"required_signals": [signal]}))
    write("prompts/agent_v1.md", "intro ## Rules\nbe factual\n## Input\nignored")
    write("prompts/debugger_v1.md", "debugger")
    write("tools/evaluate_diagnosis.py", SCORER)
    for path in logdx.MANIFEST["files"]:
        if path.endswith("eval_diagnosis_real-agent-v1.json"):
            method = {"method": "raw", "cases": [{"case_id": CASE, "diagnosis_score_v1_1": 0.675}]}
            write(path, json.dumps({"methods": [method]}))
    return tmp_path


def _run(data_dir: Path, provider, modes: list[str]) -> list[logdx.LogdxRow]:
    return asyncio.run(
        logdx.run_benchmark(
            [CASE], modes, provider, "mock", data_dir / "out",
            max_turns=2, concurrency=1, data_dir=data_dir,
        )
    )


def test_agent_run_is_scored_without_leaking_the_answer(data_dir: Path):
    """测：Agent 走真实工具循环，得到官方分数；答案字段绝不进入提示词"""
    provider = MockLLMProvider(
        turns=[
            ScriptedTurn(tool_calls=[ToolCall(id="1", name="search_log", arguments={"pattern": "error"})]),
            ScriptedTurn(text_chunks=["```json\n", json.dumps(ANSWER), "\n```"]),
        ]
    )
    (row,) = _run(data_dir, provider, ["agent"])
    assert (row.score, row.baseline, row.status) == (0.8, 0.675, "completed")
    assert row.critical_seen == 1.0
    assert row.valid_quotes == 1.0  # 引文里的 "L2: " 行号前缀已去掉
    prompt = "".join(m.content for m in provider.recorded_requests[0])
    assert "LEAK" not in prompt and "be factual" in prompt and "3 lines" in prompt
    assert "ignored" not in prompt
    saved = json.loads((data_dir / "out" / f"{CASE}_agent.json").read_text(encoding="utf-8"))
    assert saved["seen_lines"] == [2] and saved["diagnosis"]["confidence"] == 0.9


@pytest.mark.parametrize(
    ("turn", "status"),
    [
        (ScriptedTurn(text_chunks=["no json here"]), "invalid_json"),
        (ScriptedTurn(text_chunks=[json.dumps(ANSWER)], finish_reason="content_filter"), "content_filter"),
        (None, "error:RuntimeError"),
    ],
)
def test_failed_runs_count_as_zero(data_dir: Path, turn, status):
    """测：格式错误、半截回答、接口异常都记 0 分并保留在分母里"""
    provider = MockLLMProvider(turns=[turn] if turn else [])
    (row,) = _run(data_dir, provider, ["workflow"])
    assert (row.score, row.status) == (0.0, status)
    assert "0.000" in logdx.render_report([row], "mock")


def test_agent_hitting_turn_limit_scores_zero(data_dir: Path):
    """测：停用工具后仍不作答，记 0 分"""
    turn = ScriptedTurn(
        text_chunks=[json.dumps(ANSWER)],
        tool_calls=[ToolCall(id="1", name="search_log", arguments={"pattern": "x"})],
        usage=TokenUsage(input_tokens=1, output_tokens=1),
    )
    (row,) = _run(data_dir, MockLLMProvider(turns=[turn, turn]), ["agent"])
    assert (row.score, row.status, row.tool_calls) == (0.0, "max_turns", 1)


def test_normalize_log_keeps_line_numbers():
    """测：去颜色码后行号仍按 \\n 计数，不受 splitlines 的特殊断行字符影响"""
    raw = "\x1b[31mred\x1b[0m\r\n^[[38;5;9mFAIL^[[0m\u2028same line\nprogress\rdone\n"
    assert logdx.normalize_log(raw).splitlines() == ["red", "FAIL same line", "progress done"]


def test_manifest_covers_official_cases():
    """测：清单锁定 35 个样本，哈希算法与 git blob 一致"""
    cases = logdx.case_directories()
    assert len(cases) == 35 and set(logdx.SMOKE_CASES) <= set(cases)
    assert logdx._git_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_download_with_wrong_hash_is_rejected(tmp_path: Path, monkeypatch):
    import io

    monkeypatch.setattr(logdx.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"evil"))
    with pytest.raises(RuntimeError, match="校验失败"):
        logdx._ensure_file("LICENSE", tmp_path)
    assert not (tmp_path / "LICENSE").exists()
