import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "evals") not in sys.path:
    sys.path.insert(0, str(ROOT / "evals"))

from diagnosis.workflow import read_tail_lines_with_numbers, run_fixed_workflow
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import TokenUsage, ToolCall
from runner import evaluate_fixture, render_markdown_report, score_evidence

CASE_03_DIR = ROOT / "fixtures" / "case_03_buried_middle_error"


def test_tail_truncation_blinds_fixed_workflow_on_buried_middle_error():
    """测：case_03 关键报错埋在 L165~L167，固定截尾 80 行完全看不到它们（这正是 Agent 的价值所在）"""
    tail_text = read_tail_lines_with_numbers(CASE_03_DIR / "ci.log", tail_lines=80)
    assert "L515:" in tail_text
    assert "L165:" not in tail_text
    assert "re-serialized JSON" not in tail_text


async def test_fixed_workflow_runs_single_turn_with_tail_log():
    """测：固定工作流严格只发 1 轮 LLM 请求且不带 tools"""
    provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                text_chunks=["根据 git.diff 怀疑 src/webhook/auth.py，但日志末尾未包含详细堆栈。"],
                usage=TokenUsage(input_tokens=600, output_tokens=80),
            )
        ]
    )
    res = await run_fixed_workflow(CASE_03_DIR, provider, tail_lines=80)
    assert res.turns == 1
    assert res.tool_calls == 0
    assert res.usage.total_tokens == 680
    assert len(provider.recorded_requests) == 1
    assert "test_report.json" in provider.recorded_requests[0][1].content


def test_score_evidence_supports_flexible_line_citations():
    """测：证据打分器能合理识别 ci.log:165、ci.log:L166、第 167 行以及行范围 L165-L167"""
    required = ["ci.log:165", "ci.log:166", "ci.log:167", "src/webhook/auth.py"]

    good_output = "根因在 src/webhook/auth.py，日志证据见 ci.log:L165-L167。"
    matched, missing = score_evidence(good_output, required)
    assert len(matched) == 4
    assert missing == []

    partial_output = "怀疑是 src/webhook/auth.py 改坏了，日志里没有看到具体报错行。"
    matched2, missing2 = score_evidence(partial_output, required)
    assert matched2 == ["src/webhook/auth.py"]
    assert len(missing2) == 3


async def test_evaluate_fixture_head_to_head_workflow_vs_agent(tmp_path: Path):
    """测：端到端并排评测 Workflow vs Agent，验证 Agent 在 case_03 上命中率显著领先并生成 Markdown 表"""
    wf_provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                text_chunks=["从 diff 看可能是 src/webhook/auth.py，但日志末尾 80 行缺失报错细节。"],
                usage=TokenUsage(input_tokens=700, output_tokens=60),
            )
        ]
    )
    ag_provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(id="c1", name="search_log", arguments={"pattern": "SignatureMismatchError|WARNING"}),
                    ToolCall(id="c2", name="get_git_diff", arguments={}),
                ],
                usage=TokenUsage(input_tokens=500, output_tokens=50),
            ),
            ScriptedTurn(
                text_chunks=[
                    "根因：src/webhook/auth.py 使用 json.dumps 重新序列化导致 HMAC 失败。"
                    "关键证据：ci.log:L165、ci.log:L166、ci.log:L167。"
                ],
                usage=TokenUsage(input_tokens=800, output_tokens=90),
            ),
        ]
    )

    rows = await evaluate_fixture(
        CASE_03_DIR,
        wf_provider,
        ag_provider,
        tail_lines=80,
        artifacts_dir=tmp_path,
    )
    assert len(rows) == 2
    wf_row, ag_row = rows[0], rows[1]

    assert wf_row.mode == "workflow"
    assert wf_row.evidence_hits == 1  # 只命中了 src/webhook/auth.py，漏了中间 3 行日志证据
    assert ag_row.mode == "agent"
    assert ag_row.evidence_hits == 4  # 4/4 全命中！
    assert ag_row.tool_calls == 2
    assert (tmp_path / "case_03_buried_middle_error_agent_events.jsonl").exists()

    md = render_markdown_report(rows, "mock-model")
    assert "| `case_03_buried_middle_error` | **workflow** | 1/4 | 25%" in md
    assert "| `case_03_buried_middle_error` | **agent** | 4/4 | 100%" in md
