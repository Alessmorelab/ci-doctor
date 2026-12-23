import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "evals") not in sys.path:
    sys.path.insert(0, str(ROOT / "evals"))

from diagnosis.workflow import read_tail_lines_with_numbers, run_fixed_workflow
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import TokenUsage, ToolCall
from runner import (
    discover_fixtures,
    evaluate_fixture,
    extract_log_citations,
    render_markdown_report,
    score_evidence,
    score_root_cause,
)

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
                    ToolCall(id="c1", name="search_log", arguments={"pattern": "SignatureMismatchError|WARNING|raw_body="}),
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
    assert wf_row.root_cause_ok is False
    assert ag_row.root_cause_ok is True
    assert ag_row.unseen_citations == []
    assert (tmp_path / "case_03_buried_middle_error_agent_events.jsonl").exists()
    # 两种模式的原始答案都要留档，否则打分规则变化后无法复核
    saved = tmp_path / "case_03_buried_middle_error_workflow_output.md"
    assert "日志末尾 80 行缺失报错细节" in saved.read_text(encoding="utf-8")
    assert (tmp_path / "case_03_buried_middle_error_agent_output.md").exists()

    md = render_markdown_report(rows, "mock-model")
    assert "| `case_03_buried_middle_error` | **workflow** | 1/4 | 25%" in md
    assert "| `case_03_buried_middle_error` | **agent** | 4/4 | 100%" in md


@pytest.mark.parametrize(
    ("text", "explicit", "bare"),
    [
        ("见 **ci.log:L15–L18** 与 `ci.log:22`", {15, 16, 17, 18, 22}, set()),
        ("`ci.log:L165`–`ci.log:L167`", {165, 166, 167}, set()),
        ("ci.log:L165、L166 / L168", {165, 166, 168}, set()),
        ("ci.log:18, 22。", {18, 22}, set()),
        ("ci.log 第 165-167 行", {165, 166, 167}, set()),
        ("见 L18，以及第 22 行", set(), {18, 22}),
        # 破折号后面是说明文字，不是范围终点
        ("ci.log:L163 — 264 通过 / 1 失败", {163}, set()),
        # 以下都不是对 ci.log 的行号引用
        ("请执行步骤 1-3，第 2 个用例，2026-12-09T08:00:00", set(), set()),
        ("invoice.py:18、auth.py:L41、invoice.py 第 18 行", set(), set()),
        ("ci.log:L2, 42 passed", {2}, set()),
        ("ci.log:L1-L515", set(), set()),
    ],
)
def test_extract_log_citations(text, explicit, bare):
    """测：只认真正指向 ci.log 的行号，步骤编号、日期、其他文件的行号都不算"""
    assert extract_log_citations(text) == (explicit, bare)


def test_citing_unseen_line_is_not_evidence():
    """回归：模型没读到过的行，无论是编造引用还是声明缺失，都不算命中"""
    required = ["ci.log:1", "ci.log:385"]
    text = "材料缺失 ci.log:L1；OOM 见 ci.log:L385。"
    assert score_evidence(text, required, set(range(344, 424))) == (
        ["ci.log:385"],
        ["ci.log:1"],
    )


def test_wrong_root_cause_fails_even_with_all_evidence():
    """回归：引用齐全但结论错误时，根因必须判错"""
    gt = json.loads((CASE_03_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    wrong = (
        "## 根本原因\n数据库连接池耗尽，与 src/webhook/auth.py 无关。\n"
        "## 关键证据\nci.log:L165-L167 提到 raw_body 与 json.dumps。"
    )
    assert score_evidence(wrong, gt["required_evidence"])[1] == []
    assert score_root_cause(wrong, gt["root_cause_concepts"]) is False


def test_reference_root_causes_satisfy_their_own_concepts():
    """测：每个样本的标准答案满足自己的概念组，且不会误判为其他样本的根因"""
    truths = [
        json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
        for d in discover_fixtures(ROOT / "fixtures")
    ]
    for truth in truths:
        for other in truths:
            assert score_root_cause(
                truth["root_cause"], other["root_cause_concepts"]
            ) is (truth is other)
    assert score_root_cause("任意结论", []) is None


async def test_eval_flags_unseen_citations_and_partial_workflow(tmp_path: Path):
    """回归：workflow 引用截尾之外的行会被标出，被截断的回答不再写成 completed"""
    fixture = ROOT / "fixtures" / "case_02_noisy_log_oom"
    wf = MockLLMProvider(
        turns=[
            ScriptedTurn(
                text_chunks=["内存上限见 ci.log:L1，OOM 见 ci.log:L386"],
                finish_reason="content_filter",
            )
        ]
    )
    agent = MockLLMProvider(turns=[ScriptedTurn(text_chunks=["OOM 见 ci.log:L386"])])
    wf_row, ag_row = await evaluate_fixture(fixture, wf, agent)
    assert wf_row.matched_evidence == ["ci.log:386"]
    assert wf_row.unseen_citations == [1]
    assert wf_row.stop_reason == "content_filter"
    # Agent 没有调用任何工具，凭空引用的行号同样不算
    assert ag_row.matched_evidence == []
    assert ag_row.unseen_citations == [386]
    assert "| ✗ | L1 | content_filter |" in render_markdown_report([wf_row], "m")
