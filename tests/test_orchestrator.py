import json
from collections.abc import Callable
from pathlib import Path

import pytest

from diagnosis.orchestrator import (
    JobDiagnosisResult,
    run_multi_job_orchestration,
    synthesize_multi_job_report,
)
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import TokenUsage, ToolCall

ROOT = Path(__file__).resolve().parent.parent
JOB_DIRS = [
    ROOT / "fixtures" / "case_01_timezone_bug",
    ROOT / "fixtures" / "case_02_noisy_log_oom",
    ROOT / "fixtures" / "case_03_buried_middle_error",
]


def _make_factory(
    delay_sec: float, synthesis: str
) -> tuple[dict[str, MockLLMProvider], Callable[[str], MockLLMProvider]]:
    created: dict[str, MockLLMProvider] = {}

    def factory(label: str) -> MockLLMProvider:
        if label == "__synthesizer__":
            p = MockLLMProvider(
                turns=[
                    ScriptedTurn(
                        text_chunks=[synthesis],
                        usage=TokenUsage(input_tokens=300, output_tokens=90),
                    )
                ]
            )
        else:
            p = MockLLMProvider(
                turns=[
                    ScriptedTurn(
                        tool_calls=[ToolCall(id="c1", name="read_test_report", arguments={})],
                        delay_sec=delay_sec,
                    ),
                    ScriptedTurn(
                        text_chunks=[f"Job `{label}` 诊断结论已完成。"],
                        delay_sec=delay_sec,
                    ),
                ]
            )
        created[label] = p
        return p

    return created, factory


async def test_parallel_subagent_fanout_beats_serial_and_isolates_context():
    """测：3 个独立 CI Job 并行 Subagent 扇出 —— 耗时显著低于串行、各子上下文严格隔离、汇总归属不串台"""
    incorrect = "三个 Job 来自同一次提交，具有共同根因。"
    serial_providers, serial_factory = _make_factory(delay_sec=0.05, synthesis=incorrect)
    serial_res = await run_multi_job_orchestration(
        JOB_DIRS, serial_factory, parallel=False
    )

    parallel_providers, parallel_factory = _make_factory(delay_sec=0.05, synthesis=incorrect)
    parallel_res = await run_multi_job_orchestration(
        JOB_DIRS, parallel_factory, parallel=True
    )

    # 1. 并行总耗时应显著低于串行（3 个 Job 各睡 2*50ms = 100ms，串行 ~300ms vs 并行 ~100ms）
    assert parallel_res.wall_clock_ms < serial_res.wall_clock_ms * 0.75

    # 2. 上下文严格隔离：case_01 子 Agent 的消息里绝不能出现 case_02 的 OOM 报告
    case1_tool_msgs = [
        m.content
        for req in parallel_providers["case_01_timezone_bug"].recorded_requests
        for m in req
        if m.role == "tool"
    ]
    assert any("test_invoice_created_at_utc" in c for c in case1_tool_msgs)
    assert all("test_import_large_catalog_stream" not in c for c in case1_tool_msgs)

    # 3. 两条路径都应从实际报告读取归属，不能被汇总模型的错误结论覆盖。
    commits = ["a1b2c3d", "f9e8d7c", "77c0ffee"]
    for providers, result in (
        (serial_providers, serial_res),
        (parallel_providers, parallel_res),
    ):
        assert [job.commit for job in result.jobs] == commits
        system, user = providers["__synthesizer__"].recorded_requests[0]
        assert "本次提交" not in system.content + user.content
        assert "提交级" not in system.content
        assert "不得据此推断共同根因" in system.content
        assert "Runner env:" not in user.content
        assert "test_invoice_created_at_utc" not in user.content
        for text in (user.content, result.synthesized_report):
            assert text.startswith("提交归属：涉及多个提交")
            for jdir, commit in zip(JOB_DIRS, commits, strict=True):
                assert f"Job: {jdir.name} (commit={commit}," in text
                assert f"Job `{jdir.name}` 诊断结论已完成。" in text
        assert incorrect not in result.synthesized_report
        assert "未获得有效排序" in result.synthesized_report
        assert result.synthesis_tokens == 390


@pytest.mark.parametrize(
    ("commits", "expected", "conclusion"),
    [
        ([" abc1234 ", "abc1234"], ["abc1234", "abc1234"], "所有 Job 来自同一提交"),
        (["abc1234", None], ["abc1234", None], "信息不足"),
        (["", "  "], [None, None], "信息不足"),
        (["abc1234", "def5678", None], ["abc1234", "def5678", None], "涉及多个提交"),
    ],
)
async def test_commit_attribution_and_priority(tmp_path, commits, expected, conclusion):
    dirs = []
    for i, commit in enumerate(commits):
        job = tmp_path / f"job-{i}"
        job.mkdir()
        (job / "test_report.json").write_text(json.dumps({"commit": commit}), encoding="utf-8")
        dirs.append(job)

    order = [job.name for job in reversed(dirs)]
    providers, factory = _make_factory(delay_sec=0, synthesis=json.dumps(order))
    result = await run_multi_job_orchestration(dirs, factory)
    assert [job.commit for job in result.jobs] == expected
    prompt = providers["__synthesizer__"].recorded_requests[0][1].content
    for text in (prompt, result.synthesized_report):
        assert text.startswith(f"提交归属：{conclusion}")
        for job, commit in zip(dirs, expected, strict=True):
            assert f"Job: {job.name} (commit={commit or '未知'}," in text
    assert "建议修复顺序：" + " → ".join(order) in result.synthesized_report


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        (None, None),
        ("bad json", None),
        ("[]", None),
        ('{"nested": {"commit": "abc1234"}}', None),
        ('{"commit": 123}', None),
        ('{"commit": "def5678"}', "def5678"),
    ],
)
async def test_commit_comes_from_local_report_without_tool_call(tmp_path, report, expected):
    if report is not None:
        (tmp_path / "test_report.json").write_text(report, encoding="utf-8")

    # 即使子模型从未读取报告且声称知道 commit，归属也只能来自本地报告。
    def factory(label):
        return MockLLMProvider([ScriptedTurn(text_chunks=["commit=abc1234"])])

    result = await run_multi_job_orchestration([tmp_path], factory)
    assert result.jobs[0].commit == expected
    assert f"Job: {tmp_path.name} (commit={expected or '未知'}," in result.synthesized_report


async def test_legacy_job_without_commit_and_invalid_priority():
    job = JobDiagnosisResult(
        job_name="build",
        summary="构建失败",
        turns=1,
        tool_calls=0,
        total_tokens=10,
        duration_ms=1,
        stop_reason="completed",
    )
    assert job.commit is None
    provider = MockLLMProvider([ScriptedTurn(text_chunks=['["build", "invented"]'])])
    report, _ = await synthesize_multi_job_report([job], provider)
    assert "信息不足" in report
    assert "commit=未知" in report
    assert "invented" not in report
