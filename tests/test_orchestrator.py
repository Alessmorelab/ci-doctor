from pathlib import Path

from diagnosis.orchestrator import run_multi_job_orchestration
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import TokenUsage, ToolCall

ROOT = Path(__file__).resolve().parent.parent
JOB_DIRS = [
    ROOT / "fixtures" / "case_01_timezone_bug",
    ROOT / "fixtures" / "case_02_noisy_log_oom",
    ROOT / "fixtures" / "case_03_buried_middle_error",
]


def _make_factory(delay_sec: float) -> tuple[dict[str, MockLLMProvider], callable]:
    created: dict[str, MockLLMProvider] = {}

    def factory(label: str) -> MockLLMProvider:
        if label == "__synthesizer__":
            p = MockLLMProvider(
                turns=[
                    ScriptedTurn(
                        text_chunks=[
                            "汇总完成：\n"
                            "- case_01_timezone_bug: 时区回归 (ci.log:L2, L18)\n"
                            "- case_02_noisy_log_oom: 无界缓存 OOM (ci.log:L386)\n"
                            "- case_03_buried_middle_error: HMAC 验签用 json.dumps (ci.log:L166)"
                        ],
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
    serial_providers, serial_factory = _make_factory(delay_sec=0.05)
    serial_res = await run_multi_job_orchestration(
        JOB_DIRS, serial_factory, parallel=False
    )

    parallel_providers, parallel_factory = _make_factory(delay_sec=0.05)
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

    # 3. 汇总层只接收各 Subagent 的精炼摘要，并且保留了全部 3 个 Job 的清晰归属
    synth_prompt = parallel_providers["__synthesizer__"].recorded_requests[0][1].content
    for jdir in JOB_DIRS:
        assert jdir.name in synth_prompt
        assert jdir.name in parallel_res.synthesized_report
    # 原始冗长日志没有被透传进主控汇总层
    assert "Runner env:" not in synth_prompt
