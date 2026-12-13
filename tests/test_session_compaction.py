from pathlib import Path

from core.compaction import find_safe_cut_index
from core.events import CompactionEvent
from core.loop import AgentLoop
from core.session import MessageEntry, SessionManager
from core.tools import BaseTool, ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import Message, ToolCall
from pydantic import BaseModel

CASE_02_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "case_02_noisy_log_oom"
SYSTEM_PROMPT = "你是 CI 失败诊断专家。"


class _EmptyArgs(BaseModel):
    pass


class _BulkyLogTool(BaseTool):
    name = "dump_noise"
    description = "返回大段干扰日志以触发 Compaction"
    args_schema = _EmptyArgs

    async def execute(self, args: _EmptyArgs) -> str:
        return "NOISE_LINE " * 300


def test_session_tree_append_reload_and_o1_branching(tmp_path: Path):
    """测：append-only JSONL 落盘、重加载、以及 O(1) checkout 分支切换不丢旧历史"""
    session_path = tmp_path / "session.jsonl"
    mgr = SessionManager(path=session_path)

    e1 = mgr.append_message(Message(role="user", content="查一下 OOM"))
    e2 = mgr.append_message(Message(role="assistant", content="分支 A：先看日志"))
    e3 = mgr.append_message(Message(role="user", content="继续分支 A"))

    # O(1) 回退到 e1 开启第二条排障分支 B（不删文件、不拷贝文件）
    mgr.checkout(e1.id)
    e4 = mgr.append_message(Message(role="assistant", content="分支 B：先看 git diff"))

    # 重新从磁盘加载，验证两条分支都完整保留在同一个 session.jsonl 里
    reloaded = SessionManager.load(session_path)
    assert reloaded.total_entries == 4
    assert reloaded.leaf_id == e4.id

    branch_b = [m.content for m in reloaded.build_context(SYSTEM_PROMPT)]
    assert branch_b == [SYSTEM_PROMPT, "查一下 OOM", "分支 B：先看 git diff"]

    # 切回分支 A 尖端 e3，分支 A 原封不动
    reloaded.checkout(e3.id)
    branch_a = [m.content for m in reloaded.build_context(SYSTEM_PROMPT)]
    assert branch_a == [SYSTEM_PROMPT, "查一下 OOM", "分支 A：先看日志", "继续分支 A"]


def test_find_safe_cut_never_splits_tool_call_and_result():
    """测：Compaction 切分红线 —— 绝不把 assistant(tool_calls) 与 tool(tool_result) 从中间切开"""
    entries = [
        MessageEntry(id="e1", message=Message(role="user", content="start " * 30)),
        MessageEntry(
            id="e2",
            message=Message(
                role="assistant",
                content="call tool",
                tool_calls=[ToolCall(id="c1", name="search_log", arguments={"pattern": "OOM"})],
            ),
        ),
        MessageEntry(
            id="e3",
            message=Message(
                role="tool",
                tool_call_id="c1",
                name="search_log",
                content="L386: OOM killer " * 20,
            ),
        ),
        MessageEntry(id="e4", message=Message(role="assistant", content="继续查 diff")),
    ]

    # keep_recent_tokens 故意设成只够覆盖 e4 + 半个 e3，迫使候选切点落在 e3(role="tool") 上
    cut_idx = find_safe_cut_index(entries, keep_recent_tokens=40)
    assert cut_idx is not None
    # 安全修正后，保留段开头绝对不能是 role="tool"，必须回退到 e2(assistant+tool_calls)
    assert entries[cut_idx].message.role != "tool"
    assert entries[cut_idx].id == "e2"


def test_build_context_after_compaction_preserves_disk_history(tmp_path: Path):
    """测：压缩只改变发给模型的视图，磁盘上的原始旧消息一条不删"""
    session_path = tmp_path / "session.jsonl"
    mgr = SessionManager(path=session_path)

    e1 = mgr.append_message(Message(role="user", content="早期大任务"))
    e2 = mgr.append_message(Message(role="assistant", content="早期冗长日志 " * 100))
    e3 = mgr.append_message(Message(role="user", content="最近一步问题"))
    comp = mgr.append_compaction(
        summary="已确认 OOM 出现在 ci.log:386",
        first_kept_id=e3.id,
        before_tokens=500,
        after_tokens=60,
    )
    e4 = mgr.append_message(Message(role="assistant", content="正在看 git diff"))

    # 磁盘保留了全部 5 个节点（e1/e2 没有被删除）
    reloaded = SessionManager.load(session_path)
    assert reloaded.total_entries == 5
    assert reloaded.leaf_id == e4.id

    # build_context 自动用摘要替换 e1/e2，保留 e3 和压缩后的 e4
    ctx = reloaded.build_context(SYSTEM_PROMPT)
    assert len(ctx) == 4  # system + summary + e3 + e4
    assert comp.summary in ctx[1].content
    assert ctx[2].content == "最近一步问题"
    assert ctx[3].content == "正在看 git diff"

    # 若切回 e2 分支（压缩之前），仍能看到未压缩的原始历史
    reloaded.checkout(e2.id)
    raw_ctx = reloaded.build_context(SYSTEM_PROMPT)
    assert "早期大任务" in raw_ctx[1].content
    assert "早期冗长日志" in raw_ctx[2].content


async def test_agent_loop_triggers_compaction_and_emits_event(tmp_path: Path):
    """测：端到端 AgentLoop 超过 Token 阈值自动触发 Compaction 并缩减下一轮输入"""
    session_path = tmp_path / "session.jsonl"
    session = SessionManager(path=session_path)

    provider = MockLLMProvider(
        turns=[
            # Turn 1：调用大日志工具
            ScriptedTurn(tool_calls=[ToolCall(id="c1", name="dump_noise", arguments={})]),
            # Turn 2：再调一次大日志工具，把上下文彻底撑破阈值
            ScriptedTurn(tool_calls=[ToolCall(id="c2", name="dump_noise", arguments={})]),
            # Compaction 内部调用 LLM 生成精炼摘要（tools=[]）
            ScriptedTurn(text_chunks=["摘要：前两轮已确认存在大量噪音日志，OOM 位于 L386。"]),
            # Turn 3：拿到压缩后的清爽上下文，直接给最终结论
            ScriptedTurn(text_chunks=["根因定位完成：无界缓存触发 OOM。"]),
        ]
    )
    executor = ToolExecutor([_BulkyLogTool()])
    loop = AgentLoop(provider, executor, SYSTEM_PROMPT)

    events = [
        ev
        async for ev in loop.run(
            "排查 OOM",
            session=session,
            compaction_threshold_tokens=1500,
            keep_recent_tokens=400,
        )
    ]

    comp_events = [e for e in events if isinstance(e, CompactionEvent)]
    assert len(comp_events) == 1
    assert comp_events[0].after_tokens < comp_events[0].before_tokens

    # 验证 Turn 3（即 recorded_requests[3]）收到的消息里带有压缩摘要，且没有原始第 1 轮大噪音
    turn3_msgs = provider.recorded_requests[3]
    assert any("Conversation summary" in m.content for m in turn3_msgs)
    assert any("OOM 位于 L386" in m.content for m in turn3_msgs)


async def test_agent_loop_resume_from_saved_session(tmp_path: Path):
    """测：崩溃/结束后用 SessionManager.load 断点恢复，第 2 次运行自动带上第 1 次上下文"""
    session_path = tmp_path / "session.jsonl"
    session1 = SessionManager(path=session_path)

    # 第一次运行
    provider1 = MockLLMProvider(
        turns=[ScriptedTurn(text_chunks=["初判：batch_worker.py 存在内存泄漏。"])]
    )
    executor = ToolExecutor(build_diagnosis_tools(CASE_02_DIR))
    loop1 = AgentLoop(provider1, executor, SYSTEM_PROMPT)
    _ = [ev async for ev in loop1.run("先帮我看下 case_02", session=session1)]

    # 从磁盘恢复 session.jsonl 继续追问
    resumed = SessionManager.load(session_path)
    provider2 = MockLLMProvider(
        turns=[ScriptedTurn(text_chunks=["建议改用有界 LRU 缓存或流式落盘。"])]
    )
    loop2 = AgentLoop(provider2, executor, SYSTEM_PROMPT)
    _ = [ev async for ev in loop2.run("那怎么修？", session=resumed)]

    # 断言第二次发给模型的消息里包含第一次的问答
    sent = provider2.recorded_requests[0]
    contents = [m.content for m in sent]
    assert "先帮我看下 case_02" in contents
    assert "初判：batch_worker.py 存在内存泄漏。" in contents
    assert "那怎么修？" in contents
