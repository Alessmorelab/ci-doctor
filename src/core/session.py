from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, TypeAdapter

from llm.types import Message


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_entry_id() -> str:
    return f"e_{uuid4().hex[:8]}"


class SessionHeaderEntry(BaseModel):
    """会话头元信息节点（对标 Pi session header）：记录绑定的样本目录，防止 --resume 时串样本。"""

    id: str = Field(default_factory=_new_entry_id)
    timestamp: datetime = Field(default_factory=_utc_now)
    type: Literal["session_header"] = "session_header"
    fixture: str | None = None


class MessageEntry(BaseModel):
    """会话树里的普通消息节点（user / assistant / tool）。"""

    id: str = Field(default_factory=_new_entry_id)
    parent_id: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    type: Literal["message"] = "message"
    message: Message


class CompactionEntry(BaseModel):
    """上下文压缩节点（对标 Pi SessionManager）：

    不删除历史文件里的任何旧消息，而是追加一条摘要节点：
    - summary：浓缩了 first_kept_id 之前的所有早期对话与取证结论
    - first_kept_id：从该节点起保留原始完整消息
    """

    id: str = Field(default_factory=_new_entry_id)
    parent_id: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    type: Literal["compaction"] = "compaction"
    summary: str
    first_kept_id: str
    before_tokens: int
    after_tokens: int


SessionEntry = Annotated[
    SessionHeaderEntry | MessageEntry | CompactionEntry,
    Field(discriminator="type"),
]
SESSION_ENTRY_ADAPTER = TypeAdapter(SessionEntry)


class SessionManager:
    """Append-only 树形 JSONL 会话管理器（对标 Pi: session-manager.ts）。

    核心设计：
    1. 文件只追加、永不覆写或删除旧行，确保崩溃可恢复、历史全量可审计。
    2. 每个节点记录 parent_id，内存只维护一个指针 self._leaf_id：
       切换/回溯分支（checkout）只需 O(1) 修改指针，零文件拷贝成本。
    3. 每次请求大模型前调用 build_context(system_prompt)，沿当前 leaf_id
       向根回溯并自动应用最新 CompactionEntry，拼装出实际发送给模型的消息视图。
    """

    def __init__(self, path: Path | None = None, *, fixture: str | None = None) -> None:
        self._path = path
        self._entries: dict[str, MessageEntry | CompactionEntry] = {}
        self._order: list[str] = []
        self._leaf_id: str | None = None
        self._fixture: str | None = None

        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        if fixture is not None:
            self.set_fixture(fixture)

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def fixture(self) -> str | None:
        return self._fixture

    def set_fixture(self, fixture: str) -> SessionHeaderEntry:
        """记录该会话绑定的样本路径到 session.jsonl 头部，不改变消息树 leaf_id。"""
        self._fixture = fixture
        header = SessionHeaderEntry(fixture=fixture)
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(header.model_dump_json() + "\n")
        return header

    @property
    def leaf_id(self) -> str | None:
        return self._leaf_id

    @property
    def total_entries(self) -> int:
        return len(self._entries)

    def _append(self, entry: SessionEntry) -> SessionEntry:
        self._entries[entry.id] = entry
        self._order.append(entry.id)
        self._leaf_id = entry.id
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(entry.model_dump_json() + "\n")
        return entry

    def append_message(self, message: Message) -> MessageEntry:
        entry = MessageEntry(parent_id=self._leaf_id, message=message)
        self._append(entry)
        return entry

    def append_compaction(
        self,
        *,
        summary: str,
        first_kept_id: str,
        before_tokens: int,
        after_tokens: int,
    ) -> CompactionEntry:
        if first_kept_id not in self._entries:
            raise ValueError(f"Unknown first_kept_id: {first_kept_id}")
        entry = CompactionEntry(
            parent_id=self._leaf_id,
            summary=summary,
            first_kept_id=first_kept_id,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
        )
        self._append(entry)
        return entry

    def checkout(self, entry_id: str | None) -> None:
        """O(1) 切换当前分支指针，不拷贝文件、不丢弃任何历史分支。"""
        if entry_id is not None and entry_id not in self._entries:
            raise KeyError(f"Session entry not found: {entry_id}")
        self._leaf_id = entry_id

    def get_branch(self, leaf_id: str | None = None) -> list[SessionEntry]:
        """从指定 leaf_id（默认当前分支尖端）沿 parent_id 回溯到根，返回正序路径。"""
        cur_id = self._leaf_id if leaf_id is None else leaf_id
        chain: list[SessionEntry] = []
        visited: set[str] = set()
        while cur_id is not None:
            if cur_id in visited:
                raise RuntimeError(f"Cycle detected in session tree at {cur_id}")
            visited.add(cur_id)
            entry = self._entries[cur_id]
            chain.append(entry)
            cur_id = entry.parent_id
        chain.reverse()
        return chain

    def get_active_window(self) -> tuple[CompactionEntry | None, list[MessageEntry]]:
        """返回当前分支上最新一次压缩节点（若有）以及当前未被压缩覆盖的原文消息节点列表。"""
        branch = self.get_branch()
        last_comp_idx: int | None = None
        for idx, entry in enumerate(branch):
            if isinstance(entry, CompactionEntry):
                last_comp_idx = idx

        if last_comp_idx is None:
            return None, [e for e in branch if isinstance(e, MessageEntry)]

        comp = branch[last_comp_idx]
        assert isinstance(comp, CompactionEntry)

        active: list[MessageEntry] = []
        # 1. 保留压缩节点之前、从 first_kept_id 开始的原文消息
        kept_start_idx: int | None = None
        for idx in range(last_comp_idx):
            if branch[idx].id == comp.first_kept_id:
                kept_start_idx = idx
                break
        if kept_start_idx is not None:
            for entry in branch[kept_start_idx:last_comp_idx]:
                if isinstance(entry, MessageEntry):
                    active.append(entry)

        # 2. 追加压缩节点之后新产生的所有原文消息
        for entry in branch[last_comp_idx + 1 :]:
            if isinstance(entry, MessageEntry):
                active.append(entry)

        return comp, active

    def build_context(self, system_prompt: str) -> list[Message]:
        """组装发给大模型的实际上下文视图（对标 Pi: buildSessionContext）。"""
        messages: list[Message] = [Message(role="system", content=system_prompt)]
        comp, active_entries = self.get_active_window()

        if comp is not None:
            messages.append(
                Message(
                    role="user",
                    content=f"[Conversation summary of earlier turns]\n{comp.summary}",
                )
            )

        for entry in active_entries:
            messages.append(entry.message)

        return messages

    @classmethod
    def load(cls, path: Path) -> "SessionManager":
        """从已落盘的 session.jsonl 恢复完整会话树，并将 leaf_id 指向最新节点。"""
        mgr = cls(path=path)
        if not path.exists():
            return mgr
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            entry = SESSION_ENTRY_ADAPTER.validate_json(line)
            if isinstance(entry, SessionHeaderEntry):
                mgr._fixture = entry.fixture
                continue
            mgr._entries[entry.id] = entry
            mgr._order.append(entry.id)
            mgr._leaf_id = entry.id
        return mgr
