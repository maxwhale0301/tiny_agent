from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from schema import AgentEvent, ConversationTurn, ThoughtStep


@dataclass(slots=True)
class ScratchpadMemory:
    """保存 ReAct 过程中的中间轨迹。"""

    steps: list[ThoughtStep] = field(default_factory=list)
    events: list[AgentEvent] = field(default_factory=list)

    def add_step(self, step: ThoughtStep) -> None:
        """追加一步思考轨迹。"""

        self.steps.append(step)

    def add_event(self, event: AgentEvent) -> None:
        """追加一个标准化事件。"""

        self.events.append(event)

    def last_step(self) -> ThoughtStep | None:
        """返回最后一步，便于规划器参考最近观察。"""

        if not self.steps:
            return None
        return self.steps[-1]

    def format_history(self) -> str:
        """把历史整理成可读文本，便于调试和教学展示。"""

        if not self.steps:
            return "暂无历史步骤。"

        lines: list[str] = []
        for index, step in enumerate(self.steps, start=1):
            lines.append(f"Step {index} Thought: {step.thought}")
            if step.action is not None:
                lines.append(
                    f"Step {index} Action: {step.action.name}({step.action.arguments})"
                )
            if step.observation is not None:
                lines.append(
                    f"Step {index} Observation: {step.observation.output}"
                )
        return "\n".join(lines)

    def format_events(self) -> str:
        """把事件流整理成可读文本。"""

        if not self.events:
            return "暂无事件。"

        lines: list[str] = []
        for event in self.events:
            lines.append(
                f"Step {event.step_index} Event: {event.event_type} {event.payload}"
            )
        return "\n".join(lines)


@dataclass(slots=True)
class SummaryMemory:
    """保存跨回合摘要。"""

    summary_lines: list[str] = field(default_factory=list)
    max_items: int = 8

    def add_turn(self, turn: ConversationTurn) -> None:
        """把新回合摘要压入长期摘要。"""

        self.summary_lines.append(turn.summary)
        if len(self.summary_lines) > self.max_items:
            self.summary_lines = self.summary_lines[-self.max_items :]

    def format_summary(self) -> str:
        """返回适合放进 prompt 的摘要文本。"""

        if not self.summary_lines:
            return "暂无会话摘要。"
        return "\n".join(f"- {line}" for line in self.summary_lines)


@dataclass(slots=True)
class SessionMemory:
    """保存跨多轮对话的会话记忆。"""

    turns: list[ConversationTurn] = field(default_factory=list)
    summary_memory: SummaryMemory = field(default_factory=SummaryMemory)
    max_recent_turns: int = 4

    def add_turn(self, user_input: str, assistant_output: str, summary: str) -> ConversationTurn:
        """追加一个对话回合，并更新摘要。"""

        turn = ConversationTurn(
            user_input=user_input,
            assistant_output=assistant_output,
            summary=summary,
        )
        self.turns.append(turn)
        self.summary_memory.add_turn(turn)
        return turn

    def recent_turns(self) -> list[ConversationTurn]:
        """返回最近若干轮对话。"""

        return self.turns[-self.max_recent_turns :]

    def format_recent_turns(self) -> str:
        """把最近对话转成 prompt 文本。"""

        recent = self.recent_turns()
        if not recent:
            return "暂无历史对话。"
        lines: list[str] = []
        for index, turn in enumerate(recent, start=1):
            lines.append(f"Turn {index} User: {turn.user_input}")
            lines.append(f"Turn {index} Assistant: {turn.assistant_output}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """导出为 JSON 友好结构。"""

        return {
            "turns": [asdict(turn) for turn in self.turns],
            "summary_lines": list(self.summary_memory.summary_lines),
            "max_recent_turns": self.max_recent_turns,
            "summary_max_items": self.summary_memory.max_items,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> SessionMemory:
        """从 JSON 友好结构恢复。"""

        memory = cls(
            turns=[ConversationTurn(**item) for item in payload.get("turns", [])],
            summary_memory=SummaryMemory(
                summary_lines=list(payload.get("summary_lines", [])),
                max_items=payload.get("summary_max_items", 8),
            ),
            max_recent_turns=payload.get("max_recent_turns", 4),
        )
        return memory


@dataclass(slots=True)
class PersistentMemoryStore:
    """负责把会话记忆持久化到本地 JSON 文件。"""

    path: Path

    def load(self) -> SessionMemory:
        """从磁盘加载会话记忆。"""

        if not self.path.exists():
            return SessionMemory()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return SessionMemory.from_dict(payload)

    def save(self, memory: SessionMemory) -> None:
        """把会话记忆保存到磁盘。"""

        self.path.write_text(
            json.dumps(memory.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
