from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Observation:
    """描述 agent 当前感知到的输入信息。"""

    user_input: str
    normalized_input: str
    keywords: list[str]
    numbers: list[float]


@dataclass(slots=True)
class ToolCall:
    """描述一次工具调用请求。"""

    name: str
    arguments: dict[str, Any]
    rationale: str


@dataclass(slots=True)
class ToolResult:
    """描述工具执行后的结果。"""

    name: str
    output: str
    success: bool = True
    raw_data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolParameterSpec:
    """描述工具入参 schema 中的一个参数。"""

    name: str
    description: str
    value_type: str
    required: bool = True


@dataclass(slots=True)
class ThoughtStep:
    """记录一次 ReAct 中的 Thought / Action / Observation。"""

    thought: str
    action: ToolCall | None = None
    observation: ToolResult | None = None


@dataclass(slots=True)
class PlanStep:
    """描述多步规划中的单个执行步骤。"""

    intent: str
    title: str
    tool_name: str
    arguments: dict[str, Any]
    rationale: str


@dataclass(slots=True)
class ConversationTurn:
    """描述一次完整的用户回合。"""

    user_input: str
    assistant_output: str
    summary: str


@dataclass(slots=True)
class AgentEvent:
    """描述一次标准化运行事件。"""

    event_type: str
    step_index: int
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FinalAnswer:
    """描述 agent 交付给用户的最终回答。"""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
