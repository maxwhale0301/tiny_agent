from __future__ import annotations

from dataclasses import dataclass

from schema import FinalAnswer, ToolCall
from state import AgentState
from tools import ToolRegistry


@dataclass(slots=True)
class PlannerDecision:
    """规划器每一轮的输出。"""

    thought: str
    action: ToolCall | None = None
    final_answer: FinalAnswer | None = None


class ReActPlanner:
    """一个规则驱动的教学型 ReAct 规划器。"""

    def __init__(self, tool_registry: ToolRegistry) -> None:
        self.tool_registry = tool_registry

    def decide(self, state: AgentState) -> PlannerDecision:
        """根据 observation 和历史轨迹决定下一步。"""

        observation = state.observation
        last_step = state.memory.last_step()
        text = observation.normalized_input

        if last_step and last_step.observation:
            result = last_step.observation
            return PlannerDecision(
                thought="我已经拿到了工具观察结果，现在可以组织最终答案。",
                final_answer=FinalAnswer(
                    content=(
                        "下面是基于 ReAct 流程得到的回答：\n"
                        f"- 使用工具: {result.name}\n"
                        f"- 工具输出: {result.output}\n"
                        f"- 历史轨迹:\n{state.memory.format_history()}"
                    ),
                    metadata={"used_tool": result.name, "steps": state.step_count},
                ),
            )

        if any(word in text for word in ("多少", "计算", "+", "-", "*", "/", "%")):
            return PlannerDecision(
                thought="这是一个可计算的问题，我应该调用 calculator 获取可靠结果。",
                action=ToolCall(
                    name="calculator",
                    input_text=self._extract_expression(observation.user_input),
                    rationale="数学问题交给工具比直接猜测更稳定。",
                ),
            )

        if any(word in text for word in ("如何创建", "怎么创建", "自定义", "自己的 agent")):
            return PlannerDecision(
                thought="用户在问如何创建自己的 agent，我先调用 reflect 工具生成设计框架。",
                action=ToolCall(
                    name="reflect",
                    input_text=observation.user_input,
                    rationale="先给出设计框架，再结合历史轨迹展示 agent 工作方式。",
                ),
            )

        if any(word in text for word in ("agent", "react", "工具", "tool", "memory", "记忆")):
            return PlannerDecision(
                thought="用户在询问 agent 基础概念，先查询知识工具整理关键定义。",
                action=ToolCall(
                    name="knowledge",
                    input_text=observation.user_input,
                    rationale="概念解释适合由知识工具返回稳定表述。",
                ),
            )

        tool_descriptions = "\n".join(
            f"- {tool.name}: {tool.description}" for tool in self.tool_registry.list_tools()
        )
        return PlannerDecision(
            thought="当前问题不需要额外工具，我直接给出结构化解释。",
            final_answer=FinalAnswer(
                content=(
                    "这是一个教学型 ReAct agent。它的基本循环是感知输入 -> 形成 thought -> "
                    "选择 action -> 执行工具 -> 读取 observation -> 输出 final answer。\n"
                    "当前可用工具:\n"
                    f"{tool_descriptions}"
                ),
                metadata={"used_tool": None, "steps": state.step_count},
            ),
        )

    @staticmethod
    def _extract_expression(user_input: str) -> str:
        """从输入中提取计算表达式。"""

        allowed_chars = set("0123456789+-*/().% ^")
        expression = "".join(char for char in user_input if char in allowed_chars).strip()
        return expression or user_input
