from __future__ import annotations

from dataclasses import dataclass

from executor import ActionExecutor
from planner import PlannerDecision, ReActPlanner
from perception import perceive
from schema import FinalAnswer, ThoughtStep
from state import AgentState
from tools import ToolRegistry, build_default_registry


@dataclass(slots=True)
class AgentRunResult:
    """封装一次 agent 运行结果。"""

    final_answer: FinalAnswer
    trace: str


class ReActAgent:
    """串联 perception、planner、executor、memory 的最小完整 agent。"""

    def __init__(
        self,
        tool_registry: ToolRegistry | None = None,
        max_steps: int = 4,
    ) -> None:
        self.tool_registry = tool_registry or build_default_registry()
        self.planner = ReActPlanner(self.tool_registry)
        self.executor = ActionExecutor(self.tool_registry)
        self.max_steps = max_steps

    def run(self, user_input: str) -> AgentRunResult:
        """执行完整的 ReAct 循环。"""

        state = AgentState(observation=perceive(user_input), max_steps=self.max_steps)

        while not state.reached_limit():
            decision = self.planner.decide(state)
            state.step_count += 1

            if decision.final_answer is not None:
                return AgentRunResult(
                    final_answer=decision.final_answer,
                    trace=state.memory.format_history(),
                )

            self._handle_action(state, decision)

        fallback = FinalAnswer(
            content=(
                "agent 达到最大步数后停止。"
                "这通常意味着你需要更强的规划策略，或给 planner 更明确的停止条件。"
            ),
            metadata={"used_tool": None, "steps": state.step_count},
        )
        return AgentRunResult(final_answer=fallback, trace=state.memory.format_history())

    def _handle_action(self, state: AgentState, decision: PlannerDecision) -> None:
        """执行 action，并把 Thought / Action / Observation 写入记忆。"""

        if decision.action is None:
            return

        result = self.executor.execute(decision.action)
        state.memory.add_step(
            ThoughtStep(
                thought=decision.thought,
                action=decision.action,
                observation=result,
            )
        )
