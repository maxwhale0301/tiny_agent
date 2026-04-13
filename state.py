from __future__ import annotations

from dataclasses import dataclass, field

from memory import ScratchpadMemory
from schema import Observation, PlanStep


@dataclass(slots=True)
class AgentState:
    """聚合 agent 运行时状态。"""

    observation: Observation
    memory: ScratchpadMemory = field(default_factory=ScratchpadMemory)
    session_summary: str = "暂无会话摘要。"
    recent_turns_text: str = "暂无历史对话。"
    plan_steps: list[PlanStep] = field(default_factory=list)
    current_plan_index: int = 0
    step_count: int = 0
    max_steps: int = 6

    def reached_limit(self) -> bool:
        """判断是否超过最大推理轮次。"""

        return self.step_count >= self.max_steps

    def set_plan(self, steps: list[PlanStep]) -> None:
        """设置本轮任务的执行计划。"""

        self.plan_steps = steps
        self.current_plan_index = 0

    def has_plan(self) -> bool:
        """判断是否已经生成过计划。"""

        return bool(self.plan_steps)

    def has_remaining_plan(self) -> bool:
        """判断是否还有未执行的计划步骤。"""

        return self.current_plan_index < len(self.plan_steps)

    def peek_next_plan_step(self) -> PlanStep | None:
        """查看下一个待执行步骤。"""

        if not self.has_remaining_plan():
            return None
        return self.plan_steps[self.current_plan_index]

    def pop_next_plan_step(self) -> PlanStep | None:
        """弹出下一个待执行步骤。"""

        next_step = self.peek_next_plan_step()
        if next_step is None:
            return None
        self.current_plan_index += 1
        return next_step

    def completed_plan_steps(self) -> list[PlanStep]:
        """返回已经执行过的步骤。"""

        return self.plan_steps[: self.current_plan_index]

    def remaining_plan_steps(self) -> list[PlanStep]:
        """返回尚未执行的步骤。"""

        return self.plan_steps[self.current_plan_index :]
