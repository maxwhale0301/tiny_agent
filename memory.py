from __future__ import annotations

from dataclasses import dataclass, field

from schema import ThoughtStep


@dataclass(slots=True)
class ScratchpadMemory:
    """保存 ReAct 过程中的中间轨迹。"""

    steps: list[ThoughtStep] = field(default_factory=list)

    def add_step(self, step: ThoughtStep) -> None:
        """追加一步思考轨迹。"""

        self.steps.append(step)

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
                    f"Step {index} Action: {step.action.name}({step.action.input_text})"
                )
            if step.observation is not None:
                lines.append(
                    f"Step {index} Observation: {step.observation.output}"
                )
        return "\n".join(lines)
