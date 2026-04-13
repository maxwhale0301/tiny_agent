from __future__ import annotations

from dataclasses import dataclass, field

from memory import ScratchpadMemory
from schema import Observation


@dataclass(slots=True)
class AgentState:
    """聚合 agent 运行时状态。"""

    observation: Observation
    memory: ScratchpadMemory = field(default_factory=ScratchpadMemory)
    step_count: int = 0
    max_steps: int = 4

    def reached_limit(self) -> bool:
        """判断是否超过最大推理轮次。"""

        return self.step_count >= self.max_steps
