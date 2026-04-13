from __future__ import annotations

from schema import ToolCall, ToolResult
from tools import ToolRegistry


class ActionExecutor:
    """负责实际执行 planner 选择的 action。"""

    def __init__(self, tool_registry: ToolRegistry) -> None:
        self.tool_registry = tool_registry

    def execute(self, action: ToolCall) -> ToolResult:
        """执行工具调用并返回 observation。"""

        return self.tool_registry.run(action.name, action.input_text)
