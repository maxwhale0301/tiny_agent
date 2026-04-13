from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from schema import ToolResult


ToolHandler = Callable[[str], str]


@dataclass(slots=True)
class Tool:
    """描述一个可供 agent 调用的工具。"""

    name: str
    description: str
    handler: ToolHandler

    def run(self, input_text: str) -> ToolResult:
        """执行工具，并把异常统一包装成结果对象。"""

        try:
            return ToolResult(name=self.name, output=self.handler(input_text), success=True)
        except Exception as exc:  # pragma: no cover - 这里只做兜底
            return ToolResult(name=self.name, output=f"{type(exc).__name__}: {exc}", success=False)


class ToolRegistry:
    """统一管理工具，方便 agent 查询与执行。"""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def list_tools(self) -> list[Tool]:
        """返回当前已注册的所有工具。"""

        return list(self._tools.values())

    def get(self, name: str) -> Tool:
        """按名称查找工具。"""

        if name not in self._tools:
            raise KeyError(f"未知工具: {name}")
        return self._tools[name]

    def run(self, name: str, input_text: str) -> ToolResult:
        """执行指定工具。"""

        return self.get(name).run(input_text)


def _calculator_handler(input_text: str) -> str:
    """仅支持最基础的四则表达式，用于演示工具调用。"""

    safe_expression = input_text.strip().replace("^", "**")
    allowed = set("0123456789+-*/().% ")
    if not safe_expression or any(char not in allowed for char in safe_expression):
        raise ValueError("calculator 仅支持数字和 + - * / % ( )")
    return str(eval(safe_expression, {"__builtins__": {}}, {}))


def _knowledge_handler(input_text: str) -> str:
    """提供教学型知识库，让 agent 能解释自身结构。"""

    question = input_text.lower()
    knowledge_base = {
        "react": (
            "ReAct = Reason + Act。agent 会先形成思路，再决定是否调用工具，"
            "拿到观察结果后继续推理，直到能给出最终答案。"
        ),
        "agent": (
            "agent 通常由感知、记忆、规划、执行四部分组成。"
            "它和普通函数的区别是会根据上下文多轮决策，而不是一次性输出。"
        ),
        "tool": (
            "工具是 agent 与外部世界交互的接口。"
            "工具可以是搜索、数据库查询、计算器、代码执行器等。"
        ),
        "memory": (
            "记忆负责保存历史 Thought / Action / Observation，"
            "让 agent 可以基于前文继续决策。"
        ),
    }
    for key, value in knowledge_base.items():
        if key in question:
            return value
    return (
        "可查询主题: agent, react, tool, memory。"
        "这个知识库是示例实现，你可以替换成业务知识或真实检索工具。"
    )


def _reflect_handler(input_text: str) -> str:
    """输出一个简短反思模板，帮助用户理解如何设计自己的 agent。"""

    return (
        "设计自定义 agent 时，先定义目标、可用工具、状态结构、停止条件，"
        "再决定每一步如何从 observation 选择 action。"
    )


def build_default_registry() -> ToolRegistry:
    """构建教学示例所需的默认工具集。"""

    return ToolRegistry(
        tools=[
            Tool(
                name="calculator",
                description="计算数学表达式，例如 2 * (3 + 4)",
                handler=_calculator_handler,
            ),
            Tool(
                name="knowledge",
                description="解释 agent、ReAct、tool、memory 等基础概念",
                handler=_knowledge_handler,
            ),
            Tool(
                name="reflect",
                description="总结如何创建自己的 agent",
                handler=_reflect_handler,
            ),
        ]
    )
