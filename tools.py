from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from schema import ToolParameterSpec, ToolResult


ToolHandler = Callable[[dict[str, Any]], str]


@dataclass(slots=True)
class Tool:
    """描述一个可供 agent 调用的工具。"""

    name: str
    description: str
    use_case: str
    keywords: tuple[str, ...]
    examples: tuple[str, ...]
    input_schema: tuple[ToolParameterSpec, ...]
    handler: ToolHandler

    def run(self, arguments: dict[str, Any]) -> ToolResult:
        """执行工具，并把异常统一包装成结果对象。"""

        try:
            self._validate_arguments(arguments)
            return ToolResult(
                name=self.name,
                output=self.handler(arguments),
                success=True,
                raw_data={"arguments": arguments},
            )
        except Exception as exc:  # pragma: no cover - 这里只做兜底
            return ToolResult(
                name=self.name,
                output=f"{type(exc).__name__}: {exc}",
                success=False,
                raw_data={"arguments": arguments},
            )

    def matches(self, text: str) -> bool:
        """根据关键词粗略判断当前工具是否适合处理该问题。"""

        lowered = text.lower()
        return any(keyword in lowered for keyword in self.keywords)

    def describe_schema(self) -> str:
        """返回工具参数结构，便于 planner 或文档展示。"""

        return ", ".join(
            f"{parameter.name}:{parameter.value_type}"
            + ("" if parameter.required else "?")
            for parameter in self.input_schema
        )

    def _validate_arguments(self, arguments: dict[str, Any]) -> None:
        """按最基础的 schema 校验工具入参。"""

        for parameter in self.input_schema:
            if parameter.required and parameter.name not in arguments:
                raise ValueError(f"{self.name} 缺少必填参数 {parameter.name}")
            if parameter.name not in arguments:
                continue
            value = arguments[parameter.name]
            if parameter.value_type == "string" and not isinstance(value, str):
                raise TypeError(f"{self.name}.{parameter.name} 需要 string")
            if parameter.value_type == "number" and not isinstance(value, (int, float)):
                raise TypeError(f"{self.name}.{parameter.name} 需要 number")
            if parameter.value_type == "object" and not isinstance(value, dict):
                raise TypeError(f"{self.name}.{parameter.name} 需要 object")


class ToolRegistry:
    """统一管理工具，方便 agent 查询与执行。"""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def list_tools(self) -> list[Tool]:
        """返回当前已注册的所有工具。"""

        return list(self._tools.values())

    def describe_tools(self) -> str:
        """返回适合展示给用户或 planner 的工具摘要。"""

        return "\n".join(
            (
                f"- {tool.name}: {tool.description}；适用场景：{tool.use_case}"
                f"；参数：{tool.describe_schema()}；示例：{', '.join(tool.examples)}"
            )
            for tool in self.list_tools()
        )

    def recommend(self, text: str) -> list[Tool]:
        """返回与当前问题最相关的工具列表。"""

        return [tool for tool in self.list_tools() if tool.matches(text)]

    def get(self, name: str) -> Tool:
        """按名称查找工具。"""

        if name not in self._tools:
            raise KeyError(f"未知工具: {name}")
        return self._tools[name]

    def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """执行指定工具。"""

        return self.get(name).run(arguments)


def _calculator_handler(arguments: dict[str, Any]) -> str:
    """仅支持最基础的四则表达式，用于演示工具调用。"""

    input_text = arguments["expression"]
    safe_expression = input_text.strip().replace("^", "**")
    allowed = set("0123456789+-*/().% ")
    if not safe_expression or any(char not in allowed for char in safe_expression):
        raise ValueError("calculator 仅支持数字和 + - * / % ( )")
    if sum(char.isdigit() for char in safe_expression) < 2:
        raise ValueError("calculator 需要至少两个数字，才能体现一次有效计算")
    if not any(operator in safe_expression for operator in ("+", "-", "*", "/", "%", "**")):
        raise ValueError("calculator 需要至少一个运算符")
    return str(eval(safe_expression, {"__builtins__": {}}, {}))


def _knowledge_handler(arguments: dict[str, Any]) -> str:
    """提供教学型知识库，让 agent 能解释自身结构。"""

    input_text = arguments["question"]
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


def _reflect_handler(arguments: dict[str, Any]) -> str:
    """输出一个简短反思模板，帮助用户理解如何设计自己的 agent。"""

    del arguments
    return (
        "设计自定义 agent 时，先定义目标、可用工具、状态结构、停止条件，"
        "再决定每一步如何从 observation 选择 action。"
    )


def _tooling_handler(arguments: dict[str, Any]) -> str:
    """解释如何为 agent 设计工具接口。"""

    del arguments
    return (
        "设计工具时要先定义输入、输出、失败语义和适用场景。"
        "一个好工具应该单一职责、结果稳定、异常可解释，"
        "这样 planner 才能可靠决定何时调用它。"
    )


def build_default_registry() -> ToolRegistry:
    """构建教学示例所需的默认工具集。"""

    return ToolRegistry(
        tools=[
            Tool(
                name="calculator",
                description="计算数学表达式，例如 2 * (3 + 4)",
                use_case="用户提出可解析的数学表达式时",
                keywords=("多少", "计算", "+", "-", "*", "/", "%"),
                examples=("2 * (3 + 4)", "18 / 3 + 2"),
                input_schema=(
                    ToolParameterSpec(
                        name="expression",
                        description="要计算的数学表达式",
                        value_type="string",
                    ),
                ),
                handler=_calculator_handler,
            ),
            Tool(
                name="knowledge",
                description="解释 agent、ReAct、tool、memory 等基础概念",
                use_case="用户询问 agent 原理、核心概念或架构术语时",
                keywords=("agent", "react", "memory", "记忆", "架构", "原理"),
                examples=("什么是 ReAct", "agent 为什么需要 memory"),
                input_schema=(
                    ToolParameterSpec(
                        name="question",
                        description="要查询的概念问题",
                        value_type="string",
                    ),
                ),
                handler=_knowledge_handler,
            ),
            Tool(
                name="reflect",
                description="总结如何创建自己的 agent",
                use_case="用户询问如何设计、搭建或扩展自己的 agent 时",
                keywords=("如何创建", "怎么创建", "自定义", "自己的 agent", "搭建"),
                examples=("我应该如何创建自己的 agent", "怎么搭建一个问答 agent"),
                input_schema=(
                    ToolParameterSpec(
                        name="goal",
                        description="当前希望设计的 agent 目标",
                        value_type="string",
                    ),
                ),
                handler=_reflect_handler,
            ),
            Tool(
                name="tooling",
                description="解释怎样为 agent 设计好用的工具",
                use_case="用户追问工具设计、接口约束或能力边界时",
                keywords=("工具设计", "tooling", "工具怎么设计", "怎么设计工具", "tool"),
                examples=("agent 的工具怎么设计", "tool 接口应该怎么定义"),
                input_schema=(
                    ToolParameterSpec(
                        name="topic",
                        description="当前讨论的工具主题",
                        value_type="string",
                    ),
                ),
                handler=_tooling_handler,
            ),
        ]
    )
