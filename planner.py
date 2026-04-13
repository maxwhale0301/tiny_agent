from __future__ import annotations

import json
import os
from urllib import error, request
from dataclasses import dataclass
from typing import Any, Protocol

from schema import FinalAnswer, PlanStep, ToolCall
from state import AgentState
from tools import ToolRegistry


PLANNER_SYSTEM_PROMPT = """
你是一个教学型 ReAct agent 的规划器。
你的任务不是直接回答用户，而是输出下一步决策。

你必须遵守这些规则：
1. 如果任务包含多个子目标，需要先形成 plan，再按顺序执行多个 action。
2. 如果已经有工具 observation，需要基于 observation 决定是继续执行下一步，还是收敛成 final_answer，还是解释错误。
3. 如果还没有 observation，需要先判断用户意图，再决定是否调用工具。
4. 只有在无需工具时，才直接输出 final_answer。
5. 决策必须是结构化的，字段包括：
   - thought: 当前思考
   - intent: 当前识别到的意图
   - action_name: 要调用的工具名，没有则为空
   - action_input: 工具输入 JSON 对象，没有则为空
   - rationale: 选择该 action 的原因
   - answer: 若直接回答，给出最终回答
6. 你可以使用的工具由上下文中的 tool list 决定。
""".strip()


@dataclass(slots=True)
class PlannerDecision:
    """规划器每一轮的输出。"""

    thought: str
    intent: str
    action: ToolCall | None = None
    final_answer: FinalAnswer | None = None


@dataclass(slots=True)
class PlannerModelOutput:
    """模拟 LLM 结构化输出的中间表示。"""

    thought: str
    intent: str
    action_name: str | None = None
    action_input: dict[str, Any] | None = None
    rationale: str | None = None
    answer: str | None = None
    status: str = "planned"


class PlannerModel(Protocol):
    """抽象 planner 后端，真实 LLM 或规则模型都实现这个接口。"""

    def generate(self, prompt: str, state: AgentState, tool_registry: ToolRegistry) -> PlannerModelOutput:
        """根据 prompt 和上下文输出结构化决策。"""


class OpenAIPlannerModel:
    """模拟 OpenAI 风格 planner model 的接入骨架。"""

    def __init__(
        self,
        model_name: str = "gpt-4.1-mini",
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1/responses",
        timeout_seconds: int = 30,
        max_retries: int = 2,
    ) -> None:
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def generate(self, prompt: str, state: AgentState, tool_registry: ToolRegistry) -> PlannerModelOutput:
        """按真实模型接入流程组织一次 planner 调用。"""

        del state
        self.ensure_environment()
        messages = self.build_messages(prompt)
        last_error: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                response_text = self.call_model(messages)
                return self.parse_response(response_text, tool_registry)
            except (ValueError, RuntimeError) as exc:
                last_error = exc
        assert last_error is not None
        raise last_error

    def ensure_environment(self) -> None:
        """检查真实调用所需环境是否已具备。"""

        if not os.getenv(self.api_key_env):
            raise RuntimeError(
                f"缺少环境变量 {self.api_key_env}。"
                "如果你要启用真实 OpenAI planner，请先配置 API key。"
            )

    def build_messages(self, prompt: str) -> list[dict[str, str]]:
        """构造接近真实 Responses / Chat Completions 的消息格式。"""

        return [
            {"role": "system", "content": "你是一个只输出 JSON 的 planner。"},
            {"role": "user", "content": prompt},
        ]

    def call_model(self, messages: list[dict[str, str]]) -> str:
        """调用 OpenAI Responses API 并抽取文本结果。"""

        payload = {
            "model": self.model_name,
            "input": messages,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "planner_decision",
                    "strict": True,
                    "schema": self.response_schema(),
                }
            },
        }
        api_key = os.getenv(self.api_key_env)
        assert api_key is not None
        req = request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:  # pragma: no cover - 依赖真实网络
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"OpenAI API HTTPError {exc.code}: {body}") from exc
        except error.URLError as exc:  # pragma: no cover - 依赖真实网络
            raise RuntimeError(f"OpenAI API URLError: {exc.reason}") from exc
        return self.extract_response_text(response_payload)

    def parse_response(self, response_text: str, tool_registry: ToolRegistry | None = None) -> PlannerModelOutput:
        """把模型返回的 JSON 文本解析成结构化 planner 输出。"""

        payload = json.loads(response_text)
        self.validate_payload(payload, tool_registry)
        return PlannerModelOutput(
            thought=payload["thought"],
            intent=payload["intent"],
            action_name=payload.get("action_name"),
            action_input=payload.get("action_input"),
            rationale=payload.get("rationale"),
            answer=payload.get("answer"),
            status=payload.get("status", "planned"),
        )

    @staticmethod
    def response_schema() -> dict[str, Any]:
        """返回 planner 结构化输出 schema。"""

        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "thought": {"type": "string"},
                "intent": {"type": "string"},
                "action_name": {"type": ["string", "null"]},
                "action_input": {"type": ["object", "null"], "additionalProperties": True},
                "rationale": {"type": ["string", "null"]},
                "answer": {"type": ["string", "null"]},
                "status": {"type": "string"},
            },
            "required": ["thought", "intent", "action_name", "action_input", "rationale", "answer", "status"],
        }

    @staticmethod
    def extract_response_text(response_payload: dict[str, Any]) -> str:
        """从 Responses API 返回中提取文本。"""

        if isinstance(response_payload.get("output_text"), str) and response_payload["output_text"].strip():
            return response_payload["output_text"]

        for item in response_payload.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                    return content["text"]
                if content.get("type") == "refusal" and isinstance(content.get("refusal"), str):
                    raise RuntimeError(f"模型拒绝响应: {content['refusal']}")

        raise RuntimeError("无法从 OpenAI Responses API 返回中提取文本内容")

    @staticmethod
    def validate_payload(payload: dict[str, object], tool_registry: ToolRegistry | None = None) -> None:
        """校验模型返回是否满足 planner 结构要求。"""

        required_fields = ("thought", "intent")
        missing = [field for field in required_fields if field not in payload]
        if missing:
            raise ValueError(f"planner 响应缺少必要字段: {', '.join(missing)}")

        if not isinstance(payload["thought"], str) or not payload["thought"].strip():
            raise ValueError("planner 响应中的 thought 必须是非空字符串")
        if not isinstance(payload["intent"], str) or not payload["intent"].strip():
            raise ValueError("planner 响应中的 intent 必须是非空字符串")
        if not isinstance(payload.get("status", "planned"), str):
            raise ValueError("planner 响应中的 status 必须是字符串")

        has_action = payload.get("action_name") is not None or payload.get("action_input") is not None
        has_answer = payload.get("answer") is not None
        if not has_action and not has_answer:
            raise ValueError("planner 响应必须至少包含 action 或 answer 之一")
        if payload.get("action_name") is not None and payload.get("action_input") is None:
            raise ValueError("planner 响应包含 action_name 时，必须同时提供 action_input")
        if payload.get("action_input") is not None and payload.get("action_name") is None:
            raise ValueError("planner 响应包含 action_input 时，必须同时提供 action_name")
        if payload.get("action_input") is not None and not isinstance(payload.get("action_input"), dict):
            raise ValueError("planner 响应中的 action_input 必须是对象")
        if payload.get("answer") is not None and not isinstance(payload.get("answer"), str):
            raise ValueError("planner 响应中的 answer 必须是字符串")
        if payload.get("rationale") is not None and not isinstance(payload.get("rationale"), str):
            raise ValueError("planner 响应中的 rationale 必须是字符串")

        allowed_statuses = {"planned", "completed_with_tool", "completed_directly", "tool_error"}
        if payload.get("status", "planned") not in allowed_statuses:
            raise ValueError("planner 响应中的 status 不在允许范围内")

        if tool_registry is not None and payload.get("action_name") is not None:
            tool_registry.get(str(payload["action_name"]))


class RuleBasedPlannerModel:
    """用规则模拟 LLM 风格 structured output 的默认后端。"""

    def generate(self, prompt: str, state: AgentState, tool_registry: ToolRegistry) -> PlannerModelOutput:
        """基于 prompt 所描述的任务，返回结构化决策。"""

        del prompt
        observation = state.observation
        last_step = state.memory.last_step()
        text = observation.normalized_input

        if not state.has_plan():
            state.set_plan(self._build_plan(observation.user_input, text))

        if last_step and last_step.observation and not last_step.observation.success:
            result = last_step.observation
            return PlannerModelOutput(
                thought="上一步工具执行失败，我应该解释失败原因，并告诉用户如何修正输入。",
                intent="tool_error",
                answer=(
                    "这次工具调用失败了。\n"
                    f"- 失败工具: {result.name}\n"
                    f"- 错误信息: {result.output}\n"
                    "建议你检查输入格式，或给 planner 增加更严格的参数提取逻辑。"
                ),
                status="tool_error",
            )

        if state.has_remaining_plan():
            next_step = state.pop_next_plan_step()
            if next_step is None:
                raise ValueError("planner 计划状态异常：缺少下一步")
            if last_step and last_step.observation:
                return PlannerModelOutput(
                    thought=(
                        f"我已经完成上一步观察，现在继续执行计划中的下一步：{next_step.title}。"
                    ),
                    intent=next_step.intent,
                    action_name=next_step.tool_name,
                    action_input=next_step.arguments,
                    rationale=next_step.rationale,
                )
            return PlannerModelOutput(
                thought=f"我先执行计划中的第一步：{next_step.title}。",
                intent=next_step.intent,
                action_name=next_step.tool_name,
                action_input=next_step.arguments,
                rationale=next_step.rationale,
            )

        if state.has_plan():
            return PlannerModelOutput(
                thought="计划中的工具都已经执行完成，我现在汇总所有 observation 给出最终回答。",
                intent="finalize_plan",
                answer=self._synthesize_from_memory(state),
                status="completed_with_tool",
            )

        suggested_text = self._build_tool_suggestion(tool_registry, text)
        return PlannerModelOutput(
            thought="当前问题不一定需要工具，我可以直接回答，并附带可用工具说明。",
            intent="direct_answer",
            answer=(
                "这是一个教学型 ReAct agent。它的基本循环是感知输入 -> 形成 thought -> "
                "选择 action -> 执行工具 -> 读取 observation -> 输出 final answer。\n"
                "当前可用工具:\n"
                f"{tool_registry.describe_tools()}\n"
                f"基于当前输入，planner 推荐优先考虑的工具: {suggested_text}"
            ),
            status="completed_directly",
        )

    def _build_plan(self, user_input: str, normalized_input: str) -> list[PlanStep]:
        """根据问题拆出多步计划。"""

        candidates: list[tuple[int, PlanStep]] = []
        definitions = [
            (
                "calculation",
                ("多少", "计算", "+", "-", "*", "/", "%"),
                lambda: PlanStep(
                    intent="calculation",
                    title="计算表达式",
                    tool_name="calculator",
                    arguments={"expression": self._extract_expression(user_input)},
                    rationale="数学问题交给工具比直接猜测更稳定。",
                ),
            ),
            (
                "tool_design",
                ("工具设计", "tooling", "工具怎么设计", "怎么设计工具", "tool"),
                lambda: PlanStep(
                    intent="tool_design",
                    title="说明工具接口设计",
                    tool_name="tooling",
                    arguments={"topic": user_input},
                    rationale="工具设计属于方法论知识，用专门工具输出更稳定。",
                ),
            ),
            (
                "agent_creation",
                ("如何创建", "怎么创建", "自定义", "自己的 agent", "搭建"),
                lambda: PlanStep(
                    intent="agent_creation",
                    title="说明如何创建自己的 agent",
                    tool_name="reflect",
                    arguments={"goal": user_input},
                    rationale="设计类问题适合先抽出搭建框架。",
                ),
            ),
            (
                "concept_explanation",
                ("什么是", "解释", "原理", "架构", "memory", "记忆"),
                lambda: PlanStep(
                    intent="concept_explanation",
                    title="解释基础概念",
                    tool_name="knowledge",
                    arguments={"question": user_input},
                    rationale="概念解释适合由知识工具统一返回。",
                ),
            ),
        ]

        seen_intents: set[str] = set()
        for intent, keywords, builder in definitions:
            positions = [normalized_input.find(keyword) for keyword in keywords if keyword in normalized_input]
            if not positions or intent in seen_intents:
                continue
            seen_intents.add(intent)
            candidates.append((min(positions), builder()))

        candidates.sort(key=lambda item: item[0])
        plan = [step for _, step in candidates]

        if len(plan) == 1:
            return plan
        if len(plan) > 1:
            return plan
        return []

    @staticmethod
    def _build_tool_suggestion(tool_registry: ToolRegistry, text: str) -> str:
        """为直接回答场景生成工具推荐文本。"""

        suggestions = tool_registry.recommend(text)
        if suggestions:
            return ", ".join(tool.name for tool in suggestions)
        return "无明显匹配工具。"

    @staticmethod
    def _synthesize_from_memory(state: AgentState) -> str:
        """把多步工具结果汇总成最终回答。"""

        observations = [
            step for step in state.memory.steps if step.action is not None and step.observation is not None
        ]
        if not observations:
            return "没有可汇总的 observation。"
        if len(observations) == 1:
            return observations[0].observation.output

        lines = ["我按计划完成了多个步骤，结果如下："]
        for index, step in enumerate(observations, start=1):
            lines.append(f"{index}. {step.action.name}: {step.observation.output}")
        lines.append("这些结果共同组成了本次任务的最终回答。")
        return "\n".join(lines)

    @staticmethod
    def _extract_expression(user_input: str) -> str:
        """从输入中提取计算表达式。"""

        allowed_chars = set("0123456789+-*/().% ^")
        expression = "".join(char for char in user_input if char in allowed_chars).strip()
        return expression or user_input


class ReActPlanner:
    """一个带 LLM 风格接口的教学型 ReAct 规划器。"""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        planner_model: PlannerModel | None = None,
        system_prompt: str = PLANNER_SYSTEM_PROMPT,
    ) -> None:
        self.tool_registry = tool_registry
        self.planner_model = planner_model or RuleBasedPlannerModel()
        self.system_prompt = system_prompt

    @property
    def planner_backend_name(self) -> str:
        """返回当前 planner 后端名称，便于调试和文档展示。"""

        return type(self.planner_model).__name__

    def decide(self, state: AgentState) -> PlannerDecision:
        """根据 state 构造 prompt，再让 planner_model 返回结构化决策。"""

        prompt = self.build_prompt(state)
        model_output = self.planner_model.generate(prompt, state, self.tool_registry)
        return self.parse_model_output(model_output, state)

    def build_prompt(self, state: AgentState) -> str:
        """构造给 planner model 的上下文，形式上接近真实 LLM planner。"""

        last_step = state.memory.last_step()
        last_observation = "无"
        if last_step and last_step.observation:
            last_observation = (
                f"tool={last_step.observation.name}, "
                f"success={last_step.observation.success}, "
                f"output={last_step.observation.output}"
            )

        return (
            f"{self.system_prompt}\n\n"
            f"[USER INPUT]\n{state.observation.user_input}\n\n"
            f"[NORMALIZED INPUT]\n{state.observation.normalized_input}\n\n"
            f"[TOOLS]\n{self.tool_registry.describe_tools()}\n\n"
            f"[SESSION SUMMARY]\n{state.session_summary}\n\n"
            f"[RECENT TURNS]\n{state.recent_turns_text}\n\n"
            f"[TRACE]\n{state.memory.format_history()}\n\n"
            f"[PLAN]\n已完成={len(state.completed_plan_steps())}, 剩余={len(state.remaining_plan_steps())}\n\n"
            f"[LAST OBSERVATION]\n{last_observation}\n\n"
            f"[STEP]\ncurrent_step={state.step_count}, max_steps={state.max_steps}"
        )

    def parse_model_output(self, model_output: PlannerModelOutput, state: AgentState) -> PlannerDecision:
        """把结构化 model output 转成当前 agent 使用的 PlannerDecision。"""

        if model_output.answer is not None:
            metadata = {
                "used_tool": None,
                "steps": state.step_count,
                "status": model_output.status,
                "plan_total": len(state.plan_steps),
                "plan_completed": len(state.completed_plan_steps()),
            }
            last_step = state.memory.last_step()
            if last_step and last_step.action:
                metadata["used_tool"] = last_step.action.name
            if state.plan_steps:
                metadata["plan"] = [step.title for step in state.plan_steps]
            return PlannerDecision(
                thought=model_output.thought,
                intent=model_output.intent,
                final_answer=FinalAnswer(content=model_output.answer, metadata=metadata),
            )

        if model_output.action_name is None or model_output.action_input is None:
            raise ValueError("planner model 返回了不完整的 action 决策")

        return PlannerDecision(
            thought=model_output.thought,
            intent=model_output.intent,
            action=ToolCall(
                name=model_output.action_name,
                arguments=model_output.action_input,
                rationale=model_output.rationale or "planner 决定调用工具。",
            ),
        )
