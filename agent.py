from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from executor import ActionExecutor
from memory import PersistentMemoryStore, SessionMemory
from planner import PlannerDecision, PlannerModel, ReActPlanner
from perception import perceive
from schema import AgentEvent, FinalAnswer, ThoughtStep
from state import AgentState
from tools import ToolRegistry, build_default_registry


@dataclass(slots=True)
class AgentRunResult:
    """封装一次 agent 运行结果。"""

    final_answer: FinalAnswer
    trace: str
    events: list[AgentEvent]
    steps: int
    summary: str


class ReActAgent:
    """串联 perception、planner、executor、memory 的最小完整 agent。"""

    def __init__(
        self,
        tool_registry: ToolRegistry | None = None,
        planner_model: PlannerModel | None = None,
        max_steps: int = 4,
        persist_path: str | None = ".session_memory.json",
    ) -> None:
        self.tool_registry = tool_registry or build_default_registry()
        self.planner = ReActPlanner(self.tool_registry, planner_model=planner_model)
        self.executor = ActionExecutor(self.tool_registry)
        self.max_steps = max_steps
        self.memory_store = None if persist_path is None else PersistentMemoryStore(Path(persist_path))
        self.session_memory = (
            SessionMemory() if self.memory_store is None else self.memory_store.load()
        )

    def run(self, user_input: str) -> AgentRunResult:
        """执行完整的 ReAct 循环。"""

        state = self._build_state(user_input)
        state.memory.add_event(
            AgentEvent(
                event_type="run_started",
                step_index=0,
                payload={"user_input": user_input},
            )
        )

        while not state.reached_limit():
            decision = self.planner.decide(state)
            state.step_count += 1
            state.memory.add_event(
                AgentEvent(
                    event_type="planner_decision",
                    step_index=state.step_count,
                    payload={
                        "intent": decision.intent,
                        "has_action": decision.action is not None,
                        "has_final_answer": decision.final_answer is not None,
                    },
                )
            )

            if decision.final_answer is not None:
                result = self._build_result(state, decision.final_answer)
                self._record_session_turn(user_input, result)
                return result

            self._handle_action(state, decision)

        fallback = FinalAnswer(
            content=(
                "agent 达到最大步数后停止。"
                "这通常意味着你需要更强的规划策略，或给 planner 更明确的停止条件。"
            ),
            metadata={
                "used_tool": None,
                "steps": state.step_count,
                "status": "max_steps",
                "plan_total": len(state.plan_steps),
                "plan_completed": len(state.completed_plan_steps()),
            },
        )
        result = self._build_result(state, fallback)
        self._record_session_turn(user_input, result)
        return result

    def run_with_trace(self, user_input: str) -> str:
        """返回适合直接展示的完整运行结果。"""

        result = self.run(user_input)
        lines = [
            f"摘要: {result.summary}",
            "",
            result.final_answer.content,
            "",
            "Trace:",
            result.trace,
            "",
            "Events:",
            self._format_result_events(result.events),
            "",
            f"总步数: {result.steps}",
        ]
        return "\n".join(lines)

    def _handle_action(self, state: AgentState, decision: PlannerDecision) -> None:
        """执行 action，并把 Thought / Action / Observation 写入记忆。"""

        if decision.action is None:
            return

        state.memory.add_event(
            AgentEvent(
                event_type="tool_called",
                step_index=state.step_count,
                payload={
                    "tool_name": decision.action.name,
                    "arguments": decision.action.arguments,
                },
            )
        )
        result = self.executor.execute(decision.action)
        state.memory.add_step(
            ThoughtStep(
                thought=f"[{decision.intent}] {decision.thought}",
                action=decision.action,
                observation=result,
            )
        )
        state.memory.add_event(
            AgentEvent(
                event_type="tool_result",
                step_index=state.step_count,
                payload={
                    "tool_name": result.name,
                    "success": result.success,
                    "output": result.output,
                },
            )
        )

    def _build_state(self, user_input: str) -> AgentState:
        """根据当前输入和会话记忆创建运行态。"""

        return AgentState(
            observation=perceive(user_input),
            max_steps=self.max_steps,
            session_summary=self.session_memory.summary_memory.format_summary(),
            recent_turns_text=self.session_memory.format_recent_turns(),
        )

    def _build_result(self, state: AgentState, final_answer: FinalAnswer) -> AgentRunResult:
        """统一封装返回结果，并补齐元数据。"""

        final_answer.metadata.setdefault("steps", state.step_count)
        final_answer.metadata.setdefault("trace", state.memory.format_history())
        final_answer.metadata.setdefault("event_count", len(state.memory.events))
        final_answer.metadata.setdefault("summary", self._summarize_run(final_answer))
        final_answer.metadata.setdefault("planner_backend", self.planner.planner_backend_name)
        final_answer.metadata.setdefault("session_turns", len(self.session_memory.turns))
        final_answer.metadata.setdefault("session_summary", self.session_memory.summary_memory.format_summary())
        return AgentRunResult(
            final_answer=final_answer,
            trace=state.memory.format_history(),
            events=list(state.memory.events),
            steps=state.step_count,
            summary=final_answer.metadata["summary"],
        )

    def _record_session_turn(self, user_input: str, result: AgentRunResult) -> None:
        """把本轮结果写入会话记忆，并按需持久化。"""

        self.session_memory.add_turn(
            user_input=user_input,
            assistant_output=result.final_answer.content,
            summary=result.summary,
        )
        if self.memory_store is not None:
            self.memory_store.save(self.session_memory)

    def reset_session(self) -> None:
        """清空当前会话记忆。"""

        self.session_memory = SessionMemory()
        if self.memory_store is not None:
            self.memory_store.save(self.session_memory)

    @staticmethod
    def _summarize_run(final_answer: FinalAnswer) -> str:
        """生成一次运行的短摘要，便于调试和日志展示。"""

        used_tool = final_answer.metadata.get("used_tool")
        status = final_answer.metadata.get("status", "unknown")
        if used_tool:
            return f"状态={status}，工具={used_tool}"
        return f"状态={status}，未调用工具"

    @staticmethod
    def _format_result_events(events: list[AgentEvent]) -> str:
        """把运行结果中的事件流整理成文本。"""

        if not events:
            return "暂无事件。"
        return "\n".join(
            f"Step {event.step_index}: {event.event_type} {event.payload}"
            for event in events
        )
