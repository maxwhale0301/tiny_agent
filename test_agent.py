from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent import ReActAgent
from memory import PersistentMemoryStore, SessionMemory
from perception import perceive
from planner import OpenAIPlannerModel, PlannerModelOutput, ReActPlanner, RuleBasedPlannerModel
from state import AgentState
from tools import build_default_registry


class ReActAgentTestCase(unittest.TestCase):
    """验证教学型 agent 的基础行为。"""

    def setUp(self) -> None:
        self.agent = ReActAgent()

    def test_calculator_flow(self) -> None:
        """数学问题应触发 calculator 工具。"""

        result = self.agent.run("2 * (3 + 4) 等于多少")
        self.assertEqual("calculator", result.final_answer.metadata["used_tool"])
        self.assertIn("14", result.final_answer.content)
        self.assertIn("工具=calculator", result.summary)

    def test_knowledge_flow(self) -> None:
        """概念问题应触发知识工具。"""

        result = self.agent.run("什么是 react agent")
        self.assertEqual("knowledge", result.final_answer.metadata["used_tool"])
        self.assertIn("ReAct", result.final_answer.content)

    def test_direct_answer_flow(self) -> None:
        """普通说明问题可以直接回答。"""

        result = self.agent.run("介绍一下这个示例")
        self.assertIn("教学型 ReAct agent", result.final_answer.content)
        self.assertEqual("completed_directly", result.final_answer.metadata["status"])
        self.assertIn("状态=completed_directly", result.summary)

    def test_reflect_flow(self) -> None:
        """创建 agent 的问题应触发 reflect 工具。"""

        result = self.agent.run("我应该如何创建自己的 agent")
        self.assertEqual("reflect", result.final_answer.metadata["used_tool"])
        self.assertIn("设计自定义 agent", result.final_answer.content)

    def test_tooling_flow(self) -> None:
        """工具设计问题应触发 tooling 工具。"""

        result = self.agent.run("agent 的工具怎么设计")
        self.assertEqual("tooling", result.final_answer.metadata["used_tool"])
        self.assertIn("设计工具时要先定义输入", result.final_answer.content)

    def test_calculator_error_flow(self) -> None:
        """无效表达式应走工具失败分支。"""

        result = self.agent.run("abc + 1 等于多少")
        self.assertEqual("tool_error", result.final_answer.metadata["status"])
        self.assertIn("工具调用失败", result.final_answer.content)

    def test_run_with_trace_contains_summary(self) -> None:
        """带轨迹输出时应包含摘要。"""

        output = self.agent.run_with_trace("什么是 react agent")
        self.assertIn("摘要:", output)
        self.assertIn("工具=knowledge", output)
        self.assertIn("Events:", output)

    def test_planner_build_prompt_contains_context_blocks(self) -> None:
        """LLM 风格 planner 应该能构造完整上下文 prompt。"""

        planner = ReActPlanner(build_default_registry(), planner_model=RuleBasedPlannerModel())
        state = AgentState(observation=perceive("什么是 react agent"))
        prompt = planner.build_prompt(state)
        self.assertIn("[USER INPUT]", prompt)
        self.assertIn("[TOOLS]", prompt)
        self.assertIn("[SESSION SUMMARY]", prompt)
        self.assertIn("[RECENT TURNS]", prompt)
        self.assertIn("[TRACE]", prompt)
        self.assertIn("[PLAN]", prompt)

    def test_planner_parse_model_output_to_action(self) -> None:
        """planner 应把后端输出转成 action 决策。"""

        planner = ReActPlanner(build_default_registry(), planner_model=RuleBasedPlannerModel())
        state = AgentState(observation=perceive("什么是 react agent"))
        decision = planner.decide(state)
        self.assertEqual("concept_explanation", decision.intent)
        self.assertIsNotNone(decision.action)
        self.assertEqual("knowledge", decision.action.name)
        self.assertEqual("什么是 react agent", decision.action.arguments["question"])

    def test_openai_planner_model_can_parse_json_response(self) -> None:
        """OpenAI 风格 planner 骨架应能解析 JSON 输出。"""

        model = OpenAIPlannerModel()
        output = model.parse_response(
            """
            {
              "thought": "先调用知识工具",
              "intent": "concept_explanation",
              "action_name": "knowledge",
              "action_input": {"question": "什么是 react agent"},
              "rationale": "概念解释更适合走工具",
              "status": "planned"
            }
            """,
            build_default_registry(),
        )
        self.assertEqual("knowledge", output.action_name)
        self.assertEqual("concept_explanation", output.intent)
        self.assertEqual("什么是 react agent", output.action_input["question"])

    def test_openai_planner_model_builds_messages(self) -> None:
        """OpenAI planner 应能构造接近真实 API 的消息格式。"""

        model = OpenAIPlannerModel()
        messages = model.build_messages("hello planner")
        self.assertEqual("system", messages[0]["role"])
        self.assertEqual("user", messages[1]["role"])
        self.assertIn("hello planner", messages[1]["content"])

    def test_openai_planner_model_validates_missing_fields(self) -> None:
        """OpenAI planner 应拒绝不完整的 JSON 输出。"""

        model = OpenAIPlannerModel()
        with self.assertRaises(ValueError):
            model.parse_response('{"intent":"concept_explanation","answer":"x"}')

    def test_openai_planner_model_rejects_unknown_tool_name(self) -> None:
        """OpenAI planner 应拒绝未注册的工具名。"""

        model = OpenAIPlannerModel()
        with self.assertRaises(KeyError):
            model.parse_response(
                '{"thought":"t","intent":"i","action_name":"unknown","action_input":{"x":"y"},"rationale":"r","answer":null,"status":"planned"}',
                build_default_registry(),
            )

    def test_openai_planner_model_extracts_output_text(self) -> None:
        """OpenAI planner 应能从 Responses API 返回中提取 output_text。"""

        model = OpenAIPlannerModel()
        text = model.extract_response_text({"output_text": '{"thought":"t","intent":"i","answer":"a","action_name":null,"action_input":null,"rationale":null,"status":"completed_directly"}'})
        self.assertIn('"thought":"t"', text)

    def test_openai_planner_model_extracts_message_content_text(self) -> None:
        """OpenAI planner 应能从 output message content 中提取文本。"""

        model = OpenAIPlannerModel()
        text = model.extract_response_text(
            {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"thought":"t","intent":"i","answer":"a","action_name":null,"action_input":null,"rationale":null,"status":"completed_directly"}',
                            }
                        ],
                    }
                ]
            }
        )
        self.assertIn('"answer":"a"', text)

    def test_openai_planner_model_response_schema_has_required_keys(self) -> None:
        """OpenAI planner 的 JSON schema 应包含关键字段。"""

        schema = OpenAIPlannerModel.response_schema()
        self.assertIn("thought", schema["properties"])
        self.assertIn("action_input", schema["properties"])
        self.assertIn("status", schema["required"])

    def test_tool_registry_validates_structured_arguments(self) -> None:
        """工具注册表应校验结构化参数。"""

        registry = build_default_registry()
        result = registry.run("knowledge", {"wrong": "value"})
        self.assertFalse(result.success)
        self.assertIn("缺少必填参数 question", result.output)

    def test_openai_planner_model_requires_api_key_env(self) -> None:
        """真实调用前应先检查 API key 环境变量。"""

        model = OpenAIPlannerModel(api_key_env="TEST_OPENAI_API_KEY_FOR_PLANNER")
        with self.assertRaises(RuntimeError):
            model.ensure_environment()

    def test_agent_exposes_planner_backend_name(self) -> None:
        """agent 结果中应能看到当前 planner 后端名称。"""

        agent = ReActAgent()
        result = agent.run("什么是 react agent")
        self.assertEqual("RuleBasedPlannerModel", result.final_answer.metadata["planner_backend"])
        self.assertGreater(result.final_answer.metadata["event_count"], 0)

    def test_multi_step_query_uses_multiple_tools(self) -> None:
        """多意图问题应触发连续工具调用。"""

        agent = ReActAgent(max_steps=6)
        result = agent.run("先解释什么是 react agent，再告诉我如何创建自己的 agent")
        self.assertEqual("completed_with_tool", result.final_answer.metadata["status"])
        self.assertEqual(2, result.final_answer.metadata["plan_total"])
        self.assertIn("knowledge", result.trace)
        self.assertIn("reflect", result.trace)
        self.assertIn("我按计划完成了多个步骤", result.final_answer.content)

    def test_session_memory_records_multiple_turns(self) -> None:
        """agent 应跨多轮保存会话记忆。"""

        agent = ReActAgent(persist_path=None)
        agent.run("什么是 react agent")
        result = agent.run("我应该如何创建自己的 agent")
        self.assertEqual(2, len(agent.session_memory.turns))
        self.assertIn("状态=completed_with_tool", agent.session_memory.summary_memory.format_summary())
        self.assertEqual(1, result.final_answer.metadata["session_turns"])

    def test_persistent_memory_store_roundtrip(self) -> None:
        """会话记忆应能持久化并恢复。"""

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/session.json"
            store = PersistentMemoryStore(Path(path))
            memory = SessionMemory()
            memory.add_turn("u1", "a1", "s1")
            store.save(memory)
            loaded = store.load()
            self.assertEqual(1, len(loaded.turns))
            self.assertEqual("u1", loaded.turns[0].user_input)

    def test_agent_loads_persisted_memory(self) -> None:
        """新的 agent 实例应能加载已持久化的会话记忆。"""

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/session.json"
            agent1 = ReActAgent(persist_path=path)
            agent1.run("什么是 react agent")
            agent2 = ReActAgent(persist_path=path)
            self.assertEqual(1, len(agent2.session_memory.turns))

    def test_agent_emits_standard_events(self) -> None:
        """agent 应输出标准化事件流。"""

        result = self.agent.run("什么是 react agent")
        event_types = [event.event_type for event in result.events]
        self.assertIn("run_started", event_types)
        self.assertIn("planner_decision", event_types)
        self.assertIn("tool_called", event_types)
        self.assertIn("tool_result", event_types)


if __name__ == "__main__":
    unittest.main()
