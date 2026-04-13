from __future__ import annotations

import unittest

from agent import ReActAgent


class ReActAgentTestCase(unittest.TestCase):
    """验证教学型 agent 的基础行为。"""

    def setUp(self) -> None:
        self.agent = ReActAgent()

    def test_calculator_flow(self) -> None:
        """数学问题应触发 calculator 工具。"""

        result = self.agent.run("2 * (3 + 4) 等于多少")
        self.assertIn("使用工具: calculator", result.final_answer.content)
        self.assertIn("14", result.final_answer.content)

    def test_knowledge_flow(self) -> None:
        """概念问题应触发知识工具。"""

        result = self.agent.run("什么是 react agent")
        self.assertIn("使用工具: knowledge", result.final_answer.content)
        self.assertIn("ReAct", result.final_answer.content)

    def test_direct_answer_flow(self) -> None:
        """普通说明问题可以直接回答。"""

        result = self.agent.run("介绍一下这个示例")
        self.assertIn("教学型 ReAct agent", result.final_answer.content)

    def test_reflect_flow(self) -> None:
        """创建 agent 的问题应触发 reflect 工具。"""

        result = self.agent.run("我应该如何创建自己的 agent")
        self.assertIn("使用工具: reflect", result.final_answer.content)
        self.assertIn("设计自定义 agent", result.final_answer.content)


if __name__ == "__main__":
    unittest.main()
