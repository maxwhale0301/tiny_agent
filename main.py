from __future__ import annotations

from agent import ReActAgent


def main() -> None:
    """提供一个简单命令行入口，便于本地体验 agent 运行过程。"""

    agent = ReActAgent()
    print("教学型 ReAct Agent 已启动，输入 quit 退出。")
    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("已退出。")
            return
        if not user_input:
            print("请输入问题。")
            continue

        result = agent.run(user_input)
        print("\nAgent:")
        print(f"摘要: {result.summary}")
        print()
        print(result.final_answer.content)
        print("\nTrace:")
        print(result.trace)


if __name__ == "__main__":
    main()
