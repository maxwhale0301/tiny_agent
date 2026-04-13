# 教学型 ReAct Agent

日期：2026-04-13  
执行者：Codex

这个项目用一组很小的 Python 文件，演示一个 agent 是如何工作的，以及你该如何从零搭建自己的 agent。

## 这个 agent 在做什么

它实现的是一个简化版 **ReAct** 架构：

1. **Perception**：把用户输入整理成结构化 observation。
2. **Planner**：根据 observation 和历史轨迹，先形成 thought，再决定是否调用 tool。
3. **Executor**：执行工具调用，拿到 observation。
4. **Memory**：把 Thought / Action / Observation 记下来。
5. **Final Answer**：当信息足够时，输出最终回答。

你可以把它理解为一个循环：

`输入 -> 理解 -> 决策 -> 调工具 -> 读结果 -> 再决策 -> 输出`

## 文件结构

- `main.py`：命令行入口，方便你直接运行和观察 agent。
- `agent.py`：总调度器，负责串联 perception、planner、executor、memory。
- `schema.py`：核心数据结构，例如 Observation、ToolCall、FinalAnswer。
- `perception.py`：把原始输入转成结构化信息。
- `planner.py`：ReAct 的“大脑”，决定下一步是回答还是调用工具。
- `executor.py`：执行工具。
- `tools.py`：工具注册表和默认工具。
- `memory.py`：保存运行轨迹。
- `state.py`：聚合运行状态。

## 如何运行

```bash
python3 main.py
```

你可以试这些输入：

- `2 * (3 + 4) 等于多少`
- `什么是 ReAct agent`
- `我应该如何创建自己的 agent`

## 你应该重点看哪里

### 1. `agent.py`

这里定义了 agent 的主循环。它做的事情其实很固定：

- 先感知输入
- 再让 planner 决策
- 如果 planner 认为要调用工具，就交给 executor
- 把过程写进 memory
- 如果 planner 已经能回答，就返回 final answer

这就是 agent 和普通脚本的最大区别：  
**它不是一步到位，而是“边想边做边观察”。**

### 2. `planner.py`

这是最关键的文件。  
真正决定一个 agent 是否“像 agent”，不在于有没有模型接口，而在于：

- 是否有状态
- 是否能基于状态做下一步决策
- 是否能决定“继续行动”还是“停止并回答”

当前示例用的是**规则驱动 planner**，目的不是追求智能，而是让结构清楚、容易理解。以后你可以把这里替换成：

- LLM planner
- 工作流状态机
- 多路路由器
- 任务分解器

### 3. `tools.py`

工具就是 agent 的外部能力接口。  
这个示例放了三个工具：

- `calculator`：做计算
- `knowledge`：解释 agent / ReAct / tool / memory
- `reflect`：总结如何设计自己的 agent

如果你要做自己的 agent，通常最先改的就是这里。  
例如你可以增加：

- 数据库查询工具
- 网页搜索工具
- 代码执行工具
- 企业内部 API 工具

## 怎样创建你自己的 agent

建议你按这个顺序设计：

### 第一步：先定义目标

不要先写模型调用。先回答：

- 这个 agent 要解决什么问题？
- 它是问答型、执行型，还是工作流型？
- 它什么时候应该停止？

例如：

- “帮我读项目代码并回答问题”
- “根据用户需求生成周报”
- “自动调用多个内部 API 完成工单处理”

### 第二步：定义状态

一个 agent 至少要知道：

- 当前用户输入是什么
- 已经做过哪些步骤
- 上一步观察到了什么
- 还需不需要继续行动

这就是 `state.py` 和 `memory.py` 存在的原因。

### 第三步：定义工具

工具决定 agent 的能力边界。  
你的工具设计，几乎决定了 agent 最终能做什么。

一个好工具通常要满足：

- 输入清晰
- 输出稳定
- 失败可解释
- 职责单一

### 第四步：定义 planner

planner 是灵魂。你要明确：

- 什么情况下直接回答
- 什么情况下调用哪个工具
- 工具返回后如何继续
- 什么情况下停止

如果这一步没设计清楚，你做出来的就不是 agent，而只是一个会调接口的脚本。

### 第五步：补验证

至少验证三类问题：

- 正常流程是否走通
- 工具调用是否符合预期
- 停止条件是否可靠

## 后续扩展建议

如果你下一步想把这个示例升级成真正可用的 agent，可以优先做这几件事：

1. 把 `planner.py` 从规则改成 LLM 驱动。
2. 给 `tools.py` 增加真实业务工具。
3. 让 `memory.py` 支持更长上下文和摘要。
4. 在 `schema.py` 中加上更严格的结构约束。
5. 为不同任务增加不同 planner 策略。

## 一句话理解

**agent 不是“能回答问题的函数”，而是“能基于状态持续决策的系统”。**
