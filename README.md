# 教学型 ReAct Agent

日期：2026-04-13  
执行者：Codex

这个项目用一组尽量小的 Python 文件，演示一个 agent 是如何工作的，以及你该如何从零搭建自己的 agent。当前版本已经完成五个阶段的升级，覆盖了：

- 工具 schema 化
- 多步规划
- 会话记忆与持久化
- 事件流与可观测性
- 真实 OpenAI planner 后端

## 这个 agent 在做什么

它实现的是一个简化版 ReAct 架构：

1. `Perception`：把用户输入整理成结构化 observation。
2. `Planner`：识别意图、拆任务、决定是否调用一个或多个工具。
3. `Executor`：执行工具调用，得到 observation。
4. `Memory`：保存本轮轨迹、跨轮摘要和会话记忆。
5. `Final Answer`：在信息足够时输出最终回答。

可以把它理解成一个循环：

`输入 -> 理解 -> 规划 -> 调工具 -> 读结果 -> 再规划 -> 输出`

## 快速运行

```bash
python3 main.py
```

可以试这些输入：

- `2 * (3 + 4) 等于多少`
- `什么是 ReAct agent`
- `我应该如何创建自己的 agent`
- `agent 的工具怎么设计`
- `先解释什么是 react agent，再告诉我如何创建自己的 agent`

如果你要启用真实 OpenAI planner：

```bash
export OPENAI_API_KEY=your_key
```

然后在代码里这样实例化：

```python
from agent import ReActAgent
from planner import OpenAIPlannerModel

agent = ReActAgent(
    planner_model=OpenAIPlannerModel(),
    max_steps=6,
)
```

## 文件结构

- `main.py`：命令行入口。
- `agent.py`：总调度器，负责把 perception、planner、executor、memory 串起来。
- `schema.py`：核心数据结构，例如 `ToolCall`、`ToolResult`、`PlanStep`、`AgentEvent`。
- `perception.py`：把原始输入变成结构化 observation。
- `planner.py`：planner 后端接口、规则后端、OpenAI 后端、多步规划逻辑。
- `executor.py`：执行工具调用。
- `tools.py`：工具定义、schema、参数校验、默认工具集。
- `memory.py`：scratchpad、summary memory、session memory、本地持久化。
- `state.py`：运行时状态，包括 plan state 和会话上下文。
- `test_agent.py`：行为测试和回归测试。

## 代码阅读顺序

如果你想最快理解 agent 怎么工作，建议按这个顺序读：

1. `main.py`
2. `agent.py`
3. `planner.py`
4. `tools.py`
5. `memory.py`
6. `state.py`
7. `schema.py`
8. `test_agent.py`

## 核心模块

### `agent.py`

这是主循环，负责：

- 创建运行状态
- 调 planner 做决策
- 调 executor 执行动作
- 把结果写入 memory
- 输出 `final_answer`、`trace`、`summary`、`events`

当前版本还支持：

- `run_with_trace()`：直接展示摘要、回答、trace、events
- 跨多轮 session memory
- 本地 JSON 持久化

### `planner.py`

这是最关键的文件。  
当前实现是“LLM 风格 planner 接口 + 双后端”：

- `RuleBasedPlannerModel`：默认规则后端，方便本地教学和测试
- `OpenAIPlannerModel`：真实 OpenAI Responses API 后端

planner 当前负责四件事：

- 意图识别
- 多步任务拆分
- 工具调用决策
- 最终结果收敛

你最应该看的点：

- `PLANNER_SYSTEM_PROMPT`
- `PlannerModel`
- `RuleBasedPlannerModel`
- `OpenAIPlannerModel`
- `build_prompt()`
- `parse_model_output()`
- `_build_plan()`
- `_synthesize_from_memory()`

### `tools.py`

工具现在不是“随便收一个字符串”的形式，而是结构化 schema 调用。

每个工具都包含：

- `name`
- `description`
- `use_case`
- `keywords`
- `examples`
- `input_schema`

当前默认工具有四个：

- `calculator`
- `knowledge`
- `reflect`
- `tooling`

planner 输出的 `action_input` 现在是 JSON 对象，例如：

```json
{
  "action_name": "knowledge",
  "action_input": {
    "question": "什么是 react agent"
  }
}
```

这一步很重要，因为真实 LLM 更适合学习“填参数对象”，而不是“拼模糊字符串”。

### `memory.py`

当前记忆已经分成三层：

- `ScratchpadMemory`：只记录本轮 Thought / Action / Observation
- `SummaryMemory`：记录跨轮摘要
- `SessionMemory`：记录最近若干轮完整对话

此外还有：

- `PersistentMemoryStore`：把 session memory 写到本地 JSON 文件

这意味着当前 agent 已经不是“每次运行都完全失忆”。

### 可观测性

当前除了人类可读的 `trace`，还会输出标准化事件流 `events`。

当前事件包括：

- `run_started`
- `planner_decision`
- `tool_called`
- `tool_result`

这已经接近主流 agent 框架里的 tracing / event stream 概念了。

## 多步规划是怎么工作的

如果输入里包含多个子目标，例如：

- `先解释什么是 react agent，再告诉我如何创建自己的 agent`

planner 会先拆成 plan，例如：

1. `knowledge`：解释基础概念
2. `reflect`：说明如何创建自己的 agent

然后 agent 会按顺序：

1. 执行第一步
2. 读取 observation
3. 执行下一步
4. 所有步骤完成后再统一汇总最终回答

所以当前版本已经不再是“一次工具调用后立即结束”，而是真正支持连续工具调用。

## OpenAI planner 现在是怎么工作的

`OpenAIPlannerModel` 现在已经是一个真实可调用后端，而不是占位模板。

调用链路是：

1. `ensure_environment()` 检查 `OPENAI_API_KEY`
2. `build_messages()` 组装消息
3. `call_model()` 请求 OpenAI Responses API
4. `extract_response_text()` 从返回里提取文本
5. `parse_response()` 把 JSON 文本转成 `PlannerModelOutput`
6. `validate_payload()` 做严格校验

当前结构化输出约束包括：

- 必须有 `thought` 和 `intent`
- 必须至少有 `action` 或 `answer`
- `action_name` 和 `action_input` 必须成对出现
- `action_input` 必须是对象
- `status` 必须在允许范围内
- `action_name` 必须是已注册工具

## 当前版本完成了什么

1. 第一阶段：工具 schema 化，已完成
2. 第二阶段：planner 多步化，支持连续工具调用，已完成
3. 第三阶段：会话记忆、摘要和持久化，已完成
4. 第四阶段：事件流、trace 和可观测性，已完成
5. 第五阶段：真实模型调用和更严格的结构化输出，已完成

## 后续还可以怎么升级

如果你想继续往生产级 agent 靠近，下一步最值得做的是：

1. 给 `tools.py` 增加真实业务工具，并补充更强的参数校验。
2. 让 `memory.py` 支持更长上下文、摘要压缩和窗口裁剪。
3. 在 `schema.py` 中引入更严格的运行时结构校验。
4. 给不同任务增加不同 planner 策略。
5. 把当前规则式意图识别升级成真正的分类器。
6. 给 `OpenAIPlannerModel` 增加响应修复重试、耗时统计、成本统计。

## 一句话理解

agent 不是“能回答问题的函数”，而是“能基于状态持续决策的系统”。
