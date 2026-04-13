# 教学型 ReAct Agent

日期：2026-04-13  
执行者：Codex

这个项目用一组很小的 Python 文件，演示一个 agent 是如何工作的，以及你该如何从零搭建自己的 agent。当前版本已经从“最小演示版”升级成“更接近真实 agent 的教学版”。

## 这个 agent 在做什么

它实现的是一个简化版 **ReAct** 架构：

1. **Perception**：把用户输入整理成结构化 observation。
2. **Planner**：先做意图识别和任务拆分，再决定是否调用一个或多个 tool，并在工具返回后整理最终回答。
3. **Executor**：执行工具调用，拿到 observation。
4. **Memory**：把 Thought / Action / Observation 记下来。
5. **Final Answer**：当信息足够时，输出最终回答。

你可以把它理解为一个循环：

`输入 -> 理解 -> 决策 -> 调工具 -> 读结果 -> 再决策 -> 输出`

## 文件结构

- `main.py`：命令行入口，方便你直接运行和观察 agent。
- `agent.py`：总调度器，负责串联 perception、planner、executor、memory，并生成运行摘要。
- `schema.py`：核心数据结构，例如 Observation、ToolCall、FinalAnswer。
- `perception.py`：把原始输入转成结构化信息。
- `planner.py`：ReAct 的“大脑”，负责意图识别、任务拆分、多步工具调用、错误收敛和最终回答生成。
- `executor.py`：执行工具。
- `tools.py`：工具注册表和默认工具，包含关键词、适用场景、示例输入。
- `memory.py`：保存运行轨迹、会话摘要和持久化记忆。
- `state.py`：聚合运行状态。

## 如何运行

```bash
python3 main.py
```

你可以试这些输入：

- `2 * (3 + 4) 等于多少`
- `什么是 ReAct agent`
- `我应该如何创建自己的 agent`
- `agent 的工具怎么设计`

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

当前版本里，`agent.py` 还多了一层结果封装：

- 返回 `summary`
- 统一补齐 `trace`
- 提供 `run_with_trace()` 方便直接查看运行过程
- 能展示多步计划执行后的完整 trace
- 能跨多轮保存 `session memory`
- 能输出标准化 `events` 事件流

### 2. `planner.py`

这是最关键的文件。  
真正决定一个 agent 是否“像 agent”，不在于有没有模型接口，而在于：

- 是否有状态
- 是否能基于状态做下一步决策
- 是否能决定“继续行动”还是“停止并回答”

当前示例现在是**LLM 风格 planner 接口 + 双后端实现**。也就是说：

- 外层长得像真实 LLM planner：有 `system prompt`、上下文拼装、structured output 解析
- 内层默认还是规则模型：`RuleBasedPlannerModel`
- 同时已经提供了可直接调用 OpenAI Responses API 的 `OpenAIPlannerModel`
- 以后如果你要接 Claude 或本地模型，只需要替换 planner model，不用重写整个 planner

同时它已经分成四层职责：

- 意图识别：先判断用户是在问计算、概念、工具设计还是 agent 设计
- 任务拆分：如果问题包含多个子目标，就先形成 plan
- 行动生成：把意图变成 `ToolCall`
- 结果收敛：拿到工具 observation 后统一组织最终回答

现在 `planner.py` 里最值得看的几个点是：

- `PLANNER_SYSTEM_PROMPT`：模拟真实 planner 的系统指令
- `PlannerModel`：抽象后端接口
- `RuleBasedPlannerModel`：默认规则后端，负责返回结构化决策
- `OpenAIPlannerModel`：真实模型后端，包含 `call_model()`、`extract_response_text()` 和 `parse_response()`
- `ensure_environment()`：检查 API key 是否存在
- `build_messages()`：把 prompt 变成接近真实 API 的消息结构
- `response_schema()`：生成严格的 JSON schema
- `validate_payload()`：对模型返回做二次严格校验
- `build_prompt()`：组装给模型的上下文
- `parse_model_output()`：把结构化输出转回 `PlannerDecision`
- `AgentState.plan_steps`：保存整条多步计划
- `_build_plan()`：根据问题拆分出多个步骤
- `_synthesize_from_memory()`：在多步执行后汇总 observation

以后你可以把规则后端替换成：

- LLM planner
- 工作流状态机
- 多路路由器
- 任务分解器

### 4. `memory.py`

当前版本的记忆已经分成三层：

- `ScratchpadMemory`：只保存本轮运行时的 Thought / Action / Observation
- `SummaryMemory`：保存跨回合摘要，避免每次都塞入完整历史
- `SessionMemory`：保存最近若干轮对话，并提供 prompt 文本格式化

此外还有：

- `PersistentMemoryStore`：把 `SessionMemory` 持久化到本地 JSON 文件

这意味着当前 agent 已经不是“每次运行都完全失忆”，而是会把历史回合、摘要和最近对话一起带入下一轮 planner prompt。

### 5. 可观测性

第四阶段开始后，当前 agent 除了人类可读的 `trace`，还会产出标准化 `events`：

- `run_started`
- `planner_decision`
- `tool_called`
- `tool_result`

这和主流 agent 框架里的 event stream / tracing 概念更接近。  
区别在于你现在这版还比较轻量，但已经具备后续对接日志、UI、调试面板的基础。

### 3. `tools.py`

工具就是 agent 的外部能力接口。  
这个示例现在有四个工具：

- `calculator`：做计算
- `knowledge`：解释 agent / ReAct / tool / memory
- `reflect`：总结如何设计自己的 agent
- `tooling`：解释如何设计 agent 的工具接口

并且每个工具都带了这些元信息：

- `use_case`：适用场景
- `keywords`：planner 可用来做粗粒度匹配的关键词
- `examples`：给用户和文档展示的示例输入
- `input_schema`：工具要求的结构化入参

当前版本里，planner 输出的 `action_input` 已经不再是普通字符串，而是 JSON 对象，例如：

```json
{
  "action_name": "knowledge",
  "action_input": {
    "question": "什么是 react agent"
  }
}
```

这一步很重要，因为后面接真实 LLM 时，模型要学的是“填参数对象”，而不是“拼一段模糊字符串”。

## 多步规划现在是怎么工作的

如果用户问题里包含多个子目标，例如：

- `先解释什么是 react agent，再告诉我如何创建自己的 agent`

planner 会先拆成一个 plan，例如：

1. `knowledge`：解释基础概念
2. `reflect`：说明如何创建自己的 agent

然后 agent 会按顺序执行：

1. 调第一个工具
2. 读取 observation
3. 继续执行下一步
4. 所有计划步骤完成后，再统一汇总成 final answer

所以当前版本已经不再是“一次工具调用后立即结束”，而是真正支持连续工具调用。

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

## 当前版本比上一版多了什么

- planner 不再是纯 if/else 路由，而是拆成了 `system prompt`、`PlannerModel`、`build_prompt()`、`parse_model_output()` 这套更接近真实 LLM agent 的接口
- 第五阶段已经完成真实模型后端，`OpenAIPlannerModel` 现在可直接调用 OpenAI Responses API，并带严格 JSON schema 与二次校验
- 第一阶段已经完成工具 schema 化，`ToolCall` 和 `action_input` 现在都使用结构化参数对象
- 第二阶段已经完成多步规划，planner 现在支持 plan state、连续工具调用和最终汇总
- 第三阶段已经完成分层记忆，agent 现在支持 recent turns、summary memory 和本地 JSON 持久化
- 第四阶段已经完成基础可观测性，agent 现在支持标准化事件流和 event count 元数据
- tools 不再只是一个 handler 列表，而是带上了关键词、示例和适用场景，便于做工具发现
- agent 的返回结果增加了 `summary`，并能通过 `run_with_trace()` 展示完整运行摘要
- 文档和测试已经同步覆盖这些升级点

## 升级路线图

1. 第一阶段：工具 schema 化，已完成
2. 第二阶段：planner 多步化，支持连续工具调用，已完成
3. 第三阶段：会话记忆、摘要和持久化，已完成
4. 第四阶段：事件流、trace 和可观测性，已完成
5. 第五阶段：真实模型调用和更严格的结构化输出，已完成

## 后续扩展建议

如果你下一步想把这个示例升级成真正可用的 agent，可以优先做这几件事：

1. 给 `tools.py` 增加真实业务工具，并补充参数校验。
2. 让 `memory.py` 支持更长上下文、摘要和窗口裁剪。
3. 在 `schema.py` 中加上更严格的结构约束。
4. 为不同任务增加不同 planner 策略。
5. 把当前 `keywords` 匹配升级成真正的意图分类器。
6. 如果要进一步增强稳健性，可以给 `OpenAIPlannerModel` 增加响应修复重试和成本统计。

## 如果你现在就要接真实 OpenAI planner

建议这样接：

1. 配置 `OPENAI_API_KEY`。
2. 直接实例化 `ReActAgent(planner_model=OpenAIPlannerModel(), ...)`。
3. 保持 `response_schema()`、`parse_response()` 和 `validate_payload()` 不动，继续作为结构化边界。

## 一句话理解

**agent 不是“能回答问题的函数”，而是“能基于状态持续决策的系统”。**
