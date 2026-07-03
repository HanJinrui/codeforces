# 基于 DeepSeek-V4-Pro 的算法 Skill Bank 创新机制研究报告

## 执行摘要

在你当前的约束下，最可行、且真正有“研究创新点”的方向，不是把 26 个簇直接总结成一批普通的 skill card，而是构建一个**边界优先、失败感知、可检索、可修复**的算法 skill bank：让每个 skill 同时包含“何时可用”“何时不可用”“小模型最容易错在哪里”“如何修复”四层信息。你现有数据——26 个 ready clusters、每簇 5 个正例、5 个 hard negatives、3 个小模型失败样例——天然适合做这种结构化知识归纳，而不只是题解摘要。fileciteturn0file0

从可实现性看，DeepSeek 官方文档已经给出几项非常关键的能力：`deepseek-v4-pro` 可通过 OpenAI 兼容接口调用，支持 JSON Output、Thinking Mode、Context Caching，且上下文长度可达 1M、最大输出 384K、并发上限 500。对于“多轮 Builder/Critic/Refiner/Evaluator 流水线”来说，这些能力已经足以支撑一个完整的离线构建系统。citeturn3view0turn4view0turn4view1turn5view0turn5view1turn5view3

我建议采用的主方案是**平衡型变体**：以“边界优先的对比式 Skill Induction”为核心，把 hard negatives 强制注入 Builder、Critic、Retriever 与 Evaluator，把 failure examples 强制注入 Refiner 与 Evaluator；再利用 DeepSeek 的前缀缓存，把固定 rubric、schema、few-shot 示例做成稳定前缀，显著压低大批量调用成本。这个方案的研究贡献清晰、工程风险可控，也最容易在论文或项目报告中讲清楚因果链条。citeturn5view0turn5view1turn6academia1turn6academia2turn6academia0turn8academia1

## 假设与问题界定

以下方案以你当前给出的输入状态为出发点：已有一版 `candidate_clusters_v1.ready.jsonl`，当前规模为 26 个 ready clusters，每簇包含 5 个正例、5 个 hard negatives、3 个小模型失败样例；并且你当前**只能稳定调用 `deepseek-v4-pro` API**，未说明是否还可使用其他闭源 embedding API、是否允许额外人工审查、是否有固定预算上限。下面所有未明示条件，我都标成“未指定”，并给出建议值。fileciteturn0file0

从官方文档看，`deepseek-v4-pro` 采用 OpenAI/Anthropic 兼容接口；Thinking Mode 默认开启，`reasoning_effort` 可设为 `high` 或 `max`；JSON Output 需要显式设置 `response_format={"type":"json_object"}`，并且 prompt 中必须出现 “json” 字样与示例结构；Context Caching 对所有用户默认开启；`deepseek-v4-pro` 的上下文长度为 1M、最大输出为 384K、并发上限为 500。由于官方当前公开文档主要围绕 chat/completions、thinking、JSON、tool calls、context caching 等能力展开，本报告把检索与表示方案设计为**不依赖额外闭源 embedding API 才能运行**，即核心流程使用“结构化文本索引 + BM25/关键词召回 + LLM 重排”即可落地，向量检索只作为可选增强。citeturn3view0turn4view0turn4view1turn5view0turn5view1turn5view3

| 假设项 | 当前状态 | 建议值 | 说明 |
|---|---|---:|---|
| 输入簇规模 | 已指定 | 26 个簇 | 以现有 ready clusters 为冻结输入 |
| 每簇样本构成 | 已指定 | 5 正例 + 5 hard negatives + 3 failures | 这是方案成立的关键前提 |
| 可用模型 | 已指定 | `deepseek-v4-pro` | 主构建模型与裁判模型统一 |
| 预算 | 未指定 | 首轮建议控制在 \$2–\$5 以内 | 仅估 token 费用，不含人工与算力 |
| 并发 | 未指定 | 8–32 | 远低于官方 500，上手更稳 |
| 是否可人工审查 | 未指定 | 建议可，人审比例 15%–25% | 用于校准 evaluator 偏差 |
| 是否允许本地检索组件 | 未指定 | 建议允许 | BM25/SQLite/FAISS 均可本地化 |
| 是否允许本地执行代码 | 未指定 | 建议允许 | 便于做 solver online eval |
| 是否可持久化缓存 | 未指定 | 建议允许 | 充分利用缓存命中降本 |

这里“创新点”的定义，不应是“再写一版更长的 skill card”，而应是：**在 only-API 条件下，把簇级监督转成具有边界意识与失败修复能力的外部技能记忆，并证明它能在小模型解题时带来可测提升**。如果做到了这一点，你的工作就不只是知识整理，而是一个**失败驱动、对比归纳、可执行的 skill memory system**。这一定位与近两年关于 skill library、self-refinement、failure-driven improvement、test-oriented code generation 的研究主线是一致的。citeturn6academia2turn6academia1turn6academia0turn8academia1turn8academia0

## 相关工作与优先参考来源

最应该优先参考的，不是泛泛的 RAG 综述，而是三类直接相关的原始来源：**DeepSeek 官方 API 文档**、**近三年的 skill/memory/refinement 论文**、以及**代码任务上的工业/学术实践**。前者决定你能不能稳定实现，后两者决定你的“创新点”是否站得住。citeturn3view0turn4view0turn5view0turn5view1turn5view3

| 来源 | 年份 | 你最该借鉴的点 | 与本项目的直接关系 |
|---|---:|---|---|
| DeepSeek API Docs 官方文档 citeturn3view0turn4view0turn4view1turn5view0turn5view1turn5view3 | 2026 | OpenAI 兼容调用、Thinking Mode、JSON Output、Context Caching、价格与并发 | 决定实现边界与成本结构 |
| *Voyager: An Open-Ended Embodied Agent with Large Language Models* citeturn6academia2 | 2023 | “技能库”应是可复用、可检索、可组合的外部记忆，而非单次中间产物 | skill bank 的概念基础 |
| *Self-Refine: Iterative Refinement with Self-Feedback* citeturn6academia1 | 2023 | 同一模型可在测试时扮演生成者、反馈者、修订者 | Builder/Critic/Refiner 设计基础 |
| *Reflexion: Language Agents with Verbal Reinforcement Learning* citeturn6academia0 | 2023 | 通过语言化反思与失败记忆改进后续行为 | failure examples 应进入修复层而不是只做展示 |
| *Code Generation with AlphaCodium: From Prompt Engineering to Flow Engineering* citeturn8academia1 | 2024 | 对代码任务，多阶段流程往往比单次提示更有效 | skill bank 应服务多阶段求解，而非一次生成 |
| *LiveCodeBench* citeturn8academia0 | 2024 | 代码评估必须重视污染控制、自修复、执行反馈 | 评估应尽量 contest/time-disjoint，并包含 repair 场景 |
| *LLM-as-a-Judge & Reward Model: What They Can and Cannot Do* citeturn12academia1 | 2024 | 自动裁判有偏差，英文/高资源/简单场景更稳，难题与复杂推理更脆弱 | Evaluator 不能只靠模型打分，需混合人审与执行指标 |
| *Code Generation with Small Language Models: A Deep Evaluation on Codeforces* citeturn8academia2 | 2025 | 小模型在 Codeforces 上大量失败来自实现细节和边界条件，而非纯算法缺失 | failure examples 的价值非常高 |
| *SyNeg: LLM-Driven Synthetic Hard-Negatives for Dense Retrieval* citeturn7academia1 | 2024 | 高质量 hard negatives 能显著改善边界学习 | hard negatives 不应只是“陪衬样本” |
| *When Hard Negatives Hurt* citeturn7academia3 | 2026 | 难负例若不具备诊断性，反而会伤害系统 | 需要“反事实、可解释”的 hard negative 审计 |
| *On the Structural Memory of LLM Agents* citeturn9academia3 | 2024 | 不同 memory structure 适配不同任务，混合结构更抗噪 | skill card 最好拆成 concept / boundary / execution / failure 多视图 |
| *A-MEM: Agentic Memory for LLM Agents* citeturn7academia0 | 2025 | 记忆不应只追加，也应可进化、可重写、可链接 | 后续 dedup / merge / graph 化有依据 |

相关工作的共同启发很明确：已有方法已经证明，**外部技能记忆**、**迭代式自我修订**、**失败反馈**、**执行驱动的代码优化**都有效；但它们通常没有把“hard negatives 作为技能边界的第一公民”来系统设计，也很少把“小模型真实失败样例”单独建模成 skill 的 repair layer。你当前的数据形态，恰好补上了这两个缺口。citeturn6academia2turn6academia1turn6academia0turn8academia1turn8academia2turn7academia1turn7academia3

## 创新机制与总体设计

我建议把本项目的核心创新总结为四个互相咬合的机制。

第一，是**边界优先的对比式技能归纳**。传统 skill bank 往往由正例归纳技能，再补几句“适用条件”；你的数据允许反过来：**先学边界，再学定义**。也就是说，Builder 不是只看 5 个正例，而是必须同时看 5 个 hard negatives，并输出一组 `anti_trigger_signals`、`when_not_to_use`、`confusable_skills`。这样生成的 skill 不再是“线段树”“DP”这类宽泛标签，而是“什么条件下应使用、什么相似条件下反而不能用”的狭义机制单元。这个方向与 hard negative 对判别边界的重要性相吻合，也与近年的 synthetic hard negative 文献形成方法论呼应。citeturn7academia1turn7academia3

第二，是**失败感知的修复层**。你的 3 个小模型失败样例，不应仅作为“展示模型很差”的证据，而应该转为 skill 中最实用的部分：`failure_modes`、`repair_rules`、`edge_case_tests`、`self_check_questions`。这一步本质上把 Self-Refine 与 Reflexion 的思想，迁移到“技能知识库构建”上：skill 不只是定义，还要包含“模型最容易在哪一步犯错，以及如何在生成代码前自检”。对于 Codeforces 场景，这一层尤其重要，因为近期对小模型的分析表明，不少失败其实是边界条件、初始化、状态漏项、复杂度误判等实现问题。citeturn6academia1turn6academia0turn8academia2

第三，是**双视图甚至多视图的 skill card 结构**。不要只做一个自然语言说明，而要把 skill 切成四个视图：`concept_view` 负责定义与触发条件，`boundary_view` 负责 hard-negative 边界，`execution_view` 负责不变量、步骤、伪代码骨架，`failure_view` 负责常见错误与修复。结构化 memory 的研究表明，不同任务适合不同粒度与不同结构的记忆；混合结构往往比单一长文本更抗噪、更易检索。citeturn9academia3turn7academia0

第四，是**前缀稳定化的自批判流水线**。由于 DeepSeek 的 Context Caching 默认开启，且 cache hit 的输入单价远低于 cache miss，最实用的工程创新不是追求花哨 agent，而是把固定 rubric、schema、few-shot 示例、评分维度做成大段不变前缀，让 Builder/Critic/Refiner/Evaluator 都复用这些前缀，从而用很低的额外成本跑一个多阶段自我审稿系统。官方价格页显示，`deepseek-v4-pro` 输入 cache hit 为 \$0.003625 / 1M tokens，而 cache miss 为 \$0.435 / 1M，二者差一个数量级以上；这使“统一 schema + 稳定前缀”的设计不仅是工程技巧，也可以作为论文中的方法点。citeturn4view0turn5view1

```mermaid
flowchart TD
    A[ready clusters<br/>26 clusters] --> B[Builder<br/>正例+hard negatives+failures]
    B --> C[初版 skill card]
    C --> D[Critic<br/>边界泄漏审计]
    D -->|通过| E[Evaluator<br/>多维评分]
    D -->|不通过| F[Refiner<br/>失败感知修订]
    F --> E
    E -->|通过| G[Skill Bank]
    E -->|拒绝/重写| B
    G --> H[检索层<br/>正向触发召回]
    G --> I[检索层<br/>反向边界重排]
    H --> J[Solver Prompt]
    I --> J
    J --> K[小模型生成代码]
    K --> L[执行/测试]
    L --> M[失败回流到 failure view]
```

在这个设计里，有两个约束必须写得很明确。**hard negatives 必须进入 Builder、Critic、Retriever/Reranker 与 Evaluator；failure examples 必须进入 Builder、Refiner 与 Evaluator。** 如果 hard negatives 只在数据里存在、却不进入 prompt 与评分函数，它们就不会真正塑造技能边界；如果 failure examples 只做展示、不进入修复规则，它们就不能转化为对小模型有用的知识。citeturn7academia1turn7academia3turn6academia1turn6academia0

| 阶段 | 必须使用 hard negatives | 必须使用 failure examples | 原因 |
|---|---|---|---|
| Builder | 必须 | 建议必须 | 决定技能边界与首版 repair seed |
| Critic | 必须 | 建议使用 | 检查边界泄漏、误覆盖与过宽定义 |
| Refiner | 建议使用 | 必须 | 把失败转为 repair rules/self-checks |
| Evaluator | 必须 | 必须 | 同时评价覆盖率、泄漏率、修复价值 |
| Retrieval/Rerank | 必须 | 可选 | 让检索不仅“相似”，还“不过界” |
| Solver Prompt | 可选摘要 | 必须摘要 | 直接服务小模型生成与修复 |

## 实现细节

建议把最终 skill card 做成“多视图 + 证据 + 评分”的严格 JSON。这样做有两个好处：一是便于 DeepSeek 直接输出结构化对象，二是后续可以同时服务检索、显示、评估、注入小模型 prompt。DeepSeek 官方要求，要稳定输出 JSON，需要在请求中设置 `response_format={"type":"json_object"}`，并在 system/user prompt 中显式写出 “json” 以及示例结构；同时 `max_tokens` 需要留足，否则 JSON 容易截断，而且官方也明确提到偶发空内容的情况需要靠 prompt 和重试缓解。citeturn5view0

```json
{
  "skill_id": "dp_prefix_state_budget_001",
  "version": "v1.0.0",
  "cluster_id": "cluster_xxx",
  "concept_view": {
    "skill_name": "",
    "skill_name_zh": "",
    "one_sentence_definition": "",
    "parent_family": "",
    "target_subtype": "",
    "when_to_use": [],
    "trigger_signals": []
  },
  "boundary_view": {
    "when_not_to_use": [],
    "anti_trigger_signals": [],
    "confusable_skills": [],
    "hard_negative_explanations": []
  },
  "execution_view": {
    "core_invariant": "",
    "algorithm_recipe": [],
    "state_variables": [],
    "complexity": {
      "time": "",
      "space": ""
    },
    "pseudocode": "",
    "solver_prompt_snippet": ""
  },
  "failure_view": {
    "failure_modes": [],
    "repair_rules": [],
    "edge_case_tests": [],
    "self_check_questions": []
  },
  "evidence": {
    "positive_examples": [],
    "hard_negatives": [],
    "failure_examples": []
  },
  "quality": {
    "positive_coverage_score": 0.0,
    "negative_leakage_score": 0.0,
    "failure_coverage_score": 0.0,
    "execution_usefulness_score": 0.0,
    "overall_score": 0.0
  }
}
```

Builder 阶段的关键，不是“总结 5 个正例”，而是“找出所有正例共享的最小机制，并用 hard negatives 把边界压窄”。因此 prompt 必须明确禁止宽泛标签，要求输出 `anti_trigger_signals` 和 `hard_negative_explanations`，并且强制模型解释**每个 hard negative 为什么不属于该 skill**。这里建议把 failure examples 一并放进去，但 Builder 只负责抽取粗粒度 `failure_modes`，不负责最后修复。这个设计借用了 Self-Refine 的“同模型多角色”思想，但把重点放在技能对象，而不是一次性回答上。citeturn6academia1turn5view0turn5view3

```text
你是算法技能归纳器。请读取一个 candidate cluster，并输出严格 json。

任务不是总结题解，而是归纳“狭义算法 skill”：
- 先用 5 个正例找共同机制
- 再用 5 个 hard negatives 收紧边界
- 再用 3 个小模型 failure examples 抽取失败模式
- 严禁输出过宽标签，如 "dp"、"segment tree"、"greedy"

必须完成：
1. 为每个正例写 why_positive
2. 为每个 hard negative 写 why_not_this_skill
3. 输出 when_to_use 与 when_not_to_use
4. 输出 anti_trigger_signals
5. 输出初版 failure_modes
6. 输出 solver_prompt_snippet
7. 只输出合法 json

json schema:
{ ... 此处放固定 schema 示例 ... }

输入 cluster:
{cluster_json}
```

Critic 阶段的创新点，建议做成**反事实边界审计**。具体来说，不只是问“这个 skill 对不对”，而是问：这张卡会不会错误覆盖 hard negatives；如果会，最小需要补什么 anti-trigger；是否存在一个“只改一个条件就从 hard negative 变成 positive”的反事实缺口。这个阶段应强制使用 hard negatives，而且最好让模型输出 `leakage_cases`、`missing_boundary_rules`、`overgeneralized_phrases`。近年的 hard negative 工作提醒了一个风险：如果负例不具诊断性，只是“看起来像负例”，反而会引入假边界；所以 Critic 的任务是把“难负例”再审一遍，筛掉无效或可疑的 hard negative。citeturn7academia3turn7academia1

```text
你是 skill critic。请审计这张 skill card 是否“过宽、漏边界、误覆盖”。

必须使用 hard negatives 做审计。
对于每个 hard negative：
- 判断此 skill 是否会被错误触发
- 若会，指出最小缺失边界条件
- 输出 counterfactual note：需要改动什么条件，它才会变成此 skill 的合法正例

输出 json:
{
  "pass": true,
  "positive_coverage_score": 0.0,
  "negative_leakage_score": 0.0,
  "missing_boundary_rules": [],
  "leakage_cases": [],
  "overgeneralized_phrases": [],
  "revision_requests": []
}

skill_card:
{skill_json}

cluster:
{cluster_json}
```

Refiner 阶段的重点，不是文字润色，而是把 3 个失败样例转成真正服务小模型的东西：`repair_rules`、`edge_case_tests`、`self_check_questions`。这一步应该**必须使用 failure examples**，因为它决定 skill bank 是否只是一份“看的说明书”，还是一份“能帮 7B/14B 小模型少犯错的外部记忆”。如果 failure examples 显示的是“状态漏维”“初始化错误”“单调性误判”“复杂度不成立”，Refiner 就要在 skill 中显式补上相应的自检问题与测试模板。这个机制与 Reflexion、Self-Refine 在思路上同源，但更适合你当前的离线 skill induction 任务。citeturn6academia0turn6academia1turn8academia2

```text
你是 skill refiner。你的任务是根据 critic 审稿意见和真实 failure examples，重写 skill card 的 failure_view 与 execution_view。

必须完成：
- 把每个 failure example 归入具体 failure_type
- 生成 repair_rules
- 生成 edge_case_tests
- 生成 self_check_questions
- 若 critic 指出边界泄漏，必须补 anti_trigger_signals

只输出 json。
输入：
1. current_skill
2. critic_report
3. cluster_with_failures
```

Evaluator 阶段不应只让模型给一个总分，而要让它产出**四类分数**：正例覆盖、负例泄漏、失败覆盖、执行实用性。更稳妥的做法，是让 Evaluator 同时接收 `builder_version` 与 `refined_version`，做 pairwise selection，然后输出一个 `winner` 与理由。需要强调的是，自动裁判本身也有偏差——尤其在复杂推理、难题和非英语/专业场景下——所以 Evaluator 的结论只能作为主过滤器，不能完全代替人审与执行指标。citeturn12academia1

Python 调用可以保持非常简洁。官方文档已经给出 OpenAI SDK 兼容示例，Thinking Mode 需要放到 `extra_body={"thinking": {"type": "enabled"}}` 中；Thinking Mode 默认开启，并且此模式下 `temperature`、`top_p` 等参数不会生效，所以如果你想做 self-consistency，不要依赖温度采样，而要依赖**输入顺序扰动、视角扰动、stage 变体 prompt** 来制造多样性。citeturn3view0turn5view3

```python
import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

def call_deepseek_json(system_prompt: str, user_prompt: str, max_tokens: int = 12000):
    resp = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        max_tokens=max_tokens,
        reasoning_effort="high",
        extra_body={
            "thinking": {"type": "enabled"},
            "user_id": "skillbank_batch_v1"
        },
        stream=False,
    )
    return json.loads(resp.choices[0].message.content)

builder_system = (
    "你是算法技能归纳器。必须输出合法 json。"
    "不要输出 markdown，不要输出宽泛技能名。"
)

builder_user = f"""
json only.

请根据下列 cluster 归纳 skill。
必须同时使用 positive examples、hard negatives、failure examples。
schema:
{{"skill_id":"","concept_view":{{}},"boundary_view":{{}},"execution_view":{{}},"failure_view":{{}},"quality":{{}}}}

cluster_json:
{cluster_json}
"""

skill_card = call_deepseek_json(builder_system, builder_user)
print(skill_card["skill_id"])
```

要把 Context Caching 真正用起来，最重要的是把所有 stage 的固定说明、固定 schema、few-shot 示例都做成长前缀，并保证每个请求都是“固定前缀 + 动态 cluster”，而不是每轮都拼不同的 schema 段。官方文档说明，缓存按前缀单元落盘，后续请求只有在完整复用某个缓存前缀单元时才会命中；你因此应该尽量减少前缀抖动。citeturn5view1

## 评估计划

评估需要分成两层：**skill 本身好不好**，以及**skill 是否真的让小模型解题更强**。如果只验证第一层，你得到的可能是一套“写得很好看”的技能卡；如果只验证第二层，你又无法解释到底是检索问题、边界问题还是 failure repair 问题。代码评测研究也一再强调，纯静态 benchmark 已不足以说明系统的真实求解能力；需要把执行、修复和污染控制一起纳入评估。citeturn8academia0turn8academia1

离线层建议至少算六个指标。`Positive Coverage Rate` 衡量正例是否都被这张 skill 解释；`Hard-Negative Leakage Rate` 衡量 hard negatives 被误覆盖的比例；`Failure Coverage Rate` 衡量 3 个 failure examples 是否都能映射到具体 repair rule；`Execution Utility Score` 衡量 execution_view 是否足以指导小模型写代码；`Retrieval Precision@k` 衡量新题检索到正确 skill 的能力；`Boundary-Aware Rerank Gain` 衡量加入 anti-trigger 之后，重排是否减少了误检索。这里可以把前四项作为 skill quality，后两项作为 system quality。citeturn7academia1turn7academia3turn9academia3

可以把核心离线指标写成下面的形式：

\[
\text{PCR} = \frac{\#\{\text{positive 被 skill 正确覆盖}\}}{\#\{\text{positive}\}}
\]

\[
\text{HNL} = \frac{\#\{\text{hard negative 被误覆盖}\}}{\#\{\text{hard negative}\}}
\]

\[
\text{FRC} = \frac{\#\{\text{failure 能映射到 repair rule}\}}{\#\{\text{failure}\}}
\]

\[
\text{BA-RG} = \text{P@k after boundary rerank} - \text{P@k before boundary rerank}
\]

在线层则建议做四组对照，并且所有组都在**同一批 held-out 问题**上跑，以便做配对统计。最有解释力的四组是：`Baseline`（无 skill 直接求解）、`Retrieved Skill`（检索得到的 skill 注入）、`Oracle Skill`（人工指定正确 skill 注入）、`Wrong Skill`（故意注入相似但错误的 skill）。如果 `Oracle Skill - Baseline` 很大，说明 skill bank 本身有价值；如果 `Retrieved Skill - Baseline` 不明显，而 `Oracle Skill - Baseline` 明显，说明问题主要在检索；如果 `Wrong Skill` 明显拖累，则说明边界设计很关键，这恰好能验证 hard negatives 的贡献。这样的对照思路，与代码任务里的 test-based multi-stage flow 和自修复评估也是一致的。citeturn8academia1turn8academia0

样本量上，考虑你目前只有 26 个簇，我建议**最低可接受**为每簇 2 个 held-out 问题，共 52 题；**更稳妥**为每簇 3 个 held-out 问题，共 78 题。三类 held-out 问题最好各占一部分：一类是同 skill 的新正例，一类是相邻 skill 的混淆题，一类是小模型容易出实现错误的边界题。评价指标以 `pass@1`、生成测试通过率、平均修复轮数、平均 token 成本为主；如果能本地执行代码，再加“首轮失败但两轮内修好”的 repair success rate。citeturn8academia0turn8academia2

统计检验上，`pass/fail` 这类配对二元结果，最自然的是做 McNemar 检验；区间估计可以配合 Wilson 区间或 bootstrap 置信区间。McNemar 专门处理同一样本上的两种二元判定差异，非常适合比较 Baseline 与 Retrieved Skill、Baseline 与 Oracle Skill。citeturn14search1

消融设计建议至少包含五项，而且要明确指出哪些消融会伤到你所谓的“创新点”。最关键的是去掉 hard negatives、去掉 failure examples、去掉 boundary rerank、去掉 Refiner、去掉 caching 友好的统一前缀。若去掉 hard negatives 后 HNL 显著上升、Wrong Skill 伤害显著加剧，你就证明了边界优先机制的价值；若去掉 failure examples 后 repair success rate 降低，你就证明了失败感知修复层不是装饰。citeturn7academia1turn7academia3turn6academia0turn6academia1

## 成本、风险与三种实现变体

DeepSeek 官方价格页给出了一个对你非常友好的现实：`deepseek-v4-pro` 的输入 cache miss 价格为 \$0.435 / 1M tokens、cache hit 价格为 \$0.003625 / 1M tokens、输出价格为 \$0.87 / 1M tokens，而且 Context Caching 默认开启。结合你的任务结构，这意味着只要前缀设计得够稳定，多阶段流水线的 token 成本会非常低。citeturn4view0turn5view1

为了给出可执行的成本估算，我采用如下**显式假设**：Builder 单簇平均输入 18k、输出 2.5k；Critic 输入 10k、输出 1.2k；Refiner 仅对 60% 的簇触发，平均输入 12k、输出 2k；Evaluator 输入 8k、输出 1k。按 26 个簇计算，总输入约 1,123,200 tokens，总输出约 153,400 tokens；若全部按 cache miss 计费，输入成本约 \$0.489、输出约 \$0.133；如果固定前缀能实现 60% 输入 cache hit，则输入成本约降到 \$0.198。也就是说，**首轮 26 簇构建的纯 token 成本，很可能仍低于 \$1**。citeturn11calculator0turn11calculator1turn11calculator2turn4view0

风险方面，最大的不是“模型不够强”，而是以下五类工程与方法风险。其一，JSON Output 偶发空内容或截断，官方已明确提示这一点，所以必须做 retry 和 JSON repair。其二，同一模型既生成又裁判，会产生 evaluator 偏差，因此必须混入执行指标与人工抽查。其三，hard negatives 若质量不高，可能让边界学习跑偏。其四，Thinking Mode 下 `temperature/top_p` 无效，所以不能把“多样性”误借给随机采样。其五，单供应商 API 在高峰期有容量与稳定性风险，DeepSeek 过去也曾因资源约束暂停 API 充值；因此批处理要支持断点续跑与幂等重试。citeturn5view0turn5view3turn12academia1turn7academia3turn2news5turn4view1

| 风险 | 具体表现 | 缓解策略 |
|---|---|---|
| JSON 空内容/截断 | 解析失败、半截对象 | retry、增大 `max_tokens`、schema 示例固定、输出后校验 |
| Evaluator 偏差 | 给宽泛 skill 打高分 | 加入人审抽样与执行指标，不只看 judge score |
| Hard negative 失真 | 学到伪边界 | 在 Critic 中加入反事实审计与可疑负例标记 |
| Thinking 无法靠温度做多样性 | self-consistency 无法靠采样实现 | 改用视角扰动、样本顺序扰动、不同 rubric 扰动 |
| API 稳定性/批处理失败 | 429、连接关闭、任务中断 | 低并发、指数退避、断点续跑、日志与任务队列 |

三种实现变体里，我最推荐“平衡型”。保守型更适合快速出结果；激进型更像一篇方法论文，但对 26 个簇来说未必最划算。

| 变体 | 核心做法 | 开发时间 | DeepSeek 调用次数 | 预期提升 | 风险 | 人工审查需求 | 成本估计 |
|---|---|---:|---:|---|---|---|---|
| 保守型 | Builder → Critic → Evaluator，Refiner 只修明显失败簇；skill 只保留概念层和边界层 | 4–6 天 | 80–95 | 中等 | 过于像“高质量知识整理” | 中等 | \$0.4–\$1.0 |
| 平衡型 | 边界优先 + failure-aware Refiner + boundary rerank + 统一前缀缓存 | 7–10 天 | 110–140 | 中高，最均衡 | 需要更认真设计 schema 与评估 | 中高 | \$0.8–\$2.0 |
| 激进型 | 平衡型基础上，再做多视角 prompt 采样、反事实 hard-negative 合成、skill graph 合并 | 12–18 天 | 180–260 | 最高上限 | 容易过拟合 26 簇、judge 偏差更复杂 | 高 | \$1.8–\$5.0 |

三种方案的优缺点也很清楚。保守型的优点是快、稳、马上能跑通；缺点是创新点不够锋利。平衡型的优点是 hard negatives 与 failures 都真正进入主干流程，既能写成工程方案，也能写成方法点；缺点是需要你在 schema 和评估上更下功夫。激进型适合你后续把 26 簇扩展到 60+ 簇之后再做，因为反事实 hard-negative 合成、多视角 prompt 共识、skill graph 等做法，在样本太少时更容易把复杂度堆在系统上。citeturn7academia3turn9academia3turn7academia0

## 产出物与时间线

最终交付物不应只有一份 `skills.jsonl`。更合理的做法，是把构建系统的“对象层、审计层、评估层、检索层”都固化下来，这样后续扩到 60–72 个簇、或者切换小模型时，整套系统可以复用。下面这个交付物集合，是我认为最适合论文与工程并行推进的一套结构。

| 交付物 | 格式 | 内容 | 示例条目 |
|---|---|---|---|
| `skills_raw.jsonl` | JSONL | Builder 初版技能卡 | `dp_prefix_state_budget_001` |
| `skills_critic_reports.jsonl` | JSONL | Critic 审计结果、边界泄漏、修订建议 | `negative_leakage_score=0.22` |
| `skills_refined.jsonl` | JSONL | 经 Refiner 修订后的最终技能卡 | 含 `repair_rules` 和 `self_check_questions` |
| `skills_catalog.md` | Markdown | 人类可读总表，便于审查 | 每个 skill 一页摘要 |
| `retrieval_corpus.jsonl` | JSONL | 检索用文本视图 | `trigger_text / anti_trigger_text / failure_text` |
| `eval_offline.csv` | CSV | PCR、HNL、FRC、EUS 等离线指标 | 每行一个 skill |
| `eval_online.csv` | CSV | Baseline/Retrieved/Oracle/Wrong 四组问题级结果 | 每行一个问题 |
| `prompts/` | `.txt` / `.md` | Builder/Critic/Refiner/Evaluator 固定前缀与 few-shot | 可直接复用 |
| `logs/` | JSONL | API 请求、重试、解析失败日志 | 便于复盘和审计 |
| `report_v1.md` | Markdown | 方法、结果、消融、案例分析 | 论文/汇报初稿 |

时间线不需要很长，但每一阶段都应该产生“可冻结”的中间产物，而不是散落在 notebook 里的临时结果。对于 26 个簇，我建议按下面的节奏推进。

```mermaid
gantt
    title 算法 Skill Bank 首轮构建时间线
    dateFormat  YYYY-MM-DD
    axisFormat  %m-%d

    section 方案冻结
    冻结 schema 与 prompt 前缀        :a1, 2026-07-01, 2d
    样本与审计标准定稿               :a2, after a1, 1d

    section 构建流水线
    Builder 全量生成                  :b1, after a2, 2d
    Critic 边界审计                   :b2, after b1, 2d
    Refiner 失败感知修订              :b3, after b2, 2d
    Evaluator 评分与筛选              :b4, after b3, 1d

    section 检索与求解
    构建 retrieval corpus             :c1, after b4, 1d
    小模型 prompt 注入与求解脚本      :c2, after c1, 2d

    section 评测与复盘
    离线评估与消融                    :d1, after c2, 2d
    在线对照实验                      :d2, after d1, 2d
    人工抽查与最终冻结                :d3, after d2, 1d
```

如果把这份报告压缩成一句项目建议，那就是：**以“边界优先 + 失败感知 + 前缀缓存”作为你的真正创新主线，优先做平衡型方案。** 它最符合你当前数据的形状，也最符合你当前只有 `deepseek-v4-pro` API 的现实约束，同时在方法、工程与评估三个层面都能形成完整闭环。fileciteturn0file0