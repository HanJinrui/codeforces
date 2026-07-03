# open-r1 Codeforces 主数据源的数据预处理执行方案

## 执行摘要

本方案建议把 `open-r1/codeforces` 的 `verifiable` 子集作为**规范问题表**，把 `open-r1/codeforces-submissions` 的 `selected_accepted` 作为**候选正确解法池**，再把 `open-r1/codeforces-cots` 仅作为**弱辅助信号**而不是正确性来源。这样做的原因是：`open-r1/codeforces` 提供了约 10k 个 Codeforces 题，其中 `verifiable` 子集要求题目可执行，且要么拥有完整官方测试，要么拥有额外生成测试，共 8760 题；官方还明确提示 late 2024 到 early 2025 的 `test` split 不应参与训练。`open-r1/codeforces-submissions` 则提供了数百万真人提交，其中 `selected_accepted` 覆盖 9183 个问题，`selected_incorrect` 覆盖 2385 个问题；`codeforces-cots` 包含 10k 题上的 DeepSeek-R1 推理轨迹，但官方说明这些轨迹**没有按正确性过滤**，仅大约 84% 的 Python 轨迹能通过 public tests，因此只能作为辅助证据。citeturn5view0turn4view1turn3view7turn1view3

工程目标建议直接围绕后续的簇构造来定：默认目标为 **72 个候选簇**，每簇固定 **5 个正例、5 个 hard negative、3 个小模型失败样例**；聚类前先做 problem-level 清洗、accepted solution 代表性抽样、editorial 一致性检查、solution signature 生成，再做 family 内聚类。成功标准建议使用 `positive_purity`、`solution_signature_agreement`、subtype coverage 和最终可用簇数四个指标联合衡量，而不是只看聚类 silhouette。citeturn10search2turn10search0

在工程成本上，本方案的关键取舍是：**不全量重跑所有 accepted 代码**。因为 open-r1 官方已经说明 public tests 往往不够强，且他们为提升 verifiability 生成了额外测试与 checker；你应该把本地执行验证收缩到“最终入簇样本”这一层，只对可能进入 72 个候选簇的题做再验证，而不是对全部 submissions 全量执行。这样能显著降低 CPU 成本和等待时间，同时保持簇级数据纯度。citeturn1view3turn5view0

Embedding 方案建议采用三段式向量：`problem_embedding + solution_embedding + tag_embedding`。开源基线可用 Sentence Transformers：`all-mpnet-base-v2` 偏质量，`all-MiniLM-L6-v2` 偏速度；商用方案可用 OpenAI 的 `text-embedding-3-large` 或 `text-embedding-3-small`，以及 Anthropic 文档直接推荐的 Voyage 系列，其中 `voyage-code-3` 明确面向代码检索。最终向量建议做 L2 归一化并在 family 内聚类，首选 “KMeans 首轮成簇 + HDBSCAN 清噪/补簇” 的双阶段策略。citeturn7search3turn12view1turn9search6turn14view0turn13view0

## 工程目标与成功度量

这套预处理工程的目标不是得到一个“题库副本”，而是得到一个**可直接交给强模型做 skill induction 的簇级数据集**。因此，工程目标必须以“簇能否稳定支持狭义算法技能总结”为中心，而不是以“保留了多少题”为中心。

建议把成功标准定义为下表中的四层目标。

| 维度 | 默认目标 | 解释 |
|---|---:|---|
| 总候选簇数 | 72 | 8 个 broad family × 每 family 3 个 subtype × 每 subtype 3 个簇 |
| 每簇样本配置 | 5 / 5 / 3 | 5 正例，5 hard negative，3 小模型失败样例 |
| 簇纯度 | `positive_purity ≥ 0.85` | 正例之间解法机制高度一致 |
| subtype 覆盖 | `≥ 24` 个 subtype | 每个 family 至少 3 个 subtype |
| signature 一致性 | `solution_signature_agreement ≥ 0.80` | 静态特征、LLM reviewer、editorial 三方基本一致 |
| 最终通过质检的簇 | `≥ 60` | 允许部分簇被拒绝或拆分 |

为了便于工程落地，建议把 broad family 固定成和你前面设计一致的 8 类，然后把 Codeforces tags 映射到 family。映射不需要追求完美，而要追求**稳定、可解释、便于后续二级 subtype 拆分**。一个可执行的初版映射如下：

| broad family | Codeforces 常见 tags 映射示例 |
|---|---|
| Dynamic Programming | `dp`, `bitmasks`, `trees` 中的 DP 型题 |
| Greedy Algorithms | `greedy`, `constructive algorithms` |
| Sorting | `sortings`, `implementation` 中以排序为主导者 |
| Complete Search | `brute force`, `dfs and similar`, `meet-in-the-middle` |
| Bit Manipulation | `bitmasks`, `bitwise operations` |
| Range Queries | `data structures`, `segment tree`, `fenwick`, `sparse table` |
| Amortized Analysis | `two pointers`, `sliding window`, `dsu`, `monotonic` 模式 |
| Data Structures | `data structures`, `trees`, `queues`, `stacks`, `heaps` |

这里需要强调一个边界条件：Codeforces 的 `tags` 和 `editorial` 仍然主要是 **problem-level 信号**，不是 solution-level 标注。幸运的是，`open-r1/codeforces` 在约 60% 题目中提供 editorial；`open-r1/codeforces-submissions` 提供语言、运行时间、内存、verdict 和 passed test count；这使你可以把 algorithm labeling 从“全量执行 + 大量人工判断”降级为“静态特征 + editorial + LLM reviewer 的半自动推断”。citeturn5view0turn4view1

## 数据接入与版本固定

### 数据源角色定义

建议把三个主数据源的角色事先固定，避免后续 schema 漂移。

| 数据源 | 角色 | 训练/推理中的地位 |
|---|---|---|
| `open-r1/codeforces` | 规范问题表 | **唯一 canonical problem table** |
| `open-r1/codeforces-submissions` | accepted / incorrect 提交池 | accepted 主证据，incorrect 辅助失败模式 |
| `open-r1/codeforces-cots` | 辅助 reasoning 与 edge-case 信号 | 仅弱监督，不作为 correctness 来源 |

这样拆分与官方卡片信息是对齐的：`open-r1/codeforces` 明确提供问题陈述、editorial、rating、tags、official tests、generated checker 和 generated tests；`open-r1/codeforces-submissions` 明确提供按 `problem_id` 关联的问题提交；`open-r1/codeforces-cots` 提供若干 subsets，包括 `solutions`、`solutions_w_editorials`、`test_input_generator`、`checker_interactor` 等。citeturn5view0turn4view1turn3view7

### 版本固定与 split 策略

`open-r1/codeforces` 提供了一个专门的 `test` split，来自 late 2024 和 early 2025，官方明确建议不要把它用于训练。工程上应当把它从 day one 隔离出去。与此同时，Hugging Face `datasets` 官方文档支持通过 `revision` 参数绑定 branch、tag 或 commit hash，因此建议把三个数据集都固定到具体 revision，并把 revision 记录进产物 metadata。citeturn2view0turn6search0

推荐的 revision 固定策略是：

1. 首次拉取时记录每个 dataset repo 的 commit hash。
2. 代码里显式写 `revision=<commit_hash>`。
3. 所有 JSONL 产物都写入 `dataset_revision` 字段。
4. 环境中锁定 `datasets`、`huggingface_hub`、`pyarrow` 等版本。

### 必要依赖

下面是一份足够小而可执行的依赖清单：

```bash
pip install -U datasets huggingface_hub[cli,hf_xet] pyarrow pandas orjson
pip install -U sentence-transformers scikit-learn hdbscan tree-sitter
pip install -U openai voyageai
pip install -U vllm  # 或者 sglang / transformers + accelerate
```

如果你确实要下载全部 generated tests，官方建议使用 `huggingface_hub[cli,hf_xet]`；这些 generated tests 大约 110GB，并且按 contest 分成多个 parquet 文件。citeturn5view0

### 推荐的字段映射

建议建立一个统一的内部 schema，而不是直接在三个原始表上来回 join。最重要的字段如下。

| 内部字段 | 来源字段 | 说明 |
|---|---|---|
| `problem_id` | `codeforces.id` / `submissions.problem_id` | 主键 |
| `aliases` | `codeforces.aliases` | 去重与别名归并 |
| `statement` | `title + description + input_format + output_format + note` | 题面文本 |
| `editorial` | `codeforces.editorial` | 原作者题解说明 |
| `rating` | `codeforces.rating` | 难度信号 |
| `tags` | `codeforces.tags` | 初始 family/subtype 信号 |
| `official_tests` | `codeforces.official_tests` | 非截断官方测试 |
| `generated_checker` | `codeforces.generated_checker` | 多解判题器 |
| `generated_tests_count` | `codeforces.generated_tests` | 是否值得二次执行 |
| `executable` | `codeforces.executable` | 至少 3 份真人正确解可跑通官方测试 |
| `accepted_source` | `submissions.source` | accepted code |
| `language` | `submissions.programmingLanguage` | 语言 |
| `verdict` | `submissions.verdict` | OK / WA / TLE 等 |
| `passed_test_count` | `submissions.passedTestCount` | 运行表现 |
| `time_ms` | `submissions.timeConsumedMillis` | 速度排序 |
| `memory_bytes` | `submissions.memoryConsumedBytes` | 空间排序 |
| `cot_generation` | `cots.generation` | 弱辅助 reasoning |
| `cot_prompt` | `cots.prompt` | prompt 语境 |
| `cot_messages` | `cots.messages` | SFT 格式消息 |

这些字段都来自官方数据卡或 viewer：`open-r1/codeforces` 明确列出了 `editorial`、`rating`、`tags`、`generated_checker`、`generated_tests`、`executable` 等字段；`open-r1/codeforces-submissions` 列出了 `source`、`programmingLanguage`、`verdict`、`passedTestCount`、`timeConsumedMillis` 和 `memoryConsumedBytes`；`open-r1/codeforces-cots` viewer 则显示了 `prompt`、`generation`、`messages` 等列。citeturn5view0turn4view1turn4view2

### 示例下载与加载代码

下面的代码片段把 revision 固定、split 隔离和 subset 选择一次性做完：

```python
from datasets import load_dataset

REV_CF = "YOUR_COMMIT_HASH_FOR_open-r1_codeforces"
REV_SUB = "YOUR_COMMIT_HASH_FOR_open-r1_codeforces-submissions"
REV_COT = "YOUR_COMMIT_HASH_FOR_open-r1_codeforces-cots"

# 规范问题表：只取 verifiable/train
cf_train = load_dataset(
    "open-r1/codeforces",
    name="verifiable",
    split="train",
    revision=REV_CF,
)

# 留出官方 test split，不参与预处理训练
cf_test = load_dataset(
    "open-r1/codeforces",
    name="verifiable",
    split="test",
    revision=REV_CF,
)

# accepted 与 incorrect 提交池
accepted = load_dataset(
    "open-r1/codeforces-submissions",
    name="selected_accepted",
    split="train",
    revision=REV_SUB,
)

incorrect = load_dataset(
    "open-r1/codeforces-submissions",
    name="selected_incorrect",
    split="train",
    revision=REV_SUB,
)

# CoT 辅助信号：优先用 editorial-conditioned 子集
cots_wed = load_dataset(
    "open-r1/codeforces-cots",
    "solutions_w_editorials",
    split="train",
    revision=REV_COT,
)
```

如果只想下载最终入簇题对应 contest 的 generated tests，建议先跑一轮筛选拿到候选 contest_id，再按 `generated_tests/test_cases_XXXX.parquet` 的文件命名规则做**定向下载**；如果直接全量下载，官方给出的 CLI 方式如下。generated tests 约 110GB。citeturn5view0

```bash
huggingface-cli download open-r1/codeforces \
  --repo-type=dataset \
  --include='generated_tests/*.parquet' \
  --max-workers=8 \
  --local-dir ./open_r1_codeforces_tests
```

## 筛选与 solution signature 管线

### problem-level 过滤规则

这一层的目标是**把不能稳定参与 solution-level 标注的题先排除**。推荐规则如下：

| 规则 | 处理 | 理由 |
|---|---|---|
| 非 `verifiable` | 直接剔除 | 先只做可验证问题 |
| `interaction_format` 非空 | 默认剔除 | open-r1 明确说当前执行不支持 interactive |
| `executable == False` | 默认剔除 | 缺少足够强的已验证人为解 |
| `official_tests_complete == False` 且 `generated_tests == 0` | 剔除 | 既没有完整官方测试，也没有额外生成测试 |
| `editorial` 为空 | 可保留，但降优先级 | 失去强 problem-level 解法说明 |
| `tags` 为空 | 降优先级 | family/subtype 初分桶更不稳定 |
| `rating` 太低或太高 | 默认保留 1200–2400，其他降优先级 | 第一版优先做稳定中等难度簇 |
| `aliases` 命中重复题 | 只保留 canonical problem_id | 避免重复泄漏 |

这些规则都直接利用了数据集字段定义：`interaction_format` 对交互题做专门描述，且官方明确执行暂不支持；`verifiable` 子集要求 `executable` 且拥有完整官方测试或额外生成测试；`aliases` 用于处理 Div1/Div2 等重复题；`editorial` 与 `tags` 是 problem metadata 的核心字段。citeturn5view0turn2view1

建议的第一版 problem-level 保留规模大致如下：

| 阶段 | 目标保留量 |
|---|---:|
| `verifiable` 初始问题表 | 8760 |
| 去掉 interactive / 非 executable / 测试不足 | 6500–7800 |
| 过滤 rating 与重复 alias | 5000–6500 |
| 通过 accepted + editorial 一致性后 | 2500–4000 |

这里最后一层会因你的 reviewer 严格程度而变化；它不必太大，因为后续目标只是 72 个高纯度簇，而不是全量覆盖。

### accepted solution 选择策略

`selected_accepted` 已经是一个被官方执行并通过 public tests 的子集，但它仍不等于“完整 full-test 正确”。官方自己在博客中强调，Codeforces 公共显示的 tests 会被截断到约 400 字符，很多模型解虽然通过 public tests，提交到官网完整测试后仍会失败；他们正是因为这个问题才额外生成 tests 和 checker。基于这一点，实践上应采用**两阶段验证**：前期只用 `selected_accepted` 减工程量，后期只对最终入簇样本做 generated tests 二次确认。citeturn1view3turn5view0

每题默认最多保留 **3 个 accepted solution**，推荐排序函数如下：

\[
\text{accept\_repr\_score}
= 0.30 \cdot \text{language\_priority}
+ 0.20 \cdot \text{runtime\_rank}
+ 0.15 \cdot \text{memory\_rank}
+ 0.20 \cdot \text{structural\_clarity}
+ 0.15 \cdot \text{novelty}
\]

一个实际可用的语言优先级是：

1. 若你的下游小模型主要生成 Python，则优先保留 **1 个 Python accepted**。
2. 其余位置优先保留 **C++ accepted**，因为 Codeforces 主流正确解以 C++ 为主，且 open-r1/cots 也默认以 C++ 为主、Python 为 `_py` 特化子集。citeturn4view1turn3view7

推荐的代表解组合：

| 情况 | 保留方案 |
|---|---|
| 有 Python accepted | 1 Python + 2 C++ |
| 无 Python accepted | 3 C++ |
| Editorial 很清晰、accepted 很多 | 1 最优复杂度 + 1 最可读 + 1 结构差异较大 |
| Editorial 为空 | 1 最快 + 1 最可读 + 1 与前两者结构最不同 |

### editorial 一致性检查

这一层要解决的是：**problem-level 标签与具体 accepted 解法是否一致**。建议分三步执行：

首先，用 editorial 生成 `editorial_algorithm_sketch`。输入只包含题面、editorial、rating、tags，不给 code。输出 JSON，字段至少包括：

```json
{
  "parent_family": "Range Queries",
  "candidate_subtypes": [
    "fenwick_point_update_prefix_query",
    "offline_sorting_queries"
  ],
  "core_invariant": "maintain prefix aggregates under point updates",
  "expected_time_complexity": "O((n+q)log n)",
  "confidence": 0.83
}
```

第二步，用 accepted solution 生成 `solution_signature`。这一步输入题面、constraints、accepted code、语言，不输入 editorial，避免 reviewer 过度“抄答案”。

第三步，对 `editorial_algorithm_sketch` 与 `solution_signature` 做一致性打分。建议采用两级规则：

- **严格一致**：family 相同且 subtype 相同，记 1.0
- **宽松一致**：family 相同但 subtype 不同，记 0.5
- **冲突**：family 不同，记 0.0

工程上建议只保留一致性分数 `≥ 0.7` 的样本进入聚类池；低于该阈值的题，一律先放入“多解法/高歧义池”，不进入第一版 72 簇。

### solution signature 生成方法

`solution_signature` 建议由三类证据联合生成：**静态特征、LLM reviewer、约束匹配**。这一步是整个预处理工程的核心。

建议的 schema 如下：

```json
{
  "solution_id": "cf_1234A_sub_987654",
  "problem_id": "1234/A",
  "language": "Python 3",
  "parent_family": "Amortized Analysis",
  "subtype": "sliding_window_validity",
  "auxiliary_skills": ["hash_counting"],
  "core_state_or_invariant": "window [l, r] remains valid after left shrink",
  "data_structures": ["dict", "two pointers"],
  "time_complexity": "O(n)",
  "space_complexity": "O(k)",
  "code_evidence": [
    "two monotonic pointers",
    "while invalid: shrink left",
    "incremental frequency update"
  ],
  "constraint_fit": 0.92,
  "static_feature_score": 0.88,
  "llm_reviewer_score": 0.84,
  "editorial_agreement": 1.0,
  "confidence": 0.88
}
```

#### 静态特征

静态特征建议基于 AST / 语法树或轻量规则抽取。推荐优先抽这些特征：

| 特征类型 | 例子 |
|---|---|
| 控制流 | 双层循环、二分模板、DFS/BFS、递归深度 |
| 数据结构 | `heapq` / `priority_queue`、Fenwick、segment tree、deque、set/map |
| 数组模式 | `dp[i][j]`、滚动数组、prefix sum、difference array |
| 排序模式 | 自定义 comparator、排序后扫描 |
| 图处理 | 邻接表、拓扑序、并查集、最短路 |
| 位运算 | `mask`, `bit_count`, `x & -x`, `xor` |
| 复杂度线索 | `sort+scan`, `n*k`, `n log n`, `2^n` |

静态特征的目标不是独立完成分类，而是给 LLM reviewer 提供一个“低成本、可解释”的先验。

#### LLM reviewer

LLM reviewer 只需要一个强模型即可，建议输出**严格 JSON**，并强制它回答五类问题：

1. 这份代码的主 `parent_family` 是什么。
2. 这份代码最具体的 `subtype` 是什么。
3. 哪三条 `code_evidence` 最支持该判断。
4. 给定题目约束，这个复杂度是否合理。
5. 这份代码最常见的“相邻误判 subtype”是什么。

推荐 prompt 框架：

```text
你是算法解法审稿器。请只阅读题面、约束和这份 accepted code。
不要复述题解。请判断这份代码“实际使用的主算法机制”。

输出 JSON，字段固定为：
parent_family, subtype, auxiliary_skills, core_state_or_invariant,
time_complexity, space_complexity, code_evidence,
closest_confusable_subtypes, confidence

额外要求：
- subtype 必须尽量窄，不要输出 broad family 词
- 若存在多技能组合，给出主技能 + 辅助技能
- 若无法确定，confidence 降低并说明歧义来源
```

#### confidence 计算公式

建议使用下面的可执行公式：

\[
\text{confidence}
= 0.35 \cdot \text{static\_feature\_score}
+ 0.35 \cdot \text{llm\_reviewer\_score}
+ 0.20 \cdot \text{editorial\_agreement}
+ 0.10 \cdot \text{constraint\_fit}
\]

其中：

- `static_feature_score`：静态规则匹配到 subtype 模板的强度；
- `llm_reviewer_score`：强模型自报置信度，经温度 0 生成；
- `editorial_agreement`：与 editorial sketch 的一致性；
- `constraint_fit`：复杂度是否满足题面限制与 rating 直觉。

第一版建议只保留 `confidence ≥ 0.80` 的 solution signature 进聚类池；`0.70–0.80` 放入待人工抽查区；低于 `0.70` 直接剔除。

## embedding 构建方案

### 三部分向量的定义

聚类目标是“解法机制”，不是“题面主题”，所以 embedding 不能只看 problem statement。推荐的三段式向量如下：

| 向量 | 内容 | 作用 |
|---|---|---|
| `problem_embedding` | 题面、输入输出、note、示例、rating、时间/空间限制 | 捕捉表面语义与约束模式 |
| `solution_embedding` | solution signature、core invariant、complexity、code evidence | 捕捉真正的解法机制 |
| `tag_embedding` | tags、mapped family、editorial sketch 摘要 | 捕捉结构化先验 |

推荐默认融合权重：

\[
\text{final\_embedding}
= 0.35 \cdot E_p
+ 0.45 \cdot E_s
+ 0.20 \cdot E_t
\]

这套权重的核心思想是：**solution signal 比 problem signal 更重要**。因为你最终要诱导的是 skill，而不是题面聚类。

### 模型建议

开源与商用建议分别如下。

| 方案 | 推荐模型 | 默认维度 | 用途 |
|---|---|---:|---|
| 开源质量优先 | `sentence-transformers/all-mpnet-base-v2` | 768 | 主 embedding |
| 开源速度优先 | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 快速迭代、消融 |
| 商用通用优先 | `text-embedding-3-large` | 3072，可缩短 | 高质量问题/签名向量 |
| 商用低成本优先 | `text-embedding-3-small` | 1536 | 规模化批量向量化 |
| 商用代码优先 | `voyage-code-3` | 1024 | 代码/solution signature |
| Anthropic 路线 | Anthropic 官方文档推荐 Voyage | 1024 | 如果你在 Claude 生态内实现 |

Sentence Transformers 官方文档指出，`all-mpnet-base-v2` 是 all-* 系列里质量最好的通用模型，而 `all-MiniLM-L6-v2` 约快 5 倍且质量仍然不错；SentenceTransformer 的 `encode()` 方法支持 `normalize_embeddings=True`。OpenAI 官方文档说明 `text-embedding-3-small` 默认 1536 维、`text-embedding-3-large` 默认 3072 维，并支持 `dimensions` 参数做缩维；Anthropic 的 embeddings 文档则直接说明 Anthropic 不提供自有 embedding model，并推荐 Voyage。Voyage 文档还说明 `voyage-code-3` 面向 code retrieval，且返回的 embeddings 默认是归一化长度 1。citeturn7search3turn12view1turn9search6turn14view0turn13view0

### 维度、归一化与融合建议

第一版推荐两个可落地配置：

| 配置 | 分量维度 | 融合后维度 | 适用场景 |
|---|---:|---:|---|
| 低成本 | `384/384/384` | 384 | 快速构簇、频繁重跑 |
| 高质量 | `1024/1024/1024` 或 `768/768/768` | 768 或 1024 | 最终 72 簇生产 |

推荐步骤是：

1. 分别编码三段文本；
2. 各自做 L2 归一化；
3. 按权重做加权求和；
4. 再次 L2 归一化；
5. 可选地用 PCA/SVD 压到 512 或 768 维以加速聚类。

如果使用 OpenAI 的人工缩维，官方文档建议在后处理时重新做 L2 归一化。citeturn14view0turn12view1

### 示例向量化代码

下面是一段开源可直接跑的版本：

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

def normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)

def build_problem_text(row):
    return "\n".join([
        f"Title: {row['title']}",
        f"Description: {row['description']}",
        f"Input: {row['input_format']}",
        f"Output: {row['output_format']}",
        f"Note: {row.get('note', '')}",
        f"Rating: {row.get('rating', '')}",
        f"TimeLimit: {row['time_limit']}",
        f"MemoryLimit: {row['memory_limit']}",
    ])

def build_solution_text(sig):
    return "\n".join([
        f"ParentFamily: {sig['parent_family']}",
        f"Subtype: {sig['subtype']}",
        f"Invariant: {sig['core_state_or_invariant']}",
        f"Time: {sig['time_complexity']}",
        f"Space: {sig['space_complexity']}",
        "Evidence: " + "; ".join(sig["code_evidence"]),
    ])

def build_tag_text(row, sig):
    tags = ", ".join(row.get("tags", []))
    return "\n".join([
        f"Tags: {tags}",
        f"MappedFamily: {sig['parent_family']}",
        f"EditorialSketch: {row.get('editorial_sketch', '')}",
    ])

def make_embedding(problem_row, signature):
    p = model.encode(build_problem_text(problem_row), normalize_embeddings=True)
    s = model.encode(build_solution_text(signature), normalize_embeddings=True)
    t = model.encode(build_tag_text(problem_row, signature), normalize_embeddings=True)
    emb = 0.35 * p + 0.45 * s + 0.20 * t
    emb = normalize(np.array(emb))
    return emb
```

如果你用 OpenAI，可以把三段文本分别送入 `text-embedding-3-small` 或 `text-embedding-3-large`；官方文档也说明这些模型适用于 clustering、search 和 code search。若走 Anthropic 路线，则应直接调用 Voyage，比如 `voyage-code-3` 用于 `solution_embedding`，`voyage-4` 用于 `problem_embedding`。citeturn9search6turn13view0

## 聚类与簇构造

### family 分桶与 subtype 初筛

第一版**不要全局无监督聚类**。建议先按 parent family 分桶，再在每个桶内做 subtype 级聚类。原因很简单：KMeans 在假设簇大致凸、方差近似时更稳定，但会要求事先给出簇数；HDBSCAN 更适合处理噪声和不规则簇，但如果你把全局 heterogeneous 数据直接丢进去，往往会把大量样本判成噪声。scikit-learn 文档对 KMeans 的描述就是“最小化 inertia，需要指定簇数，且更适合大样本规模”；HDBSCAN 文档则强调它是分层密度聚类，`min_cluster_size` 是关键参数，小簇会被视为噪声。citeturn15view0turn10search1turn10search8turn10search20

建议流程是：

1. 依据 tags + editorial sketch + signature family，把样本分到 8 个 broad family；
2. 在 family 内用 signature subtype 做初步过滤；
3. 对每个 subtype 候选池单独做聚类；
4. 对大簇二次拆分，对小簇丢弃或等待补样。

### KMeans 与 HDBSCAN 对比

| 方法 | 优点 | 缺点 | 推荐用法 |
|---|---|---|---|
| KMeans | 速度快、可扩展、容易解释；在 family 内样本量较大时稳定 | 必须先指定 `k`；对非凸形簇、异常点不友好 | **首轮主方法** |
| HDBSCAN | 不必预先给簇数；能自动识别噪声；对不规则簇更友好 | 参数敏感；样本稀疏时容易过多噪声 | **清噪、补簇、救残簇** |
| KMeans → HDBSCAN | 兼顾可控粒度与噪声处理 | 工程略复杂 | **本方案推荐** |

推荐策略如下：

- **第一遍**：每个 family 内先做 KMeans；
- **第二遍**：对 KMeans 中 silhouette 偏低、内部差异大的簇，再单独跑 HDBSCAN；
- **第三遍**：对 HDBSCAN 全噪声但人工看起来明显同类的小集合，回退到小 `k` 的 KMeans。

Silhouette coefficient 的定义来自样本内平均距离 `a` 与最近外部簇距离 `b`，取值范围在 [-1, 1]；值越高，簇越清晰。它在没有 ground truth 时适合作为内在评估，但不应作为唯一标准。citeturn10search2turn10search6

### 超参与簇大小规则

推荐的默认超参如下。

| 步骤 | 默认值 | 说明 |
|---|---:|---|
| KMeans 候选 `k` | `⌈√n / 2⌉` 到 `⌈2√n⌉` | family 内按样本规模搜索 |
| KMeans 选择标准 | silhouette 最大 + 簇大小满足约束 | 指标与业务规则联合 |
| HDBSCAN `min_cluster_size` | 8–15 | 第一版建议从 10 起 |
| HDBSCAN `min_samples` | 5–10 | 可小于 `min_cluster_size` 以减少噪声 |
| 最小簇大小 | 12 | 因为最终需要 13 条簇样本但允许少量替换 |
| 最大簇大小 | 80 | 超过就二次拆分 |
| 二次拆分触发 | 大簇内部 subtype 混杂或 purity < 0.8 | 强制再聚类 |

二次拆分规则建议简单而刚性：

- `cluster_size > 80`：先按 solution subtype 再拆一次；
- `12 ≤ cluster_size ≤ 80` 但 `positive_purity < 0.80`：用 HDBSCAN 清噪；
- `cluster_size < 12`：暂不生成簇，进入“待补样池”。

### 正例、hard negative 与失败样例的自动化挑选规则

这一层的目标不是“从簇里随便挑题”，而是构造**边界清晰、互相制约的簇输入**。

#### 正例

从同一高纯度小簇中选 5 个正例，使用下面的排序：

\[
\text{positive\_score}
= 0.30 \cdot \text{cluster\_centrality}
+ 0.25 \cdot \text{signature\_confidence}
+ 0.20 \cdot \text{editorial\_agreement}
+ 0.15 \cdot \text{surface\_diversity}
+ 0.10 \cdot \text{difficulty\_spread}
\]

选取时，强制满足：

- 至少 1 个簇 medoid；
- 至少 2 个题面表面不同、机制相同；
- 至少 1 个边界条件明显题；
- difficulty 不全相同。

字段模板建议如下：

```json
{
  "problem_id": "1234/A",
  "role": "positive",
  "why_positive": "该题的 accepted 解都依赖前缀和 + 二分答案的可行性检查；题面表面不同，但核心判断函数与复杂度结构一致。",
  "core_skill_evidence": [
    "binary search outer loop",
    "feasibility check monotonicity",
    "O(n log V)"
  ]
}
```

#### hard negative

hard negative 不从簇内抽，而是从**同 family 相邻 subtype**和**跨 family 表面相似题**中挖。建议 5 个 hard negative 的配方固定为：

- 2 个 same-family different-subtype；
- 2 个 cross-family surface-similar；
- 1 个 trap negative。

字段模板如下：

```json
{
  "problem_id": "1456/C",
  "role": "hard_negative",
  "negative_type": "same_surface_different_algorithm",
  "correct_skill": "prefix_sum_hash_counting",
  "why_negative": "题面也包含 subarray 和 constraint，但合法性不单调，标准 sliding window 无法维护全局正确性。",
  "confusable_signals": [
    "subarray",
    "linear scan",
    "window-like description"
  ]
}
```

#### 失败样例

失败样例必须优先来自**真实运行失败**，其次才是 `selected_incorrect`。因为 `selected_incorrect` 是“历史错误提交”，而你真正关心的是“小模型会犯什么错”。

建议模板如下：

```json
{
  "problem_id": "1705/B",
  "role": "small_model_failure",
  "model": "Qwen2.5-Coder-7B-Instruct",
  "failure_type": "wrong_algorithm",
  "model_attempt_summary": "模型选择了贪心扫描，但题目需要前缀状态 DP 才能保住后效性。",
  "observed_error": "Wrong Answer on generated tests",
  "root_cause": "状态没有显式编码剩余资源维度，导致局部最优不可扩展。",
  "correct_skill": "dp_prefix_resource"
}
```

## 小模型失败样例计划

### 数据源分工

小模型失败样例建议按“两层来源”构造：

| 层级 | 来源 | 作用 |
|---|---|---|
| 第一层 | `selected_incorrect` | 先验失败模式库 |
| 第二层 | 小模型真实运行 | 目标模型特异性失败样本 |

`selected_incorrect` 的定义是：不是 Accepted，但通过了至少一个 public test case；官方每题最多保留 10 个这类提交，并优先选择通过测试最多的提交。这非常适合做“错误但看起来不离谱”的失败先验。citeturn4view1

### 小模型版本与 prompt 设计

建议默认模型为：

- `Qwen2.5-Coder-7B-Instruct`，如果你后续就是优化这一模型；
- 若想做“更接近 open-r1 生态”的对照，也可以并行跑一个 `OlympicCoder-7B` 风格模型作参考，但候选簇里的“失败样例”应仍以你的最终目标小模型为准。open-r1 官方博文说明他们使用此类数据对 Qwen2.5 Coder Instruct 7B/32B 做过微调。citeturn1view3

推荐 prompt 模板：

```text
You are solving a competitive programming problem.

Requirements:
- Output only runnable Python 3 code.
- Read from standard input and write to standard output.
- The solution must satisfy the time and memory limits.
- Do not include explanations.

Problem:
{FULL_PROBLEM_STATEMENT}
```

建议不要在失败收集阶段加入 skill 提示。否则你收集到的是“带提示条件下的失败”，而不是 baseline failure。

### 采样参数、并行与执行判定

推荐采样配置如下：

| 参数 | 默认值 |
|---|---:|
| `temperature` | 0.2 |
| `top_p` | 0.95 |
| `max_new_tokens` | 4096–8192 |
| `n` | 2 |
| stop | 无特殊 stop，靠 code block/EOF 截断 |

并行化建议：

- **推理并行**：vLLM tensor parallel 1–2 卡即可；
- **执行并行**：CPU 多进程 + open-r1 compile/run 脚本或 Piston 容器；
- **任务分桶**：按 contest_id 或 family 切块，避免 generated tests 下载与执行碎片化。

open-r1 官方数据卡明确推荐使用他们的 `compile` 和 `run` 脚本，并给出了通过 Piston 调用的 payload 示例，包含 `input.txt`、`correct_output.txt`、可选 `checker.py` 与 `grader_config`。这意味着你可以直接复用他们的执行协议，而不是自己从头造 judge。citeturn5view0

### 失败样例抽取规则

建议只保留以下三类失败作为最终 failure examples：

| failure_type | 保留 | 原因 |
|---|---|---|
| `wrong_algorithm` | 是 | 对 skill induction 最有价值 |
| `wrong_complexity` | 是 | 常见于 public tests 过、generated tests 崩 |
| `boundary_condition` | 是 | 直接暴露 skill 的边界 |
| `syntax_error` | 否 | 对算法技能帮助小 |
| `format_error` | 一般否 | 除非题目就是 checker/多解输出相关 |
| `random_failure` | 否 | 难以总结可复用技能 |

推荐的失败样例来源配比是：

- 每簇 3 个 failure 中，**至少 2 个来自真实小模型运行失败**；
- 允许最多 1 个来自 `selected_incorrect` 作为“历史相似错误”补位。

## 质量控制、资源估算与最终产物

### 自动化质量检查

建议定义两个核心质量分数：`solution_signature_agreement` 和 `positive_purity`。

第一，`solution_signature_agreement`：

\[
\text{solution\_signature\_agreement}
=
0.4 \cdot \text{static-vs-llm}
+ 0.4 \cdot \text{llm-vs-editorial}
+ 0.2 \cdot \text{static-vs-editorial}
\]

其中每项取值规则为：

- 同 subtype：1.0
- 同 family 不同 subtype：0.5
- 不同 family：0.0

第二，`positive_purity`：

\[
\text{positive\_purity}
=
0.5 \cdot \text{avg\_intra\_positive\_cosine}
+ 0.3 \cdot \text{subtype\_consistency}
+ 0.2 \cdot \text{editorial\_consistency}
\]

这里 `avg_intra_positive_cosine` 用融合 embedding 上的余弦相似度；`subtype_consistency` 看 5 个正例是否全部同 subtype；`editorial_consistency` 看 editorial sketch 是否都支持同一机制。之所以单独保留余弦项，是因为 silhouette 高并不自动意味着“适合做 skill induction”；对你的任务来说，簇内部的 solution mechanism 一致性更关键。citeturn10search2turn10search9

### 质检门槛与拒绝规则

建议执行以下硬门槛：

| 指标 | 阈值 | 动作 |
|---|---:|---|
| `solution_signature_agreement` | `< 0.80` | 拒绝入簇 |
| `positive_purity` | `< 0.85` | 先清噪，再不行则拆分 |
| 正例数量 | `< 5` | 补样或暂存 |
| hard negative 数量 | `< 5` | 重新挖掘 |
| 真实 failure 数量 | `< 2` | 补跑小模型 |
| 簇大小 | `> 80` | 二次拆分 |
| 簇大小 | `< 12` | 暂不生成 |

人工抽查建议按三层抽样：

- 全量簇中抽 **15%** 做完整人工审核；
- 每个 family 至少抽 **2 个簇**；
- 所有 `confidence` 落在 0.75–0.85 的 borderline 样本，额外全审。

### 工程资源与时间估算

下面给出两种可执行方案。

| 方案 | 目标 | 计算资源 | 存储 | 预计时长 | 适用情况 |
|---|---|---|---:|---:|---|
| 低成本方案 | 先做 72 簇 MVP | 1×24GB GPU + 32–48 CPU 核 | 200–300GB | 7–10 天 | 先验证方法 |
| 高质量方案 | 做高纯度生产版 | 2×48GB GPU 或 4×24GB GPU + 64–96 CPU 核 | 400–700GB | 2–3 周 | 准备长期迭代 |

低成本方案的资源分配建议：

- GPU：1 卡跑 LLM reviewer 和小模型失败采样；
- CPU：32 核用于执行验证与 parquet 处理；
- 存储：问题表 + submissions 子集 + 局部 generated tests，约 200–300GB；
- 人员：1 名工程师可完成，外加 0.2–0.5 名研究实习生做抽查。

高质量方案的资源分配建议：

- GPU：多卡并行 reviewer、失败收集和 rerun；
- CPU：大规模 generated tests 重跑；
- 存储：若全量下载 generated tests，仅官方提供的 generated tests 就约 110GB，还不含中间缓存与产物。citeturn5view0

如果你只验证最终入簇样本，执行开销会远低于全量重跑。按 72 簇 × 13 条样本 = 936 条条目估算，即使每条条目附带 1–3 次 rerun，总 execution 规模仍然是“千级样本”，而不是“百万级提交”。

### 计划阶段、里程碑与验收标准

```mermaid
timeline
    title open-r1 Codeforces 预处理执行时间线
    Week 1 : 固定 revision 与环境
           : 下载 codeforces / submissions / cots 元数据
           : 建立 canonical schema 与 join 脚本
    Week 2 : 完成 problem-level 过滤
           : accepted solution 抽样
           : editorial sketch 与静态特征抽取
    Week 3 : 生成 solution_signature
           : 计算 embedding
           : 在 family 内完成首轮聚类
    Week 4 : 自动挑选 5 正例与 5 hard negatives
           : 运行小模型收集失败样例
           : 完成 cluster quality gate
    Week 5 : 产出 72 个候选簇 JSONL
           : 完成人工抽查与复跑
           : 冻结 v1 版本
```

| 阶段 | 交付物 | 验收标准 |
|---|---|---|
| 数据接入 | revision 固定脚本、环境锁文件、字段映射表 | 三个数据集可复现加载；`test` split 隔离 |
| 问题清洗 | `problems_clean.parquet` | interactive 和低可验证问题被剔除 |
| 解法抽样 | `accepted_repr.parquet` | 每题最多 3 个代表 accepted |
| signature 生成 | `solution_signatures.parquet` | `confidence ≥ 0.8` 样本占比达到目标 |
| 向量化/聚类 | `cluster_candidates.parquet` | family 内完成首轮聚类，簇大小合规 |
| 样本挑选 | `cluster_samples.jsonl` | 每簇满足 5/5/3 结构 |
| 质检冻结 | `candidate_clusters_v1.jsonl` | ≥ 60 簇通过质检并具备复现元数据 |

### 输出格式与最终产物

最终产物应至少包含三类文件：

1. **问题级表**：`problems_clean.parquet`
2. **解法级表**：`solution_signatures.parquet`
3. **簇级 JSONL**：`candidate_clusters_v1.jsonl`

推荐的 JSONL schema 如下：

```json
{
  "cluster_id": "amortized_sliding_window_validity_003",
  "version": "v1.0.0",
  "created_at": "2026-06-26",
  "dataset_revisions": {
    "open-r1/codeforces": "COMMIT_HASH_A",
    "open-r1/codeforces-submissions": "COMMIT_HASH_B",
    "open-r1/codeforces-cots": "COMMIT_HASH_C"
  },
  "parent_family": "Amortized Analysis",
  "target_subtype": "sliding_window_validity",
  "source_policy": {
    "problem_table": "open-r1/codeforces:verifiable/train",
    "accepted_pool": "open-r1/codeforces-submissions:selected_accepted/train",
    "incorrect_pool": "open-r1/codeforces-submissions:selected_incorrect/train",
    "cot_pool": "open-r1/codeforces-cots:solutions_w_editorials"
  },
  "positive_examples": [],
  "hard_negatives": [],
  "small_model_failures": [],
  "cluster_quality": {
    "solution_signature_agreement": 0.89,
    "positive_purity": 0.87,
    "avg_intra_positive_cosine": 0.83,
    "manual_audit": "passed"
  },
  "reproducibility": {
    "embedding_model": "text-embedding-3-small@1024",
    "clustering": "kmeans_then_hdbscan",
    "random_seed": 42
  }
}
```

每个簇条目还应带上：

- `why_positive`
- `why_negative`
- `root_cause`
- `editorial_excerpt_summary`
- `code_evidence`
- `validation_status`
- `generated_tests_checked`

这样后续大模型读簇时，既能看见“是什么”，也能看见“为什么”。

### 优先参考与优先抓取源

下表按实际工程价值排序给出建议的优先源。用户要求“中文优先”，因此我把中文镜像列为辅助入口；但**权威定义仍应以 Hugging Face 官方数据卡与文档为准**。

| 优先级 | 推荐源 | 用途 |
|---|---|---|
| A | `open-r1/codeforces` 数据集卡与字段说明 citeturn5view0turn2view1 | 规范问题表、字段定义、generated tests、checker、split 规则 |
| A | `open-r1/codeforces-submissions` 数据集卡 citeturn4view1 | accepted/incorrect 提交池定义与字段 |
| A | `open-r1/codeforces-cots` 数据集卡与 viewer citeturn3view7turn4view2 | CoT 子集、Python/C++、正确性边界 |
| A | Open R1 Update #3 博文 citeturn1view3 | 为什么 public tests 不够、为什么要 generated tests |
| A | Hugging Face Datasets `load_dataset` revision 文档 citeturn6search0 | 版本固定与可复现 |
| B | scikit-learn 聚类与 silhouette 文档 citeturn15view0turn10search2 | KMeans 选择与聚类评价 |
| B | HDBSCAN 官方文档 citeturn10search1turn10search8turn10search20 | HDBSCAN 参数与噪声处理 |
| B | Sentence Transformers 文档 citeturn7search3turn12view1 | 开源 embedding 方案 |
| B | OpenAI embeddings 文档 citeturn9search6turn14view0 | 商用 embedding 方案 |
| B | Anthropic embeddings 文档与 Voyage 文档 citeturn13view0 | Anthropic 路线下的 embedding 实施 |
| C | ModelScope 中文镜像页 citeturn0search3turn0search21 | 中文阅读入口，便于团队沟通 |

### 建议的最终决策

如果你现在就要开工，我建议直接按下面的最小可行路线执行：

1. 只用 `open-r1/codeforces:verifiable/train` 建 canonical problem table。
2. 只接 `selected_accepted` 与 `selected_incorrect` 两个 submissions 子集。
3. 每题最多保留 3 个 accepted。
4. 先做 editorial sketch，再做 solution signature。
5. 只让 `confidence ≥ 0.8` 的样本进入 embedding 池。
6. family 内先 KMeans，再 HDBSCAN 清噪。
7. 每簇按 5/5/3 生成，先凑满 72 个，再统一过质检。
8. generated tests 与 checker 只对**最终入簇样本**重跑确认，不做全量执行。

这是目前在工程量、数据质量和可复现性之间最均衡的方案。它充分利用了 open-r1 系列数据集最有价值的部分——可执行问题表、accepted/incorrect 提交池、editorial 和 generated tests——同时避免把 `codeforces-cots` 的未过滤 correctness 轨迹误当成 ground truth。citeturn5view0turn4view1turn3view7turn1view3