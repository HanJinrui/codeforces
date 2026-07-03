# Codeforces 技能簇数据预处理（生产级，忠实于 deep-research-report.md）

用强模型（deepseek-v4-pro）指导小模型（Qwen2.5-Coder-7B）生成竞赛代码这一整体 idea 的**第一阶段：数据预处理**。本仓库把 open-r1 的 Codeforces 数据加工成**按细粒度算法技能聚类的簇级数据集**，每簇带 5 正例 / 5 hard negative / 3 小模型失败例，供后续强模型做 skill 归纳。

> 本阶段产物 = `data/output/candidate_clusters_v1.jsonl`（M2 冻结后再加 `candidate_clusters_v1.frozen.jsonl`）。skill 生成 / 注入 / 评测属于后续阶段，不在本仓库范围内。

实现严格对齐 `deep-research-report.md`，分两个里程碑：
- **M1 生产级核心链路**：真实 HF 数据 + 真实 deepseek 标注 + all-mpnet 向量 + 两阶段聚类 + 硬质检门槛 + generated tests 复验。
- **M2 真实失败例**：判题沙箱（Piston）+ Qwen2.5-Coder-7B vLLM 真跑，用真实失败替换占位并冻结 v1。

## 离线冒烟（无需联网 / GPU / API key）

```bash
pip install -r requirements.txt
USE_FIXTURES=1 EMB_BACKEND=hashing bash run_mvp.sh
```

用本地合成数据 + 确定性 mock + hashing 向量把 s01–s11 全链路跑通，用于验证代码而非产出真实数据。

## 生产运行（联网 GPU 机器）

1. **确认数据集字段名**（强烈建议先做一次）：

```bash
python -m src.pipeline.verify_schema
```

打印三个数据集的真实字段并核对；若字段名漂移，只需在 `src/pipeline/s01_ingest.py` 的 `_normalize_*` 里给 `_pick` 补别名。

2. **固定 revision 与单价**：在 `config.yaml` 填 `revisions.{codeforces,submissions,cots}` 的 commit hash（保证可复现，写入每个产物的 metadata）。

3. **真实标注**：配置 deepseek API key（s05/s06 自动切真实 API；无 key 才回退 mock）。
   - 单 key：`export DEEPSEEK_API_KEY=sk-xxx`
   - **多 key 并行（推荐，明显加速）**：`export DEEPSEEK_API_KEYS=sk-a,sk-b,sk-c,sk-d`
     请求按 key 轮转，每 key 独立并发/限速，总并发 = `llm.per_key_concurrency × key 数量`（默认 8×4=32）。
     若 deepseek 有每分钟请求上限，设 `llm.requests_per_minute`（按单 key 计）。
   - 安全提示：key 只放环境变量，**不要写进 config.yaml 或提交到仓库**。

4. **跑 M1**：

```bash
bash run_mvp.sh          # config.yaml 默认 use_fixtures:false / backend:st / 门槛生效
```

   **全 8 family（联网机器推荐）**：`run_mvp.sh` 默认复用已缓存的 submissions；
   首次或要覆盖全部 8 个 broad family 时，用封装脚本强制重扫提交并保持联网：

```bash
bash run_8family.sh                          # FORCE_INGEST + 联网 + 8 family
ENFORCE_GATES=1 MAX_PROBLEMS=2000 bash run_8family.sh   # 生产门槛 + 更大规模
```

   注意：**不要设 `HF_HUB_OFFLINE`**（否则离线无法拉取非 DP family 的 submissions、
   s11 也会跳过 official/generated tests 复验）。离线只适合“数据已缓存”的子集（如纯 DP）。
   规模开关：`MAX_PROBLEMS`（按优先级取 top N 题）、`MAX_SUBMISSIONS_SCAN`、`MIN_CLUSTER_SIZE`、`FAMILIES`。

5. **跑 M2**（需要 GPU + vllm + 运行中的 Piston 沙箱，且 `config.yaml: execute.backend=piston`）：

```bash
bash run_m2.sh
```

## 流水线

每个阶段 = 一个脚本 = 一个落盘产物，可断点续跑，LLM 调用按 id 缓存。

| 步骤 | 脚本 | 产物 | 对应文档 |
|---|---|---|---|
| 1 接入 | `s01_ingest.py` | `raw/problems_raw.parquet`、隔离的 `problems_test.parquet`、`_ingest_meta.json` | 数据接入与版本固定 |
| 2 过滤 | `s02_filter_problems.py` | `interim/problems_clean.parquet` | problem-level 过滤规则（含 alias 去重） |
| 3 代表解 | `s03_select_accepted.py` | `accepted_repr.parquet` | accept_repr_score（真实 novelty/clarity） |
| 4 静态特征 | `s04_static_features.py` | `static_feats.parquet` | 跨 family 静态特征表（+tree-sitter） |
| 5 题解草图 | `s05_editorial_sketch.py` | `editorial_sketch.parquet` | editorial 一致性 |
| 6 解法签名 | `s06_solution_signature.py` | `solution_signatures.parquet` | signature + confidence 三档分流 |
| 7 向量化 | `s07_embed.py` | `embeddings.npy`、`emb_problem.npy`、`emb_index.parquet` | embedding 构建（all-mpnet + 可选 PCA） |
| 8 聚类 | `s08_cluster.py` | `cluster_candidates.parquet` | family桶→subtype池→KMeans→HDBSCAN→小k回退 |
| 9 样本挑选 | `s09_select_samples.py` | `cluster_samples.jsonl` | positive_score + 2/2/1 hard negative 配方 |
| 10 质检产物 | `s10_quality_gate.py` | `output/candidate_clusters_v1.jsonl`、`manual_audit_list.jsonl` | 硬门槛 + 人工抽查清单 |
| 11 两阶段复验 | `s11_revalidate.py` | 原地回写 `validation_status` | generated tests 定向复验 |
| M2-a 失败收集 | `m2_qwen_failures.py` | `interim/qwen_failures.parquet` | Qwen 真跑 + 判题沙箱 |
| M2-b 回填冻结 | `m2_backfill.py` | `output/candidate_clusters_v1.frozen.jsonl` | 真实失败替换占位 + 冻结 v1 |

## 关键设计（对齐文档）

- **family = 文档固定 8 类**（`src/utils/family_map.py`：Dynamic Programming / Greedy Algorithms / Sorting / Complete Search / Bit Manipulation / Range Queries / Amortized Analysis / Data Structures），加权投票 + 确定性 tie-break，映射不到的题进 `uncovered` 桶显式排除。
- **分类靠 s06 的 LLM 标签**（静态特征只作低成本先验）；聚类（s08）只做簇内代表抽样和纯度校验。
- **confidence 三档分流**：`>=0.80` 入聚类池 / `0.70–0.80` 待人工抽查 / `<0.70` 剔除。
- **reviewer = deepseek-v4-pro（OpenAI 兼容）**，带并发 + 限流 + 磁盘缓存；无 key 时回退确定性 mock 仅供冒烟。
- **embedding = all-mpnet-base-v2**，三段 L2→0.35/0.45/0.20 加权→再 L2，可选 PCA 压维。
- **硬质检门槛生效**：`positive_purity>=0.85`、`solution_signature_agreement>=0.80`，目标 72 簇 / 最终 >=60。
- **执行隔离**：M1 执行器只跑真人 accepted（subprocess+rlimit，低风险）；M2 跑不可信 Qwen 输出时切 Piston 沙箱。

## 已知局限（v1）

- 8 类映射对图论/数学/字符串题有低估（文档已声明），落在 `uncovered` 的题被显式排除。
- generated tests 的解析复验在联网接入对应 parquet 后才把 `generated_tests_checked` 置 True。

## 成本/时间估算器

真正花钱标注前，先 dry-run 预测 deepseek token 量与 Qwen 时长（不调用任何付费 API）：

```bash
USE_FIXTURES=1 EMB_BACKEND=hashing python -m src.pipeline.estimate_cost
```

在 `config.yaml` 的 `estimate.price_in_per_mtok / price_out_per_mtok` 填上 deepseek 单价即可直接出钱数。产物：`data/output/cost_estimate.json`。
