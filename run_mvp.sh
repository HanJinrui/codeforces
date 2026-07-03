#!/usr/bin/env bash
# 端到端跑通数据预处理流水线（MVP）。
# 用法：bash run_mvp.sh
# 说明：
#   - 默认 config.yaml 里 mvp.use_fixtures=true，离线即可跑通。
#   - 设了 DEEPSEEK_API_KEY 则 s05/s06 走真实 deepseek-v4-pro，否则用 mock。
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

STEPS=(
  s01_ingest
  s02_filter_problems
  s03_select_accepted
  s04_static_features
  s05_editorial_sketch
  s06_solution_signature
  s07_embed
  s08_cluster
  s09_select_samples
  s10_quality_gate
  s11_revalidate
)

for step in "${STEPS[@]}"; do
  echo "==================== ${step} ===================="
  python -m "src.pipeline.${step}"
done

echo "==================== DONE ===================="
echo "最终产物：data/output/candidate_clusters_v1.jsonl"
