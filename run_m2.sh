#!/usr/bin/env bash
# M2：真实小模型失败例（需要 GPU + vllm + Piston 沙箱）
# 前置：已跑完 M1（data/output/candidate_clusters_v1.jsonl 存在），
#       config.yaml: execute.backend=piston 且 Piston 服务在 execute.piston_url 运行。
set -euo pipefail
cd "$(dirname "$0")"

for step in m2_qwen_failures m2_backfill; do
  echo "==================== ${step} ===================="
  python -m "src.pipeline.${step}"
done
echo "==================== DONE (M2) ===================="
echo "冻结产物：data/output/candidate_clusters_v1.frozen.jsonl"
