#!/usr/bin/env bash
# 在【联网机器】上跑全 8 family 的 M1 数据预处理（s01→s11）。
#
# 与 run_mvp.sh 的区别：本脚本强制重扫 submissions 以覆盖全部 8 个 broad family，
# 并保持联网（不设 HF_HUB_OFFLINE），以便 s11 拉取 official/generated tests 做复验。
#
# 前置条件：
#   1) ./.env.local 内含 DEEPSEEK_API_KEYS（逗号分隔的 4 个 key）。
#   2) 能稳定访问 huggingface.co（首次会下载题库 ~2.3G + ST 模型 ~420M，并流式扫描 submissions）。
#   3) pip install -r requirements.txt（含 hdbscan 时 s08 启用 HDBSCAN 清噪，否则自动回退 KMeans）。
#
# 可调参数（环境变量覆盖，均有默认值）：
#   PER_FAMILY_PROBLEMS   每个 broad family 的题目配额（主控旋钮：控 token + 平衡各 family），默认 200
#   MAX_PROBLEMS          全局题数天花板（安全上限，通常不触发），默认 100000
#   MAX_SUBMISSIONS_SCAN  submissions 流式扫描行数上限，默认 2000 万（尽量覆盖各 family）
#   ENFORCE_GATES         1=启用硬质检门槛（生产），0=放行全部候选簇便于检视，默认 0
#
# 用法：
#   bash run_8family.sh
#   PER_FAMILY_PROBLEMS=250 ENFORCE_GATES=1 bash run_8family.sh
set -euo pipefail
cd "$(dirname "$0")"

# 清掉可能从交互 shell 泄漏进来的离线/单 family 变量，确保是“联网 + 全 8 family”。
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE FAMILIES || true

if [[ -f ./.env.local ]]; then
  set -a; . ./.env.local; set +a
fi
if [[ -z "${DEEPSEEK_API_KEYS:-}${DEEPSEEK_API_KEY:-}" ]]; then
  echo "！未检测到 DEEPSEEK_API_KEYS/DEEPSEEK_API_KEY，请先在 .env.local 配置。" >&2
  exit 1
fi
n_keys=$(printf '%s' "${DEEPSEEK_API_KEYS:-${DEEPSEEK_API_KEY}}" | tr ',' '\n' | grep -c .)
echo "[run_8family] DeepSeek keys=${n_keys} | 8 family 全量 | 联网模式"

export FORCE_INGEST=1
# 主控旋钮：按 family 配额取题（均衡 + 控 token）。全局 MAX_PROBLEMS 仅作安全天花板。
export PER_FAMILY_PROBLEMS="${PER_FAMILY_PROBLEMS:-200}"
export MAX_PROBLEMS="${MAX_PROBLEMS:-100000}"
export MAX_SUBMISSIONS_SCAN="${MAX_SUBMISSIONS_SCAN:-20000000}"
export ENFORCE_GATES="${ENFORCE_GATES:-0}"
# FAMILIES 不设 -> 用 config.yaml 里的 8 类。
echo "[run_8family] per_family=${PER_FAMILY_PROBLEMS} | max_problems(ceiling)=${MAX_PROBLEMS}"

exec bash run_mvp.sh
