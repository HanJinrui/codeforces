#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -f .env.local ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env.local
  set +a
fi

READY_PATH="${S13_READY_PATH:-data/output/refined_v1_pure/candidate_clusters_v1.ready.jsonl}"
JOINED_PATH="${S13_JOINED_PATH:-data/output/refined_v1_pure/candidate_clusters_v1.joined.jsonl}"
OUT_DIR="${S13_OUTPUT_DIR:-data/output/skill_build_v1_cf_ready_$(date +%Y%m%d_%H%M%S)}"
COMPACT_TARGET="${S13_COMPACT_TOKEN_TARGET:-900}"
EXPECTED_KEYS="${S13_EXPECT_KEYS:-4}"

keys="${DEEPSEEK_API_KEYS:-${DEEPSEEK_API_KEY:-}}"
if [[ -z "${keys}" ]]; then
  echo "[s13] missing DEEPSEEK_API_KEYS. Put keys in the environment or .env.local." >&2
  exit 2
fi

key_count="$(
  printf '%s' "${keys}" \
    | tr ',[:space:]' '\n' \
    | sed '/^$/d' \
    | sort -u \
    | wc -l \
    | tr -d ' '
)"
if [[ "${key_count}" -lt "${EXPECTED_KEYS}" ]]; then
  echo "[s13] expected at least ${EXPECTED_KEYS} DeepSeek keys, found ${key_count}." >&2
  exit 2
fi

if [[ ! -f "${READY_PATH}" || ! -f "${JOINED_PATH}" ]]; then
  echo "[s13] missing input artifacts:" >&2
  echo "  ready=${READY_PATH}" >&2
  echo "  joined=${JOINED_PATH}" >&2
  exit 2
fi

if [[ -e "${OUT_DIR}" ]]; then
  echo "[s13] output dir already exists, choose another S13_OUTPUT_DIR: ${OUT_DIR}" >&2
  exit 2
fi

mkdir -p data/logs
log_path="data/logs/$(basename "${OUT_DIR}").log"

echo "[s13] DeepSeek key count: ${key_count}"
echo "[s13] ready: ${READY_PATH} ($(wc -l < "${READY_PATH}" | tr -d ' ') rows)"
echo "[s13] joined: ${JOINED_PATH} ($(wc -l < "${JOINED_PATH}" | tr -d ' ') rows)"
echo "[s13] output: ${OUT_DIR}"
echo "[s13] dry-run input check"
python -m src.pipeline.s13_skill_induction \
  --ready-path "${READY_PATH}" \
  --joined-path "${JOINED_PATH}" \
  --dry-run

echo "[s13] running full real DeepSeek skill induction"
PYTHONUNBUFFERED=1 python -m src.pipeline.s13_skill_induction \
  --ready-path "${READY_PATH}" \
  --joined-path "${JOINED_PATH}" \
  --output-dir "${OUT_DIR}" \
  --compact-token-target "${COMPACT_TARGET}" \
  --require-real-llm \
  2>&1 | tee "${log_path}"

echo "[s13] validating outputs"
python -m src.pipeline.s13_skill_induction \
  --output-dir "${OUT_DIR}" \
  --check-only

python - "${OUT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
audit = json.loads((out / "skill_build_audit.json").read_text(encoding="utf-8"))
status = audit.get("status_counts", {})
print(
    "[s13] done "
    f"output={out} "
    f"candidate={status.get('candidate', 0)} "
    f"quarantined={status.get('quarantined', 0)} "
    f"log=data/logs/{out.name}.log"
)
PY
