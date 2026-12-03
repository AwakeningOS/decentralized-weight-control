#!/usr/bin/env bash
# Re-run MBPP Sanitized (N=257, B=10) on Granite-4.1-3B and MiniCPM5-1B
# under the two-process out-of-process grader, saving full candidate code
# and test-suite execution summaries.
#
# Environment overrides:
#   PYTHON_BIN         Path to Python interpreter (default: python3)
#   MINICPM_MODEL_DIR  Optional local snapshot directory for MiniCPM5-1B
#   DWC_CHECKPOINT     Controller checkpoint path (default: results/dwc_v2_1_seed42/best.pt)
#   SOURCE_TUNING_JSON Source tuning JSON path (default: results/major_revision/source_tuning_kl05.json)
#   OUT_DIR            Output directory (default: results/minor_revision_mbpp)
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON_BIN:-python3}"
CKPT="${DWC_CHECKPOINT:-results/dwc_v2_1_seed42/best.pt}"
SRC_TUNE="${SOURCE_TUNING_JSON:-results/major_revision/source_tuning_kl05.json}"
OUT_DIR="${OUT_DIR:-results/minor_revision_mbpp}"
mkdir -p "$OUT_DIR"

if [ ! -f "$OUT_DIR/mbpp_granite4_1_3b_b10_verified.json" ]; then
  echo "[$(date -Iseconds)] [1/2] START Granite-4.1-3B MBPP Sanitized (out-of-process verified, N=257, B=10)"
  "$PY" -u -m src.eval_dwc_v2_mbpp \
    --model granite4_1_3b --device cuda --checkpoint "$CKPT" \
    --source-tuning-json "$SRC_TUNE" --budget 10 --max-new-tokens 160 \
    --out-json "$OUT_DIR/mbpp_granite4_1_3b_b10_verified.json" | tee "$OUT_DIR/01_mbpp_granite_verified.log"
  echo "[$(date -Iseconds)] [1/2] DONE Granite-4.1-3B MBPP Sanitized"
fi

if [ ! -f "$OUT_DIR/mbpp_minicpm5_1b_b10_verified.json" ]; then
  echo "[$(date -Iseconds)] [2/2] START MiniCPM5-1B MBPP Sanitized (out-of-process verified, N=257, B=10)"
  MODEL_DIR_ARGS=()
  if [ -n "${MINICPM_MODEL_DIR:-}" ]; then
    MODEL_DIR_ARGS=(--model-dir "$MINICPM_MODEL_DIR")
  fi
  "$PY" -u -m src.eval_dwc_v2_mbpp \
    --model minicpm5_1b "${MODEL_DIR_ARGS[@]}" --device cuda --checkpoint "$CKPT" \
    --source-tuning-json "$SRC_TUNE" --budget 10 --max-new-tokens 160 \
    --out-json "$OUT_DIR/mbpp_minicpm5_1b_b10_verified.json" | tee "$OUT_DIR/02_mbpp_minicpm_verified.log"
  echo "[$(date -Iseconds)] [2/2] DONE MiniCPM5-1B MBPP Sanitized"
fi

echo "[$(date -Iseconds)] ALL MBPP VERIFIED RUNS COMPLETED SUCCESSFULLY!"
