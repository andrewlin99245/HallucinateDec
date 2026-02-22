#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/andrew99245/HallucinateDec"

scripts=(
  "$ROOT/Animal_AF3_synthetic_focus_token_attn.py"
  "$ROOT/Animal_Qwen_inf_synthetic_focus.py"
)

for script in "${scripts[@]}"; do
  if [[ ! -f "$script" ]]; then
    echo "Missing script: $script" >&2
    exit 1
  fi
  echo "Running: $script"
  python "$script"
done
