#!/usr/bin/env bash
# Non-expert format study: which format for conv/attn/dense/head (NPU side) holds the deployed model at or under stock drift.
#   ./nx_batch.sh <expert-method-for-rot-rows>   (rot or rot_gptq, whichever scored best)
set -uo pipefail
cd "$(dirname "$0")"
PY=/d/AI/apps/qat_env/Scripts/python.exe
M=/d/AI/models/LFM2.5-8B-A1B-GGUF
W=D:/AI/models/LFM2.5-8B-A1B-GGUF
BEST=${1:-rot}

run() {  # $1 = label, $2 = script, $3 = method, then env assignments
  local label=$1 script=$2 method=$3; shift 3
  local f=nx-$label
  if [ "$script" = eff ]; then
    env "$@" "$PY" make_eff_variant.py "$W/LFM2.5-8B-A1B-BF16.gguf" "$W/$f.gguf" "$method" 0 "$W/LFM2.5-8B-A1B-Q4_0.gguf" > "$M/$f.build.log" 2>&1
  else
    env "$@" "$PY" make_rot_variant.py "$W/LFM2.5-8B-A1B-BF16.gguf" "$W/$f.gguf" "$method" "$W/LFM2.5-8B-A1B-Q4_0.gguf" "$W/calib_lfm25" > "$M/$f.build.log" 2>&1
  fi || { echo "build $label failed"; tail -4 "$M/$f.build.log"; return; }
  echo "== $label"
  bash kld_eval.sh score "$M/$f.gguf" | grep -E "Mean    KLD|Same top p:"
  rm -f "${M:?}/${f:?}.gguf"
}

run q8rest_stockexp   eff stock+nx       NX_SRC=$W/LFM2.5-8B-A1B-Q8_0.gguf
run q6rest_stockexp   eff stock+nx       NX_SRC=$W/LFM2.5-8B-A1B-Q6_K.gguf
run pc8rest_stockexp  eff stock+nx       NX_FMT=pc8
run pc8rest_${BEST}exp rot "$BEST+nx"   NX_FMT=pc8
run pc4rest_stockexp  eff stock+nx       NX_FMT=pc4
run q8rest_${BEST}exp  rot "$BEST+nx"   NX_SRC=$W/LFM2.5-8B-A1B-Q8_0.gguf
