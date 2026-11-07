#!/usr/bin/env bash
# Opus's per-class request: one non-expert class at a time in each NPU-candidate format, experts fixed (container's),
# everything else BF16. Rows go to <container>.study.tsv as class, format, mean KLD, same-top %.
#   ./nx_study.sh <container.gguf> [classes] [formats]
set -uo pipefail
cd "$(dirname "$0")"
PY=/d/AI/apps/qat_env/Scripts/python.exe
C=$1
CLASSES=${2:-"conv attn dense head"}
FORMATS=${3:-"pc4 pc4had bs16 pc8 q4_0"}
BF16=D:/AI/models/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-BF16.gguf
OUT=${C%.gguf}.study.tsv
WC=$(cygpath -m "$C")

score() {  # $1 $2 = class format
  FULLGPU=1 bash kld_eval.sh score "$C" > /dev/null
  kld=$(grep -m1 "Mean    KLD" "${C%.gguf}.kld.log" | awk '{print $3}')
  top=$(grep -m1 "Same top p:" "${C%.gguf}.kld.log" | awk '{print $4}')
  printf "%s\t%s\t%s\t%s\n" "$1" "$2" "$kld" "$top" | tee -a "$OUT"
}

apply() {  # retry once: a just-exited llama-perplexity can still hold VRAM
  "$PY" nx_study.py apply "$WC" "$BF16" "$1" "$2" >> "${C%.gguf}.apply.log" 2>&1 && return
  sleep 15
  "$PY" nx_study.py apply "$WC" "$BF16" "$1" "$2" >> "${C%.gguf}.apply.log" 2>&1
}

[ -f "$OUT" ] || { printf "class\tformat\tkld\tsame_top_pct\n" > "$OUT"; score none bf16; }
for cls in $CLASSES; do
  for fmt in $FORMATS; do
    apply "$cls" "$fmt" || { echo "apply $cls $fmt failed"; exit 1; }
    score "$cls" "$fmt"
    apply "$cls" bf16 || { echo "restore $cls failed"; exit 1; }
  done
done
