#!/usr/bin/env bash
# One-layer-at-a-time sensitivity: stock Q4_0 everywhere except the routed experts of layer L, taken from VARIANT.
#   ./layer_sweep.sh <variant.gguf> [chunks]
# Output: <variant>.sweep.tsv with layer, mean KLD, same-top %. Rows "stock" and "all" are the 0- and 22-layer ends.
set -uo pipefail

PY=/d/AI/apps/qat_env/Scripts/python.exe
BIN=/d/AI/apps/llama.cpp.tqport/build/bin/llama-perplexity.exe
DIR=/d/AI/models/LFM2.5-8B-A1B-GGUF
STOCK=$DIR/LFM2.5-8B-A1B-Q4_0.gguf
BASE=$DIR/kld_base_bf16_c512_n100.bin
TEXT=/d/AI/datasets/wikitext-2-raw/wiki.test.raw
VAR=$1
CHUNKS=${2:-100}   # KLD mode follows the base file, 100
OUT=${VAR%.gguf}.sweep.tsv
TMP=$DIR/_sweep_tmp.gguf
HERE=$(cd "$(dirname "$0")" && pwd)

score() {  # $1 = gguf, $2 = label
  "$BIN" -m "$1" -f "$TEXT" -c 512 --chunks "$CHUNKS" -ngl 99 \
    --kl-divergence-base "$BASE" --kl-divergence > "$DIR/_sweep_$2.log" 2>&1
  kld=$(grep -m1 "Mean    KLD" "$DIR/_sweep_$2.log" | awk '{print $3}')
  top=$(grep -m1 "Same top p:" "$DIR/_sweep_$2.log" | awk '{print $4}')
  printf "%s\t%s\t%s\n" "$2" "$kld" "$top" | tee -a "$OUT"
}

printf "layer\tkld\tsame_top_pct\n" > "$OUT"
[ -z "${SKIP_ENDS:-}" ] && score "$STOCK" stock
[ -z "${SKIP_ENDS:-}" ] && score "$VAR" all
for L in $(seq 2 23); do
  "$PY" "$(cygpath -w "$HERE/gguf_q4_tools.py")" mix "$(cygpath -m "$STOCK")" "$(cygpath -m "$TMP")" "$L:$(cygpath -m "$VAR")" > /dev/null || { echo "mix failed at $L"; exit 1; }
  score "$TMP" "$L"
done
rm -f "$TMP"
