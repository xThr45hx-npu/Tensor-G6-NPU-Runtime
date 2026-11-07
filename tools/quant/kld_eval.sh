#!/usr/bin/env bash
# KLD / same-top-token eval of LFM2.5-8B-A1B GGUF variants vs the BF16 reference, on the PC (RTX 4060).
#   ./kld_eval.sh base                 # once: BF16 logits -> $BASE (experts on CPU, rest on GPU)
#   ./kld_eval.sh score <variant.gguf> # any Q4_0-layout variant; log lands next to it
set -euo pipefail

BIN=/d/AI/apps/llama.cpp.tqport/build/bin/llama-perplexity.exe
DIR=/d/AI/models/LFM2.5-8B-A1B-GGUF
TEXT=/d/AI/datasets/wikitext-2-raw/wiki.test.raw
CTX=512
CHUNKS=100   # 100 x 255 scored tokens; base file ~ 25.5k tok x 128k vocab x 2 B ~ 6.5 GB
BASE=$DIR/kld_base_bf16_c${CTX}_n${CHUNKS}.bin

case "${1:-}" in
  base)
    "$BIN" -m "$DIR/LFM2.5-8B-A1B-BF16.gguf" -f "$TEXT" -c $CTX --chunks $CHUNKS \
      -ngl 99 -ot "ffn_.*_exps=CPU" --kl-divergence-base "$BASE" \
      > "$DIR/kld_base_bf16.log" 2>&1
    ;;
  score)
    m="$2"
    off=()
    # anything bigger than the 4060's 8 GB keeps the routed experts in host RAM
    if [ -z "${FULLGPU:-}" ] && [ "$(stat -c %s "$m")" -gt 6000000000 ]; then off=(-ot "ffn_.*_exps=CPU"); fi
    "$BIN" -m "$m" -f "$TEXT" -c $CTX --chunks $CHUNKS -ngl 99 "${off[@]}" \
      --kl-divergence-base "$BASE" --kl-divergence \
      > "${m%.gguf}.kld.log" 2>&1
    grep -E "Mean PPL|Mean    KLD|Median  KLD|Same top p|RMS Δp" "${m%.gguf}.kld.log" || tail -n 40 "${m%.gguf}.kld.log"
    ;;
  *) echo "usage: $0 base | score <model.gguf>"; exit 2 ;;
esac
