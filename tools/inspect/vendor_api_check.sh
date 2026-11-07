#!/usr/bin/env bash
# vendor_api_check.sh — check that each given vendor libedgetpu_util.so (any Tensor generation) exports every DarwinnApi2
# call libnpu_g6 dlsyms. The list is read from core/src/npu_g6.c LOAD(...) so it stays in sync with the runtime.
#   tools/inspect/vendor_api_check.sh <libedgetpu_util.so> [...]      (needs binutils nm; aarch64 ELF is fine)
# 2026-11-01, G3/G4/G5/G6 (Android 17 CP3A factory images): all 27/27, identical 230-symbol Darwinn* export set.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
need=$(grep -o -E 'LOAD\([A-Za-z0-9_]+\)' "$ROOT/core/src/npu_g6.c" | sed -E 's/LOAD\((.*)\)/\1/' | grep -v '^n$' | sort -u)
first=""
for lib in "$@"; do
  syms=$(nm -D --defined-only "$lib" | awk '{print $3}' | sed 's/@.*//' | sort -u)
  darwinn=$(grep -E '^Darwinn' <<<"$syms" || true)
  miss=""; n=0; total=0
  for s in $need; do
    total=$((total + 1))
    if grep -q -x -E "Darwinn(Api2|Delegate)_$s" <<<"$syms"; then n=$((n + 1)); else miss="$miss $s"; fi
  done
  same=""
  if [ -z "$first" ]; then first="$darwinn"; else
    [ "$darwinn" = "$first" ] && same=" (Darwinn* set identical to the first lib)" || same=" (Darwinn* set DIFFERS from the first lib)"
  fi
  echo "$lib: $n/$total libnpu_g6 calls, $(grep -c . <<<"$darwinn") Darwinn* exports$same${miss:+; missing:$miss}"
done
