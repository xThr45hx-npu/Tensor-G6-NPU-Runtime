#!/bin/sh
# build bonsai_npu: C runtime + llama.cpp CPU static libs (vocab/tokenizer only).
# LLAMA_DIR = a built llama.cpp tree with the turbo-quant KV types (we use AtomicBot-ai/atomic-llama-cpp-turboquant), build/ inside.
set -e; cd "$(dirname "$0")"; LT=${LLAMA_DIR:?set LLAMA_DIR to your built llama.cpp (turboquant) tree}
CC=${CC:-clang}; CXX=${CXX:-clang++}; O=$(mktemp -d)
$CC -O3 -mcpu=native -fopenmp -Wall -Wno-unused-function -I$LT/include -I$LT/ggml/include -c bonsai_npu.c -o $O/bonsai_npu.o
$CC -O2 -c santafe_stub.c -o $O/santafe_stub.o
$CC -O3 -mcpu=native -fopenmp -Wall -I$LT/include -I$LT/ggml/include -c dspark.c -o $O/dspark.o
$CC -O3 -mcpu=native -c $LT/ggml/src/ggml-turbo-quant.c -I$LT/ggml/src -I$LT/ggml/include -o $O/turbo_quant.o   # NEON turbo3 row kernels
$CXX -O2 -fopenmp $O/bonsai_npu.o $O/dspark.o $O/santafe_stub.o $O/turbo_quant.o -o bonsai_npu $LT/build/src/libllama.a \
  $LT/build/ggml/src/libggml.a $LT/build/ggml/src/libggml-cpu.a $LT/build/ggml/src/libggml-base.a -lm -ldl
rm -rf "$O"; ls -la bonsai_npu
