#!/bin/sh
# Wire the ggml-g4npu backend into a llama.cpp tree (idempotent; option defaults OFF): wire_g4npu.sh <llama.cpp dir>
set -e; L=${1:?llama.cpp dir}; B=$(cd "$(dirname "$0")" && pwd)
ln -sfn "$B" "$L/ggml/src/ggml-g4npu"; ln -sf "$B/ggml-g4npu.h" "$L/ggml/include/ggml-g4npu.h"
grep -q 'GGML_G4NPU' "$L/ggml/CMakeLists.txt" || sed -i 's|^option(GGML_WEBGPU  |option(GGML_G4NPU                           "ggml: use the Tensor G4 NPU (libnpu_g4)"         OFF)\noption(GGML_WEBGPU  |' "$L/ggml/CMakeLists.txt"
grep -q 'ggml_add_backend(G4NPU)' "$L/ggml/src/CMakeLists.txt" || sed -i 's|^ggml_add_backend(WebGPU)|ggml_add_backend(G4NPU)\nggml_add_backend(WebGPU)|' "$L/ggml/src/CMakeLists.txt"
if ! grep -q 'GGML_USE_G4NPU' "$L/ggml/src/ggml-backend-reg.cpp"; then
  awk '/^#ifdef GGML_USE_WEBGPU$/ { n++; if (n == 1) print "#ifdef GGML_USE_G4NPU\n#include \"ggml-g4npu.h\"\n#endif\n";
        if (n == 2) print "#ifdef GGML_USE_G4NPU\n        if (getenv(\"GGML_DISABLE_G4NPU\") == nullptr) register_backend(ggml_backend_g4npu_reg());\n#endif" } { print }' \
      "$L/ggml/src/ggml-backend-reg.cpp" > "$L/ggml/src/ggml-backend-reg.cpp.g4" && mv "$L/ggml/src/ggml-backend-reg.cpp.g4" "$L/ggml/src/ggml-backend-reg.cpp"
fi
grep -n "G4NPU" "$L/ggml/CMakeLists.txt" "$L/ggml/src/CMakeLists.txt" "$L/ggml/src/ggml-backend-reg.cpp"
