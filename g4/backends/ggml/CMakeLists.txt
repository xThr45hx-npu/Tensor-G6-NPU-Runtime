# ggml-g4npu: Tensor G4 NPU backend. This directory is linked into a llama.cpp tree as ggml/src/ggml-g4npu
# (wire_g4npu.sh); the libnpu_g4 core (src/npu_g4.c) is compiled in.
get_filename_component(G4NPU_REAL "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
set(G4NPU_CORE "${G4NPU_REAL}/../.." CACHE PATH "libnpu_g4 dir")
ggml_add_backend_library(ggml-g4npu ggml-g4npu.cpp ${G4NPU_CORE}/src/npu_g4.c)
get_filename_component(G4NPU_GGML_SRC "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
target_include_directories(ggml-g4npu PRIVATE ${G4NPU_CORE}/include ${G4NPU_REAL} ${G4NPU_GGML_SRC})
target_link_libraries(ggml-g4npu PRIVATE dl m)
