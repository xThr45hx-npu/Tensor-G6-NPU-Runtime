# ggml-g6npu: Tensor G6 NPU backend. This directory is linked into a llama.cpp tree as ggml/src/ggml-g6npu
# (scripts in Tensor_G6_runtime/llama/); the libnpu_g6 core is compiled in from the repo.
get_filename_component(G6NPU_REAL "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
set(G6NPU_CORE "${G6NPU_REAL}/../../core" CACHE PATH "Tensor_G6_runtime core dir")
ggml_add_backend_library(ggml-g6npu
                         ggml-g6npu.cpp
                         ${G6NPU_CORE}/src/npu_g6.c
                         ${G6NPU_CORE}/src/npu_g6_pack.c
                        )
get_filename_component(G6NPU_GGML_SRC "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)   # lexical parent = <llama.cpp>/ggml/src (not through the symlink)
target_include_directories(ggml-g6npu PRIVATE ${G6NPU_CORE}/include ${G6NPU_REAL} ${G6NPU_GGML_SRC})
target_link_libraries(ggml-g6npu PRIVATE dl m)
