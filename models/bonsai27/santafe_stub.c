/* our llama.cpp build registers an old experimental NPU backend symbol; this runtime only needs the tokenizer + sampler */
#include <stddef.h>
void *ggml_backend_santafe_reg(void) { return NULL; }
