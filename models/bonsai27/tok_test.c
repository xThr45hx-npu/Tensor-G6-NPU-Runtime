#include <stdio.h>
#include <string.h>
#include "llama.h"
int main(int argc, char **argv) {
  struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
  struct llama_model *m = llama_model_load_from_file(argv[1], mp); if (!m) { fprintf(stderr, "load failed\n"); return 1; }
  const struct llama_vocab *v = llama_model_get_vocab(m);
  llama_token t[256]; int n = llama_tokenize(v, argv[2], strlen(argv[2]), t, 256, true, true);
  printf("n_vocab %d, %d tokens:", llama_vocab_n_tokens(v), n); for (int i = 0; i < n; ++i) printf(" %d", t[i]); printf("\n");
  char buf[64]; for (int i = 0; i < n; ++i) { int k = llama_token_to_piece(v, t[i], buf, sizeof buf, 0, true); printf("[%.*s]", k, buf); } printf("\n");
  llama_model_free(m); return 0;
}
