// g4limit.c: how many graphs can one client load on the G4 NPU? g4limit <model.dgc0> [max]
#include "npu_g4.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s model.dgc0 [max]\n", argv[0]); return 1; }
  int max = argc > 2 ? atoi(argv[2]) : 2000; g4_dev *d = g4_open(); if (!d) return 2;
  g4_model **M = calloc(max, sizeof *M); int n = 0; double t0 = g4_now_ms();
  for (; n < max; n++) { M[n] = g4_load_file(d, argv[1]); if (!M[n]) break; }
  printf("loaded %d graphs in %.0f ms%s%s\n", n, g4_now_ms() - t0, n < max ? "; next failed: " : "", n < max ? g4_last_error(d) : "");
  // does the last one still run?
  if (n > 0) {
    const g4_info *I = g4_model_info(M[n - 1]); g4_buf *in = g4_alloc(d, I->in[0].size), *out = g4_alloc(d, I->out[0].size);
    printf("run last: %s\n", g4_run(d, M[n - 1], &in, &out) ? g4_last_error(d) : "ok");
    printf("run first: %s\n", g4_run(d, M[0], &in, &out) ? g4_last_error(d) : "ok");
  }
  for (int i = 0; i < n; i++) g4_unload(d, M[i]);
  // after unloading our buffers, can we load again?
  g4_model *x = g4_load_file(d, argv[1]); printf("load after unload: %s\n", x ? "ok" : g4_last_error(d));
  g4_close(d); return 0;
}
