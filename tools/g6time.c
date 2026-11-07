// g6time — time one NPU program dir (desc + p0..pN, its own p1) with zeroed inputs: g6time <dir> [iters] [inflight]
#include "npu_g6.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: g6time <dir> [iters] [inflight]\n"); return 1; }
  int it = argc > 2 ? atoi(argv[2]) : 100, fl = argc > 3 ? atoi(argv[3]) : 1; g6_dev *d = g6_open(6); if (!d) return 2;
  g6_prog *p = g6_load(d, argv[1]); if (!p) return 3; void *g = g6_bind(d, p, NULL); if (!g) return 4;
  g6_buf *in[8], *out[8]; int ni = 0, no = g6_num_outputs(g);
  for (; ni < 8; ++ni) { size_t n = g6_in_size(g, ni); if (!n) break; in[ni] = g6_alloc(d, n); memset(in[ni]->host, 0, n); g6_flush(in[ni]); }
  for (int i = 0; i < no; ++i) out[i] = g6_alloc(d, g6_out_size(g, i));
  double *t = malloc(sizeof(double) * it); void *rq[16];
  for (int i = 0; i < it; ++i) {
    double a = g6_now_ms(); for (int k = 0; k < fl; ++k) rq[k] = g6_submit(d, g, in, ni, out, no); for (int k = 0; k < fl; ++k) if (g6_wait(rq[k])) return 5;
    t[i] = (g6_now_ms() - a) / fl;
  }
  qsort(t + 5, it - 5, sizeof(double), cmpd);
  printf("%s: in %d out %d | per call best %.3f median %.3f ms (inflight %d)\n", argv[1], ni, no, t[5], t[5 + (it - 5) / 2], fl); return 0;
}
