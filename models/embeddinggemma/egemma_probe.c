// egemma_probe — run the EmbeddingGemma-300M AOT program (DGC0 split from the G6 .tflite) through libnpu_g6, no LiteRT.
//   egemma_probe <split dir> <ids file (whitespace int32)> <out.f32> [iters]
// Input int32 [1,seq] token ids zero-padded; output float32 [1,768] (unnormalized, as the .tflite returns it).
#include "npu_g6.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s <split dir> <ids file> <out.f32> [iters]\n", argv[0]); return 1; }
  int iters = argc > 4 ? atoi(argv[4]) : 20;
  g6_dev *d = g6_open(6); if (!d) return 2;
  double t0 = g6_now_ms(); g6_prog *p = g6_load(d, argv[1]); if (!p) return 3; void *g = g6_bind(d, p, NULL); if (!g) return 4;
  size_t ni = g6_in_size(g, 0), no = g6_out_size(g, 0); fprintf(stderr, "load+bind %.0f ms; in %zu B, out %zu B, outputs %d\n", g6_now_ms() - t0, ni, no, g6_num_outputs(g));
  g6_buf *in = g6_alloc(d, ni), *out = g6_alloc(d, no); int32_t *ids = in->host; memset(ids, 0, ni);
  FILE *f = fopen(argv[2], "r"); if (!f) return 5; int n = 0, v; while (n < (int)(ni / 4) && fscanf(f, "%d", &v) == 1) ids[n++] = v; fclose(f);
  g6_flush(in); double best = 1e9, sum = 0;
  for (int it = 0; it < iters; ++it) {
    double a = g6_now_ms(); void *r = g6_submit(d, g, &in, 1, &out, 1); if (!r || g6_wait(r)) return 6; double t = g6_now_ms() - a;
    if (it) { sum += t; if (t < best) best = t; }
  }
  g6_invalidate(out); const float *y = out->host;
  fprintf(stderr, "%d ids; ms per call best %.2f mean %.2f; y[0..3] %.5f %.5f %.5f %.5f\n", n, best, sum / (iters - 1), y[0], y[1], y[2], y[3]);
  FILE *o = fopen(argv[3], "wb"); fwrite(y, 1, no, o); fclose(o); return 0;
}
