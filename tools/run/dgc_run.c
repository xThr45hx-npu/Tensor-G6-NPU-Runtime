// dgc_run.c (Opus, ani_motion workspace 2026-11-01) — run one split G6 program (desc.bin + p0..p2.bin, from santafe/split_program.py) DIRECTLY on the NPU via
// libnpu_g6 (DarwinnApi2, no LiteRT). Tensor names/order come from <progdir>/io.txt (dgc_io.py); inputs are read from
// <indir>/<model>.in.<name>.bin, outputs written to <outprefix>.<name>.bin. Run as root.
//   build: clang -O2 -Wall -I$RT/core/include -o dgc_run dgc_run.c $RT/core/src/npu_g6.c -ldl -lm
//   usage: dgc_run <progdir> <model> <indir> <outprefix> [iters]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_g6.h"

#define MAXT 64   // was 16: LocalVQE has 32 inputs / 31 outputs (read_io silently drops indices >= MAXT)
#define PAD64(n) (((n) + 63) & ~(size_t)63)   // runtime rejects buffers not padded to 64 B (e.g. ua_en codes = 100 B)
static int read_io(const char *dir, char in[MAXT][128], int *nin, char out[MAXT][128], int *nout) {
  char p[4096], line[512]; snprintf(p, sizeof p, "%s/io.txt", dir);
  FILE *f = fopen(p, "r"); if (!f) { perror(p); return -1; }
  *nin = *nout = 0;
  while (fgets(line, sizeof line, f)) {
    int idx; char name[128];
    if (sscanf(line, " in[%d] %127s", &idx, name) == 2 && idx < MAXT) { strcpy(in[idx], name); if (idx + 1 > *nin) *nin = idx + 1; }
    else if (sscanf(line, " out[%d] %127s", &idx, name) == 2 && idx < MAXT) { strcpy(out[idx], name); if (idx + 1 > *nout) *nout = idx + 1; }
  }
  fclose(f); return 0;
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s <progdir> <model> <indir> <outprefix> [iters]\n", argv[0]); return 1; }
  const char *dir = argv[1], *model = argv[2], *indir = argv[3], *outp = argv[4]; int iters = argc > 5 ? atoi(argv[5]) : 20;
  char inn[MAXT][128], outn[MAXT][128]; int nin, nout;
  if (read_io(dir, inn, &nin, outn, &nout)) return 2;
  double t0 = g6_now_ms();
  g6_dev *d = g6_open(6); if (!d) return 3;
  g6_prog *p = g6_load(d, dir); if (!p) return 4;
  void *g = g6_bind(d, p, NULL); if (!g) return 5;
  double t_load = g6_now_ms() - t0;
  int nout_dev = g6_num_outputs(g);
  if (nout_dev != nout) { fprintf(stderr, "[FAIL] program has %d outputs, io.txt %d\n", nout_dev, nout); return 6; }
  g6_buf *bi[MAXT], *bo[MAXT]; char path[4096];
  for (int i = 0; i < nin; ++i) {
    size_t sz = g6_in_size(g, i);
    snprintf(path, sizeof path, "%s/%s.in.%s.bin", indir, model, inn[i]);
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); return 7; }
    fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
    fprintf(stderr, "  in[%d] %-16s dev %zu B, file %ld B\n", i, inn[i], sz, fsz);
    bi[i] = g6_alloc(d, PAD64(sz)); if (!bi[i]) return 8;
    memset(bi[i]->host, 0, PAD64(sz));
    if ((size_t)fsz != sz) { fprintf(stderr, "[FAIL] size mismatch for %s\n", inn[i]); return 9; }
    if (fread(bi[i]->host, 1, sz, f) != sz) return 9;
    fclose(f); g6_flush(bi[i]);
  }
  for (int o = 0; o < nout; ++o) {
    size_t sz = g6_out_size(g, o);
    fprintf(stderr, "  out[%d] %-16s dev %zu B\n", o, outn[o], sz);
    bo[o] = g6_alloc(d, PAD64(sz)); if (!bo[o]) return 8;
  }
  double a = g6_now_ms();
  void *rq = g6_submit(d, g, bi, nin, bo, nout); if (!rq || g6_wait(rq)) { fprintf(stderr, "[FAIL] first run\n"); return 10; }
  double t_first = g6_now_ms() - a, sum = 0, best = 1e30;
  for (int k = 0; k < iters; ++k) {
    a = g6_now_ms();
    rq = g6_submit(d, g, bi, nin, bo, nout); if (!rq || g6_wait(rq)) { fprintf(stderr, "[FAIL] run %d\n", k); return 10; }
    double t = g6_now_ms() - a; sum += t; if (t < best) best = t;
  }
  for (int o = 0; o < nout; ++o) {
    g6_invalidate(bo[o]);
    snprintf(path, sizeof path, "%s.%s.bin", outp, outn[o]);
    FILE *f = fopen(path, "wb"); if (!f) { perror(path); return 11; }
    fwrite(bo[o]->host, 1, g6_out_size(g, o), f); fclose(f);
  }
  fprintf(stderr, "RESULT %s load_ms=%.1f first_ms=%.3f avg_ms=%.3f best_ms=%.3f iters=%d\n",
          model, t_load, t_first, iters ? sum / iters : 0.0, best, iters);
  return 0;
}
