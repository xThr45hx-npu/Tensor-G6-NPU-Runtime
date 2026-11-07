// g6cpu — CPU cost per NPU call: thread CPU time spent in flush / submit / wait / invalidate (g6cpu <dir> [iters])
#include "npu_g6.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char **argv) {
  int it = argc > 2 ? atoi(argv[2]) : 200; g6_dev *d = g6_open(6); g6_prog *p = g6_load(d, argv[1]); void *g = g6_bind(d, p, NULL); if (!g) return 2;
  g6_buf *in = g6_alloc(d, g6_in_size(g, 0)), *out = g6_alloc(d, g6_out_size(g, 0)); memset(in->host, 0, in->size);
  double cf = 0, cs = 0, cw = 0, ci = 0, wall = 0;
  for (int i = 0; i < it; ++i) {
    double w0 = g6_now_ms(), a = cpu_ms(); g6_flush(in); double b = cpu_ms(); void *r = g6_submit(d, g, &in, 1, &out, 1); double c = cpu_ms();
    g6_wait(r); double e = cpu_ms(); g6_invalidate(out); double f = cpu_ms(); wall += g6_now_ms() - w0;
    if (i >= 10) { cf += b - a; cs += c - b; cw += e - c; ci += f - e; }
  }
  int n = it - 10; printf("%-60s in %7zu B out %8zu B | wall %.3f ms | CPU/call flush %.3f submit %.3f wait %.3f inval %.3f = %.3f ms\n",
    argv[1], in->size, out->size, wall / it, cf / n, cs / n, cw / n, ci / n, (cf + cs + cw + ci) / n); return 0;
}
