// gatt_test: gpu_att kernels vs the CPU math of bonsai_npu.c attention_npu() on dma-bufs (no NPU, no model).
// clang -O2 gatt_test.c gpu_att.c -o gatt_test -lm ; LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ./gatt_test
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "gpu_att.h"

enum { QH = 24, KVH = 4, AHD = 256, NY_ATT = 14336, NO = 6144, NROT = 64, GQ = 6, MAXB = 4, SEG = 1024 };
static const float EPS = 1e-6f, ROPE_BASE = 1e7f;
typedef struct { void *host; size_t n; int fd; void *cl; } DB;
static DB db_new(size_t n) {
  DB b = { 0 }; b.n = n; int h = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  struct dma_heap_allocation_data d = { .len = (n + 4095) & ~(size_t)4095, .fd_flags = O_RDWR | O_CLOEXEC };
  if (h < 0 || ioctl(h, DMA_HEAP_IOCTL_ALLOC, &d) < 0) { perror("dma_heap"); exit(1); }
  close(h); b.fd = d.fd; b.host = mmap(NULL, d.len, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd, 0); memset(b.host, 0, n);
  b.cl = gatt_import(b.fd, n); if (!b.cl) exit(1); return b;
}
static void sync_(DB *b, int start, int write) { struct dma_buf_sync s = { (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) | (write ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ) }; ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &s); }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static unsigned st = 12345; static float rnd(void) { st = st * 1664525u + 1013904223u; return (st >> 8) / 16777216.0f - 0.5f; }
// ---- CPU reference (copied from bonsai_npu.c)
static float g_hs[AHD];
static void fwht256(float *x) { for (int len = 1; len < AHD; len <<= 1) for (int i = 0; i < AHD; i += len << 1) for (int j = i; j < i + len; ++j) { float a = x[j], b = x[j + len]; x[j] = a + b; x[j + len] = a - b; } }
static void hrot(float *x) { for (int i = 0; i < AHD; ++i) x[i] *= g_hs[i]; fwht256(x); for (int i = 0; i < AHD; ++i) x[i] *= 1.0f / 16; }
static void hunrot(float *x) { fwht256(x); for (int i = 0; i < AHD; ++i) x[i] *= g_hs[i] / 16; }
static void rmsnorm_w(float *x, const float *w, int n) { float s = 0; for (int i = 0; i < n; ++i) s += x[i] * x[i]; float r = 1.0f / sqrtf(s / n + EPS); for (int i = 0; i < n; ++i) x[i] *= r * w[i]; }
static void rope(float *x, const float *cs, const float *sn) { for (int i = 0; i < NROT / 2; ++i) { float a = x[i], b = x[i + NROT / 2]; x[i] = a * cs[i] - b * sn[i]; x[i + NROT / 2] = a * sn[i] + b * cs[i]; } }
static void q4row(const float *x, uint8_t *codes, float *scale) {
  float amax = 0; for (int i = 0; i < AHD; ++i) amax = fmaxf(amax, fabsf(x[i]));
  static const float F[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f }; float best = INFINITY, bs = 0;
  for (int f = 0; f < 5 && amax > 0; ++f) { const float sc = amax * F[f] / 7, inv = 1 / sc; float e = 0;
    for (int i = 0; i < AHD; ++i) { float c = fminf(fmaxf(rintf(x[i] * inv), -8), 7); float d = c * sc - x[i]; e += d * d; } if (e < best) { best = e; bs = sc; } }
  const float inv = bs > 0 ? 1 / bs : 0;
  for (int i = 0; i < AHD; i += 2) { int c0 = (int)fminf(fmaxf(rintf(x[i] * inv), -8), 7) + 8, c1 = (int)fminf(fmaxf(rintf(x[i + 1] * inv), -8), 7) + 8; codes[i / 2] = (uint8_t)(c0 | c1 << 4); }
  *scale = bs;
}
static double relerr(const float *a, const float *b, size_t n) { double num = 0, den = 0; for (size_t i = 0; i < n; ++i) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; } return sqrt(num / (den + 1e-30)); }

int main(int argc, char **argv) {
  const int nb = argc > 1 ? atoi(argv[1]) : 4, T = nb > 1 ? MAXB : 1, pos0 = argc > 2 ? atoi(argv[2]) : 1000, R = T * GQ;
  unsigned s2 = 0x5eed1234u; for (int i = 0; i < AHD; ++i) { s2 = s2 * 1664525u + 1013904223u; g_hs[i] = (s2 >> 31) ? -1.0f : 1.0f; }
  if (getenv("QOS")) { int fd = open("/dev/cpu_dma_latency", O_WRONLY); int32_t us = atoi(getenv("QOS")); if (fd < 0 || write(fd, &us, 4) != 4) perror("qos"); else printf("PM QoS %d us held\n", us); }
  if (gatt_init(g_hs, AHD, NROT, QH, KVH, GQ)) { fprintf(stderr, "gatt_init failed\n"); return 1; }
  printf("GPU: %s | nb %d T %d pos0 %d\n", gatt_device(), nb, T, pos0);
  DB Y = db_new((size_t)MAXB * NY_ATT * 4), Q = db_new((size_t)KVH * R * AHD * 4), AO = db_new((size_t)KVH * R * AHD * 4), O = db_new((size_t)MAXB * NO * 4);
  DB kc[KVH], vc[KVH], ks[KVH], vs[KVH]; void *kcl[KVH], *vcl[KVH], *ksl[KVH], *vsl[KVH];
  for (int g = 0; g < KVH; ++g) { kc[g] = db_new(SEG * AHD / 2); vc[g] = db_new(SEG * AHD / 2); ks[g] = db_new(SEG * 4); vs[g] = db_new(SEG * 4);
    kcl[g] = kc[g].cl; vcl[g] = vc[g].cl; ksl[g] = ks[g].cl; vsl[g] = vs[g].cl; }
  float qn[AHD], kn[AHD]; for (int i = 0; i < AHD; ++i) { qn[i] = 1 + rnd(); kn[i] = 1 + rnd(); }
  void *qnb = gatt_buffer(qn, sizeof qn), *knb = gatt_buffer(kn, sizeof kn);
  float *y = Y.host; sync_(&Y, 1, 1);                         // inproj-like rows: a few massive-activation channels
  for (int i = 0; i < MAXB * NY_ATT; ++i) y[i] = 3 * rnd() * ((i % 97) == 5 ? 20 : 1);
  float *ao = AO.host; for (size_t i = 0; i < (size_t)KVH * R * AHD; ++i) ao[i] = rnd();
  sync_(&Y, 0, 1); sync_(&AO, 1, 1); sync_(&AO, 0, 1);
  float rc[MAXB][NROT / 2][2];                                 // rope table per row (host, as the engine will do once per chunk)
  for (int t = 0; t < MAXB; ++t) for (int i = 0; i < NROT / 2; ++i) { float th = (pos0 + t) * powf(ROPE_BASE, -2.0f * i / NROT); rc[t][i][0] = cosf(th); rc[t][i][1] = sinf(th); }
  void *rcb = gatt_buffer(NULL, sizeof rc); gatt_write(rcb, rc, sizeof rc);
  const int srow0 = pos0 % SEG;
  double t0 = now_ms();
  if (gatt_pre(Y.cl, NY_ATT, qnb, knb, rcb, nb, T, Q.cl, 0, nb, srow0, kcl, vcl, ksl, vsl, EPS) || gatt_post(AO.cl, Y.cl, NY_ATT, nb, T, O.cl, NO, MAXB) || gatt_finish()) { fprintf(stderr, "enqueue failed\n"); return 1; }
  double t1 = now_ms(); const int REP = 50;
  for (int r = 0; r < REP; ++r) { gatt_pre(Y.cl, NY_ATT, qnb, knb, rcb, nb, T, Q.cl, 0, nb, srow0, kcl, vcl, ksl, vsl, EPS); gatt_finish(); }
  double t2 = now_ms();
  for (int r = 0; r < REP; ++r) { gatt_post(AO.cl, Y.cl, NY_ATT, nb, T, O.cl, NO, MAXB); gatt_finish(); }
  double t3 = now_ms();
  printf("first call %.2f ms | pre %.3f ms, post %.3f ms per call (enqueue + finish)\n", t1 - t0, (t2 - t1) / REP, (t3 - t2) / REP);
  double t4 = now_ms(); for (int r = 0; r < REP; ++r) gatt_pre(Y.cl, NY_ATT, qnb, knb, rcb, nb, T, Q.cl, 0, nb, srow0, kcl, vcl, ksl, vsl, EPS); gatt_finish();
  double t5 = now_ms(); for (int r = 0; r < REP; ++r) gatt_post(AO.cl, Y.cl, NY_ATT, nb, T, O.cl, NO, MAXB); gatt_finish();
  double t6 = now_ms(); for (int r = 0; r < REP; ++r) gatt_finish();
  double t7 = now_ms();
  printf("back-to-back (one finish per %d): pre %.3f ms, post %.3f ms per call | empty finish %.3f ms\n", REP, (t5 - t4) / REP, (t6 - t5) / REP, (t7 - t6) / REP);
  // CPU reference
  float *Qr = calloc((size_t)KVH * R * AHD, 4), *Or = calloc((size_t)MAXB * NO, 4); uint8_t kr[MAXB][KVH][AHD / 2], vr[MAXB][KVH][AHD / 2]; float ksr[MAXB][KVH], vsr[MAXB][KVH];
  for (int t = 0; t < nb; ++t) {
    const float *yt = y + (size_t)t * NY_ATT; const float *cs = &rc[t][0][0];
    float c[NROT / 2], sn[NROT / 2]; for (int i = 0; i < NROT / 2; ++i) { c[i] = cs[2 * i]; sn[i] = cs[2 * i + 1]; }
    for (int g = 0; g < KVH; ++g) {
      float k[AHD], v[AHD]; memcpy(k, yt + QH * 2 * AHD + g * AHD, AHD * 4); rmsnorm_w(k, kn, AHD); rope(k, c, sn); hrot(k);
      memcpy(v, yt + QH * 2 * AHD + KVH * AHD + g * AHD, AHD * 4); hrot(v); q4row(k, kr[t][g], &ksr[t][g]); q4row(v, vr[t][g], &vsr[t][g]);
    }
    for (int H = 0; H < QH; ++H) { float *q = Qr + ((size_t)(H / GQ) * R + t * GQ + H % GQ) * AHD; memcpy(q, yt + H * 2 * AHD, AHD * 4);
      rmsnorm_w(q, qn, AHD); rope(q, c, sn); hrot(q); for (int i = 0; i < AHD; ++i) q[i] *= 1.0f / 16; }
  }
  for (int t = 0; t < MAXB; ++t) { const int ts = t < nb ? t : nb - 1;
    for (int H = 0; H < QH; ++H) { float o[AHD]; memcpy(o, ao + ((size_t)(H / GQ) * R + (ts < T ? ts : T - 1) * GQ + H % GQ) * AHD, AHD * 4); hunrot(o);
      const float *gate = y + (size_t)ts * NY_ATT + H * 2 * AHD + AHD; for (int i = 0; i < AHD; ++i) Or[(size_t)t * NO + H * AHD + i] = o[i] / (1.0f + expf(-gate[i])); } }
  sync_(&Q, 1, 0); sync_(&O, 1, 0); for (int g = 0; g < KVH; ++g) { sync_(&kc[g], 1, 0); sync_(&vc[g], 1, 0); sync_(&ks[g], 1, 0); sync_(&vs[g], 1, 0); }
  int cmis = 0, cbig = 0, ctot = 0; double smax = 0;
  for (int t = 0; t < nb; ++t) for (int g = 0; g < KVH; ++g) for (int a = 0; a < 2; ++a) {
    const uint8_t *gc = (uint8_t *)(a ? vc : kc)[g].host + (size_t)(srow0 + t) * AHD / 2, *rcod = a ? vr[t][g] : kr[t][g];
    for (int i = 0; i < AHD / 2; ++i) for (int h = 0; h < 2; ++h) { int x1 = (gc[i] >> 4 * h) & 15, x2 = (rcod[i] >> 4 * h) & 15; ctot++; if (x1 != x2) { cmis++; if (abs(x1 - x2) > 1) cbig++; } }
    const float sg = ((float *)(a ? vs : ks)[g].host)[srow0 + t], sr = a ? vsr[t][g] : ksr[t][g]; const double e = fabs(sg - sr) / (fabs(sr) + 1e-30); if (e > smax) smax = e;
  }
  int qzero = 1; for (int t = nb; t < T; ++t) for (int H = 0; H < QH; ++H) for (int i = 0; i < AHD; ++i) if (((float *)Q.host)[((size_t)(H / GQ) * R + t * GQ + H % GQ) * AHD + i] != 0) qzero = 0;
  printf("Q rel err %.2e (padding rows zero: %s) | KV int4 codes: %d / %d differ (%d by more than 1), scale max rel %.2e | O rel err %.2e\n",
         relerr(Q.host, Qr, (size_t)KVH * R * AHD), qzero ? "yes" : "NO", cmis, ctot, cbig, smax, relerr(O.host, Or, (size_t)MAXB * NO));
  return 0;
}
