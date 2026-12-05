// lfm3npu_test.c — TEST: replay llama.cpp reference dumps (LFM3A_DUMP) through lfm3_npu: depthformer passes, feedback
// embeddings and 20 chained codec frames vs the ggml CPU outputs; then time 200 depth + 200 codec calls.
//   lfm3npu_test <progdir> <refdir>   (root)
#include "lfm3_npu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static size_t rd(const char *dir, const char *name, void *buf, size_t n) {
    char p[1024]; snprintf(p, sizeof p, "%s/%s.bin", dir, name); FILE *f = fopen(p, "rb"); if (!f) return 0;
    size_t r = fread(buf, 1, n, f); fclose(f); return r;
}
static double cosd(const float *a, const float *b, int n, double *maxd) {
    double ab = 0, aa = 0, bb = 0; *maxd = 0;
    for (int i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; double d = fabs(a[i] - b[i]); if (d > *maxd) *maxd = d; }
    return ab / sqrt(aa * bb);
}
static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <progdir> <refdir>\n", argv[0]); return 1; }
    double t0 = ms(); lfm3npu *n = lfm3npu_open(argv[1]); if (!n) return 1;
    printf("open %.0f ms\n", ms() - t0);
    static float h[LFM3NPU_NEMBD], lg[LFM3NPU_NCB * LFM3NPU_NVOCAB], ref[LFM3NPU_NCB * LFM3NPU_NVOCAB], fb[LFM3NPU_NEMBD], feats[LFM3NPU_NSTFT * LFM3NPU_NFEAT];
    int32_t codes[LFM3NPU_NCB]; char nm[64]; double md, worst = 1;
    for (int f = 0; f < 3; f++) {
        snprintf(nm, sizeof nm, "f%d_h0", f); if (!rd(argv[2], nm, h, sizeof h)) { fprintf(stderr, "missing %s\n", nm); return 1; }
        for (int p = 0; p < 3; p++) {
            snprintf(nm, sizeof nm, "f%d_codes_in%d", f, p); rd(argv[2], nm, codes, sizeof codes);
            snprintf(nm, sizeof nm, "f%d_logits%d", f, p); rd(argv[2], nm, ref, sizeof ref);
            if (lfm3npu_depth(n, h, codes, lg)) return 1;
            int same = 0; for (int c = 0; c < LFM3NPU_NCB; c++) { int a = 0, b = 0; for (int v = 1; v < LFM3NPU_NVOCAB; v++) { if (lg[c * LFM3NPU_NVOCAB + v] > lg[c * LFM3NPU_NVOCAB + a]) a = v; if (ref[c * LFM3NPU_NVOCAB + v] > ref[c * LFM3NPU_NVOCAB + b]) b = v; } same += a == b; }
            double c = cosd(lg, ref, LFM3NPU_NCB * LFM3NPU_NVOCAB, &md); if (c < worst) worst = c;
            printf("frame %d pass %d: logits cos %.6f max|d| %.3f argmax %d/12\n", f, p, c, md, same);
        }
        snprintf(nm, sizeof nm, "f%d_codes_all0", f); rd(argv[2], nm, codes, sizeof codes);
        snprintf(nm, sizeof nm, "f%d_fb0", f); rd(argv[2], nm, ref, 4 * LFM3NPU_NEMBD);
        lfm3npu_feedback(n, codes, fb); printf("frame %d feedback cos %.7f max|d| %.2e\n", f, cosd(fb, ref, LFM3NPU_NEMBD, &md), md);
    }
    lfm3npu_codec_reset(n); double wc = 1;
    for (int i = 0; i < 20; i++) {
        snprintf(nm, sizeof nm, "wav%d_codes", i); if (!rd(argv[2], nm, codes, sizeof codes)) break;
        snprintf(nm, sizeof nm, "wav%d_feats", i); rd(argv[2], nm, ref, 4 * LFM3NPU_NSTFT * LFM3NPU_NFEAT);
        if (lfm3npu_codec(n, codes, feats)) return 1;
        // log magnitude (first 641 of each row) and phase separately; phase near +-pi can wrap
        double cm = cosd(feats, ref, LFM3NPU_NSTFT * LFM3NPU_NFEAT, &md); if (cm < wc) wc = cm;
        if (i < 3 || i % 5 == 4) printf("codec call %2d: feats cos %.6f max|d| %.3f\n", i, cm, md);
    }
    printf("worst: depth %.6f codec %.6f\n", worst, wc);
    double dm, cm; int dc, cc; lfm3npu_stats(n, &dm, &dc, &cm, &cc); const double d0 = dm, c0 = cm; const int dc0 = dc, cc0 = cc;
    for (int i = 0; i < 200; i++) lfm3npu_depth(n, h, codes, lg);
    lfm3npu_codec_reset(n); for (int i = 0; i < 200; i++) lfm3npu_codec(n, codes, feats);
    lfm3npu_stats(n, &dm, &dc, &cm, &cc);
    printf("timing: depth %.2f ms/call, codec %.2f ms/call (incl. host prep + copies)\n", (dm - d0) / (dc - dc0), (cm - c0) / (cc - cc0));
    lfm3npu_close(n); return 0;
}
