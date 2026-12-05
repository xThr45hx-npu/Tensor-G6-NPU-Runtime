// lfm3_npu.c — see lfm3_npu.h. Programs come from apps/lfm3_omni/export (PyTorch copy of llama.cpp's lfm3a-gen graph,
// litert-torch, beta Tensor SDK AOT for Tensor_G6, santafe/split_program.py). libnpu_g6 is resolved with dlopen so this
// file links into any host (llama.cpp tools/mtmd) without the g6npu ggml backend: LFM3NPU_LIB overrides the path.
#include "lfm3_npu.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { void *host, *dev; size_t size; int fd; } g6_buf;
static struct {
    void *(*open)(int); g6_buf *(*alloc)(void *, size_t); int (*flush)(g6_buf *); int (*inval)(g6_buf *);
    void *(*load)(void *, const char *); void *(*bind)(void *, void *, const char *);
    size_t (*in_size)(void *, int); size_t (*out_size)(void *, int);
    void *(*submit)(void *, void *, g6_buf **, int, g6_buf **, int); int (*wait)(void *); void (*buf_free)(g6_buf *);
} G;

#define MAXT 24
typedef struct { void *prog, *graph; int nin, nout, in_arg[MAXT], out_arg[MAXT]; } prog_t;   // io index -> torch arg/output index

#define NCONV 5
#define NKV   6
#define NST   (NCONV + NKV)
#define CDIM  512
#define PREFIX 29
#define NKEYS (PREFIX + LFM3NPU_NSTFT)
#define HD    64
#define NEG   (-30000.0f)

struct lfm3npu {
    void *d; prog_t dep, cod;
    g6_buf *dep_in[2], *dep_out;
    g6_buf *cod_in[4], *cod_feats, *st[2][NST]; int cur, base;
    float *mask_embd, *fsq; const uint8_t *embd_q8, *oemb_q8; void *host; size_t host_size;
    double t_dep, t_cod; int n_dep, n_cod;
};

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static int load_lib(void) {
    if (G.open) return 0;
    const char *p = getenv("LFM3NPU_LIB");
    void *h = dlopen(p ? p : "libnpu_g6.so", RTLD_NOW | RTLD_LOCAL);
    if (!h && !p) h = dlopen("/data/data/com.termux/files/home/agents/claude/workspace/Tensor_G6_runtime/core/libnpu_g6.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "lfm3npu: dlopen libnpu_g6: %s\n", dlerror()); return -1; }
#define S(f, n) if (!(*(void **)&G.f = dlsym(h, n))) { fprintf(stderr, "lfm3npu: missing %s\n", n); return -1; }
    S(open, "g6_open") S(alloc, "g6_alloc") S(flush, "g6_flush") S(inval, "g6_invalidate") S(load, "g6_load") S(bind, "g6_bind")
    S(in_size, "g6_in_size") S(out_size, "g6_out_size") S(submit, "g6_submit") S(wait, "g6_wait") S(buf_free, "g6_buf_free")
#undef S
    return 0;
}

// io.txt (ani_motion/dgc_io.py): "in[k] serving_default_args_N ..." / "out[k] serving_default_output_N_output ..."
static int load_prog(lfm3npu *n, prog_t *P, const char *dir, const char *name) {
    char path[1024], line[512]; snprintf(path, sizeof path, "%s/%s/io.txt", dir, name);
    FILE *f = fopen(path, "r"); if (!f) { perror(path); return -1; }
    P->nin = P->nout = 0;
    while (fgets(line, sizeof line, f)) {
        int k, a; char nm[160];
        if (sscanf(line, " in[%d] %159s", &k, nm) == 2 && k < MAXT && sscanf(nm, "serving_default_args_%d", &a) == 1) { P->in_arg[k] = a; if (k + 1 > P->nin) P->nin = k + 1; }
        else if (sscanf(line, " out[%d] %159s", &k, nm) == 2 && k < MAXT && sscanf(nm, "serving_default_output_%d", &a) == 1) { P->out_arg[k] = a; if (k + 1 > P->nout) P->nout = k + 1; }
    }
    fclose(f);
    snprintf(path, sizeof path, "%s/%s", dir, name);
    if (!(P->prog = G.load(n->d, path)) || !(P->graph = G.bind(n->d, P->prog, NULL))) { fprintf(stderr, "lfm3npu: cannot load %s\n", path); return -1; }
    return 0;
}

static g6_buf *alloc_z(lfm3npu *n, size_t sz) {
    g6_buf *b = G.alloc(n->d, (sz + 63) & ~(size_t)63); if (b) { memset(b->host, 0, b->size); G.flush(b); } return b;
}
static int in_idx(const prog_t *P, int arg) { for (int k = 0; k < P->nin; k++) if (P->in_arg[k] == arg) return k; return -1; }
static int out_idx(const prog_t *P, int arg) { for (int k = 0; k < P->nout; k++) if (P->out_arg[k] == arg) return k; return -1; }

lfm3npu *lfm3npu_open(const char *dir) {
    if (load_lib()) return NULL;
    lfm3npu *n = calloc(1, sizeof *n);
    char path[1024]; snprintf(path, sizeof path, "%s/host.bin", dir);
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); free(n); return NULL; }
    fseek(f, 0, SEEK_END); n->host_size = ftell(f); fseek(f, 0, SEEK_SET);
    n->host = malloc(n->host_size);
    const size_t want = 8 + 4 * (1024 + 2016 * 4) + (size_t)LFM3NPU_NCB * LFM3NPU_NVOCAB * 1088 + (size_t)LFM3NPU_NCB * LFM3NPU_NVOCAB * 2176;
    if (fread(n->host, 1, n->host_size, f) != n->host_size || n->host_size != want || memcmp(n->host, "L3NH", 4)) {
        fprintf(stderr, "lfm3npu: bad %s (%zu bytes, want %zu)\n", path, n->host_size, want); fclose(f); free(n->host); free(n); return NULL;
    }
    fclose(f);
    uint8_t *p = (uint8_t *)n->host + 8;
    n->mask_embd = (float *)p; p += 4 * 1024; n->fsq = (float *)p; p += 4 * 2016 * 4;
    n->embd_q8 = p; p += (size_t)LFM3NPU_NCB * LFM3NPU_NVOCAB * 1088; n->oemb_q8 = p;

    if (!(n->d = G.open(6))) { fprintf(stderr, "lfm3npu: g6_open failed\n"); lfm3npu_close(n); return NULL; }
    if (load_prog(n, &n->dep, dir, "lfm3_depth") || load_prog(n, &n->cod, dir, "lfm3_codec")) { lfm3npu_close(n); return NULL; }
    if (n->dep.nin != 2 || n->dep.nout != 1 || n->cod.nin != 4 + NST || n->cod.nout != 1 + NST) {
        fprintf(stderr, "lfm3npu: unexpected program I/O (%d/%d, %d/%d)\n", n->dep.nin, n->dep.nout, n->cod.nin, n->cod.nout); lfm3npu_close(n); return NULL;
    }
    for (int a = 0; a < 2; a++) n->dep_in[a] = alloc_z(n, G.in_size(n->dep.graph, in_idx(&n->dep, a)));
    n->dep_out = alloc_z(n, G.out_size(n->dep.graph, 0));
    for (int a = 0; a < 4; a++) n->cod_in[a] = alloc_z(n, G.in_size(n->cod.graph, in_idx(&n->cod, a)));
    n->cod_feats = alloc_z(n, G.out_size(n->cod.graph, out_idx(&n->cod, 0)));
    for (int s = 0; s < NST; s++) {
        size_t sz = G.in_size(n->cod.graph, in_idx(&n->cod, 4 + s));
        if (sz != G.out_size(n->cod.graph, out_idx(&n->cod, 1 + s))) { fprintf(stderr, "lfm3npu: state %d size mismatch\n", s); lfm3npu_close(n); return NULL; }
        n->st[0][s] = alloc_z(n, sz); n->st[1][s] = alloc_z(n, sz);
    }
    if (G.in_size(n->dep.graph, in_idx(&n->dep, 0)) != 4 * LFM3NPU_NEMBD || G.out_size(n->dep.graph, 0) != 4 * LFM3NPU_NCB * LFM3NPU_NVOCAB ||
        G.out_size(n->cod.graph, out_idx(&n->cod, 0)) != 4 * LFM3NPU_NSTFT * LFM3NPU_NFEAT) {
        fprintf(stderr, "lfm3npu: unexpected tensor sizes\n"); lfm3npu_close(n); return NULL;
    }
    return n;
}

void lfm3npu_close(lfm3npu *n) {
    if (!n) return;
    if (G.buf_free) {
        g6_buf *all[] = { n->dep_in[0], n->dep_in[1], n->dep_out, n->cod_in[0], n->cod_in[1], n->cod_in[2], n->cod_in[3], n->cod_feats };
        for (size_t i = 0; i < sizeof all / sizeof *all; i++) if (all[i]) G.buf_free(all[i]);
        for (int k = 0; k < 2; k++) for (int s = 0; s < NST; s++) if (n->st[k][s]) G.buf_free(n->st[k][s]);
    }
    free(n->host); free(n);   // programs and the device live until exit (libnpu_g6 has no unload)
}

static void q8_row(const uint8_t *row, int ncols, float *out, int accumulate) {
    for (int b = 0; b < ncols / 32; b++, row += 34) {
        __fp16 dh; memcpy(&dh, row, 2); const float d = (float)dh; const int8_t *q = (const int8_t *)(row + 2);
        for (int j = 0; j < 32; j++) { const float v = d * q[j]; if (accumulate) out[b * 32 + j] += v; else out[b * 32 + j] = v; }
    }
}

static int run(lfm3npu *n, prog_t *P, g6_buf **in_by_arg, g6_buf **out_by_arg) {
    g6_buf *in[MAXT], *out[MAXT];
    for (int k = 0; k < P->nin; k++) in[k] = in_by_arg[P->in_arg[k]];
    for (int k = 0; k < P->nout; k++) out[k] = out_by_arg[P->out_arg[k]];
    void *rq = G.submit(n->d, P->graph, in, P->nin, out, P->nout);
    return (!rq || G.wait(rq)) ? -1 : 0;
}

int lfm3npu_depth(lfm3npu *n, const float *h, const int32_t *codes, float *logits) {
    const double t0 = now_ms();
    memcpy(n->dep_in[0]->host, h, 4 * LFM3NPU_NEMBD);
    float *tm = n->dep_in[1]->host;
    for (int i = 0; i < LFM3NPU_NCB; i++) {
        if (codes[i] >= 0 && codes[i] < LFM3NPU_NVOCAB) q8_row(n->embd_q8 + ((size_t)i * LFM3NPU_NVOCAB + codes[i]) * 1088, 1024, tm + i * 1024, 0);
        else memcpy(tm + i * 1024, n->mask_embd, 4 * 1024);
    }
    G.flush(n->dep_in[0]); G.flush(n->dep_in[1]);
    g6_buf *out[1] = { n->dep_out };
    if (run(n, &n->dep, n->dep_in, out)) { fprintf(stderr, "lfm3npu: depth run failed\n"); return -1; }
    G.inval(n->dep_out);
    memcpy(logits, n->dep_out->host, 4 * LFM3NPU_NCB * LFM3NPU_NVOCAB);
    n->t_dep += now_ms() - t0; n->n_dep++;
    return 0;
}

void lfm3npu_feedback(lfm3npu *n, const int32_t *codes, float *fb) {
    memset(fb, 0, 4 * LFM3NPU_NEMBD);
    for (int i = 0; i < LFM3NPU_NCB; i++)
        q8_row(n->oemb_q8 + ((size_t)i * LFM3NPU_NVOCAB + codes[i]) * 2176, LFM3NPU_NEMBD, fb, 1);
}

void lfm3npu_codec_reset(lfm3npu *n) {
    for (int k = 0; k < 2; k++) for (int s = 0; s < NST; s++) { memset(n->st[k][s]->host, 0, n->st[k][s]->size); G.flush(n->st[k][s]); }
    n->cur = 0; n->base = 0;
}

int lfm3npu_codec(lfm3npu *n, const int32_t *codes, float *feats) {
    const double t0 = now_ms();
    float *q48 = n->cod_in[0]->host, *rc = n->cod_in[1]->host, *rs = n->cod_in[2]->host, *mk = n->cod_in[3]->host;
    for (int i = 0; i < LFM3NPU_NCB; i++) { const int c = codes[i] < 0 ? 0 : codes[i] > 2015 ? 2015 : codes[i]; memcpy(q48 + 4 * i, n->fsq + 4 * c, 16); }
    for (int i = 0; i < LFM3NPU_NSTFT; i++)
        for (int k = 0; k < HD / 2; k++) {
            const double a = (double)(n->base + i) * pow(1e6, -2.0 * k / HD);
            rc[i * (HD / 2) + k] = (float)cos(a); rs[i * (HD / 2) + k] = (float)sin(a);
        }
    for (int q = 0; q < LFM3NPU_NSTFT; q++)
        for (int j = 0; j < NKEYS; j++)   // key j holds position base - PREFIX + j; window of 30 ending at the query
            mk[q * NKEYS + j] = (j >= q && j <= q + PREFIX && n->base - PREFIX + j >= 0) ? 0.0f : NEG;
    for (int a = 0; a < 4; a++) G.flush(n->cod_in[a]);
    g6_buf *in[4 + NST], *out[1 + NST];
    for (int a = 0; a < 4; a++) in[a] = n->cod_in[a];
    out[0] = n->cod_feats;
    for (int s = 0; s < NST; s++) { in[4 + s] = n->st[n->cur][s]; out[1 + s] = n->st[n->cur ^ 1][s]; }
    if (run(n, &n->cod, in, out)) { fprintf(stderr, "lfm3npu: codec run failed\n"); return -1; }
    G.inval(n->cod_feats);
    memcpy(feats, n->cod_feats->host, 4 * LFM3NPU_NSTFT * LFM3NPU_NFEAT);
    n->cur ^= 1; n->base += LFM3NPU_NSTFT;
    n->t_cod += now_ms() - t0; n->n_cod++;
    return 0;
}

void lfm3npu_stats(const lfm3npu *n, double *dm, int *dc, double *cm, int *cc) {
    if (dm) *dm = n->t_dep; if (dc) *dc = n->n_dep; if (cm) *cm = n->t_cod; if (cc) *cc = n->n_cod;
}
