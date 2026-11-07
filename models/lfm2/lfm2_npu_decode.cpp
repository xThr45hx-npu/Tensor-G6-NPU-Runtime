// lfm2_npu_decode — native LFM2.5-8B-A1B decode with every weight matmul on the G6 NPU (libnpu_g6).
// Same math as the Python prototype (llmc/npu_runner.py). CPU: BF16 embedding row, RMSNorms, q/k norm + RoPE,
// KV-cache row writes + mask, router (sigmoid + bias, top-4), expert-input rotation (FWHT), combine, argmax.
// Run as root:
//   G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6 LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:$PREFIX/lib \
//   lfm2_npu_decode <progdir> <aux.g6pk> <embed.bf16.bin> <expert blob dir> <expert prog dir> <tokens file|-> <n_gen> <out prefix>
// Writes <prefix>.tokens (generated ids) and <prefix>.logits.f32 (float32 [steps][128000]).
#include "npu_g6.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static const int D = 2048, NH = 32, NKV = 8, HD = 64, NE = 32, TOPK = 4, NL = 24, VOC = 128000, HEADN = 32000, NHEAD = 4;
static const float EPS = 1e-5f;
static const double BASE = 5000000.0;
static bool is_attn(int L) { return L == 2 || L == 6 || L == 10 || L == 14 || L == 18 || L == 21; }
static void die(const char *m) { fprintf(stderr, "lfm2_npu_decode: %s\n", m); exit(1); }

// ---- G6PK aux pack (tools/pack_lfm2_aux.py)
struct Pack {
  std::map<std::string, std::vector<float>> t;
  void load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) die("open aux pack");
    char mg[4]; uint32_t ver = 0, n = 0; if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "G6PK", 4) || fread(&ver, 4, 1, f) != 1 || fread(&n, 4, 1, f) != 1) die("bad pack header");
    struct E { char name[48]; uint32_t dt, count; uint64_t off; };
    std::vector<E> es(n); if (fread(es.data(), sizeof(E), n, f) != n) die("bad pack table");
    for (auto &e : es) {
      std::vector<float> v(e.count); fseek(f, (long)e.off, SEEK_SET); if (fread(v.data(), 4, e.count, f) != e.count) die("short pack");
      t[std::string(e.name, strnlen(e.name, 48))] = std::move(v);
    }
    fclose(f);
  }
  bool has(const std::string &n) const { return t.count(n) > 0; }
  float m(const std::string &n) { return get(n, 1)[0]; }
  const float *get(const std::string &n, size_t cnt) {
    auto it = t.find(n); if (it == t.end() || it->second.size() != cnt) { fprintf(stderr, "pack entry %s\n", n.c_str()); die("missing/size"); }
    return it->second.data();
  }
};

// ---- timing
static double T_WAIT, T_SUBMIT, T_FLUSH, T_INVAL;
static g6_dev *DEV;
struct Prog { g6_prog *p = nullptr; void *g = nullptr; std::vector<g6_buf *> in, out; };
static Prog load_prog(const std::string &dir, g6_buf *p1 = nullptr) {
  Prog P; P.p = g6_load(DEV, dir.c_str()); if (!P.p) die(dir.c_str());
  P.g = p1 ? g6_bind_buf(DEV, P.p, p1) : g6_bind(DEV, P.p, nullptr); if (!P.g) die(dir.c_str());
  int no = g6_num_outputs(P.g);
  for (int i = 0; i < 8; ++i) { size_t n = g6_in_size(P.g, i); if (!n) break; P.in.push_back(g6_alloc(DEV, n)); }
  for (int i = 0; i < no; ++i) P.out.push_back(g6_alloc(DEV, g6_out_size(P.g, i)));
  return P;
}
static void flush(g6_buf *b) { double a = g6_now_ms(); if (g6_flush(b)) die("flush"); T_FLUSH += g6_now_ms() - a; }
static void inval(g6_buf *b) { double a = g6_now_ms(); if (g6_invalidate(b)) die("invalidate"); T_INVAL += g6_now_ms() - a; }
static void *submit(Prog &P, g6_buf **in, int nin, g6_buf **out, int nout) {
  double a = g6_now_ms(); void *r = g6_submit(DEV, P.g, in, nin, out, nout); T_SUBMIT += g6_now_ms() - a; if (!r) die("submit"); return r;
}
static void wait(void *r) { double a = g6_now_ms(); if (g6_wait(r)) die("wait"); T_WAIT += g6_now_ms() - a; }
static void run(Prog &P) { wait(submit(P, P.in.data(), (int)P.in.size(), P.out.data(), (int)P.out.size())); }

// ---- CPU math (matches the numpy prototype)
static void rms(const float *x, const float *w, float *y, int n) {
  double s = 0; for (int i = 0; i < n; ++i) s += (double)x[i] * x[i];
  double d = std::sqrt(s / n + EPS); for (int i = 0; i < n; ++i) y[i] = (float)(x[i] / d) * w[i];
}
static void q16(const float *x, float s, int16_t *q, int n) {
  for (int i = 0; i < n; ++i) { float r = nearbyintf(x[i] / s); q[i] = (int16_t)std::max(-32767.f, std::min(32767.f, r)); }
}
// int8 hi/lo rows through one int8 weight copy: x ~ s (hi + lo / 128). Static: s given. Dynamic: s = max|x| / 127.
static float hilo(const float *x, float s, int8_t *q2, int n) {
  if (s <= 0) { float m = 0; for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i])); s = (m > 0 ? m : 1.f) / 127.f; }
  for (int i = 0; i < n; ++i) {
    float hi = std::max(-127.f, std::min(127.f, nearbyintf(x[i] / s))), lo = nearbyintf((x[i] - hi * s) * 128.f / s);
    q2[i] = (int8_t)hi; q2[n + i] = (int8_t)std::max(-127.f, std::min(127.f, lo));
  }
  return s;
}
static void comb(const int16_t *y2, float osc2, float mul, float *y, int n) {     // y = mul * osc2 * (row0 + row1 / 128)
  const float k = mul * osc2; for (int i = 0; i < n; ++i) y[i] = k * (y2[i] + y2[n + i] * (1.f / 128.f));
}
static void rope(float *h, int pos) {                       // NEOX, one head of HD
  for (int i = 0; i < HD / 2; ++i) {
    double a = pos * std::pow(BASE, -(2.0 * i) / HD); float c = (float)std::cos(a), s = (float)std::sin(a);
    float x1 = h[i], x2 = h[i + HD / 2]; h[i] = x1 * c - x2 * s; h[i + HD / 2] = x2 * c + x1 * s;
  }
}
static void fwht(const float *x, const float *d1, float *v) {   // R1 x = H2048 (d1 * x) / sqrt(2048), Sylvester order
  for (int i = 0; i < D; ++i) v[i] = x[i] * d1[i];
  for (int h = 1; h < D; h <<= 1)
    for (int b = 0; b < D; b += 2 * h)
      for (int j = b; j < b + h; ++j) { float a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
  const float k = (float)(1.0 / std::sqrt((double)D)); for (int i = 0; i < D; ++i) v[i] *= k;
}

int main(int argc, char **argv) {
  if (argc < 9) die("usage: <progdir> <aux.g6pk> <embed.bf16.bin> <expert blob dir> <expert prog dir> <tokens|-> <n_gen> <out prefix>");
  std::string pd = argv[1], bd = argv[4], exd = argv[5], pre = argv[8]; int n_gen = atoi(argv[7]);
  Pack A; A.load(argv[2]); const int C = (int)A.get("C", 1)[0];
  int fd = open(argv[3], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) die("embedding file");
  if ((size_t)st.st_size != (size_t)VOC * D * 2) die("embedding size");
  const uint16_t *emb = (const uint16_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); if (emb == MAP_FAILED) die("mmap embedding");
  DEV = g6_open(6); if (!DEV) die("g6_open");
  double t0 = g6_now_ms();
  std::map<int, Prog> CV, QKV, AT, DN; Prog HP[NHEAD];
  for (int L = 0; L < NL; ++L) {
    if (is_attn(L)) { QKV[L] = load_prog(pd + "/sp_qkv" + std::to_string(L)); AT[L] = load_prog(pd + "/sp_attn" + std::to_string(L)); }
    else CV[L] = load_prog(pd + "/sp_conv" + std::to_string(L));
  }
  for (int L = 0; L < 2; ++L) DN[L] = load_prog(pd + "/sp_dense" + std::to_string(L));
  for (int j = 0; j < NHEAD; ++j) HP[j] = load_prog(pd + "/sp_head" + std::to_string(j));
  std::vector<g6_buf *> blob((size_t)NL * NE, nullptr);
  for (int L = 2; L < NL; ++L) for (int e = 0; e < NE; ++e) {
    std::string fn = bd + "/L" + std::to_string(L) + "_e" + std::to_string(e) + ".p1"; FILE *f = fopen(fn.c_str(), "rb"); if (!f) die(fn.c_str());
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); g6_buf *b = g6_alloc(DEV, n); if (!b) die("alloc blob");
    if (fread(b->host, 1, n, f) != (size_t)n) die("read blob"); fclose(f); if (g6_flush(b)) die("flush blob"); blob[L * NE + e] = b;
  }
  Prog EX = load_prog(exd, blob[2 * NE + 0]); g6_buf *ey[TOPK] = {EX.out[0]}; for (int i = 1; i < TOPK; ++i) ey[i] = g6_alloc(DEV, EX.out[0]->size);
  fprintf(stderr, "loaded programs + %d expert blobs in %.0f ms\n", 22 * NE, g6_now_ms() - t0);
  // conv state: 3 rotating buffers per layer (st0, st1, bx out); device-written, CPU never reads them
  std::map<int, std::vector<g6_buf *>> CS;
  for (auto &kv : CV) { auto &P = kv.second; CS[kv.first] = {P.in[1], P.in[2], P.out[1]};
    for (g6_buf *b : CS[kv.first]) { memset(b->host, 0, b->size); flush(b); } }
  for (auto &kv : AT) { auto &P = kv.second; memset(P.in[1]->host, 0, P.in[1]->size); memset(P.in[2]->host, 0, P.in[2]->size);
    float *m = (float *)P.in[3]->host; for (int i = 0; i < C; ++i) m[i] = -1e9f; for (int i = 1; i < 4; ++i) flush(P.in[i]); }
  const float *d1 = A.get("d1", D), *fnorm = A.get("fnorm", D);
  const float *OPN[NL], *FFN[NL], *SC[NL], *DSC[2], *HSC[NHEAD], *WR[NL], *BR[NL], *QN[NL], *KN[NL];   // resolved once
  for (int L = 0; L < NL; ++L) {
    std::string l = std::to_string(L); OPN[L] = A.get("opn." + l, D); FFN[L] = A.get("ffn." + l, D);
    SC[L] = is_attn(L) ? A.get("scale.attn." + l, 8) : A.get("scale.conv." + l, 2);
    if (is_attn(L)) { QN[L] = A.get("qn." + l, HD); KN[L] = A.get("kn." + l, HD); }
    if (L >= 2) { WR[L] = A.get("router.w." + l, NE * D); BR[L] = A.get("router.b." + l, NE); }
  }
  for (int L = 0; L < 2; ++L) DSC[L] = A.get("scale.dense." + std::to_string(L), 2);
  const bool HL = A.has("hilo"); float X8[NL] = {0}, Q2[NL] = {0}, K2[NL] = {0}, V2[NL] = {0}, DX8[2] = {0}, HO2[NHEAD] = {0};
  if (HL) {
    for (int L = 0; L < NL; ++L) { std::string l = std::to_string(L);
      if (is_attn(L)) { Q2[L] = A.m("m.attn" + l + ".q2"); K2[L] = A.m("m.attn" + l + ".k2"); V2[L] = A.m("m.attn" + l + ".v2"); } else X8[L] = A.m("m.conv" + l + ".x8"); }
    for (int L = 0; L < 2; ++L) DX8[L] = A.m("m.dense" + std::to_string(L) + ".x8");
    for (int j = 0; j < NHEAD; ++j) HO2[j] = A.m("m.head" + std::to_string(j) + ".o2");
  }
  fprintf(stderr, "programs: %s\n", HL ? "int8 hi/lo inputs" : "int16 inputs");
  for (int j = 0; j < NHEAD; ++j) HSC[j] = A.get("scale.head." + std::to_string(j), 2);
  std::vector<float> h(D), xn(D), fn(D), o(D), f(D), xr(D), q(NH * HD), k(NKV * HD), v(NKV * HD), logits(VOC), pr(NE), sel(NE);
  int pos = 0;
  auto step = [&](int tok) {
    for (int i = 0; i < D; ++i) { uint32_t u = (uint32_t)emb[(size_t)tok * D + i] << 16; memcpy(&h[i], &u, 4); }
    for (int L = 0; L < NL; ++L) {
      rms(h.data(), OPN[L], xn.data(), D);
      if (!is_attn(L)) {
        Prog &P = CV[L]; const float *sc = SC[L]; auto &S = CS[L];
        if (HL) hilo(xn.data(), X8[L], (int8_t *)P.in[0]->host, D); else q16(xn.data(), sc[0], (int16_t *)P.in[0]->host, D);
        flush(P.in[0]);
        g6_buf *ins[3] = {P.in[0], S[0], S[1]}, *outs[2] = {P.out[0], S[2]}; wait(submit(P, ins, 3, outs, 2));
        inval(P.out[0]); const int16_t *oq = (const int16_t *)P.out[0]->host; for (int i = 0; i < D; ++i) o[i] = oq[i] * sc[1];
        g6_buf *t = S[0]; S[0] = S[1]; S[1] = S[2]; S[2] = t;                  // st0 <- st1, st1 <- bx, free -> next bx
      } else {
        Prog &P = QKV[L], &B = AT[L]; const float *sc = SC[L], *qn = QN[L], *kn = KN[L];
        float xm = 0;
        if (HL) xm = 127.f * hilo(xn.data(), 0.f, (int8_t *)P.in[0]->host, D); else q16(xn.data(), sc[0], (int16_t *)P.in[0]->host, D);
        flush(P.in[0]); run(P);
        for (int i = 0; i < 3; ++i) inval(P.out[i]);
        const int16_t *qq = (const int16_t *)P.out[0]->host, *kq = (const int16_t *)P.out[1]->host, *vq = (const int16_t *)P.out[2]->host;
        if (HL) { comb(qq, Q2[L], xm, q.data(), NH * HD); comb(kq, K2[L], xm, k.data(), NKV * HD); comb(vq, V2[L], xm, v.data(), NKV * HD); }
        else {
          for (int i = 0; i < NH * HD; ++i) q[i] = qq[i] * sc[1];
          for (int i = 0; i < NKV * HD; ++i) { k[i] = kq[i] * sc[2]; v[i] = vq[i] * sc[3]; }
        }
        float tmp[HD];
        for (int hh = 0; hh < NH; ++hh) { rms(&q[hh * HD], qn, tmp, HD); memcpy(&q[hh * HD], tmp, sizeof tmp); rope(&q[hh * HD], pos); }
        for (int hh = 0; hh < NKV; ++hh) { rms(&k[hh * HD], kn, tmp, HD); memcpy(&k[hh * HD], tmp, sizeof tmp); rope(&k[hh * HD], pos); }
        q16(q.data(), sc[4], (int16_t *)B.in[0]->host, NH * HD);
        int16_t *Kc = (int16_t *)B.in[1]->host, *Vc = (int16_t *)B.in[2]->host;
        for (int hh = 0; hh < NKV; ++hh) { q16(&k[hh * HD], sc[5], Kc + ((size_t)hh * C + pos) * HD, HD); q16(&v[hh * HD], sc[6], Vc + ((size_t)hh * C + pos) * HD, HD); }
        ((float *)B.in[3]->host)[pos] = 0.f;
        for (int i = 0; i < 4; ++i) flush(B.in[i]);
        run(B); inval(B.out[0]); const int16_t *oq = (const int16_t *)B.out[0]->host; for (int i = 0; i < D; ++i) o[i] = oq[i] * sc[7];
      }
      for (int i = 0; i < D; ++i) h[i] += o[i];
      rms(h.data(), FFN[L], fn.data(), D);
      if (L < 2) {
        Prog &P = DN[L]; const float *sc = DSC[L];
        if (HL) hilo(fn.data(), DX8[L], (int8_t *)P.in[0]->host, D); else q16(fn.data(), sc[0], (int16_t *)P.in[0]->host, D);
        flush(P.in[0]); run(P); inval(P.out[0]);
        const int16_t *oq = (const int16_t *)P.out[0]->host; for (int i = 0; i < D; ++i) f[i] = oq[i] * sc[1];
      } else {
        const float *Wr = WR[L], *br = BR[L];
        for (int e = 0; e < NE; ++e) { float s = 0; const float *w = Wr + (size_t)e * D; for (int i = 0; i < D; ++i) s += w[i] * fn[i]; pr[e] = 1.f / (1.f + std::exp(-s)); sel[e] = pr[e] + br[e]; }
        int top[TOPK]; std::vector<int> idx(NE); for (int e = 0; e < NE; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
        float ws = 0; for (int i = 0; i < TOPK; ++i) { top[i] = idx[i]; ws += pr[top[i]]; } ws = std::max(ws, 6.103515625e-5f);
        fwht(fn.data(), d1, (float *)EX.in[0]->host); flush(EX.in[0]);
        void *rq[TOPK];
        for (int i = 0; i < TOPK; ++i) { if (g6_set_param(EX.g, 1, blob[L * NE + top[i]])) die("set_param"); g6_buf *ob[1] = {ey[i]}; rq[i] = submit(EX, EX.in.data(), 1, ob, 1); }
        std::fill(f.begin(), f.end(), 0.f);
        for (int i = 0; i < TOPK; ++i) { wait(rq[i]); inval(ey[i]); const float *y = (const float *)ey[i]->host; float w = pr[top[i]] / ws; for (int j = 0; j < D; ++j) f[j] += w * y[j]; }
      }
      for (int i = 0; i < D; ++i) h[i] += f[i];
    }
    rms(h.data(), fnorm, xn.data(), D); void *rq[NHEAD]; float hm = 0;
    for (int j = 0; j < NHEAD; ++j) { const float *sc = HSC[j];
      if (HL) hm = 127.f * hilo(xn.data(), 0.f, (int8_t *)HP[j].in[0]->host, D); else q16(xn.data(), sc[0], (int16_t *)HP[j].in[0]->host, D);
      flush(HP[j].in[0]);
      rq[j] = submit(HP[j], HP[j].in.data(), 1, HP[j].out.data(), 1); }
    for (int j = 0; j < NHEAD; ++j) { wait(rq[j]); inval(HP[j].out[0]); const float *sc = HSC[j];
      const int16_t *oq = (const int16_t *)HP[j].out[0]->host;
      if (HL) comb(oq, HO2[j], hm, &logits[(size_t)j * HEADN], HEADN); else for (int i = 0; i < HEADN; ++i) logits[(size_t)j * HEADN + i] = oq[i] * sc[1]; }
    ++pos;
    int best = 0; for (int i = 1; i < VOC; ++i) if (logits[i] > logits[best]) best = i; return best;
  };
  std::vector<int> toks;
  if (strcmp(argv[6], "-")) { FILE *tf = fopen(argv[6], "r"); if (!tf) die("tokens file"); int t; while (fscanf(tf, "%d", &t) == 1) toks.push_back(t); fclose(tf); }
  FILE *lf = fopen((pre + ".logits.f32").c_str(), "wb"); if (!lf) die("logits out");
  std::vector<double> tms, hostms, waitms; std::vector<int> gen; int nxt = 1;
  auto timed = [&](int tok) {
    T_WAIT = T_SUBMIT = T_FLUSH = T_INVAL = 0; double a = g6_now_ms(); int r = step(tok); double t = g6_now_ms() - a;
    tms.push_back(t); waitms.push_back(T_WAIT); hostms.push_back(t - T_WAIT - T_SUBMIT - T_FLUSH - T_INVAL);
    fwrite(logits.data(), 4, VOC, lf); return r;
  };
  for (int t : toks) nxt = timed(t);
  for (int g = 0; g < n_gen; ++g) { gen.push_back(nxt); nxt = timed(nxt); }
  gen.push_back(nxt); fclose(lf);
  FILE *of = fopen((pre + ".tokens").c_str(), "w"); for (size_t i = 0; i < gen.size(); ++i) fprintf(of, "%s%d", i ? " " : "", gen[i]); fclose(of);
  auto med = [](std::vector<double> v) { if (v.size() > 2) v.erase(v.begin(), v.begin() + 2); std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
  auto mn = [](std::vector<double> v) { if (v.size() > 2) v.erase(v.begin(), v.begin() + 2); return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); };
  printf("steps %zu: ms/token median %.1f best %.1f | NPU wait median %.1f | host CPU median %.2f | generated", tms.size(), med(tms), mn(tms), med(waitms), med(hostms));
  for (size_t i = 0; i < gen.size() && i < 16; ++i) printf(" %d", gen[i]); printf("\n");
  return 0;
}
