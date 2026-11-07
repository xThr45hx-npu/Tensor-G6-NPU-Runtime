// turbo3 KV flash-attention test (llama/patches/turbo3-cpu-fast.patch): correctness vs a double-precision reference
// attention over the decoded KV + timing, CPU backend only, no model. Env: TAIL=n masks n unused cells, KVF16=1 uses f16 KV,
// MICRO=1 prints per-row decode/dot costs.   fa_turbo3_test <n_threads> <N> <n_kv> [reps]
// Build: clang++ -std=c++17 -O2 -I<llama.cpp>/ggml/include fa_turbo3_test.cpp <build>/ggml/src/libggml-cpu.a <build>/ggml/src/libggml-base.a -fopenmp -lm -ldl
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
static const float C3[8] = {-0.190207f, -0.118786f, -0.066822f, -0.021663f, 0.021663f, 0.066822f, 0.118786f, 0.190207f};
struct blk3 { ggml_fp16_t norm; uint8_t qs[32]; uint8_t signs[16]; };
static void ref_decode(const blk3 * b, float * y) {   // scalar decode (the original stub)
  float n = ggml_fp16_to_fp32(b->norm);
  for (int j = 0; j < 128; j++) { int idx = ((b->qs[j/4] >> ((j%4)*2)) & 3) | (((b->signs[j/8] >> (j%8)) & 1) << 2); y[j] = C3[idx] * n; }
}
int main(int argc, char ** argv) {
  const int nth = atoi(argv[1]), N = atoi(argv[2]), NKV = atoi(argv[3]), reps = argc > 4 ? atoi(argv[4]) : 3;
  const int D = 128, H = 32, HKV = 8;
  std::mt19937 rng(42); std::normal_distribution<float> nd(0, 1);
  size_t mem = (size_t)D*N*H*4*2 + (size_t)NKV*HKV*50*2 + (size_t)NKV*N*2 + (size_t)NKV*HKV*D*4*2 + (size_t)NKV*HKV*D*2*2 + (64<<20);
  ggml_init_params ip = { mem, nullptr, false }; ggml_context * ctx = ggml_init(ip);
  ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1);
  ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_TURBO3_0, D, NKV, HKV, 1);
  ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_TURBO3_0, D, NKV, HKV, 1);
  ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, N, 1, 1);
  for (int64_t i = 0; i < ggml_nelements(q); i++) ((float *) q->data)[i] = nd(rng) * 0.5f;
  std::vector<float> row(D);
  auto * tt = ggml_get_type_traits(GGML_TYPE_TURBO3_0);
  for (ggml_tensor * t : {k, v}) for (int r = 0; r < NKV * HKV; r++) { for (auto & x : row) x = nd(rng); tt->from_float_ref(row.data(), (char *) t->data + (size_t)r * t->nb[1], D); }
  const int TAIL = getenv("TAIL") ? atoi(getenv("TAIL")) : 0;   // unused KV cells at the end (masked), like a real cache
  auto vis = [&](int i, int j) { return j < NKV - TAIL && j <= NKV - TAIL - N + i; };
  for (int i = 0; i < N; i++) for (int j = 0; j < NKV; j++) ((ggml_fp16_t *) m->data)[(size_t)i*NKV + j] = ggml_fp32_to_fp16(vis(i, j) ? 0.0f : -INFINITY);
  // 1) decode: ggml to_float vs scalar stub, bit-exact
  std::vector<float> Kd((size_t)NKV*HKV*D), Vd(Kd.size()); size_t ndiff = 0;
  for (int r = 0; r < NKV * HKV; r++) {
    tt->to_float((char *) k->data + (size_t)r * k->nb[1], &Kd[(size_t)r*D], D); tt->to_float((char *) v->data + (size_t)r * v->nb[1], &Vd[(size_t)r*D], D);
    float ref[128]; ref_decode((const blk3 *)((char *) k->data + (size_t)r * k->nb[1]), ref); ndiff += memcmp(ref, &Kd[(size_t)r*D], sizeof ref) != 0;
  }
  printf("decode: %zu/%d rows differ from scalar stub (bit-exact check)\n", ndiff, NKV*HKV);
  // 2) vec_dot vs double
  { auto * tc = ggml_get_type_traits_cpu(GGML_TYPE_TURBO3_0); double maxrel = 0;
    for (int r = 0; r < 256 && r < N * H; r++) { float s; const float * y = (const float *) q->data + (size_t)r * D; tc->vec_dot(D, &s, 0, (char *) k->data + (size_t)r * k->nb[1], 0, y, 0, 1);
      double d = 0, a = 0; for (int j = 0; j < D; j++) { d += (double) Kd[(size_t)r*D + j] * y[j]; a += fabs((double) Kd[(size_t)r*D + j] * y[j]); } maxrel = fmax(maxrel, fabs(s - d) / a); }
    printf("vec_dot: max |err| / sum|terms| = %.2e over 256 rows\n", maxrel); }
  if (getenv("KVF16")) {   // same values as f16 K/V (to compare the f16 tiled path)
    ggml_tensor * k16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, HKV, 1), * v16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, HKV, 1);
    for (size_t i = 0; i < Kd.size(); i++) { ((ggml_fp16_t *) k16->data)[i] = ggml_fp32_to_fp16(Kd[i]); ((ggml_fp16_t *) v16->data)[i] = ggml_fp32_to_fp16(Vd[i]); }
    k = k16; v = v16;
  }
  if (getenv("MICRO")) {   // per-row costs: decode, fused dot, f32 dot+mad
    auto * tc = ggml_get_type_traits_cpu(GGML_TYPE_TURBO3_0); const int R = NKV * HKV; std::vector<float> buf(D); float acc = 0;
    auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < R; r++) { tt->to_float((char *) k->data + (size_t)r * k->nb[1], buf.data(), D); acc += buf[5]; }
    auto t1 = std::chrono::steady_clock::now(); for (int r = 0; r < R; r++) { float s; tc->vec_dot(D, &s, 0, (char *) k->data + (size_t)r * k->nb[1], 0, (const float *) q->data, 0, 1); acc += s; }
    auto t2 = std::chrono::steady_clock::now(); for (int r = 0; r < R; r++) { float s = 0; const float * kr = &Kd[(size_t)r*D]; const float * qq = (const float *) q->data; for (int c = 0; c < D; c++) s += kr[c]*qq[c]; acc += s; }
    auto t3 = std::chrono::steady_clock::now();
    auto ns = [&](auto a, auto b) { return std::chrono::duration<double>(b - a).count() * 1e9 / R; };
    printf("per 128-row: decode %.1f ns, fused dot %.1f ns, f32 dot %.1f ns (acc %g)\n", ns(t0,t1), ns(t1,t2), ns(t2,t3), acc);
  }
  const float scale = 1.0f / 8.0f;
  ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f); ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
  ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, out);
  double best = 1e30;
  for (int it = 0; it < reps; it++) { auto t0 = std::chrono::steady_clock::now(); ggml_graph_compute_with_ctx(ctx, gf, nth);
    best = fmin(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
  // 3) reference attention (double) on sampled rows
  double maxerr = 0, maxref = 0; int checked = 0;
  for (int i = 0; i < N; i += (N > 16 ? N / 16 : 1)) for (int h = 0; h < H; h += 3) {
    const float * qq = (const float *) q->data + ((size_t)h * N + i) * D; const int hk = h / (H / HKV);
    std::vector<double> s(NKV); double mx = -1e300;
    for (int j = 0; j < NKV; j++) { if (!vis(i, j)) { s[j] = -1e300; continue; } double d = 0; for (int c = 0; c < D; c++) d += (double) qq[c] * Kd[((size_t)hk * NKV + j) * D + c]; s[j] = d * scale; mx = fmax(mx, s[j]); }
    double sum = 0; std::vector<double> o(D, 0.0);
    for (int j = 0; j < NKV; j++) { if (s[j] <= -1e299) continue; double w = exp(s[j] - mx); sum += w; for (int c = 0; c < D; c++) o[c] += w * Vd[((size_t)hk * NKV + j) * D + c]; }
    const float * got = (const float *) out->data + ((size_t)i * H + h) * D;
    for (int c = 0; c < D; c++) { maxerr = fmax(maxerr, fabs(got[c] - o[c] / sum)); maxref = fmax(maxref, fabs(o[c] / sum)); }
    checked++;
  }
  printf("FA N=%d n_kv=%d threads=%d: %.1f ms (best of %d) | max abs err %.2e (max |out| %.2e) over %d (row,head)\n", N, NKV, nth, best * 1e3, reps, maxerr, maxref, checked);
  ggml_free(ctx); return 0;
}
