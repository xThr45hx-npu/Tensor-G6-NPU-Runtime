// lfm3_npu.h — LFM3-Omni speech generator on the Tensor G6 NPU: the depthformer MaskGIT pass and the liquid-codec
// frame step as two compiled programs (libnpu_g6, loaded with dlopen), plus the host-side tables (code/feedback
// embeddings, FSQ levels) from host.bin. The backbone stays in llama.cpp. Run as root (NPU device).
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LFM3NPU_NCB    12      // codebooks per frame
#define LFM3NPU_NVOCAB 2017    // codes per codebook incl. end-of-audio (2016)
#define LFM3NPU_NEMBD  2048    // backbone hidden size
#define LFM3NPU_NSTFT  6       // STFT frames per codec frame
#define LFM3NPU_NFEAT  1282    // 2 * 641 bins: log magnitude, then phase
typedef struct lfm3npu lfm3npu;
// dir holds lfm3_depth/ and lfm3_codec/ (split programs + io.txt) and host.bin; NULL on failure (reason on stderr)
lfm3npu *lfm3npu_open(const char *dir);
void lfm3npu_close(lfm3npu *n);
// one depthformer pass: h [2048] + codes [12] (-1 = masked) -> logits [12][2017]
int lfm3npu_depth(lfm3npu *n, const float *h, const int32_t *codes, float *logits);
// feedback embedding of a complete frame: sum of the 12 code rows -> fb [2048] (host, exact)
void lfm3npu_feedback(lfm3npu *n, const int32_t *codes, float *fb);
// one codec frame (12 codes in 0..2015) -> feats [6][1282]; the conv taps and attention window stay on the NPU
int lfm3npu_codec(lfm3npu *n, const int32_t *codes, float *feats);
void lfm3npu_codec_reset(lfm3npu *n);
// cumulative ms in depth / codec calls and call counts
void lfm3npu_stats(const lfm3npu *n, double *depth_ms, int *depth_calls, double *codec_ms, int *codec_calls);
#ifdef __cplusplus
}
#endif
