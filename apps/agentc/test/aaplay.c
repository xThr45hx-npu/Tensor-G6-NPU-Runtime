/* aaplay FILE.wav — play 16-bit mono/stereo PCM WAV through AAudio (blocking writes). Test for agentc voice output. */
#include <aaudio/AAudio.h>
#include <dlfcn.h>
/* Termux targets API 24; AAudio is API 26 -> resolve from the system lib at runtime */
#define AA(ret, name, args) static ret (*p_##name) args;
AA(aaudio_result_t, AAudio_createStreamBuilder, (AAudioStreamBuilder **))
AA(void, AAudioStreamBuilder_setDirection, (AAudioStreamBuilder *, aaudio_direction_t))
AA(void, AAudioStreamBuilder_setSampleRate, (AAudioStreamBuilder *, int32_t))
AA(void, AAudioStreamBuilder_setChannelCount, (AAudioStreamBuilder *, int32_t))
AA(void, AAudioStreamBuilder_setFormat, (AAudioStreamBuilder *, aaudio_format_t))
AA(void, AAudioStreamBuilder_setPerformanceMode, (AAudioStreamBuilder *, aaudio_performance_mode_t))
AA(aaudio_result_t, AAudioStreamBuilder_openStream, (AAudioStreamBuilder *, AAudioStream **))
AA(aaudio_result_t, AAudioStreamBuilder_delete, (AAudioStreamBuilder *))
AA(const char *, AAudio_convertResultToText, (aaudio_result_t))
AA(int32_t, AAudioStream_getSampleRate, (AAudioStream *))
AA(int32_t, AAudioStream_getChannelCount, (AAudioStream *))
AA(int32_t, AAudioStream_getFramesPerBurst, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_requestStart, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_requestStop, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_close, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_write, (AAudioStream *, const void *, int32_t, int64_t))
static int aa_load(void) {
  void *h = dlopen("libaaudio.so", RTLD_NOW); if (!h) return -1;
#define L(name) if (!(p_##name = dlsym(h, #name))) return -1;
  L(AAudio_createStreamBuilder) L(AAudioStreamBuilder_setDirection) L(AAudioStreamBuilder_setSampleRate)
  L(AAudioStreamBuilder_setChannelCount) L(AAudioStreamBuilder_setFormat) L(AAudioStreamBuilder_setPerformanceMode)
  L(AAudioStreamBuilder_openStream) L(AAudioStreamBuilder_delete) L(AAudio_convertResultToText) L(AAudioStream_getSampleRate)
  L(AAudioStream_getChannelCount) L(AAudioStream_getFramesPerBurst) L(AAudioStream_requestStart) L(AAudioStream_requestStop)
  L(AAudioStream_close) L(AAudioStream_write)
  return 0;
}
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
int main(int argc, char **argv) {
  if (aa_load()) { fprintf(stderr, "cannot load libaaudio\n"); return 1; }
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
  uint8_t h[44]; if (fread(h, 1, 44, f) != 44) return 1;
  int ch = h[22] | h[23] << 8, rate = h[24] | h[25] << 8 | h[26] << 16 | h[27] << 24;
  AAudioStreamBuilder *b; AAudioStream *s;
  if (p_AAudio_createStreamBuilder(&b) != AAUDIO_OK) { fprintf(stderr, "no builder\n"); return 1; }
  p_AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_OUTPUT);
  p_AAudioStreamBuilder_setSampleRate(b, rate); p_AAudioStreamBuilder_setChannelCount(b, ch);
  p_AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
  p_AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
  aaudio_result_t r = p_AAudioStreamBuilder_openStream(b, &s);
  if (r != AAUDIO_OK) { fprintf(stderr, "open: %s\n", p_AAudio_convertResultToText(r)); return 1; }
  fprintf(stderr, "AAudio: %d Hz x%d, burst %d, state ok\n", p_AAudioStream_getSampleRate(s), p_AAudioStream_getChannelCount(s), p_AAudioStream_getFramesPerBurst(s));
  p_AAudioStream_requestStart(s);
  int16_t buf[4800 * 2]; size_t n;
  while ((n = fread(buf, 2 * ch, 4800, f)) > 0) {
    aaudio_result_t w = p_AAudioStream_write(s, buf, (int32_t)n, 2000000000LL);
    if (w < 0) { fprintf(stderr, "write: %s\n", p_AAudio_convertResultToText(w)); break; }
  }
  int16_t z[2400 * 2] = {0}; p_AAudioStream_write(s, z, 2400, 1000000000LL);   /* flush tail */
  p_AAudioStream_requestStop(s); p_AAudioStream_close(s); p_AAudioStreamBuilder_delete(b);
  return 0;
}
