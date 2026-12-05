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
AA(aaudio_result_t, AAudioStream_read, (AAudioStream *, void *, int32_t, int64_t))
#include <math.h>
int main(void) {
  if (aa_load()) { fprintf(stderr, "cannot load libaaudio\n"); return 1; }
  p_AAudioStream_read = dlsym(dlopen("libaaudio.so", RTLD_NOW), "AAudioStream_read");
  AAudioStreamBuilder *b; AAudioStream *s;
  p_AAudio_createStreamBuilder(&b);
  p_AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_INPUT);
  p_AAudioStreamBuilder_setSampleRate(b, 16000); p_AAudioStreamBuilder_setChannelCount(b, 1);
  p_AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
  aaudio_result_t r = p_AAudioStreamBuilder_openStream(b, &s);
  if (r != AAUDIO_OK) { fprintf(stderr, "open input: %s\n", p_AAudio_convertResultToText(r)); return 1; }
  p_AAudioStream_requestStart(s);
  int16_t buf[8000];
  for (int k = 0; k < 4; k++) {
    int got = 0; while (got < 8000) { int n = p_AAudioStream_read(s, buf + got, 8000 - got, 1000000000LL); if (n <= 0) { fprintf(stderr, "read: %d\n", n); return 1; } got += n; }
    double e = 0; for (int i = 0; i < 8000; i++) e += (double)buf[i] * buf[i];
    printf("0.5 s block %d: rms %.0f\n", k, sqrt(e / 8000));
  }
  p_AAudioStream_requestStop(s); p_AAudioStream_close(s);
  return 0;
}
