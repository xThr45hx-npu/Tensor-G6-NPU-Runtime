/* voice.c — agentc voice mode: push-to-talk mic (AAudio) -> STT server (Whisper via CrispASR) -> the agent loop ->
 * sentence splitter -> TTS server (Chatterbox via CrispASR, streamed PCM) -> AAudio speaker.
 * Speech services speak OpenAI's audio API (/v1/audio/transcriptions, /v1/audio/speech with "stream": true, "pcm"),
 * so a faster backend (S3Gen on the NPU) can replace the CPU one without touching this file.
 * AAudio is API 26 and Termux builds for 24, so libaaudio.so is loaded at runtime. */
#include <aaudio/AAudio.h>
#include <curl/curl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "agentc.h"

voice_cfg g_voice;

/* ---------------- AAudio (dlopen) ---------------- */
#define AA(ret, name, args) static ret (*p_##name) args;
AA(aaudio_result_t, AAudio_createStreamBuilder, (AAudioStreamBuilder **))
AA(void, AAudioStreamBuilder_setDirection, (AAudioStreamBuilder *, aaudio_direction_t))
AA(void, AAudioStreamBuilder_setSampleRate, (AAudioStreamBuilder *, int32_t))
AA(void, AAudioStreamBuilder_setChannelCount, (AAudioStreamBuilder *, int32_t))
AA(void, AAudioStreamBuilder_setFormat, (AAudioStreamBuilder *, aaudio_format_t))
AA(void, AAudioStreamBuilder_setPerformanceMode, (AAudioStreamBuilder *, aaudio_performance_mode_t))
AA(void, AAudioStreamBuilder_setInputPreset, (AAudioStreamBuilder *, aaudio_input_preset_t))
AA(aaudio_result_t, AAudioStreamBuilder_openStream, (AAudioStreamBuilder *, AAudioStream **))
AA(aaudio_result_t, AAudioStreamBuilder_delete, (AAudioStreamBuilder *))
AA(const char *, AAudio_convertResultToText, (aaudio_result_t))
AA(aaudio_result_t, AAudioStream_requestStart, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_requestStop, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_requestPause, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_requestFlush, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_close, (AAudioStream *))
AA(aaudio_result_t, AAudioStream_write, (AAudioStream *, const void *, int32_t, int64_t))
AA(aaudio_result_t, AAudioStream_read, (AAudioStream *, void *, int32_t, int64_t))

static int aa_load(void) {
  static int done = 0;
  if (done) return done > 0 ? 0 : -1;
  void *h = dlopen("libaaudio.so", RTLD_NOW);
  done = -1;
  if (!h) return -1;
#define L(name) if (!(p_##name = dlsym(h, #name))) return -1;
  L(AAudio_createStreamBuilder) L(AAudioStreamBuilder_setDirection) L(AAudioStreamBuilder_setSampleRate)
  L(AAudioStreamBuilder_setChannelCount) L(AAudioStreamBuilder_setFormat) L(AAudioStreamBuilder_setPerformanceMode)
  L(AAudioStreamBuilder_openStream) L(AAudioStreamBuilder_delete) L(AAudio_convertResultToText) L(AAudioStream_requestStart)
  L(AAudioStream_requestStop) L(AAudioStream_requestPause) L(AAudioStream_requestFlush) L(AAudioStream_close)
  L(AAudioStream_write) L(AAudioStream_read)
#undef L
  p_AAudioStreamBuilder_setInputPreset = dlsym(h, "AAudioStreamBuilder_setInputPreset");   /* API 28, optional */
  done = 1;
  return 0;
}

static AAudioStream *aa_open(int input, int rate) {
  AAudioStreamBuilder *b; AAudioStream *s = NULL;
  if (aa_load() || p_AAudio_createStreamBuilder(&b) != AAUDIO_OK) return NULL;
  p_AAudioStreamBuilder_setDirection(b, input ? AAUDIO_DIRECTION_INPUT : AAUDIO_DIRECTION_OUTPUT);
  p_AAudioStreamBuilder_setSampleRate(b, rate);
  p_AAudioStreamBuilder_setChannelCount(b, 1);
  p_AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
  p_AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
  if (input && p_AAudioStreamBuilder_setInputPreset) p_AAudioStreamBuilder_setInputPreset(b, AAUDIO_INPUT_PRESET_VOICE_RECOGNITION);
  aaudio_result_t r = p_AAudioStreamBuilder_openStream(b, &s);
  p_AAudioStreamBuilder_delete(b);
  if (r != AAUDIO_OK) { fprintf(stderr, "[audio %s: %s]\n", input ? "input" : "output", p_AAudio_convertResultToText(r)); return NULL; }
  return s;
}

/* ---------------- speaker: PCM ring buffer + player thread ---------------- */
#define RING (24000 * 60)   /* 60 s at 24 kHz */
static int16_t *g_ring; static size_t g_rhead, g_rtail;          /* write at head, read at tail */
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static int g_quit, g_flush, g_playing;
static AAudioStream *g_out;

static size_t ring_used(void) { return (g_rhead + RING - g_rtail) % RING; }

static void ring_push(const int16_t *p, size_t n) {
  pthread_mutex_lock(&g_mu);
  while (n && !g_flush && !g_quit) {
    while (ring_used() >= RING - 1 && !g_flush && !g_quit) pthread_cond_wait(&g_cv, &g_mu);
    size_t room = RING - 1 - ring_used(), k = n < room ? n : room;
    for (size_t i = 0; i < k; i++) { g_ring[g_rhead] = p[i]; g_rhead = (g_rhead + 1) % RING; }
    p += k; n -= k;
    pthread_cond_broadcast(&g_cv);
  }
  pthread_mutex_unlock(&g_mu);
}

static void *player(void *arg) {
  (void)arg;
  int16_t buf[1200];   /* 50 ms */
  for (;;) {
    pthread_mutex_lock(&g_mu);
    while (!ring_used() && !g_quit) { g_playing = 0; pthread_cond_broadcast(&g_cv); pthread_cond_wait(&g_cv, &g_mu); }
    if (g_quit) { pthread_mutex_unlock(&g_mu); break; }
    g_playing = 1;
    size_t n = 0;
    while (n < 1200 && ring_used()) { buf[n++] = g_ring[g_rtail]; g_rtail = (g_rtail + 1) % RING; }
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
    if (g_out) p_AAudioStream_write(g_out, buf, (int32_t)n, 1000000000LL);
  }
  return NULL;
}

/* ---------------- TTS: sentence queue + synth thread ---------------- */
typedef struct sent { char *text; struct sent *next; } sent;
static sent *g_q, *g_qtail; static int g_pending;   /* sentences queued or being synthesized */
static volatile sig_atomic_t g_abort_tts;
static char g_carry[2]; static int g_ncarry;          /* odd byte between PCM chunks */
static pthread_t g_tplay, g_tsynth;
static int g_started;

static size_t tts_data(char *d, size_t s, size_t n, void *u) {
  (void)u; size_t len = s * n;
  if (g_abort_tts) return 0;
  char tmp[16384 + 2]; size_t k = 0;
  if (g_ncarry) { tmp[k++] = g_carry[0]; g_ncarry = 0; }
  while (len) {
    size_t take = len < 16384 - k ? len : 16384 - k;
    memcpy(tmp + k, d, take); k += take; d += take; len -= take;
    size_t even = k & ~(size_t)1;
    ring_push((int16_t *)tmp, even / 2);
    if (k & 1) { g_carry[0] = tmp[k - 1]; g_ncarry = 1; }
    k = 0;
  }
  return s * n;
}
static int tts_progress(void *u, curl_off_t a, curl_off_t b, curl_off_t c, curl_off_t d) {
  (void)u; (void)a; (void)b; (void)c; (void)d; return g_abort_tts ? 1 : 0;
}

static void synth(const char *text) {
  cJSON *b = cJSON_CreateObject();
  cJSON_AddStringToObject(b, "input", text);
  if (g_voice.tts_voice[0]) cJSON_AddStringToObject(b, "voice", g_voice.tts_voice);
  cJSON_AddBoolToObject(b, "stream", 1);
  cJSON_AddStringToObject(b, "response_format", "pcm");
  if (g_voice.no_disclaimer) {
    cJSON_AddBoolToObject(b, "spoken_disclaimer", 0);
    cJSON_AddStringToObject(b, "marking_attestation", "Owner accepts the AI-content disclosure duty for this personal on-device assistant.");
    cJSON_AddStringToObject(b, "consent_attestation", "Owner has the rights to this synthetic reference voice.");
  }
  char *body = cJSON_PrintUnformatted(b); cJSON_Delete(b);
  CURL *c = curl_easy_init();
  char url[600]; snprintf(url, sizeof url, "%s/v1/audio/speech", g_voice.tts_url);
  struct curl_slist *h = curl_slist_append(NULL, "Content-Type: application/json");
  curl_easy_setopt(c, CURLOPT_URL, url);
  curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
  curl_easy_setopt(c, CURLOPT_POSTFIELDS, body);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, tts_data);
  curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, tts_progress);
  g_ncarry = 0;
  CURLcode rc = curl_easy_perform(c);
  long code = 0; curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
  if (rc != CURLE_OK && rc != CURLE_WRITE_ERROR && rc != CURLE_ABORTED_BY_CALLBACK) fprintf(stderr, "\n[tts: %s]\n", curl_easy_strerror(rc));
  else if (code >= 400) fprintf(stderr, "\n[tts: HTTP %ld]\n", code);
  curl_slist_free_all(h); curl_easy_cleanup(c); free(body);
}

static void *synth_thread(void *arg) {
  (void)arg;
  for (;;) {
    pthread_mutex_lock(&g_mu);
    while (!g_q && !g_quit) pthread_cond_wait(&g_cv, &g_mu);
    if (g_quit) { pthread_mutex_unlock(&g_mu); break; }
    sent *s = g_q; g_q = s->next; if (!g_q) g_qtail = NULL;
    pthread_mutex_unlock(&g_mu);
    if (!g_abort_tts) synth(s->text);
    free(s->text); free(s);
    pthread_mutex_lock(&g_mu); g_pending--; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mu);
  }
  return NULL;
}

static void enqueue(const char *text) {
  sent *s = calloc(1, sizeof *s); s->text = strdup(text);
  pthread_mutex_lock(&g_mu);
  if (g_qtail) g_qtail->next = s; else g_q = s;
  g_qtail = s; g_pending++;
  pthread_cond_broadcast(&g_cv);
  pthread_mutex_unlock(&g_mu);
}

/* ---------------- sentence splitter (fed with the streamed reply) ---------------- */
static char g_sb[4096]; static size_t g_sn;

static void emit_sentence(void) {
  /* keep words and [tags]; drop markdown and stray symbols that TTS would read out */
  char out[4096]; size_t k = 0;
  for (size_t i = 0; i < g_sn && k + 1 < sizeof out; i++) {
    char ch = g_sb[i];
    if (ch == '*' || ch == '#' || ch == '`' || ch == '_' || ch == '>' || ch == '|') continue;
    if (ch == '\n' || ch == '\t') ch = ' ';
    if (ch == ' ' && k && out[k - 1] == ' ') continue;
    out[k++] = ch;
  }
  out[k] = 0; g_sn = 0;
  char *p = out; while (*p == ' ' || *p == '-') p++;
  int letters = 0; for (char *q = p; *q; q++) if ((*q >= 'A' && *q <= 'Z') || (*q >= 'a' && *q <= 'z') || (*q >= '0' && *q <= '9')) letters++;
  if (letters) enqueue(p);
}

void voice_feed(const char *s) {
  if (!g_started) return;
  for (; *s; s++) {
    if (g_sn + 1 < sizeof g_sb) g_sb[g_sn++] = *s;
    int end = 0;
    if (*s == '\n' && g_sn > 1) end = 1;
    else if ((*s == '.' || *s == '!' || *s == '?') && g_sn >= 12) end = 2;   /* confirm on the next char */
    else if ((*s == ',' || *s == ';' || *s == ':') && g_sn >= 80) end = 2;     /* long sentence: speak the clause now */
    if (end == 1 || g_sn + 1 >= sizeof g_sb) emit_sentence();
    else if (end == 2 && (s[1] == ' ' || s[1] == '\n' || s[1] == 0)) emit_sentence();
  }
}

void voice_flush(void) { if (g_started && g_sn) emit_sentence(); }

/* wait until everything queued has been spoken; Enter or Ctrl-C stops early. Returns 1 if interrupted. */
int voice_wait(void) {
  if (!g_started) return 0;
  for (;;) {
    pthread_mutex_lock(&g_mu);
    int busy = g_pending || ring_used() || g_playing;
    pthread_mutex_unlock(&g_mu);
    if (!busy) return 0;
    struct pollfd pf = { 0, POLLIN, 0 };
    if (voice_take_trigger()) { voice_stop(); return 2; }
    if (g_interrupt || (isatty(0) && poll(&pf, 1, 0) > 0)) {
      if (!g_interrupt) { char t[256]; if (!fgets(t, sizeof t, stdin)) {} }
      voice_stop(); g_interrupt = 0;
      return 1;
    }
    usleep(50000);
  }
}

void voice_stop(void) {
  if (!g_started) return;
  g_abort_tts = 1;
  pthread_mutex_lock(&g_mu);
  while (g_q) { sent *s = g_q; g_q = s->next; free(s->text); free(s); g_pending--; }
  g_qtail = NULL; g_rhead = g_rtail = 0; g_sn = 0;
  g_flush = 1; pthread_cond_broadcast(&g_cv);
  pthread_mutex_unlock(&g_mu);
  while (1) { pthread_mutex_lock(&g_mu); int p = g_pending; pthread_mutex_unlock(&g_mu); if (!p) break; usleep(20000); }
  if (g_out) { p_AAudioStream_requestPause(g_out); p_AAudioStream_requestFlush(g_out); p_AAudioStream_requestStart(g_out); }
  pthread_mutex_lock(&g_mu); g_flush = 0; g_rhead = g_rtail = 0; pthread_mutex_unlock(&g_mu);
  g_abort_tts = 0;
}

/* ---------------- Volume Up = talk (root getevent; the watchdog stops it when agentc exits) ---------------- */
static volatile int g_trigger;
static pthread_t g_tkeys; static int g_keys_fd = -1;

int voice_take_trigger(void) { return __sync_lock_test_and_set(&g_trigger, 0); }

static void *keys_thread(void *arg) {
  (void)arg; char buf[512]; size_t n = 0;
  for (;;) {
    ssize_t k = read(g_keys_fd, buf + n, sizeof buf - 1 - n);
    if (k <= 0) break;
    n += (size_t)k; buf[n] = 0;
    char *nl;
    while ((nl = strchr(buf, '\n'))) {
      *nl = 0;
      if (strstr(buf, "KEY_VOLUMEUP") && strstr(buf, "DOWN")) g_trigger = 1;
      memmove(buf, nl + 1, strlen(nl + 1) + 1); n = strlen(buf);
    }
    if (n >= sizeof buf - 1) n = 0;
  }
  return NULL;
}

static void keys_start(void) {
  int p[2]; if (pipe(p)) return;
  char cmd[512];
  snprintf(cmd, sizeof cmd, "getevent -ql & G=$!; while kill -0 %d 2>/dev/null; do sleep 1; done; kill $G", (int)getpid());
  pid_t pid = fork();
  if (pid == 0) {
    setsid();
    dup2(p[1], 1); int dn = open("/dev/null", O_RDWR); if (dn >= 0) { dup2(dn, 0); dup2(dn, 2); }
    if (syscall(436 /* close_range */, 3U, ~0U, 0U)) for (int k = 3; k < 1024; k++) close(k);
    execlp("su", "su", "0", "-c", cmd, (char *)NULL);
    _exit(127);
  }
  close(p[1]);
  if (pid < 0) { close(p[0]); return; }
  g_keys_fd = p[0];
  pthread_create(&g_tkeys, NULL, keys_thread, NULL);
  pthread_detach(g_tkeys);
}

/* ---------------- speech services (STT/TTS servers) on demand ---------------- */
static pid_t g_svc[2];

static int http_ok(const char *base, const char *path) {
  CURL *c = curl_easy_init(); char u[600]; snprintf(u, sizeof u, "%s%s", base, path);
  curl_easy_setopt(c, CURLOPT_URL, u); curl_easy_setopt(c, CURLOPT_TIMEOUT, 2L); curl_easy_setopt(c, CURLOPT_NOBODY, 0L);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, (curl_write_callback)NULL);
  FILE *dn = fopen("/dev/null", "w"); curl_easy_setopt(c, CURLOPT_WRITEDATA, dn);
  long code = 0; int ok = curl_easy_perform(c) == CURLE_OK && (curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code), code == 200);
  curl_easy_cleanup(c); fclose(dn);
  return ok;
}

static int svc_up(int i, const char *name, const char *url, const char *launch) {
  if (http_ok(url, "/health")) return 0;
  if (!launch[0]) { fprintf(stderr, "[%s is not answering at %s]\n", name, url); return -1; }
  char log[4200]; snprintf(log, sizeof log, "%s/%s.log", adir(), name);
  pid_t pid = fork();
  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGTERM);   /* dies with agentc */
    setpgid(0, 0);
    int fd = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0644); if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); }
    int dn = open("/dev/null", O_RDONLY); if (dn >= 0) dup2(dn, 0);
    if (syscall(436 /* close_range */, 3U, ~0U, 0U)) for (int k = 3; k < 1024; k++) close(k);
    char cmd[4200]; snprintf(cmd, sizeof cmd, "exec %s", launch);
    execl("/data/data/com.termux/files/usr/bin/sh", "sh", "-c", cmd, (char *)NULL);
    _exit(127);
  }
  g_svc[i] = pid;
  fprintf(stderr, "%s[starting %s", dim(), name);
  for (int t = 0; t < 240; t++) {
    if (http_ok(url, "/health")) { fprintf(stderr, " ready]%s\n", rst()); return 0; }
    int st; if (waitpid(pid, &st, WNOHANG) == pid) { g_svc[i] = 0; fprintf(stderr, " failed; see %s]%s\n", log, rst()); return -1; }
    if (g_interrupt) break;
    if (t % 4 == 0) fputc('.', stderr);
    usleep(500000);
  }
  fprintf(stderr, "]%s\n", rst());
  return -1;
}

static void svc_stop_all(void) {
  /* a root service (su) can't be signalled from here: its root watchdog stops it once agentc exits, so never block */
  for (int i = 0; i < 2; i++) if (g_svc[i] > 0) {
    kill(-g_svc[i], SIGTERM);
    for (int t = 0; t < 30 && waitpid(g_svc[i], NULL, WNOHANG) == 0; t++) usleep(50000);
    g_svc[i] = 0;
  }
}

/* ---------------- mic + STT ---------------- */
static volatile int g_rec_stop;
typedef struct { int16_t *p; size_t n, cap; AAudioStream *s; int spoke, ended, timeout; } recbuf;

/* End-of-speech: 20 ms frames, noise floor = slow-tracking minimum; speech = 3 frames above max(3x floor, 400 rms);
 * done after 800 ms below 2x floor once speech was heard; no speech within 8 s = give up; hard cap 30 s. */
static void *rec_thread(void *arg) {
  recbuf *r = arg; int16_t buf[320];
  double floor_rms = 0; int frames = 0, loud = 0, quiet = 0;
  while (!g_rec_stop) {
    aaudio_result_t k = p_AAudioStream_read(r->s, buf, 320, 200000000LL);
    if (k < 0) break;
    if (!k) continue;
    if (r->n + (size_t)k > r->cap) { r->cap = (r->n + k) * 2; r->p = realloc(r->p, r->cap * 2); }
    memcpy(r->p + r->n, buf, (size_t)k * 2); r->n += (size_t)k;
    double e = 0; for (int i = 0; i < k; i++) e += (double)buf[i] * buf[i];
    double rms = sqrt(e / k);
    frames++;
    if (frames < 5) continue;                              /* skip the start-up click */
    if (!floor_rms) floor_rms = rms;
    floor_rms = rms < floor_rms ? rms : floor_rms * 0.995 + rms * 0.005;
    double on = floor_rms * 3 > 400 ? floor_rms * 3 : 400, off = floor_rms * 2 > 250 ? floor_rms * 2 : 250;
    if (!r->spoke) { loud = rms > on ? loud + 1 : 0; if (loud >= 3) r->spoke = 1; }
    else { quiet = rms < off ? quiet + 1 : 0; if (quiet >= 40) { r->ended = 1; break; } }
    if (!r->spoke && frames > 400) { r->timeout = 1; break; }
    if (frames > 1500) { r->ended = 1; break; }
  }
  g_rec_stop = 1;
  return NULL;
}

/* short tone through the speaker queue (listening cue) */
static void beep(int hz, int ms) {
  int n = 24 * ms; int16_t *t = malloc((size_t)n * 2);
  for (int i = 0; i < n; i++) {
    double env = i < 240 ? i / 240.0 : (n - i < 240 ? (n - i) / 240.0 : 1.0);
    t[i] = (int16_t)(6000 * env * sin(2 * 3.14159265 * hz * i / 24000.0));
  }
  ring_push(t, (size_t)n); free(t);
  while (1) { pthread_mutex_lock(&g_mu); int b = ring_used() || g_playing; pthread_mutex_unlock(&g_mu); if (!b) break; usleep(10000); }
}

static char *wav_bytes(const int16_t *pcm, size_t n, int rate, size_t *len) {
  *len = 44 + n * 2; char *w = malloc(*len); uint32_t v;
  memcpy(w, "RIFF", 4); v = (uint32_t)(36 + n * 2); memcpy(w + 4, &v, 4); memcpy(w + 8, "WAVEfmt ", 8);
  v = 16; memcpy(w + 16, &v, 4); uint16_t s16 = 1; memcpy(w + 20, &s16, 2); memcpy(w + 22, &s16, 2);
  v = (uint32_t)rate; memcpy(w + 24, &v, 4); v = (uint32_t)rate * 2; memcpy(w + 28, &v, 4);
  s16 = 2; memcpy(w + 32, &s16, 2); s16 = 16; memcpy(w + 34, &s16, 2);
  memcpy(w + 36, "data", 4); v = (uint32_t)(n * 2); memcpy(w + 40, &v, 4); memcpy(w + 44, pcm, n * 2);
  return w;
}

typedef struct { char *p; size_t n; } mem;
static size_t mem_write(char *d, size_t s, size_t n, void *u) {
  mem *m = u; size_t l = s * n; m->p = realloc(m->p, m->n + l + 1); memcpy(m->p + m->n, d, l); m->n += l; m->p[m->n] = 0; return l;
}

char *voice_transcribe(const char *wav, size_t len) {
  CURL *c = curl_easy_init(); curl_mime *mm = curl_mime_init(c);
  curl_mimepart *pt = curl_mime_addpart(mm); curl_mime_name(pt, "file"); curl_mime_filename(pt, "speech.wav");
  curl_mime_type(pt, "audio/wav"); curl_mime_data(pt, wav, len);
  pt = curl_mime_addpart(mm); curl_mime_name(pt, "response_format"); curl_mime_data(pt, "json", CURL_ZERO_TERMINATED);
  pt = curl_mime_addpart(mm); curl_mime_name(pt, "language"); curl_mime_data(pt, "en", CURL_ZERO_TERMINATED);   /* skip language detection */
  char url[600]; snprintf(url, sizeof url, "%s/v1/audio/transcriptions", g_voice.stt_url);
  mem m = {0};
  curl_easy_setopt(c, CURLOPT_URL, url); curl_easy_setopt(c, CURLOPT_MIMEPOST, mm);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, mem_write); curl_easy_setopt(c, CURLOPT_WRITEDATA, &m);
  curl_easy_setopt(c, CURLOPT_TIMEOUT, 120L);
  CURLcode rc = curl_easy_perform(c);
  curl_mime_free(mm); curl_easy_cleanup(c);
  char *text = NULL;
  if (rc == CURLE_OK && m.p) {
    cJSON *j = cJSON_Parse(m.p);
    const char *t = cJSON_GetStringValue(cJSON_GetObjectItem(j, "text"));
    if (t) { while (*t == ' ') t++; text = strdup(t); }
    cJSON_Delete(j);
  }
  if (!text) fprintf(stderr, "[stt failed: %s]\n", rc == CURLE_OK ? (m.p ? m.p : "empty reply") : curl_easy_strerror(rc));
  free(m.p);
  return text;
}

/* Record until Enter; returns the transcript (caller frees) or NULL. */
char *voice_listen(void) {
  AAudioStream *in = aa_open(1, 16000);
  if (!in) { fprintf(stderr, "[no microphone: grant Termux RECORD_AUDIO]\n"); return NULL; }
  recbuf r = { NULL, 0, 0, in, 0, 0, 0 };
  beep(880, 90);
  g_rec_stop = 0; voice_take_trigger();
  p_AAudioStream_requestStart(in);
  pthread_t t; pthread_create(&t, NULL, rec_thread, &r);
  fprintf(stderr, "%s[listening... sends when you stop talking]%s\n", mag(), rst());
  while (!g_rec_stop) {   /* Enter or Volume Up also ends it */
    struct pollfd pf = { 0, POLLIN, 0 };
    if (isatty(0) && poll(&pf, 1, 50) > 0) { char line[256]; if (!fgets(line, sizeof line, stdin)) {} r.spoke = 1; break; }
    if (voice_take_trigger()) { r.spoke = 1; break; }
    if (g_interrupt) { g_interrupt = 0; g_rec_stop = 1; pthread_join(t, NULL); p_AAudioStream_requestStop(in); p_AAudioStream_close(in); free(r.p); return NULL; }
    if (!isatty(0)) usleep(50000);
  }
  g_rec_stop = 1; pthread_join(t, NULL);
  p_AAudioStream_requestStop(in); p_AAudioStream_close(in);
  if (r.timeout || !r.spoke) { free(r.p); fprintf(stderr, "%s[didn't hear anything]%s\n", dim(), rst()); return NULL; }
  if (r.n < 16000 / 4) { free(r.p); fprintf(stderr, "[too short]\n"); return NULL; }
  /* The STT encoder window is 10 s (NPU program): longer recordings are cut at the quietest 100 ms between 6 and 9.5 s
   * into the remaining audio, each piece transcribed on its own, the texts joined. */
  char *text = NULL; size_t start = 0;
  while (start < r.n) {
    size_t len = r.n - start;
    if (len > 152000) {                                 /* > 9.5 s left: find a quiet cut */
      size_t best = start + 152000; double best_e = 1e30;
      for (size_t c = start + 96000; c + 1600 <= start + 152000; c += 800) {
        double e = 0; for (size_t k = 0; k < 1600; k++) e += (double)r.p[c + k] * r.p[c + k];
        if (e < best_e) { best_e = e; best = c + 800; }
      }
      len = best - start;
    }
    size_t wl; char *w = wav_bytes(r.p + start, len, 16000, &wl);
    char *t = voice_transcribe(w, wl); free(w);
    if (t && *t) {
      size_t a = text ? strlen(text) : 0, b = strlen(t);
      text = realloc(text, a + b + 2);
      if (a) text[a++] = ' ';
      memcpy(text + a, t, b + 1);
    }
    free(t);
    start += len;
  }
  free(r.p);
  return text;
}

/* ---------------- warm-up: first requests load/prepare models (Whisper first pass, voice clone conds) ---------------- */
static void *warmup_thread(void *arg) {
  (void)arg;
  int16_t sil[8000] = {0};                          /* 0.5 s of silence at 16 kHz */
  size_t wl; char *w = wav_bytes(sil, 8000, 16000, &wl);
  char *t = voice_transcribe(w, wl); free(t); free(w);
  int save = g_abort_tts; (void)save;
  /* synthesize a short phrase and drop the audio (abort flag makes tts_data discard nothing; send to a null sink) */
  cJSON *b = cJSON_CreateObject();
  cJSON_AddStringToObject(b, "input", "Hi.");
  if (g_voice.tts_voice[0]) cJSON_AddStringToObject(b, "voice", g_voice.tts_voice);
  cJSON_AddStringToObject(b, "response_format", "pcm");
  if (g_voice.no_disclaimer) {
    cJSON_AddBoolToObject(b, "spoken_disclaimer", 0);
    cJSON_AddStringToObject(b, "marking_attestation", "Owner accepts the AI-content disclosure duty for this personal on-device assistant.");
    cJSON_AddStringToObject(b, "consent_attestation", "Owner has the rights to this synthetic reference voice.");
  }
  char *body = cJSON_PrintUnformatted(b); cJSON_Delete(b);
  CURL *c = curl_easy_init(); char url[600]; snprintf(url, sizeof url, "%s/v1/audio/speech", g_voice.tts_url);
  struct curl_slist *h = curl_slist_append(NULL, "Content-Type: application/json");
  mem m = {0};
  curl_easy_setopt(c, CURLOPT_URL, url); curl_easy_setopt(c, CURLOPT_HTTPHEADER, h); curl_easy_setopt(c, CURLOPT_POSTFIELDS, body);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, mem_write); curl_easy_setopt(c, CURLOPT_WRITEDATA, &m); curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
  curl_easy_perform(c);
  curl_slist_free_all(h); curl_easy_cleanup(c); free(body); free(m.p);
  return NULL;
}

/* ---------------- lifecycle ---------------- */
int voice_start(void) {
  if (g_started) return 0;
  if (aa_load()) { fprintf(stderr, "[cannot load libaaudio.so]\n"); return -1; }
  if (svc_up(0, "stt", g_voice.stt_url, g_voice.stt_launch)) return -1;
  if (svc_up(1, "tts", g_voice.tts_url, g_voice.tts_launch)) { svc_stop_all(); return -1; }
  g_out = aa_open(0, 24000);
  if (!g_out) { svc_stop_all(); return -1; }
  keys_start();
  { pthread_t w; pthread_create(&w, NULL, warmup_thread, NULL); pthread_detach(w); }
  p_AAudioStream_requestStart(g_out);
  g_ring = calloc(RING, sizeof *g_ring);
  g_quit = 0;
  pthread_create(&g_tplay, NULL, player, NULL);
  pthread_create(&g_tsynth, NULL, synth_thread, NULL);
  g_started = 1;
  return 0;
}

void voice_end(void) {
  if (!g_started) return;
  voice_stop();
  pthread_mutex_lock(&g_mu); g_quit = 1; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mu);
  pthread_join(g_tplay, NULL); pthread_join(g_tsynth, NULL);
  p_AAudioStream_requestStop(g_out); p_AAudioStream_close(g_out); g_out = NULL;
  free(g_ring); g_ring = NULL;
  if (g_keys_fd >= 0) { close(g_keys_fd); g_keys_fd = -1; }   /* the root watchdog ends getevent when we exit */
  svc_stop_all();
  g_started = 0;
}
