/* OpenAI-compatible /chat/completions client: libcurl, SSE streaming, tool-call deltas, Ctrl-C abort. */
#include <curl/curl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "agentc.h"

typedef struct { char *p; size_t n, cap; } sbuf;
static void sb_add(sbuf *b, const char *s, size_t n) {
  if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->p = realloc(b->p, b->cap); }
  memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0;
}
static char *sb_take(sbuf *b) { char *p = b->p ? b->p : strdup(""); b->p = NULL; b->n = b->cap = 0; return p; }

#define MAXCALLS 16
typedef struct {
  llm_reply *out; llm_token_cb cb; void *ud;
  sbuf line, content, reasoning, raw;
  sbuf args[MAXCALLS]; char *ids[MAXCALLS], *names[MAXCALLS]; int ncalls;
  int sse, have_timings;
} sctx;

void llm_init(void) { curl_global_init(CURL_GLOBAL_DEFAULT); }

static struct curl_slist *headers(const model_cfg *m, int json) {
  struct curl_slist *h = NULL;
  if (json) h = curl_slist_append(h, "Content-Type: application/json");
  const char *k = m->key_env[0] ? getenv(m->key_env) : NULL;
  if (k && *k) {
    size_t n = strlen(k) + 32; char *a = malloc(n);
    snprintf(a, n, "Authorization: Bearer %s", k);
    h = curl_slist_append(h, a);
    memset(a, 0, n); free(a);
  }
  return h;
}

static size_t sink(char *d, size_t s, size_t n, void *u) { (void)d; (void)u; return s * n; }

int llm_health(const model_cfg *m, int timeout_s) {
  CURL *c = curl_easy_init(); if (!c) return 0;
  char u[600]; snprintf(u, sizeof u, "%s/models", m->url);
  curl_easy_setopt(c, CURLOPT_URL, u);
  if (m->proxy[0]) curl_easy_setopt(c, CURLOPT_PROXY, m->proxy);
  curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(c, CURLOPT_TIMEOUT, (long)timeout_s);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, sink);
  struct curl_slist *h = headers(m, 0);
  if (h) curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
  long code = 0;
  int ok = curl_easy_perform(c) == CURLE_OK;
  if (ok) { curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code); ok = code == 200; }
  curl_slist_free_all(h); curl_easy_cleanup(c);
  return ok;
}

static double num(const cJSON *o, const char *k, double dflt) {
  const cJSON *v = cJSON_GetObjectItem(o, k);
  return cJSON_IsNumber(v) ? v->valuedouble : dflt;
}

static void on_event(sctx *x, const char *json) {
  cJSON *j = cJSON_Parse(json); if (!j) return;
  llm_reply *o = x->out;
  cJSON *e = cJSON_GetObjectItem(j, "error");
  if (e) {
    const char *msg = cJSON_IsString(e) ? e->valuestring : cJSON_GetStringValue(cJSON_GetObjectItem(e, "message"));
    snprintf(o->err, sizeof o->err, "%s", msg ? msg : "server error");
  }
  cJSON *t = cJSON_GetObjectItem(j, "timings");   /* llama-server */
  if (cJSON_IsObject(t)) {
    x->have_timings = 1;
    o->cache_n = (long)num(t, "cache_n", 0); o->prompt_n = (long)num(t, "prompt_n", -1); o->gen_n = (long)num(t, "predicted_n", -1);
    o->gen_tps = num(t, "predicted_per_second", 0); o->prompt_tps = num(t, "prompt_per_second", 0);
  }
  cJSON *u = cJSON_GetObjectItem(j, "usage");      /* other OpenAI servers */
  if (cJSON_IsObject(u) && !x->have_timings) {
    o->cache_n = 0; o->prompt_n = (long)num(u, "prompt_tokens", -1); o->gen_n = (long)num(u, "completion_tokens", -1);
  }
  cJSON *ch;
  cJSON_ArrayForEach(ch, cJSON_GetObjectItem(j, "choices")) {
    const char *fr = cJSON_GetStringValue(cJSON_GetObjectItem(ch, "finish_reason"));
    if (fr) snprintf(o->finish, sizeof o->finish, "%s", fr);
    cJSON *d = cJSON_GetObjectItem(ch, "delta");
    if (!d) d = cJSON_GetObjectItem(ch, "message");   /* non-streaming answer */
    if (!d) continue;
    const char *r = cJSON_GetStringValue(cJSON_GetObjectItem(d, "reasoning_content"));
    if (r && *r) { sb_add(&x->reasoning, r, strlen(r)); if (x->cb) x->cb(x->ud, TOK_REASONING, r); }
    const char *c = cJSON_GetStringValue(cJSON_GetObjectItem(d, "content"));
    if (c && *c) { sb_add(&x->content, c, strlen(c)); if (x->cb) x->cb(x->ud, TOK_CONTENT, c); }
    cJSON *tc;
    cJSON_ArrayForEach(tc, cJSON_GetObjectItem(d, "tool_calls")) {
      cJSON *iv = cJSON_GetObjectItem(tc, "index");
      int i = cJSON_IsNumber(iv) ? iv->valueint : x->ncalls;
      if (i < 0 || i >= MAXCALLS) continue;
      if (i >= x->ncalls) x->ncalls = i + 1;
      const char *id = cJSON_GetStringValue(cJSON_GetObjectItem(tc, "id"));
      if (id && *id && !x->ids[i]) x->ids[i] = strdup(id);
      cJSON *fn = cJSON_GetObjectItem(tc, "function");
      const char *nm = cJSON_GetStringValue(cJSON_GetObjectItem(fn, "name"));
      if (nm && *nm && !x->names[i]) x->names[i] = strdup(nm);
      cJSON *a = cJSON_GetObjectItem(fn, "arguments");
      if (cJSON_IsString(a)) sb_add(&x->args[i], a->valuestring, strlen(a->valuestring));
      else if (cJSON_IsObject(a)) { char *s = cJSON_PrintUnformatted(a); sb_add(&x->args[i], s, strlen(s)); free(s); }
    }
  }
  cJSON_Delete(j);
}

static void on_line(sctx *x, char *l, size_t n) {
  if (n && l[n - 1] == '\r') l[--n] = 0;
  if (!strncmp(l, "data:", 5)) {
    x->sse = 1;
    const char *p = l + 5; while (*p == ' ') p++;
    if (strcmp(p, "[DONE]")) on_event(x, p);
  } else if (!x->sse && n) { sb_add(&x->raw, l, n); sb_add(&x->raw, "\n", 1); }
}

static size_t on_data(char *d, size_t s, size_t n, void *u) {
  sctx *x = u; size_t len = s * n, i = 0;
  while (i < len) {
    char *nl = memchr(d + i, '\n', len - i);
    size_t k = nl ? (size_t)(nl - (d + i)) : len - i;
    sb_add(&x->line, d + i, k);
    i += k;
    if (nl) { on_line(x, x->line.p, x->line.n); x->line.n = 0; x->line.p[0] = 0; i++; }
  }
  return len;
}

static int on_progress(void *u, curl_off_t a, curl_off_t b, curl_off_t c, curl_off_t d) {
  (void)u; (void)a; (void)b; (void)c; (void)d;
  return g_interrupt ? 1 : 0;
}

int llm_chat(const model_cfg *m, const cJSON *messages, const cJSON *tools, const char *effort, int max_tokens, int stream,
             llm_token_cb cb, void *ud, llm_reply *out) {
  memset(out, 0, sizeof *out);
  out->prompt_n = out->cache_n = out->gen_n = -1;
  cJSON *body = cJSON_CreateObject();
  cJSON_AddStringToObject(body, "model", m->model);
  cJSON_AddItemReferenceToObject(body, "messages", (cJSON *)messages);
  cJSON_AddBoolToObject(body, "stream", stream ? 1 : 0);
  if (stream) { cJSON *so = cJSON_AddObjectToObject(body, "stream_options"); cJSON_AddBoolToObject(so, "include_usage", 1); }
  if (tools && cJSON_GetArraySize(tools)) cJSON_AddItemReferenceToObject(body, "tools", (cJSON *)tools);
  if (effort && *effort && strcmp(effort, "default")) cJSON_AddStringToObject(body, "reasoning_effort", effort);
  if (max_tokens > 0) cJSON_AddNumberToObject(body, "max_tokens", max_tokens);
  char *req = cJSON_PrintUnformatted(body);
  cJSON_Delete(body);

  sctx x; memset(&x, 0, sizeof x); x.out = out; x.cb = cb; x.ud = ud;
  CURL *c = curl_easy_init();
  char u[600]; snprintf(u, sizeof u, "%s/chat/completions", m->url);
  struct curl_slist *h = headers(m, 1);
  curl_easy_setopt(c, CURLOPT_URL, u);
  if (m->proxy[0]) curl_easy_setopt(c, CURLOPT_PROXY, m->proxy);
  curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L);
  curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
  curl_easy_setopt(c, CURLOPT_POSTFIELDS, req);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_data);
  curl_easy_setopt(c, CURLOPT_WRITEDATA, &x);
  curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, on_progress);
  CURLcode rc = curl_easy_perform(c);
  long code = 0; curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
  if (x.line.n) on_line(&x, x.line.p, x.line.n);
  if (rc == CURLE_ABORTED_BY_CALLBACK) out->aborted = 1;
  else if (rc != CURLE_OK) snprintf(out->err, sizeof out->err, "%s (%s)", curl_easy_strerror(rc), u);
  else if (code >= 400) {
    char msg[480] = "";
    cJSON *j = x.raw.p ? cJSON_Parse(x.raw.p) : NULL;
    cJSON *e = j ? cJSON_GetObjectItem(j, "error") : NULL;
    const char *em = e ? (cJSON_IsString(e) ? e->valuestring : cJSON_GetStringValue(cJSON_GetObjectItem(e, "message"))) : NULL;
    snprintf(msg, sizeof msg, "%s", em ? em : x.raw.p ? x.raw.p : "");
    if (!out->err[0]) snprintf(out->err, sizeof out->err, "HTTP %ld: %s", code, msg);
    cJSON_Delete(j);
  } else if (!x.sse && x.raw.n) on_event(&x, x.raw.p);   /* server ignored stream:true */
  curl_slist_free_all(h); curl_easy_cleanup(c); free(req);

  out->content = sb_take(&x.content);
  out->reasoning = sb_take(&x.reasoning);
  for (int i = 0; i < x.ncalls; i++) {
    if (x.names[i] && !out->aborted) {
      if (!out->tool_calls) out->tool_calls = cJSON_CreateArray();
      cJSON *t = cJSON_CreateObject();
      char idb[32]; snprintf(idb, sizeof idb, "call_%d", i);
      cJSON_AddStringToObject(t, "id", x.ids[i] ? x.ids[i] : idb);
      cJSON_AddStringToObject(t, "type", "function");
      cJSON *fn = cJSON_AddObjectToObject(t, "function");
      cJSON_AddStringToObject(fn, "name", x.names[i]);
      cJSON_AddStringToObject(fn, "arguments", x.args[i].p && x.args[i].n ? x.args[i].p : "{}");
      cJSON_AddItemToArray(out->tool_calls, t);
    }
    free(x.ids[i]); free(x.names[i]); free(x.args[i].p);
  }
  free(x.line.p); free(x.raw.p);
  return out->err[0] ? -1 : 0;
}

void llm_reply_free(llm_reply *r) {
  free(r->content); free(r->reasoning); cJSON_Delete(r->tool_calls);
  r->content = r->reasoning = NULL; r->tool_calls = NULL;
}
