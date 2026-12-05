#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "agentc.h"

const char *home(void) {
  const char *h = getenv("HOME");
  return h && *h ? h : "/data/data/com.termux/files/home";
}

const char *adir(void) {
  static char d[PATH_MAX];
  if (!d[0]) {
    const char *e = getenv("AGENTC_HOME");
    if (e && *e) snprintf(d, sizeof d, "%s", e); else snprintf(d, sizeof d, "%s/.agentc", home());
  }
  return d;
}

char *read_whole(const char *path, size_t *len) {
  FILE *f = fopen(path, "rb"); if (!f) return NULL;
  size_t cap = 65536, n = 0; char *b = malloc(cap);
  for (;;) {
    if (n + 4096 + 1 > cap) { cap *= 2; b = realloc(b, cap); }
    size_t k = fread(b + n, 1, cap - n - 1, f);
    n += k;
    if (k == 0) break;
  }
  fclose(f); b[n] = 0;
  if (len) *len = n;
  return b;
}

int write_whole(const char *path, const char *data, size_t len) {
  FILE *f = fopen(path, "wb"); if (!f) return -1;
  int ok = fwrite(data, 1, len, f) == len;
  return (fclose(f) == 0 && ok) ? 0 : -1;
}

char *expand_path(const char *p) {
  if (!p) return NULL;
  if (p[0] == '~' && (p[1] == '/' || !p[1])) {
    size_t n = strlen(home()) + strlen(p) + 1; char *r = malloc(n);
    snprintf(r, n, "%s%s", home(), p + 1); return r;
  }
  const char *d = g_cwd[0] ? g_cwd : g_ws;
  if (p[0] != '/' && d[0]) {   /* relative: the shell's current directory (starts as the workspace) */
    size_t n = strlen(d) + strlen(p) + 2; char *r = malloc(n);
    snprintf(r, n, "%s/%s", d, p); return r;
  }
  return strdup(p);
}

const char *dim(void) { return g_color ? "\033[2m" : ""; }
const char *mag(void) { return g_color ? "\033[35m" : ""; }
const char *rst(void) { return g_color ? "\033[0m" : ""; }
