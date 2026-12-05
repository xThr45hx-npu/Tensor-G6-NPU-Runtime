/* Local model on demand: when a model's endpoint is down and it has a `launch` command (e.g. the LFM2.5 NPU llama-server),
 * take the fleet heavy-job lock, wait for memory, start it (as root through su for the NPU) and wait until it answers.
 * A root-side watchdog shell owns the server: it stops it when agentc exits for any reason (even kill -9), when
 * agentc asks (stop file), or when MemAvailable drops below the kill floor, so a model never outlives the chat. */
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "agentc.h"

static int g_lock = -1;
static pid_t g_wd = 0;           /* watchdog (su) pid */
static char g_stopf[PATH_MAX];
static const model_cfg *g_cur;
#define KILL_MB 1200
int g_launch_ctx;

int local_started(void) { return g_wd > 0; }

static long mem_avail_mb(void) {
  FILE *f = fopen("/proc/meminfo", "r"); char l[256]; long v = -1;
  while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "MemAvailable:", 13)) { v = atol(l + 13) / 1024; break; }
  if (f) fclose(f);
  return v;
}

static void tail_log(const char *path, int n) {
  size_t len = 0; char *d = read_whole(path, &len); if (!d) return;
  const char *p = d + len; int k = 0;
  while (p > d && k <= n) { p--; if (*p == '\n') k++; }
  fprintf(stderr, "%s%s%s", dim(), p, rst());
  free(d);
}

int local_ensure(const model_cfg *m) {
  if (g_wd > 0 && g_cur == m) {           /* ours: still alive? */
    int st; if (waitpid(g_wd, &st, WNOHANG) == 0) return 0;
    g_wd = 0; fprintf(stderr, "[%s stopped; restarting it]\n", m->name);
  } else if (llm_health(m, 3)) return 0;  /* someone else's server (or a remote endpoint) */
  if (!m->launch[0]) {
    fprintf(stderr, "[%s is not answering at %s]\n", m->name, m->url);
    return -1;
  }
  if (g_wd > 0) local_stop();             /* a different local model */

  char lp[PATH_MAX]; snprintf(lp, sizeof lp, "%s/agents/tmp/heavy.lock", home());
  if (g_lock < 0) g_lock = open(lp, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
  if (g_lock >= 0 && flock(g_lock, LOCK_EX | LOCK_NB)) {
    fprintf(stderr, "[another job holds the NPU/memory lock; waiting for it (Ctrl-C to give up)]\n");
    while (flock(g_lock, LOCK_EX)) if (g_interrupt) return -1;
  }
  for (int i = 0; i < 120; i++) {
    long a = mem_avail_mb();
    if (a < 0 || a >= m->min_mb) break;
    if (!i) fprintf(stderr, "[waiting for memory: %ld MB available, need %d]\n", a, m->min_mb);
    if (g_interrupt) return -1;
    sleep(1);
  }

  char log[PATH_MAX + 16]; snprintf(log, sizeof log, "%s/server.log", adir());
  snprintf(g_stopf, sizeof g_stopf, "%s/server.stop", adir());
  unlink(g_stopf);
  int lf = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0644); if (lf >= 0) close(lf);
  char launch[1100];
  if (g_launch_ctx > 0) snprintf(launch, sizeof launch, "%s -c %d", m->launch, g_launch_ctx);
  else snprintf(launch, sizeof launch, "%s", m->launch);
  char cmd[4096];
  snprintf(cmd, sizeof cmd,
    "cd /; %s </dev/null >>'%s' 2>&1 & S=$!; "
    "while kill -0 %d 2>/dev/null && kill -0 $S 2>/dev/null && [ ! -e '%s' ]; do "
    "a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); "
    "if [ \"$a\" -lt %d ]; then log -t agentc \"MemAvailable $a MB: stopping %s\"; echo \"[agentc: MemAvailable $a MB, model stopped]\" >>'%s'; break; fi; "
    "sleep 1; done; kill $S 2>/dev/null; "
    "for i in 1 2 3 4 5 6 7 8; do kill -0 $S 2>/dev/null || exit 0; sleep 1; done; kill -9 $S 2>/dev/null",
    launch, log, (int)getpid(), g_stopf, KILL_MB, m->name, log);
  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    setsid();
    int dn = open("/dev/null", O_RDWR); if (dn >= 0) { dup2(dn, 0); dup2(dn, 1); dup2(dn, 2); }
    if (syscall(436 /* close_range */, 3U, ~0U, 0U)) for (int i = 3; i < 1024; i++) close(i);
    if (m->launch_root) execlp("su", "su", "0", "-c", cmd, (char *)NULL);
    else execl("/system/bin/sh", "sh", "-c", cmd, (char *)NULL);
    _exit(127);
  }
  g_wd = pid; g_cur = m;

  time_t t0 = time(NULL); int last = -1;
  fprintf(stderr, "%s[loading %s on the NPU", dim(), m->name);
  for (;;) {
    if (llm_health(m, 2)) break;
    int st;
    if (waitpid(g_wd, &st, WNOHANG) == g_wd) {
      g_wd = 0;
      fprintf(stderr, "]%s\n[%s failed to start; last lines of %s:]\n", rst(), m->name, log);
      tail_log(log, 8);
      return -1;
    }
    int el = (int)(time(NULL) - t0);
    if (g_interrupt || el > 600) { fprintf(stderr, "]%s\n", rst()); local_stop(); return -1; }
    if (el / 3 != last) { last = el / 3; fputc('.', stderr); }
    usleep(500000);
  }
  fprintf(stderr, " ready in %d s]%s\n", (int)(time(NULL) - t0), rst());
  return 0;
}

void local_stop(void) {
  if (g_wd <= 0) return;
  int fd = open(g_stopf, O_WRONLY | O_CREAT, 0644); if (fd >= 0) close(fd);
  int st;
  for (int i = 0; i < 120 && waitpid(g_wd, &st, WNOHANG) == 0; i++) usleep(100000);   /* up to 12 s */
  unlink(g_stopf);
  g_wd = 0; g_cur = NULL;
  if (g_lock >= 0) { flock(g_lock, LOCK_UN); close(g_lock); g_lock = -1; }
}
