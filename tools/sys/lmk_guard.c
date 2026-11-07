// lmk_guard — keep chosen app processes out of lmkd's kill range (root daemon).
// lmkd only kills processes with oom adj >= 0 and takes each app's adj from ActivityManager over /dev/socket/lmkd
// (LMK_PROCPRIO). This daemon re-sends LMK_PROCPRIO with a negative adj (default -800, like persistent system apps)
// for every process whose cmdline matches one of the given names, once per interval, so an ActivityManager reset
// lasts at most one interval. Kernel OOM is also covered (lmkd writes /proc/<pid>/oom_score_adj itself).
//   lmk_guard [-i ms] [-a adj] <process name> [...]       e.g. lmk_guard com.termux
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

enum { LMK_PROCPRIO = 1, PROC_TYPE_APP = 0 };
static int lmkd_connect(void) {
  int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0); if (fd < 0) return -1;
  struct sockaddr_un a = {0}; a.sun_family = AF_UNIX; strcpy(a.sun_path, "/dev/socket/lmkd");
  if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }
  return fd;
}
static int procprio(int fd, int pid, int uid, int adj) {
  int32_t pk[5] = { (int32_t)htonl(LMK_PROCPRIO), (int32_t)htonl(pid), (int32_t)htonl(uid), (int32_t)htonl(adj), (int32_t)htonl(PROC_TYPE_APP) };
  return send(fd, pk, sizeof pk, MSG_NOSIGNAL) == (ssize_t)sizeof pk ? 0 : -1;
}
static int cur_adj(int pid) {
  char p[64], b[32]; snprintf(p, sizeof p, "/proc/%d/oom_score_adj", pid); int fd = open(p, O_RDONLY); if (fd < 0) return 9999;
  int n = (int)read(fd, b, sizeof b - 1); close(fd); if (n <= 0) return 9999; b[n] = 0; return atoi(b);
}
int main(int argc, char **argv) {
  int ms = 1000, adj = -800, o;
  while ((o = getopt(argc, argv, "i:a:")) != -1) { if (o == 'i') ms = atoi(optarg); else if (o == 'a') adj = atoi(optarg); }
  if (optind >= argc) { fprintf(stderr, "usage: %s [-i ms] [-a adj] <process name> [...]\n", argv[0]); return 1; }
  if (adj < -1000 || adj > 1000) return 1;
  int fd = -1; long sent = 0;
  for (;;) {
    if (fd < 0 && (fd = lmkd_connect()) < 0) { fprintf(stderr, "lmk_guard: cannot connect to lmkd: %s\n", strerror(errno)); sleep(5); continue; }
    DIR *d = opendir("/proc"); struct dirent *e;
    while (d && (e = readdir(d))) {
      int pid = atoi(e->d_name); if (pid <= 0) continue;
      char p[64], cmd[256]; snprintf(p, sizeof p, "/proc/%d/cmdline", pid); int cf = open(p, O_RDONLY); if (cf < 0) continue;
      int n = (int)read(cf, cmd, sizeof cmd - 1); close(cf); if (n <= 0) continue; cmd[n] = 0;
      for (int i = optind; i < argc; ++i) {
        if (strcmp(cmd, argv[i])) continue;
        if (cur_adj(pid) == adj) break;                          // already ours (AM has not reset it)
        struct stat st; snprintf(p, sizeof p, "/proc/%d", pid); if (stat(p, &st)) break;
        if (procprio(fd, pid, (int)st.st_uid, adj)) { close(fd); fd = -1; break; }
        if (++sent <= 3 || sent % 100 == 0) fprintf(stderr, "lmk_guard: %s pid %d uid %d -> adj %d (#%ld)\n", argv[i], pid, (int)st.st_uid, adj, sent);
        break;
      }
    }
    if (d) closedir(d);
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L }; nanosleep(&ts, NULL);
  }
}
