// udmabuf_cost — per-call cost of composing a p1 from page ranges of a memfd via udmabuf and importing/mapping it to
// the NPU (route A for one-call-per-layer experts): udmabuf_cost [MB per range] [ranges] [iters]
#include "npu_g6.h"
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
int main(int argc, char **argv) {
  size_t mb = argc > 1 ? atoi(argv[1]) : 3; int nr = argc > 2 ? atoi(argv[2]) : 8, it = argc > 3 ? atoi(argv[3]) : 50;
  size_t rsz = mb << 20, pool = rsz * nr * 4;                     // memfd holds 4x the ranges (pick scattered ranges)
  int mfd = (int)syscall(SYS_memfd_create, "experts", MFD_ALLOW_SEALING); if (mfd < 0 || ftruncate(mfd, pool)) { perror("memfd"); return 1; }
  if (fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK)) { perror("seal"); return 1; }
  char *p = mmap(NULL, pool, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0); memset(p, 1, pool);   // populate pages
  int ud = open("/dev/udmabuf", O_RDWR); if (ud < 0) { perror("udmabuf"); return 1; }
  g6_dev *d = g6_open(6); if (!d) return 2;
  double tc = 0, ti = 0, tf = 0;
  for (int i = 0; i < it; ++i) {
    struct udmabuf_create_list *l = calloc(1, sizeof *l + nr * sizeof(struct udmabuf_create_item)); l->flags = UDMABUF_FLAGS_CLOEXEC; l->count = nr;
    for (int r = 0; r < nr; ++r) { l->list[r].memfd = mfd; l->list[r].offset = (size_t)((r * 3 + i) % (nr * 4)) * rsz; l->list[r].size = rsz; }
    double a = g6_now_ms(); int fd = ioctl(ud, UDMABUF_CREATE_LIST, l); double b = g6_now_ms(); free(l);
    if (fd < 0) { perror("UDMABUF_CREATE_LIST"); return 3; }
    g6_buf *gb = g6_import_fd(d, fd, rsz * nr, 0); double c = g6_now_ms(); if (!gb) return 4;
    g6_buf_free(gb); double e = g6_now_ms();
    if (i >= 3) { tc += b - a; ti += c - b; tf += e - c; }
  }
  int n = it - 3; printf("udmabuf %zu MB (%d ranges of %zu MB): create %.3f ms, import+map %.3f ms, unmap+free %.3f ms per call\n", rsz * nr >> 20, nr, mb, tc / n, ti / n, tf / n);
  return 0;
}
