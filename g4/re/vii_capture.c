/* vii_capture.c — LD_PRELOAD into a process that drives the edgetpu device IN-PROCESS (e.g. g4probe via
 * libedgetpu_util.so) and dump the exact VII traffic the vendor library builds:
 *   - every 0xED ioctl's arg struct (before/after)
 *   - MAP_DMABUF: remember (device_address, size, dmabuf_fd) and mmap the dma-buf read-only
 *   - VII_COMMAND: decode the 48B command and HEXDUMP the bytes at dma_descriptor.address/size by
 *     resolving it into a mapped dma-buf (this is the firmware command descriptor FlatBuffer)
 * Output: stderr.  Build: clang -shared -fPIC -O2 -o libviicap.so vii_capture.c -ldl
 * Bionic ioctl prototype is int ioctl(int, int, ...); we do NOT include <sys/ioctl.h>. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int (*real_ioctl)(int, int, ...);
#define REQU(op) ((unsigned long)(unsigned int)(op))
#define IOC_TYPE(r) (((r) >> 8) & 0xff)
#define IOC_NR(r) ((r) & 0xff)
#define IOC_SIZE(r) (((r) >> 16) & 0x3fff)

static void hexdump(const char *tag, const void *p, unsigned n) {
  const unsigned char *b = p; fprintf(stderr, "  %s (%u B):", tag, n);
  for (unsigned i = 0; i < n; i++) { if (i % 16 == 0) fprintf(stderr, "\n    %04x: ", i); fprintf(stderr, "%02x ", b[i]); }
  fprintf(stderr, "\n");
}

typedef struct { uint64_t va, size; int fd; void *host; } region_t;
static region_t R[64]; static int nR;

static void remember(uint64_t va, uint64_t size, int fd) {
  if (nR >= 64) return;
  int dfd = dup(fd); void *h = dfd >= 0 ? mmap(NULL, size, PROT_READ, MAP_SHARED, dfd, 0) : MAP_FAILED;
  R[nR++] = (region_t){ va, size, fd, h == MAP_FAILED ? NULL : h };
  fprintf(stderr, "    [cap] region#%d va=0x%llx size=0x%llx dmabuf_fd=%d host=%p\n", nR - 1,
          (unsigned long long)va, (unsigned long long)size, fd, h == MAP_FAILED ? NULL : h);
}
static const void *resolve(uint64_t va, uint64_t n, int *idx) {
  for (int i = 0; i < nR; i++)
    if (R[i].host && va >= R[i].va && va + n <= R[i].va + R[i].size) { *idx = i; return (char *)R[i].host + (va - R[i].va); }
  return NULL;
}

int ioctl(int fd, int op, ...) {
  if (!real_ioctl) real_ioctl = dlsym(RTLD_NEXT, "ioctl");
  va_list ap; va_start(ap, op); void *arg = va_arg(ap, void *); va_end(ap);
  unsigned long req = REQU(op); int edge = IOC_TYPE(req) == 0xED; unsigned sz = IOC_SIZE(req), nr = IOC_NR(req);
  if (edge && arg && sz && sz <= 256) {
    fprintf(stderr, "[cap] fd=%d nr=0x%02x size=%u BEFORE\n", fd, nr, sz); hexdump("in", arg, sz);
    if (nr == 0x23 && sz >= 48) {   /* VII_COMMAND: seq@0 code@8 prio@10 dma.addr@16 dma.size@24 dma.flags@28 */
      const unsigned char *c = arg; uint64_t seq, addr; uint16_t code; uint32_t dsz, dfl;
      memcpy(&seq, c, 8); memcpy(&code, c + 8, 2); memcpy(&addr, c + 16, 8); memcpy(&dsz, c + 24, 4); memcpy(&dfl, c + 28, 4);
      fprintf(stderr, "    [cap] VII_COMMAND seq=%llu code=0x%04x prio=%u dma.addr=0x%llx dma.size=0x%x dma.flags=0x%x cluster_bits=0x%02x qos=%u\n",
              (unsigned long long)seq, code, c[10], (unsigned long long)addr, dsz, dfl, c[45], c[44]);
      int idx = -1; const void *p = resolve(addr, dsz, &idx);
      if (p) { fprintf(stderr, "    [cap] descriptor lives in region#%d (+0x%llx)\n", idx, (unsigned long long)(addr - R[idx].va));
               hexdump("VII_DESCRIPTOR", p, dsz > 4096 ? 4096 : dsz); }
      else fprintf(stderr, "    [cap] descriptor va not in a captured dma-buf region\n");
    }
  }
  int rc = real_ioctl(fd, op, arg);
  if (edge && arg && sz && sz <= 256) {
    fprintf(stderr, "[cap] fd=%d nr=0x%02x rc=%d AFTER\n", fd, nr, rc); hexdump("out", arg, sz);
    if (nr == 0x11 && rc == 0 && sz >= 32) {   /* MAP_DMABUF: offset@0 size@8 device_address@16 dmabuf_fd@24 */
      const unsigned char *c = arg; uint64_t size, va; int32_t dfd;
      memcpy(&size, c + 8, 8); memcpy(&va, c + 16, 8); memcpy(&dfd, c + 24, 4); remember(va, size, dfd);
    }
  }
  return rc;
}
