// g4raw.c — FULLY RAW Tensor G4 (rio/komodo) NPU dispatch. Zero vendor libraries:
// open /dev/edgetpu, replay the exact 0xED ioctl + VII sequence captured from libedgetpu_util.so
// (vii_capture.c on g4probe), with our own dma-heap buffers, our own device VAs patched into the
// firmware descriptor FlatBuffers, and the graph token taken from the load-program response.
//
// Sequence (captured 2026-11-19, fc_ternary.dgc0):
//   CREATE_GROUP {cmdq 12, respq 6, cmd 48, resp 24, 0x58}   SET_EVENTFD{0}  _IO 0x08 (finalize group)
//   SET_EVENTFD{1}   MAP 2x512K (flags 4, die 0)   _IO 0x1a (acquire wakelock)   _IOR 0x1b (fw version)
//   VII seq0 type5 {cluster0 scratch va,size}   VII seq1 type5 {cluster1 scratch}   (cluster bits 1 / 2)
//   VII seq2 type6 {3,1}  (tpu+mem wake lock, prio 10 qos 2)
//   MAP dgc0 (flags 0, die -1)   VII seq3 type3 {exec va = dgc+0x1340, size 0x1cc0}  -> retval = graph token
//   MAP in/out (flags 0xc, die 0x101 -> 36-bit VAs)   VII seq4 type1 {token, inputs[{va,64}], outputs[{va,64}]}
//   VII code is 0x0000 for every command; firmware dispatches on the descriptor union type.
// usage (root, clean env):  ./g4raw fc_ternary.dgc0 [exec_off exec_size]
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define ED_IO(nr) _IO(0xED, nr)
#define ED_IOR(nr, sz) _IOC(_IOC_READ, 0xED, nr, sz)
#define ED_IOW(nr, sz) _IOC(_IOC_WRITE, 0xED, nr, sz)
#define ED_IOWR(nr, sz) _IOC(_IOC_READ | _IOC_WRITE, 0xED, nr, sz)
#define EDGETPU_SET_EVENTFD ED_IOW(0x05, 8)
#define EDGETPU_CREATE_GROUP ED_IOW(0x06, 20)
#define EDGETPU_FINALIZE_GROUP ED_IO(0x08)
#define EDGETPU_MAP_DMABUF ED_IOWR(0x11, 40)
#define EDGETPU_ACQUIRE_WAKELOCK ED_IO(0x1a)
#define EDGETPU_FW_VERSION ED_IOR(0x1b, 16)
#define EDGETPU_VII_COMMAND ED_IOWR(0x23, 80)
#define EDGETPU_VII_RESPONSE ED_IOWR(0x24, 24)

struct map_dmabuf { uint64_t offset, size, device_address; int32_t dmabuf_fd; uint32_t flags, die_index, pad; };
struct vii_resp { uint64_t seq; uint16_t code; int8_t cluster; uint8_t rsvd; uint32_t client_id; uint64_t retval; };
_Static_assert(sizeof(struct map_dmabuf) == 40, "map"); _Static_assert(sizeof(struct vii_resp) == 24, "resp");

static int tpu_fd = -1, efd0 = -1;
typedef struct { int fd; void *host; size_t len; uint64_t va; } dbuf;

static unsigned long long tpu_cycles(void) {
  FILE *f = fopen("/sys/devices/platform/1a000000.rio/tpu_active_cycle_count", "r"); unsigned long long v = 0;
  if (f) { if (fscanf(f, "%llu", &v) != 1) v = 0; fclose(f); } return v;
}
static void sync_buf(dbuf *b, uint64_t fl) { struct dma_buf_sync s = { fl }; ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &s); }

static int dalloc(dbuf *b, size_t len, uint32_t flags, uint32_t die, const char *what) {
  int h = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC); if (h < 0) { perror("dma_heap"); return 1; }
  struct dma_heap_allocation_data a = { .len = len, .fd_flags = O_RDWR | O_CLOEXEC };
  int r = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); if (r) { perror("HEAP_ALLOC"); return 1; }
  b->fd = a.fd; b->len = len;
  b->host = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0); if (b->host == MAP_FAILED) { perror("mmap"); return 1; }
  sync_buf(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW); memset(b->host, 0, len); sync_buf(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
  struct map_dmabuf m = { .size = len, .dmabuf_fd = a.fd, .flags = flags, .die_index = die };
  if (ioctl(tpu_fd, EDGETPU_MAP_DMABUF, &m)) { fprintf(stderr, "MAP_DMABUF %s: %s\n", what, strerror(errno)); return 1; }
  b->va = m.device_address;
  fprintf(stderr, "  map %-8s len=0x%zx flags=0x%x die=0x%x -> va=0x%llx\n", what, len, flags, die, (unsigned long long)b->va);
  return 0;
}
static void put(dbuf *b, const void *src, size_t n) {
  sync_buf(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE); memset(b->host, 0, b->len); memcpy(b->host, src, n);
  sync_buf(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}
static void wr64(uint8_t *p, size_t off, uint64_t v) { memcpy(p + off, &v, 8); }

// VII command (48 B) + 32 B tail (fence arrays; zero = none) = 80 B ioctl arg
static int vii(uint64_t seq, uint8_t prio, dbuf *d, uint32_t dsz, uint8_t qos, uint8_t cl, uint8_t b12, int ff20,
               uint64_t *retval) {
  uint8_t c[80] = { 0 };
  memcpy(c, &seq, 8); c[10] = prio; c[12] = b12;
  memcpy(c + 16, &d->va, 8); memcpy(c + 24, &dsz, 4);
  if (ff20) memset(c + 32, 0xff, 8);
  c[44] = qos; c[45] = cl;
  if (ioctl(tpu_fd, EDGETPU_VII_COMMAND, c)) { fprintf(stderr, "VII_COMMAND seq%llu: %s\n", (unsigned long long)seq, strerror(errno)); return 1; }
  struct timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
  for (;;) {
    struct vii_resp r = { 0 };
    if (!ioctl(tpu_fd, EDGETPU_VII_RESPONSE, &r)) {
      fprintf(stderr, "  VII seq%llu -> resp seq=%llu code=0x%x cluster=%d client=%u retval=0x%llx\n", (unsigned long long)seq,
              (unsigned long long)r.seq, r.code, r.cluster, r.client_id, (unsigned long long)r.retval);
      if (r.seq != seq) continue;
      if (retval) *retval = r.retval;
      return r.code != 0;
    }
    if (errno != ENOENT) { fprintf(stderr, "VII_RESPONSE: %s\n", strerror(errno)); return 1; }
    struct pollfd p = { efd0, POLLIN, 0 }; if (poll(&p, 1, 100) > 0) { uint64_t x; if (read(efd0, &x, 8) < 0) {} }
    clock_gettime(CLOCK_MONOTONIC, &t);
    if ((t.tv_sec - t0.tv_sec) > 5) { fprintf(stderr, "  VII seq%llu: TIMEOUT (no response in 5 s)\n", (unsigned long long)seq); return 1; }
  }
}

// ---- descriptor templates (bytes captured from libedgetpu_util.so; VA/token fields patched at runtime) ----
static const uint8_t D_SCRATCH[0x48] = {   // type 5: vector<{u64 va, u64 size}> @0x34 (len 1), va @0x38, size @0x40
  0x14,0,0,0, 0,0,0,0, 0,0, 0x0a,0, 0x12,0, 0x08,0, 0x07,0, 0x0c,0, 0x0a,0,0,0, 0,0,0,0x05, 0x30,0,0,0,
  0x0c,0,0,0, 0,0, 0x06,0, 0x08,0, 0x04,0, 0x06,0,0,0, 0x04,0,0,0, 0x01,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0 };
static const uint8_t D_WAKE[0x30] = {      // type 6: {u16 3, u16 1}
  0x10,0,0,0, 0,0, 0x0a,0, 0x10,0, 0x08,0, 0x07,0, 0x0c,0, 0x0a,0,0,0, 0,0,0,0x06, 0x18,0,0,0, 0x0c,0,0,0,
  0x08,0, 0x08,0, 0x04,0, 0x06,0, 0x08,0,0,0, 0x03,0, 0x01,0 };
static const uint8_t D_LOAD[0x84] = {      // type 3: struct{u64 exec_va @0x38, u64 exec_size @0x40} ...
  0x18,0,0,0, 0,0,0,0, 0,0,0,0, 0,0, 0x0a,0, 0x12,0, 0x08,0, 0x07,0, 0x0c,0, 0x0a,0,0,0, 0,0,0,0x03,
  0x6c,0,0,0, 0x10,0,0,0, 0,0, 0x0a,0, 0x18,0, 0x04,0, 0,0, 0x14,0, 0x0a,0,0,0, 0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0, 0x04,0,0,0, 0x38,0,0,0, 0x0c,0,0,0, 0x08,0, 0x0c,0, 0x04,0, 0x08,0, 0x08,0,0,0,
  0x0c,0,0,0, 0x04,0,0,0, 0,0,0,0, 0x01,0,0,0, 0x0c,0,0,0, 0,0, 0x06,0, 0x08,0, 0x04,0, 0x06,0,0,0,
  0x04,0,0,0 };
static const uint8_t D_EXEC[0xd8] = {      // type 1: token @0x68; outputs vec @0xac {va @0xb0, size @0xb8}; inputs vec @0xc4 {va @0xc8, size @0xd0}
  0x1c,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0, 0x0a,0, 0x12,0, 0x08,0, 0x07,0, 0x0c,0, 0x0a,0,0,0,
  0,0,0,0x01, 0xb8,0,0,0, 0x24,0,0,0, 0,0, 0x1e,0, 0x2c,0, 0x08,0, 0x0c,0, 0x1c,0, 0x24,0, 0,0, 0,0, 0,0,
  0,0, 0x04,0, 0x06,0, 0x10,0, 0x14,0, 0x18,0, 0x1e,0,0,0, 0x03,0, 0x01,0, 0x70,0,0,0, 0x54,0,0,0, 0x20,0,0,0,
  0xff,0xff,0xff,0xff, 0x14,0,0,0, 0,0,0,0,0,0,0,0, 0x02,0,0,0,0,0,0,0, 0,0,0,0, 0x20,0,0,0,
  0x0c,0,0,0, 0x08,0, 0x0c,0, 0x04,0, 0x08,0, 0x08,0,0,0, 0x0c,0,0,0, 0x04,0,0,0, 0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0, 0,0,0,0, 0x01,0,0,0, 0,0,0,0,0,0,0,0, 0x40,0,0,0,0,0,0,0,
  0,0,0,0, 0x01,0,0,0, 0,0,0,0,0,0,0,0, 0x40,0,0,0,0,0,0,0 };

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s model.dgc0 [exec_off exec_size]\n", argv[0]); return 1; }
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
  fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *dgc = malloc(n); if (fread(dgc, 1, n, f) != n) return 1; fclose(f);
  uint64_t xoff = argc > 3 ? strtoull(argv[2], 0, 0) : 0x1340, xsz = argc > 3 ? strtoull(argv[3], 0, 0) : 0;
  if (!xsz) { uint32_t l; memcpy(&l, dgc + xoff - 4, 4); xsz = l; }   // nested executable is length-prefixed
  fprintf(stderr, "model %s %zu B, executable @+0x%llx size 0x%llx\n", argv[1], n, (unsigned long long)xoff, (unsigned long long)xsz);

  tpu_fd = open("/dev/edgetpu", O_RDWR | O_CLOEXEC); if (tpu_fd < 0) { perror("/dev/edgetpu"); return 2; }
  uint8_t grp[20] = { 0x0c,0,0,0, 0x06,0,0,0, 0x30,0,0,0, 0x18,0,0,0, 0x58,0,0,0 };
  if (ioctl(tpu_fd, EDGETPU_CREATE_GROUP, grp)) { perror("CREATE_GROUP"); return 2; }
  efd0 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK); int efd1 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  int32_t ev0[2] = { 0, efd0 }, ev1[2] = { 1, efd1 };
  if (ioctl(tpu_fd, EDGETPU_SET_EVENTFD, ev0)) { perror("SET_EVENTFD 0"); return 2; }
  if (ioctl(tpu_fd, EDGETPU_FINALIZE_GROUP)) { perror("_IO 0x08"); return 2; }
  if (ioctl(tpu_fd, EDGETPU_SET_EVENTFD, ev1)) { perror("SET_EVENTFD 1"); return 2; }
  dbuf s0, s1, dsc, dwk, dg, dld, bin, bout;
  if (dalloc(&s0, 0x80000, 4, 0, "scratch0") || dalloc(&s1, 0x80000, 4, 0, "scratch1")) return 3;
  if (ioctl(tpu_fd, EDGETPU_ACQUIRE_WAKELOCK)) { perror("_IO 0x1a"); return 3; }
  uint32_t fw[4] = { 0 };
  if (ioctl(tpu_fd, EDGETPU_FW_VERSION, fw)) perror("_IOR 0x1b"); else fprintf(stderr, "  fw 0x1b: %u %u %u %u\n", fw[0], fw[1], fw[2], fw[3]);

  uint8_t t[0x100]; uint64_t tok = 0;
  if (dalloc(&dsc, 0x1000, 0, 0xffffffff, "desc0")) return 4;
  memcpy(t, D_SCRATCH, sizeof D_SCRATCH); wr64(t, 0x38, s0.va); wr64(t, 0x40, s0.len); put(&dsc, t, sizeof D_SCRATCH);
  if (vii(0, 11, &dsc, 0x80, 0, 0x01, 0, 0, NULL)) return 4;
  memcpy(t, D_SCRATCH, sizeof D_SCRATCH); wr64(t, 0x38, s1.va); wr64(t, 0x40, s1.len); put(&dsc, t, sizeof D_SCRATCH);
  if (vii(1, 11, &dsc, 0x80, 0, 0x02, 0, 0, NULL)) return 4;
  if (dalloc(&dwk, 0x1000, 0, 0xffffffff, "desc1")) return 4;
  put(&dwk, D_WAKE, sizeof D_WAKE);
  if (vii(2, 10, &dwk, 0x40, 2, 0x01, 0, 0, NULL)) return 4;

  if (dalloc(&dg, (n + 4095) & ~(size_t)4095, 0, 0xffffffff, "dgc0")) return 5;
  put(&dg, dgc, n);
  if (dalloc(&dld, 0x1000, 0, 0xffffffff, "desc2")) return 5;
  memcpy(t, D_LOAD, sizeof D_LOAD); wr64(t, 0x38, dg.va + xoff); wr64(t, 0x40, xsz); put(&dld, t, sizeof D_LOAD);
  if (vii(3, 11, &dld, 0x100, 0, 0x01, 0, 0, &tok)) return 5;
  fprintf(stderr, "  graph token = 0x%llx\n", (unsigned long long)tok);

  if (dalloc(&bin, 0x1000, 0xc, 0x101, "input") || dalloc(&bout, 0x1000, 0xc, 0x101, "output")) return 6;
  const char *xs = getenv("G4RAW_X"); float xv = xs ? strtof(xs, 0) : 1.0f;   // fc_ternary: [1,8] filled with x
  float in[16] = { 0 }; for (int i = 0; i < 8; i++) in[i] = xv;
  put(&bin, in, sizeof in);
  uint8_t aa[64]; memset(aa, 0xAA, 64); put(&bout, aa, 64);
  memcpy(t, D_EXEC, sizeof D_EXEC); wr64(t, 0x68, tok);
  wr64(t, 0xb0, bout.va); wr64(t, 0xb8, 64); wr64(t, 0xc8, bin.va); wr64(t, 0xd0, 64);
  put(&dld, t, sizeof D_EXEC);
  unsigned long long c0 = tpu_cycles();
  int bad = vii(4, 11, &dld, 0x100, 1, 0x81, 0x40, 1, NULL);
  unsigned long long c1 = tpu_cycles();
  sync_buf(&bout, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
  float *o = bout.host; int nan = 0;
  printf("==> RAW %s  TPU_cycle_delta=%llu  NPU_OUT=[", bad ? "FAIL" : "ok", c1 - c0);
  for (int i = 0; i < 4; i++) { printf("%s%.6f", i ? " " : "", o[i]); if (o[i] != o[i]) nan++; }
  printf("] nan=%d  (expect 0.1 2.2 -3.7 3.4)\n", nan);
  sync_buf(&bout, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
  close(tpu_fd);
  return bad;
}
