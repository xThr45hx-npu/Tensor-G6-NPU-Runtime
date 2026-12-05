// g4probe.c — libnpu_g6's in-process DarwinnApi2 flow, ported to the Tensor G4 (komodo/rio).
// No Binder, no Tachyon, no LiteRt: dlopen /vendor/lib64/libedgetpu_util.so (same 230-symbol API as G6)
// and let the vendor library build the VII descriptors + do the ioctls in OUR process.
// usage (root): ./g4probe2 <model.dgc0> <nin> <nout> [outprefix]   (oracle: deterministic inputs, raw outputs dumped)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct { uint64_t code; const char *msg; } St;
static St (*GetDefaultDeviceSpec)(int *, uint8_t *, int *, int *, const char **, int *);
static St (*CreateVirtualDevice)(int, uint8_t, int, int, const char *, int, void **);
static void *(*EdgeTpuDevice_GetVirtualDevice)(void *);
static void *(*VirtualDevice_GetBufferFactory)(void *);
static St (*VirtualDevice_RegisterGraphWithExternalParameter)(void *, const void *, size_t, int, int, int, int, void **, size_t, void **);
static St (*Graph_GetInputTensor)(void *, int, void **), (*Graph_GetOutputTensor)(void *, int, void **);
static size_t (*TensorInfo_SizeBytes)(void *);
static void *(*AllocateMemoryOptions2)(int, int, int, int);
static St (*BufferFactory_ImportBufferByFd)(void *, void *, int, int, size_t, size_t, void **);
static St (*Buffer_MapToDevice)(void *), (*Buffer_FlushCache)(void *), (*Buffer_InvalidateCache)(void *);
static St (*VirtualDevice_CreateInferenceRequest)(void *, void *, void **);
static St (*InferenceRequest_AddInput)(void *, int, void *), (*InferenceRequest_AddOutput)(void *, int, void *);
static St (*VirtualDevice_Submit)(void *, void *), (*Request_Wait)(void *);
static void (*Request_Free)(void *);
static St (*VirtualDevice_CreateTpuAndMemoryWakeLock)(void *, int, int, void **);
static St (*VirtualDevice_CreateAcquireWakeLockRequest)(void *, void *, void **);

#define LOAD(n) do { *(void **)&n = dlsym(L, "DarwinnApi2_" #n); if (!n) *(void **)&n = dlsym(L, "DarwinnDelegate_" #n); \
  if (!n) { fprintf(stderr, "missing %s\n", #n); return 2; } } while (0)
static int bad(St s, const char *w) { if (!s.code) { fprintf(stderr, "  ok   %s\n", w); return 0; }
  fprintf(stderr, "  FAIL %s: code %llu %s\n", w, (unsigned long long)s.code, s.msg ? s.msg : ""); return 1; }
static unsigned long long tpu(void) { FILE *f = fopen("/sys/devices/platform/1a000000.rio/tpu_active_cycle_count", "r");
  unsigned long long v = 0; if (f) { if (fscanf(f, "%llu", &v) != 1) v = 0; fclose(f); } return v; }

typedef struct { void *host, *dev; size_t size; int fd; } buf_t;
static void *vfac, *vmem;
static int alloc_buf(buf_t *b, size_t size) {
  int h = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC); if (h < 0) { perror("dma_heap"); return 1; }
  struct dma_heap_allocation_data a = { .len = (size + 4095) & ~(size_t)4095, .fd_flags = O_RDWR | O_CLOEXEC };
  int r = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); if (r < 0) { perror("HEAP_ALLOC"); return 1; }
  size = (size + 63) & ~(size_t)63;            /* G4 DarwiNN: I/O buffers must be padded to 64 B */
  b->size = size; b->fd = a.fd;
  b->host = mmap(NULL, a.len, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0); if (b->host == MAP_FAILED) return 1;
  if (bad(BufferFactory_ImportBufferByFd(vfac, vmem, 0, a.fd, size, 0, &b->dev), "ImportBufferByFd")) return 1;
  return bad(Buffer_MapToDevice(b->dev), "MapToDevice");
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s model.dgc0 [regmode]\n", argv[0]); return 1; }
  if (argc < 4) { fprintf(stderr, "usage: %s model.dgc0 nin nout [outprefix]\n", argv[0]); return 1; }
  int mode = 0;
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
  fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
  void *dgc = malloc(n); if (fread(dgc, 1, n, f) != n) return 1; fclose(f);
  { size_t base = 0; for (size_t k = 4; k + 4 <= n && k < 65536; k++) if (!memcmp((char *)dgc + k, "DGC0", 4)) { base = k - 4; break; }
    if (base) { memmove(dgc, (char *)dgc + base, n - base); n -= base; fprintf(stderr, "  stripped %zu-byte cache wrapper\n", base); } }
  fprintf(stderr, "model %s  %zu B  magic=%.4s\n", argv[1], n, (char *)dgc + 4);

  void *L = dlopen("/vendor/lib64/libedgetpu_util.so", RTLD_NOW | RTLD_LOCAL);
  if (!L) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
  LOAD(GetDefaultDeviceSpec); LOAD(CreateVirtualDevice); LOAD(EdgeTpuDevice_GetVirtualDevice); LOAD(VirtualDevice_GetBufferFactory);
  LOAD(VirtualDevice_RegisterGraphWithExternalParameter); LOAD(Graph_GetInputTensor); LOAD(Graph_GetOutputTensor);
  LOAD(TensorInfo_SizeBytes); LOAD(AllocateMemoryOptions2); LOAD(BufferFactory_ImportBufferByFd);
  LOAD(Buffer_MapToDevice); LOAD(Buffer_FlushCache); LOAD(Buffer_InvalidateCache);
  LOAD(VirtualDevice_CreateInferenceRequest); LOAD(InferenceRequest_AddInput); LOAD(InferenceRequest_AddOutput);
  LOAD(VirtualDevice_Submit); LOAD(Request_Wait); LOAD(Request_Free);
  LOAD(VirtualDevice_CreateTpuAndMemoryWakeLock); LOAD(VirtualDevice_CreateAcquireWakeLockRequest);

  int fam = 0, dt = 0, cnt = 0, fl = 0; uint8_t ht = 0; const char *sp = NULL; void *edev = NULL, *wl = NULL, *wr = NULL;
  if (bad(GetDefaultDeviceSpec(&fam, &ht, &dt, &cnt, &sp, &fl), "GetDefaultDeviceSpec")) return 3;
  fprintf(stderr, "  spec: family=%d hwtype=%u devtype=%d count=%d spec=\"%s\" flags=%d\n", fam, ht, dt, cnt, sp ? sp : "(null)", fl);
  if (bad(CreateVirtualDevice(fam, ht, dt, cnt, sp, fl, &edev), "CreateVirtualDevice")) return 3;
  void *vdev = EdgeTpuDevice_GetVirtualDevice(edev); vfac = VirtualDevice_GetBufferFactory(vdev);
  if (bad(VirtualDevice_CreateTpuAndMemoryWakeLock(vdev, 3, 1, &wl), "CreateTpuAndMemoryWakeLock")) return 3;
  if (bad(VirtualDevice_CreateAcquireWakeLockRequest(vdev, wl, &wr), "CreateAcquireWakeLockRequest")) return 3;
  if (bad(VirtualDevice_Submit(vdev, wr), "Submit(acquire)") || bad(Request_Wait(wr), "Wait(acquire)")) return 3;
  Request_Free(wr);
  vmem = AllocateMemoryOptions2(0, 1, 1, 0);

  // RegisterGraph int args: G6 uses (0,0,1,0). Try variants for the monolithic G4 DGC0 (no external params).
  static const int m4[4][4] = { {0, 0, 1, 0}, {0, 0, 0, 0}, {0, 0, 1, 1}, {1, 0, 1, 0} };
  void *g = NULL;
  const int *a = m4[mode & 3];
  fprintf(stderr, "RegisterGraph args (%d,%d,%d,%d), 0 external params\n", a[0], a[1], a[2], a[3]);
  if (bad(VirtualDevice_RegisterGraphWithExternalParameter(vdev, dgc, n, a[0], a[1], a[2], a[3], NULL, 0, &g), "RegisterGraph")) return 4;

  int nin = atoi(argv[2]), nout = atoi(argv[3]); const char *pfx = argc > 4 ? argv[4] : "vout";
  buf_t bi[16], bo[16]; size_t isz[16], osz[16];
  for (int i = 0; i < nin; i++) { void *t = NULL; if (bad(Graph_GetInputTensor(g, i, &t), "GetInputTensor")) return 5;
    isz[i] = TensorInfo_SizeBytes(t); if (alloc_buf(&bi[i], isz[i])) return 6;
    float *p = bi[i].host; for (size_t k = 0; k < isz[i] / 4; k++) p[k] = (float)((int)((k * 7 + i * 3) % 17) - 8) / 8.0f;
    fprintf(stderr, "  in[%d] %zu B\n", i, isz[i]); if (bad(Buffer_FlushCache(bi[i].dev), "Flush(in)")) return 6; }
  for (int i = 0; i < nout; i++) { void *t = NULL; if (bad(Graph_GetOutputTensor(g, i, &t), "GetOutputTensor")) return 5;
    osz[i] = TensorInfo_SizeBytes(t); if (alloc_buf(&bo[i], osz[i])) return 6; memset(bo[i].host, 0xAA, osz[i]);
    fprintf(stderr, "  out[%d] %zu B\n", i, osz[i]); if (bad(Buffer_FlushCache(bo[i].dev), "Flush(out)")) return 6; }
  void *r = NULL; unsigned long long t0 = tpu();
  if (bad(VirtualDevice_CreateInferenceRequest(vdev, g, &r), "CreateInferenceRequest")) return 7;
  for (int i = 0; i < nin; i++) if (bad(InferenceRequest_AddInput(r, i, bi[i].dev), "AddInput")) return 7;
  for (int i = 0; i < nout; i++) if (bad(InferenceRequest_AddOutput(r, i, bo[i].dev), "AddOutput")) return 7;
  if (bad(VirtualDevice_Submit(vdev, r), "Submit(infer)") || bad(Request_Wait(r), "Wait(infer)")) return 8;
  unsigned long long t1 = tpu(); Request_Free(r);
  for (int i = 0; i < nout; i++) { if (bad(Buffer_InvalidateCache(bo[i].dev), "Invalidate(out)")) return 9;
    char fn[256]; snprintf(fn, sizeof fn, "%s_%d.bin", pfx, i); FILE *o = fopen(fn, "wb"); fwrite(bo[i].host, 1, osz[i], o); fclose(o);
    float *fo = bo[i].host; printf("  out[%d] -> %s  first: %g %g %g %g\n", i, fn, fo[0], fo[1], fo[2], fo[3]); }
  printf("==> VENDOR TPU_cycle_delta=%llu\n", t1 - t0);
  return 0;
}
