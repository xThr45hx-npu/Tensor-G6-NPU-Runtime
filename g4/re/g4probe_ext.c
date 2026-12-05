// g4probe_ext.c — drive the G4 vendor DarwinnApi2 external-parameter path, to capture (with libviicap.so) how
// Graph_SetExternalParameter swaps a registered graph's params and how UnregisterGraph frees a graph slot.
// usage (root): ./g4probe_ext model.dgc0 params1.bin params2.bin x.bin outdir [n_ext_at_register=1] [set_idx=0]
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
static St (*Graph_SetExternalParameter)(void *, int, void *), (*VirtualDevice_UnregisterGraph)(void *, void *);
#define LOAD(n) do { *(void **)&n = dlsym(L, "DarwinnApi2_" #n); if (!n) *(void **)&n = dlsym(L, "DarwinnDelegate_" #n); \
  if (!n) { fprintf(stderr, "missing %s\n", #n); return 2; } } while (0)
static int bad(St s, const char *w) { if (!s.code) { fprintf(stderr, "  ok   %s\n", w); return 0; }
  fprintf(stderr, "  FAIL %s: code %llu %s\n", w, (unsigned long long)s.code, s.msg ? s.msg : ""); return 1; }
typedef struct { void *host, *dev; size_t size; int fd; } buf_t;
static void *vfac, *vmem;
static int alloc_buf(buf_t *b, size_t size, const char *what) {
  int h = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC); if (h < 0) { perror("dma_heap"); return 1; }
  struct dma_heap_allocation_data a = { .len = (size + 4095) & ~(size_t)4095, .fd_flags = O_RDWR | O_CLOEXEC };
  int r = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); if (r < 0) { perror("HEAP_ALLOC"); return 1; }
  size = (size + 63) & ~(size_t)63; b->size = size; b->fd = a.fd;
  b->host = mmap(NULL, a.len, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0); if (b->host == MAP_FAILED) return 1;
  fprintf(stderr, "[probe] alloc %s %zu B fd=%d\n", what, size, a.fd);
  if (bad(BufferFactory_ImportBufferByFd(vfac, vmem, 0, a.fd, size, 0, &b->dev), "ImportBufferByFd")) return 1;
  return bad(Buffer_MapToDevice(b->dev), "MapToDevice");
}
static void *rd(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  void *b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b; }
static int infer(void *vdev, void *g, buf_t *bi, buf_t *bo, const char *od, const char *tag) {
  void *r = NULL; fprintf(stderr, "[probe] ===== infer %s\n", tag);
  if (bad(VirtualDevice_CreateInferenceRequest(vdev, g, &r), "CreateInferenceRequest")) return 1;
  if (bad(InferenceRequest_AddInput(r, 0, bi->dev), "AddInput") || bad(InferenceRequest_AddOutput(r, 0, bo->dev), "AddOutput")) return 1;
  if (bad(VirtualDevice_Submit(vdev, r), "Submit") || bad(Request_Wait(r), "Wait")) return 1;
  Request_Free(r); bad(Buffer_InvalidateCache(bo->dev), "Invalidate");
  char fn[512]; snprintf(fn, sizeof fn, "%s/ext_%s.bin", od, tag); FILE *f = fopen(fn, "wb"); fwrite(bo->host, 1, bo->size, f); fclose(f);
  float *o = bo->host; printf("%s: %g %g %g %g -> %s\n", tag, o[0], o[1], o[2], o[3], fn); fflush(stdout); return 0;
}
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s model.dgc0 params1.bin params2.bin x.bin outdir [n_ext=1] [set_idx=0]\n", argv[0]); return 1; }
  int next = argc > 6 ? atoi(argv[6]) : 1, sidx = argc > 7 ? atoi(argv[7]) : 0;
  size_t n, np1, np2, nx; void *dgc = rd(argv[1], &n), *p1 = rd(argv[2], &np1), *p2 = rd(argv[3], &np2), *x = rd(argv[4], &nx);
  void *L = dlopen("/vendor/lib64/libedgetpu_util.so", RTLD_NOW | RTLD_LOCAL); if (!L) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
  LOAD(GetDefaultDeviceSpec); LOAD(CreateVirtualDevice); LOAD(EdgeTpuDevice_GetVirtualDevice); LOAD(VirtualDevice_GetBufferFactory);
  LOAD(VirtualDevice_RegisterGraphWithExternalParameter); LOAD(Graph_GetInputTensor); LOAD(Graph_GetOutputTensor);
  LOAD(TensorInfo_SizeBytes); LOAD(AllocateMemoryOptions2); LOAD(BufferFactory_ImportBufferByFd);
  LOAD(Buffer_MapToDevice); LOAD(Buffer_FlushCache); LOAD(Buffer_InvalidateCache);
  LOAD(VirtualDevice_CreateInferenceRequest); LOAD(InferenceRequest_AddInput); LOAD(InferenceRequest_AddOutput);
  LOAD(VirtualDevice_Submit); LOAD(Request_Wait); LOAD(Request_Free);
  LOAD(VirtualDevice_CreateTpuAndMemoryWakeLock); LOAD(VirtualDevice_CreateAcquireWakeLockRequest);
  LOAD(Graph_SetExternalParameter); LOAD(VirtualDevice_UnregisterGraph);
  int fam = 0, dt = 0, cnt = 0, fl = 0; uint8_t ht = 0; const char *sp = NULL; void *edev = NULL, *wl = NULL, *wr = NULL;
  if (bad(GetDefaultDeviceSpec(&fam, &ht, &dt, &cnt, &sp, &fl), "GetDefaultDeviceSpec") || bad(CreateVirtualDevice(fam, ht, dt, cnt, sp, fl, &edev), "CreateVirtualDevice")) return 3;
  void *vdev = EdgeTpuDevice_GetVirtualDevice(edev); vfac = VirtualDevice_GetBufferFactory(vdev);
  if (bad(VirtualDevice_CreateTpuAndMemoryWakeLock(vdev, 3, 1, &wl), "WakeLock") || bad(VirtualDevice_CreateAcquireWakeLockRequest(vdev, wl, &wr), "AcquireReq")) return 3;
  if (bad(VirtualDevice_Submit(vdev, wr), "Submit(acquire)") || bad(Request_Wait(wr), "Wait(acquire)")) return 3;
  Request_Free(wr); vmem = AllocateMemoryOptions2(0, 1, 1, 0);
  buf_t bp1, bp2; if (alloc_buf(&bp1, np1, "params1") || alloc_buf(&bp2, np2, "params2")) return 4;
  memcpy(bp1.host, p1, np1); memcpy(bp2.host, p2, np2); Buffer_FlushCache(bp1.dev); Buffer_FlushCache(bp2.dev);
  void *ext[4] = { bp1.dev, bp1.dev, bp1.dev, bp1.dev }; void *g = NULL;
  fprintf(stderr, "[probe] ===== RegisterGraphWithExternalParameter (%d external)\n", next);
  if (bad(VirtualDevice_RegisterGraphWithExternalParameter(vdev, dgc, n, 0, 0, 1, 0, next ? ext : NULL, (size_t)next, &g), "RegisterGraph")) return 5;
  void *ti, *to; if (bad(Graph_GetInputTensor(g, 0, &ti), "In") || bad(Graph_GetOutputTensor(g, 0, &to), "Out")) return 5;
  buf_t bi, bo; if (alloc_buf(&bi, TensorInfo_SizeBytes(ti), "in") || alloc_buf(&bo, TensorInfo_SizeBytes(to), "out")) return 6;
  memcpy(bi.host, x, nx < bi.size ? nx : bi.size); Buffer_FlushCache(bi.dev);
  if (infer(vdev, g, &bi, &bo, argv[5], "p1")) return 7;
  fprintf(stderr, "[probe] ===== SetExternalParameter(idx %d, params2)\n", sidx);
  if (!bad(Graph_SetExternalParameter(g, sidx, bp2.dev), "SetExternalParameter")) infer(vdev, g, &bi, &bo, argv[5], "p2");
  fprintf(stderr, "[probe] ===== SetExternalParameter(idx %d, params1) again\n", sidx);
  if (!bad(Graph_SetExternalParameter(g, sidx, bp1.dev), "SetExternalParameter")) infer(vdev, g, &bi, &bo, argv[5], "p1b");
  fprintf(stderr, "[probe] ===== UnregisterGraph\n");
  bad(VirtualDevice_UnregisterGraph(vdev, g), "UnregisterGraph");
  return 0;
}
