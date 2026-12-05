# Results: Tensor G6 NPU runtime (runtime-facing measurements)

Runtime and backend results. The full research log is kept in the private dev repo.

## llama.cpp backend ggml-g6npu on libnpu_g6 (2026-10-31, evening)
- p1 layouts decoded and ported to C (`Tensor_G6_runtime/core/src/npu_g6_pack.c`), byte-identical to the compiler:
  int8 per-channel FC (x int8 hi/lo [1,R,K], f32 out): U = ceil(N/512) units of 512 rows, 32-row blocks round-robin
  (block b → unit b % U), per unit K/C column chunks of [f32 s·(1/127) × 512][C/4 groups × 512 rows × 4 B (q+128)],
  pad rows 0; C = 64 (K=2048), 112 (K=7168 at R=2/128), 64 (K=7168 at R=16). Checked on 512/2048/6144/7168/32000×2048
  and 2048×7168. p1 shared across R = 2/16/128 for K=2048 shapes (not R=1024; head not at R=128).
  Rotated expert: separable nibble map pos = P00 + B[n] + S[k] (tables in kernels/*.g6map, 95 KB); layout differs
  between M=1 and M=16; M=16 costs the same per call (0.217 vs 0.209 ms, 4 in flight) → M=16 everywhere.
- Template desc compiled from other weights + runtime-packed p1 (layers 17/9/1) → rel err vs float on the same int8
  weights 1.3e-4–4.4e-4 (hi/lo per-token scale), so desc's weight-dependent bytes do not matter.
- Recipe GGUF (`tools/g6gguf_recipe`, C): q4rot GGUF + 67 tensors → BF16 (cos vs old Q4_0 ≥ 0.9936), 5.8 GB.
- Backend: ACCEL device, CPU buffers, lazy packing; MUL_MAT → FC templates (buckets 2/16/128 rows), MoE fused.
  Greedy tokens on prompt B = native runner for 27 tokens; chat answers correct.
  llama-bench (pp512 / tg64 t/s, -r 3): NPU -t 1 92.9 / 12.0; -t 2 195.4 / 20.4; -t 4 216.5 / 17.2.
  CPU-only, stock Q4_0, -t 6 -nr (OpenClaw config): 33.5 / 10.5. AMENDED 2026-11-07: -nr (--no-repack) disables the
  aarch64 repacked Q4_0 kernels, so that baseline was handicapped. Fair stock baseline (upstream llama.cpp fd27b20,
  2026-11-07, NDK r27c, -march=armv8.7a, GGML_OPENMP=OFF, repack on, `llama-bench -p 512 -n 32 -r 1`):
  -t 4: pp512 108.0 / tg32 34.1; -t 6: pp512 119.1 / tg32 24.5. vs NPU: pp ~2x faster, tg ~2x slower.
- CPU cost: each NPU call costs ~0.4 ms CPU (driver: request, submit, wait, cache maintenance; 300 vs 30 calls of
  the head program: +0.11 s CPU for +0.5 s wall); ~158 calls/token. Server at ~1k context, -t 2: ~99 ms/token,
  1.7 cores; -t 1: 0.8 cores.

## turbo3 KV attention on the CPU (2026-11-01, `llama/patches/turbo3-cpu-fast.patch`)
The turbo fork's CPU turbo3 path was a stub ("Metal shader handles dequant on GPU"): scalar bit-unpack of every K/V row once
per (query, head), and no tiled/split FA path for quantized KV; on SVE builds (`-mcpu=native` on G6) ggml's `simd_gemm`
also fell back to a scalar triple loop. LFM2.5-8B-A1B: 6 attention layers, 32 q / 8 kv heads, head_dim 64 zero-padded to 128.
Fix: NEON turbo3 decode (bit-identical to the scalar decode) + fused dot; tiled FA for turbo3 (decode once per 64x64 tile);
GQA small-batch FA (each K/V row decoded once per 4-head group and all <=16 tokens, fused NEON dot/axpy); NEON simd_gemm.
Op test `tests/fa_turbo3_test.cpp` (one attention layer, max abs err vs double reference ~2e-7 on every path):

| case (one layer) | old | new |
|---|---|---|
| prefill N=512, n_kv=4096, 4 thr | 12.0 s | 0.24-0.80 s |
| prefill N=512, n_kv=16384, 4 thr | ~48 s (extrap.) | 3.1 s |
| decode N=1, n_kv=4096, 2 thr | 49.8 ms | 2.9 ms |
| decode N=1, n_kv=16384, 2 thr | 138 ms | 11.2 ms |
| verify N=10, n_kv=16384, 4 thr | 1072 ms | 55 ms |
| batch N=40, n_kv=16384, 4 thr | 1430 ms | 118 ms |

Server (greedy, 2831-token prompt): prefill 65.3 s (43 t/s) -> 23.3 s (121 t/s); decode at 2.8k ctx 7.7 -> 11.3 t/s.
Greedy text diverges from the old binary at a near-tie (" think" -0.74 vs " remember" -0.99 nats); the same binary moves that
gap by 0.15-0.2 nats between decode and prefill batch shapes (NPU hi/lo int8 activation rounding), so this is path noise.

## Load-time memory peak (2026-11-01)
Restarting the LLM service got Termux killed by lmkd (killinfo: com.termux, oom_adj 0 = foreground, memory PSI some avg10
~25%). Cause: llama.cpp maps the 5.8 GB recipe GGUF with MAP_POPULATE + WILLNEED (whole file read into page cache) while
the NPU backend fills ~4.9 GB of unswappable NPU buffers -> ~10.7 GB transient on a 15.3 GB phone. Fix: `LLAMA_MMAP_NO_PREFETCH=1`
(patches/mmap-no-prefetch.patch) + the backend `MADV_PAGEOUT`s each weight's source pages right after packing it
(`G6NPU_KEEP_SRC=1` disables). Restart trace after the fix: MemAvailable 9.1 -> 3.7 GB smoothly, page cache 3.4 -> 2.0 GB,
PSI avg10 peak 1.6%, load 18 s (was ~36 s); greedy output identical.

## LFM2.5 server CPU wait policy (2026-11-07, llama-server-g6npu, chat 256 tok at temp 0, short prompt, root launcher)
| variant | gen tok/s | server CPU cores | tok per core-s |
|---|---|---|---|
| default -t 2 (libomp spin, KMP_BLOCKTIME 200 ms) | 19.1 | 1.44 | 13.3 |
| KMP_BLOCKTIME=0 | 6.1 | 0.78 | 7.9 |
| KMP_BLOCKTIME=0 + cpu_dma_latency 100 us | 6.5 | 0.89 | 7.3 |
| KMP_BLOCKTIME=1 | 11.7 | 1.28 | 9.1 |
| -t 1 | 10.6 | 0.68 | 15.6 |
The Bonsai quiet-CPU fix does not transfer: LFM still does CPU work every token (turbo3 attention/KV, norms, conv1d, router) in
many short OpenMP bursts between ~158 NPU calls, so without spinning each burst pays wake-up + clock ramp. Keep the default.
Real fix = move attention/KV to the NPU (int4 Hadamard KV attention from the Bonsai engine) + fuse NPU calls; then quiet CPU.
No-root run (untrusted_app uid, read-only DMA heap open, 2026-11-07): llama-bench pp512 198 / tg32 8.6 (KMP_BLOCKTIME=0 in that run).

## No root, SELinux enforcing (2026-11-07)
Pixel 11 Pro XL (kodiak, user build CD1A.261005.003), `setenforce 1`, `/dev/edgetpu-soc` at the stock 0660:
- llama.cpp + ggml-g6npu (LFM2.5-8B-A1B recipe) as a plain app uid (untrusted_app_27), with
  `vendor.edgetpu.service.allow_unlisted_app=true`: llama-bench pp512 259.8, tg32 17.35 t/s. The device fd comes from
  Google's `edgetpu_app_service` (apps may read/write/ioctl/map `edgetpu_device` but not open it); the DMA heap is opened
  read-only (`/dev/dma_heap/system` is 0444).
- Without an allowlist entry or the bypass property: "Failed to open device fd from EdgeTPU service" (the direct path is
  gated by the EdgeTPU allowlist, `persist.device_config.edgetpu_native.allowlist_*`, empty on this phone).
- Shell uid 2000: the direct path is refused (libedgetpu_util asks the service only for app uids; policy gives shell only
  getattr on `edgetpu_device`). LiteRT models through Google's Tachyon compute service run for both app and shell, with no
  allowlist (gate: `uses-feature android.hardware.npu` for apps targeting SDK 37+).

## Fair CPU baseline (2026-11-07)
Stock upstream llama.cpp (fd27b20, NDK r27c, -march=armv8.7a, GGML_OPENMP=OFF, repack on), LFM2.5-8B-A1B Q4_0,
`llama-bench -p 512 -n 32 -r 1`: -t 4 pp512 108.0 / tg32 34.1; -t 6 pp512 119.1 / tg32 24.5. (An earlier 33.5 / 10.5 used
`--no-repack`, which disables the repacked ARM kernels - not a fair baseline.)

## EdgeTPU allowlist entry format (2026-11-07)
Google's `edgetpu_app_service` hands the NPU device fd to apps listed in
`persist.device_config.edgetpu_native.allowlist_app1` .. `allowlist_app20` (plus a built-in list: MD5 of package name +
SHA-256 of the signing cert, e.g. Google Photos/Camera/AICore). Verified format, with the stock service:

    /e<md5 hex of the package name>,<flags>,<base64 of SHA-256(signing certificate DER)>

- `/e` marks the key as an MD5; without it the service prepends `com.google.android.` to the name (cloud entries use short
  names like `apps.photos`), so the key never matches.
- flags: empty works on a user build. The parser also accepts `u` and `h` (a second signature list and an alternative
  signature encoding); not needed, not characterized.
- Shared-UID apps are looked up as `shared:<sharedUserId>`. Values are limited to 92 bytes (this format is 80).
- `tools/edgetpu_allowlist_entry.sh <package> <apk|cert>` prints the entry.
- Test: LLMHub (non-shared uid 10354), /dev/edgetpu-soc at the stock 0660, bypass off. No entry -> "com.llmhub.llmhub is not
  in the EdgeTPU allowed list"; with `/e1dbf866fc57a90e53f5df57b81299757,,+ZsvkQeTX2oRoqWxFjzqfJR0z15VQmH8mNaTGq3XlZE=` ->
  "com.llmhub.llmhub is allowed to access EdgeTPU" and the fd /dev/edgetpu-soc. The same test under enforcing could not
  run from a root shell (exec into an app domain is denied); under enforcing a granted app uses the fd normally (shown
  with the bypass property). The values come from DeviceConfig (`edgetpu_native`), so a ROM should set them there
  (`device_config put edgetpu_native allowlist_app1 '<entry>'`) and keep a GMS flag sync from overwriting them.

## Needle-in-a-haystack, stock CPU vs NPU, SELinux enforcing (2026-11-07)
Pixel 11 Pro XL (kodiak), `getenforce` = Enforcing, inference server = plain app uid (untrusted_app_27), LFM2.5-8B-A1B,
thinking off, temperature 0, no prompt cache, unmeasured warm-up per run, each run in the top-app cpuset and started only at
thermal status 0 with the mid cores <= 45 C. Prompt = a public-domain Sherlock Holmes text with one planted fact.
- cpu = stock upstream llama.cpp fd27b20 (NDK r27c, -march=armv8.7a, GGML_OPENMP=OFF, repack on), Q4_0 GGUF, -t 4 -tb 6, f16 KV.
- npu = llama.cpp + ggml-g6npu, recipe GGUF (rotated per-channel int4 experts, int8 elsewhere), -t 4 -tb 6, f16 KV;
  attention/norms/KV on the CPU.

| prompt tokens | engine | TTFT s | pp t/s | tg t/s | server cores pp / tg | NPU ioctls in gen | needle |
|---|---|---|---|---|---|---|---|
| 628 | cpu | 17.0 | 37.4 | 25.4 | 2.27 / 3.66 | 0 | yes |
| 628 | npu | 3.1 | 211.1 | 17.7 | 4.57 / 3.60 | 12,088 | yes |
| 4,136 | cpu | 49.6 | 83.8 | 0.6 | 5.18 / 1.92 | 0 | yes |
| 4,136 | npu | 19.6 | 211.5 | 13.7 | 5.44 / 3.54 | 12,483 | yes |
| 32,110 | cpu | 1306.9 | 24.6 | 0.8 | 3.79 / 2.92 | 0 | yes |
| 32,110 | npu | 793.7 | 40.5 | 5.5 | 3.62 / 2.56 | 12,853 | yes |

Stock CPU generation after a long prefill is erratic across identical starts at 4k (0.6, 2.6, 4.2, 2.9, 15.5, 12.0 t/s):
not swap or I/O (monitored), it tracks throttling after 1-2 min of 4-7 cores flat out. A cool llama-bench burst gives
tg32 35.1, tg32 at depth 4096 20.1. NPU generation at 4k is steady (13.7 / 14.1). dmesg edgetpu errors 0 before and after
every run.

## Google Camera + NNAPI alongside the NPU backend, SELinux enforcing (2026-11-07)
Our LFM2.5 NPU server (app uid) generating continuously; Google Camera opened, photo + ~5 s video, closed after 16 s:
39,082 of our NPU ioctls ran while the camera was open (122,315 over the session), 0 Google Camera crashes in the logcat
crash buffer. NNAPI `google-edgetpu` (MobileNet v1 quant) Invoke OK during our load (2.0 ms) and after (18.4 ms).
dmesg edgetpu error lines: 0 at start, 0 at end.
