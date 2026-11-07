# Tensor_G6_runtime — on-device inference for the Pixel 11 (Tensor G6): NPU + PowerVR GPU + CPU

Goal: run models with every weight matmul on the G6 NPU, through one shared native library that
frameworks plug into — llama.cpp first (so OpenClaw's llama-server can use it unchanged), others later.

## Layout
| dir | what | language |
|---|---|---|
| `core/` | `libnpu_g6.so` (named to stay clear of Google's libtpu.so, which the FEX/JAX tracks load): device open, memory power state + wake lock, cross-process NPU lock, dma-buf buffers, program load/bind, weight swap, submit/wait ring, weight packers (p1 layouts). Stable C header `include/npu_g6.h`, functions `g6_*`. | C now; C++ inside a C ABI as it grows |
| `kernels/` | NPU program templates per op × shape × batch bucket (desc/p0/p2; weights are packed at load) + manifest | data |
| `backends/ggml/` | ggml backend for llama.cpp (`GGML_G6NPU`): claims the weight matmuls, fuses known patterns into single programs | C++ |
| `backends/litert_plugin/` | LiteRT compiler plugin that serves precompiled programs to unchanged LiteRT apps (plain tflite in, stock Google dispatch runs it; verified on G6 2026-11-01) | C |
| `llama/` | build of llama.cpp with CPU + Vulkan (PowerVR) + OpenCL + G6NPU backends; llama-server service files for OpenClaw | scripts |
| `tools/` | offline Python: build/compile templates (beta SDK under FEX), p1 layout decoders, weight packers, accuracy evals; `tools/quant/` = Gnarl's PC-side KLD harness + rot+GPTQ builder/exporter; `tools/aot/` = `split_dgc0.py` (compiled tflite → desc/p0/p1/p2/io.txt, same bytes as the phone splitter); `tools/inspect/` = DGC0 program params, tflite signatures, cross-gen vendor API check; `tools/run/dgc_run.c` = generic split-program runner; `tools/dgc0/` = DGC0 walker/survey/parser + sub-byte weight packer | Python / C |
| `common/` | shared C: `spm_bpe.c` SentencePiece BPE tokenizer (Gemma), matches sentencepiece on 1,680/1,680 test lines | C |
| `models/` | model runners/servers on libnpu_g6: `lfm2/` decode runner, `embeddinggemma/` OpenAI `/v1/embeddings` server (DGC0 direct, no LiteRT) | C (lfm2 runner C++ → C pending) |
| `apps/` | `g6rag`: fleet text RAG (index / query / MCP server) on the egemma embedding service | C |
| `docs/` | results (`RESULTS.md`), backend design (`ggml-backend-design-gnarl.md`), cross-generation runtime G3–G6/G7 (`CROSSGEN.md`), how LiteRT NPU JIT/AOT works + where we hook in (`LITERT_JIT.md`), **any model → NPU step by step, with and without the beta SDK (`PIPELINE.md`)**, DGC0 container RE notes (`re/`) | |

Production code is C (owner rule): Python is only for tests and offline experiments; nothing on the per-token path is Python (the Python prototype runner spent 35 ms of
135 ms per token in host code, plus 7.6 ms of ctypes submit overhead).

## Status (2026-10-31)
- Proven on silicon (prototype in `agents/claude/workspace/llmc`): LFM2.5-8B-A1B decode with every weight matmul on the
  NPU; greedy text matches llama.cpp for 27 tokens; logits cos median 0.99997 vs a float reference with the same weights.
- Formats: experts rotated + GPTQ int4 per-channel; everything else int8 per-channel with int8 hi/lo activations
  (two int8 rows through one int8 weight copy = int16 accuracy at 1.06 B/weight). Gnarl's KLD vs BF16: 0.108
  (stock Q4_0 on CPU: 0.268).
- Native runner `models/lfm2/lfm2_npu_decode` (C++ on libnpu_g6): 67.7 ms/token median, 57.3 best, same tokens as the
  Python prototype (110.7 ms); host CPU work 6 ms/token, NPU wait 55 ms (int16-activation programs, before hi/lo).
- Hi/lo program set (int8 hi/lo inputs on qkv, head, conv in_proj, dense gate/up): non-expert weights 0.93 GB/token
  (was 1.55), same tokens, ~58 ms/token median back to back vs ~86–91 for the int16 set on a busy phone.
  The program builder still lives in the prototype (`llmc/npu_build_hilo.py`, needs its graph/schema helpers); porting it here is pending.
- EmbeddingGemma-300M seq512: the G6 .tflite is one DISPATCH op; its DGC0 program runs directly through libnpu_g6
  (bit-identical output to LiteRT, ~55 ms/embedding). `egemma_server` (C, tokenizer + HTTP + NPU) answers like the
  Python :8101 server (embeddings equal to 1e-7, same token counts), 64 vs 93 ms per single-input request.
- egemma_server holds the seq256/512/1024/2048 programs and runs each input on the smallest that fits (41 / 55 / 126 /
  405 ms; identical embeddings for the same tokens). Live as the `openclaw-embed` service on :8101.
- `apps/g6rag`: markdown corpus → heading-aware chunks (default ≤1000 tokens: 10/10 top-1 on a 10-query check vs 8/10 at
  1900) → index; `g6rag-mcp` registered for Claude Code, agy, grok, opencode.
- Parked (owner, 2026-10-31): omni RAG (EmbeddingGemma-2 740m `.litertlm`, image/audio/video) — revisit after the
  litertlm C work; the bundle has CPU adapter sections besides the NPU encoder (text model was a single DISPATCH op).
- **llama.cpp backend `backends/ggml` (GGML_G6NPU) WORKS (2026-10-31):** ACCEL device; weights packed at load from the GGUF
  by libnpu_g6 (int8 per-channel FC layout + rotated expert layout, decoded and byte-identical to the compiler), every
  weight matmul on the NPU incl. the 128k head; MoE gate/up/swiglu/down fused per expert. Recipe GGUF from
  `tools/g6gguf_recipe` (rot+GPTQ experts + BF16 rest). Greedy tokens = native runner for 27 tokens.
  llama-bench pp512 / tg64: NPU backend `-t 2` 195 / 20.4 tok/s (~1.7 cores); CPU-only stock Q4_0 `-t 6 --no-repack` 33.5 / 10.5 (handicapped: no repacked kernels); fair stock upstream (repack on): `-t 6` 119.1 / 24.5, `-t 4` 108.0 / 34.1 (pp512 / tg32, 2026-11-07).
  Run: root, `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:$PREFIX/lib G6NPU_EXPERTS=rot llama-server -m <recipe.gguf> -t 2 --no-repack`.
- **2026-11-01, cross-generation (`docs/CROSSGEN.md`).**
  - The vendor `libedgetpu_util.so` on G3/G4/G5/G6 exports an identical 230-symbol Darwinn* set, including all 27 calls libnpu_g6 uses. ABI is unverified off G6.
  - G4 (rio_a0, DGC0 v5) programs are monolithic: no external params, no p0. G6 (santafe_a0, v7) is desc + p0..p2.
  - The beta SDK names G7 (PRODUCT_P27_LIKE / DEVICE_TYPE_TENSOR_G7), but v2.1 has no system builder for it yet.
- **2026-11-01, LiteRT JIT path (`docs/LITERT_JIT.md`).** Verified from source: plugin dir → JIT cache → plugin Compile → DISPATCH_OP → stock dispatch → `libedgetpu_litert.so` (on-device compiler + thr*). Planned drop-in: a compiler plugin that serves precompiled programs (test pending).
- Not solved yet (prefill now batched in the backend): fewer NPU calls per token (fusion) to cut the ~0.4 ms CPU per call; int8 p1 layout (needed to pack GGUF weights at load instead of compiling
  per model); in-graph hi/lo for the three projections whose input is computed inside a program.

## Build order
1. `core/`: grow g6eng into libnpu_g6 (C ABI), add the hi/lo FC helper, Hadamard, request ring.
2. `kernels/`: hi/lo program set (half the bytes) + prefill batch buckets; measure.
3. `backends/ggml/`: v0 op-level MUL_MAT / MUL_MAT_ID on the NPU, logits checked against CPU; then fused patterns.
4. `llama/`: llama-server with CPU + Vulkan + NPU; OpenClaw points at it (same OpenAI API).
5. Other framework adapters (ONNX Runtime EP, ExecuTorch delegate, MNN) on the same C ABI.

## Running
The NPU path needs root and system libraries first: `su 0 -c "LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:$PREFIX/lib …"`.
Env: `G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6`. Every process takes `/data/local/tmp/.npu_lock` (flock) in `g6_open`
(`G6_NOLOCK=1` opts out).

## License
MIT (see `LICENSE`), Copyright (c) 2026 xThr45hx. `NOTICE` lists what the license does not cover (compiled NPU
programs from Google's SDK, Google vendor libraries, the LiquidAI-derived chat template, llama.cpp).
