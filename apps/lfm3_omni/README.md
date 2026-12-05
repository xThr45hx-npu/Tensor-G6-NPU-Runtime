# LFM3-Omni-2B speech generator on the Tensor G6 NPU

Text-to-speech in LFM3-Omni is three parts per 80 ms audio frame (llama.cpp `tools/mtmd`, `lfm3a_gen_audio_pipeline`):
1. the backbone (`lfm3`, 1.7B, Q4_0) decodes one position, which gives a hidden state h [2048];
2. the depthformer (3 blocks of 1024, 12 codebooks) runs 3 MaskGIT passes (4 codebooks revealed per pass);
3. the liquid codec (8 blocks of 512, stateful: conv taps plus a 29-position attention window) turns the frame's
   12 codes into 6 STFT frames; the ISTFT runs on the host.

## Profile (2026-11-07, CPU, -t 4, 80-frame runs, `LFM3A_PROF=1` / `CLIP_PROF=1` in our llama.cpp build)
| part | ms/frame | note |
|---|---|---|
| backbone decode | 76-104 | llama-bench tg32: 29 tok/s with repack, 25 without |
| depthformer, 3 passes | 113-177 | about 31 ms of compute per pass for about 0.45 GMAC (graph build + alloc are 0.1 ms) |
| feedback embedding | 4-10 | a get_rows + sum, run as a ggml graph |
| codec | 60-82 | |
| total | ~270-370 | real time needs 80 |

Runs were noisy because the owner was using the phone. Offloading each matmul through the ggml g6npu backend made
TTS slower (RTF 8.8 vs 6.6). The backbone went to 18 tok/s (from 25-29), and the CPU-only stages also slowed in
that process. The cause of that second slowdown is not found yet. It is not the NPU wake lock (a CPU bench is
unchanged while another process holds it), and it is not thread affinity.

## This port
- `export/` (run on an x86 Linux PC): `lfm3gen.py` is a PyTorch copy of `models/lfm3a-gen.cpp`, with weights dequantized
  from the Q8_0 mmproj. Checked against ggml dumps (`LFM3A_DUMP=<dir>` in our llama.cpp build):
  - depthformer logits: cos 0.99991-0.99998;
  - feedback: exact;
  - codec feats: cos 0.99994-0.999997 over 20 chained calls.
  `export_gen.py` writes the fixed-shape TFLite files. `aot_pc.py` compiles them on the PC with beta SDK v2.1
  (env_v21) for Tensor_G6: depth 257/257 ops, codec 630/630 ops, 1 partition each, about 15 s per graph.
- Programs: `~/agents/G6_NPU_Models/lfm3_omni_gen/{lfm3_depth,lfm3_codec}`, split with `santafe/split_program.py`,
  `io.txt` from `ani_motion/dgc_io.py`. `host.bin` (`make_host_bin.py`) holds the mask embedding, the FSQ levels,
  and the Q8_0 code/feedback embedding rows.
- `lfm3_npu.c/.h`: loads libnpu_g6 with dlopen. One call per depthformer pass (logits [12,2017]) and one per codec
  frame. The codec state ping-pongs between two NPU buffer sets and is never touched by the CPU. Rope tables and the
  sliding-window mask are built on the host.
- llama.cpp hook: `LFM3_NPU=<dir>` (Android builds; `MTMD_LFM3_NPU`). The depthformer and codec go to the NPU, mtmd
  runs only the ISTFT (new feats input on GEN_WAV), and the backbone stays on the CPU with repack. Run with
  `G6NPU_DISABLE=1`.
- `lfm3npu_test.c`: replays the reference dumps through the NPU programs and times 200 calls of each.

## Status
Exported, compiled and wired. On-device parity and timing are not run yet: the NPU job is waiting on heavy-gate.
