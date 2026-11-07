# quant/eval — LFM2.5-8B-A1B NPU format scoring (gnarl, PC side)

Scores NPU weight formats by **KL divergence + same-top-token % vs BF16 logits** (llama.cpp `llama-perplexity`, wikitext-2 test,
c=512, 100 chunks) on an RTX 4060. Paths are hard-coded for the PC (`D:\AI\models\LFM2.5-8B-A1B-GGUF`, tqport llama.cpp, `qat_env` python).
Results and decisions: `../../docs/ggml-backend-design-gnarl.md` §5.

| script | what it does |
|---|---|
| `kld_eval.sh` | `base` = BF16 reference logits; `score <gguf>` = KLD / same-top vs that reference (experts go to host RAM above 6 GB unless `FULLGPU=1`) |
| `make_q4_variant.py` | gnarl RTN-MSE repack of the routed experts into Q4_0 layout (`pc` / 256 / 128 / 32); the packer is byte-exact vs stock Q4_0 |
| `gguf_q4_tools.py` | `verify` (non-experts unchanged, which scale-sharing group the experts follow) / `mix` (per-layer expert swap, in place) |
| `layer_sweep.sh` | one-layer-at-a-time sensitivity sweep |
| `make_eff_variant.py` | formats Q4_0 can't hold (bs16, rotated): writes the *effective* expert weights into a copy of the BF16 GGUF. `+nx` suffix: non-experts = stock Q4_0 (or `NX_SRC=<gguf>`, or `NX_FMT=pc8\|pc4`, `NX_HEAD_FMT`) |
| `make_rot_variant.py` | Opus's deployable rotation spec (rng 1234 d1/d2, H2048 on the gate/up input, 7×H256 on the down input) ± GPTQ (torch port of `lfm25_moe_requant.py`, verified exact); `Q4OUT=<path>` also exports the rotated-basis Q4_0 file the NPU consumes |
| `nx_study.py` / `nx_study.sh` | per-class non-expert format study (conv / attn / dense / head × int8 / Q4_0 / bs16 / Hadamard-int4 / int4) in a mixed container with a split `output.weight`; `split` adds a separate head to any variant |
| `lfm25_moe_requant.py` | Opus's numpy reference quantizer (pc_mse / pc_hmse / pc_gptq) |

Key numbers (KLD / same-top vs BF16): stock Q4_0 0.268 / 75.0 %; all-NPU recipe (rot+GPTQ int4 experts + int8 rest) **0.108 / 84.1 %**;
the same with an int4 head (embedding split, BF16) 0.129 / 81.8 %; Q8_0 0.027 / 92.5 %; backend noise floor 0.006.
