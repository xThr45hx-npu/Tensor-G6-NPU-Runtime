# Template NPU programs for the llama.cpp backend: int8 hi/lo FC (x int8 [1,R,K], nominal scale 1/127) with int8
# per-channel weights [N,K] → float32 [1,R,N]. Real LFM2.5 weights per shape so the C packer can be checked on every
# shape (the runtime replaces p1 with weights packed from the GGUF).  python build_fc_templates.py <outdir> [R,R,...]
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p1_decode_i8 as P, cmp_bf16 as CB, nvfp4_moe as NV
def W(n):
    hb = CB.HB[n]; raw = np.fromfile(os.path.join(NV.CACHE, "bf16." + n + ".bin"), np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(hb["shape"])
def q8pc(M): s = np.abs(M).max(1) / 127; s = np.where(s == 0, 1, s).astype(np.float32); return np.clip(np.round(M / s[:, None]), -127, 127).astype(np.int8), s
SRC = {"6144x2048": lambda: W("model.layers.3.conv.in_proj.weight"), "2048x2048": lambda: W("model.layers.3.conv.out_proj.weight"),
       "512x2048": lambda: W("model.layers.2.self_attn.k_proj.weight"), "7168x2048": lambda: W("model.layers.0.feed_forward.w1.weight"),
       "2048x7168": lambda: W("model.layers.0.feed_forward.w2.weight"), "32000x2048": lambda: W("model.embed_tokens.weight")[:32000]}
out = sys.argv[1]; Rs = [int(r) for r in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2]; os.makedirs(out, exist_ok=True)
for shp, f in SRC.items():
    q, s = q8pc(f())
    for R in Rs: P.build(q, s, os.path.join(out, f"fc{shp}_r{R}.tflite"), R); print("built", shp, R, flush=True)
