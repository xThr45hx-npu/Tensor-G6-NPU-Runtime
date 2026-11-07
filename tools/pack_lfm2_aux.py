# Pack the CPU-side ("aux") tensors of LFM2.5-8B-A1B and the NPU program scales into one flat file for the native runner.
#   python pack_lfm2_aux.py <bf16 dir (bf16.<name>.bin files)> <bf16 header json> <programs meta.json> <out.g6pk>
# Format G6PK v1: "G6PK" u32 version u32 n, then n × {char name[48]; u32 dtype (0 = f32); u32 count; u64 offset},
# then f32 data (each entry 64-byte aligned). Entries: opn.L ffn.L [2048], router.w.L [32*2048] router.b.L [32] (L>=2),
# qn.L kn.L [64] (attention layers), fnorm [2048], d1 [2048] (expert rotation signs, rng 1234),
# scale.conv.L [x,o], scale.attn.L [x,q,k,v,qr,K,V,o], scale.dense.L [x,o], scale.head.J [x,o], C [1],
# m.<prog>.<key> [1] for every meta scale, hilo [1] when the programs take int8 hi/lo inputs.
import sys, os, json, struct, numpy as np
bdir, hdr, metaf, out = sys.argv[1:5]; H = json.load(open(hdr)); M = json.load(open(metaf))
def W(n):
    h = H[n]; raw = np.fromfile(os.path.join(bdir, "bf16." + n + ".bin"), np.uint16 if h["dtype"] == "BF16" else np.float32)
    return ((raw.astype(np.uint32) << 16).view(np.float32) if h["dtype"] == "BF16" else raw).reshape(-1).astype(np.float32)
CONV = [0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 22, 23]; ATTN = [2, 6, 10, 14, 18, 21]
E = []
for L in range(24): E += [(f"opn.{L}", W(f"model.layers.{L}.operator_norm.weight")), (f"ffn.{L}", W(f"model.layers.{L}.ffn_norm.weight"))]
for L in range(2, 24): E += [(f"router.w.{L}", W(f"model.layers.{L}.feed_forward.gate.weight")), (f"router.b.{L}", W(f"model.layers.{L}.feed_forward.expert_bias"))]
for L in ATTN: E += [(f"qn.{L}", W(f"model.layers.{L}.self_attn.q_layernorm.weight")), (f"kn.{L}", W(f"model.layers.{L}.self_attn.k_layernorm.weight"))]
E += [("fnorm", W("model.embedding_norm.weight")), ("d1", np.random.default_rng(1234).choice([-1.0, 1.0], 2048).astype(np.float32))]
for L in CONV: E.append((f"scale.conv.{L}", np.array([M[f"conv{L}"][k] for k in ("x", "o")], np.float32)))
for L in ATTN: E.append((f"scale.attn.{L}", np.array([M[f"attn{L}"][k] for k in ("x", "q", "k", "v", "qr", "K", "V", "o")], np.float32)))
for L in (0, 1): E.append((f"scale.dense.{L}", np.array([M[f"dense{L}"][k] for k in ("x", "o")], np.float32)))
for j in range(4): E.append((f"scale.head.{j}", np.array([M[f"head{j}"][k] for k in ("x", "o")], np.float32)))
E.append(("C", np.array([M["C"]], np.float32)))
for prog, d in M.items():                                         # every program scale by name: m.<prog>.<key> [1]
    if isinstance(d, dict): E += [(f"m.{prog}.{k}", np.array([v], np.float32)) for k, v in d.items()]
if M.get("hilo"): E.append(("hilo", np.array([1], np.float32)))   # int8 hi/lo programs (npu_build_hilo.py)
off = 12 + 64 * len(E); off = (off + 63) & ~63; tab = []; blobs = []
for n, a in E:
    tab.append(struct.pack("<48sIIQ", n.encode(), 0, a.size, off)); b = a.astype("<f4").tobytes(); pad = (-len(b)) % 64; blobs.append(b + b"\0" * pad); off += len(b) + pad
with open(out, "wb") as f:
    f.write(b"G6PK" + struct.pack("<II", 1, len(E)) + b"".join(tab)); f.write(b"\0" * ((-f.tell()) % 64)); [f.write(b) for b in blobs]
print(out, len(E), "entries", os.path.getsize(out), "B")
