# Export the decoded p1 layout of the rotated LFM2-MoE expert program (llmc/p1_decode_rot.py probe map) as compact
# tables for the C packer (RE/offline tool). The layout is separable: nibble position(n, k) = P00 + B[n] + S[k].
#   python export_rot_map.py <p1rot map dir> <out .g6map>
# File: "G6MAPROT" u32 ver=1, u32 p1_bytes, then for w13 (N=3584,K=2048) and w2 (N=2048,K=1792):
#   u32 N, u32 K, i64 P00, i32 B[N], i32 S[K], i32 scale_word[N]; then template: u32 nruns, {u32 off, u32 len, bytes};
#   then "D1" u32 2048, int8 d1[2048] (expert-input rotation signs).
import sys, struct, numpy as np
d, out = sys.argv[1].rstrip("/") + "/", sys.argv[2]; tpl = np.load(d + "rmap_template.npy"); buf = [b"G6MAPROT", struct.pack("<II", 1, len(tpl))]
for m, (N, K) in (("w13", (3584, 2048)), ("w2", (2048, 1792))):
    pos = np.load(d + f"rmap_{m}_pos.npy"); flat = np.load(d + f"rmap_{m}_flat.npy"); P = np.full(N * K, -1, np.int64); P[flat] = pos; P = P.reshape(N, K)
    B = (P[:, 0] - P[0, 0]).astype(np.int32); S = (P[0, :] - P[0, 0]).astype(np.int32); assert np.array_equal(P[0, 0] + B[:, None].astype(np.int64) + S[None, :], P)
    sc = np.load(d + f"rmap_{m}_scales.npy"); w = np.zeros(N, np.int32); w[sc[:, 1]] = sc[:, 0]; assert len(np.unique(sc[:, 1])) == N
    buf += [struct.pack("<IIq", N, K, int(P[0, 0])), B.tobytes(), S.tobytes(), w.tobytes()]
nz = np.nonzero(tpl)[0]; runs = []
if len(nz):
    st = nz[0]; pv = nz[0]
    for i in nz[1:]:
        if i != pv + 1: runs.append((st, pv + 1)); st = i
        pv = i
    runs.append((st, pv + 1))
buf.append(struct.pack("<I", len(runs)))
for a, b in runs: buf += [struct.pack("<II", a, b - a), tpl[a:b].tobytes()]
d1 = np.random.default_rng(1234).choice([-1.0, 1.0], 2048).astype(np.int8)    # expert-input rotation signs (R1 = H2048 diag(d1)/sqrt(2048))
buf += [b"D1", struct.pack("<I", len(d1)), d1.tobytes()]
open(out, "wb").write(b"".join(buf)); print(out, sum(map(len, buf)), "bytes;", len(runs), "template runs,", int(sum(b - a for a, b in runs)), "template bytes")
