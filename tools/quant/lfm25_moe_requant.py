# Re-quantize LFM2.5-8B-A1B MoE experts from the BF16 GGUF into per-channel int4 (one fp16 scale per output row),
# stored as ordinary Q4_0 blocks inside a copy of the stock Q4_0 GGUF (every 32-block of a row carries the row scale),
# so the same file feeds llama.cpp (scoring) and the G6 per-channel program (weights = d * (nibble - 8)).
#
#   python moe_requant.py --bf16 <BF16.gguf> --q4 <stock Q4_0.gguf> --out <out.gguf> --method pc_gptq
#                         [--calib <dir with x_<L>.f16 + route.bin>] [--damp 0.1] [--act-order] [--layers 2-23]
# methods:
#   pc_mse  : per-row fp16 scale from a clip-ratio search minimising weight MSE (no calibration)
#   pc_hmse : same search, error weighted by diag(H) of the calibration inputs (activation-aware scale only)
#   pc_gptq : GPTQ rounding (H = X^T X of the calibration inputs) with the pc_mse fp16 row scale held fixed
# Calibration format (from moe_route.cpp MOE_CALIB_DIR): x_<L>.f16 = fp16 rows [T, 2048] = input of layer L's FFN
# (ffn_norm output); route.bin = int32 T, n_prompt, n_layer, 4, then ids[T][n_layer][4], then tokens[T].
# H for gate/up = all T rows (shared input). H for down, per expert = SiLU(X W1^T) * (X W3^T) over the rows routed to
# that expert (BF16 weights); experts with < --min-rows routed rows use all T rows.
# Every written tensor is re-read with gguf-py and must dequantize to exactly the quantizer's d*q (max |diff| == 0).
import argparse, os, shutil, sys, time
import numpy as np
try:
    import gguf
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../llama-turbo/gguf-py")); import gguf
GG = {"gate": "w1", "up": "w3", "down": "w2"}
RATIOS = np.linspace(0.5, 1.0, 26)

def fp16(v): return np.asarray(v, np.float32).astype(np.float16).astype(np.float32)

def row_scales(W, hdiag=None):
    """fp16 per-row scale (q in [-8,7]) minimising sum_k h_k (W - s q)^2 over clip ratios; h = 1 when hdiag is None"""
    m = np.abs(W).max(1); best = np.full(len(W), np.inf, np.float64); bs = fp16(np.where(m == 0, 0, m / 7))
    for r in RATIOS:
        s = fp16(m * r / 7); sd = np.where(s == 0, 1, s)[:, None]
        D = np.clip(np.round(W / sd), -8, 7) * sd - W
        e = (D * D).sum(1) if hdiag is None else (D * D) @ hdiag
        k = e < best; best[k] = e[k]; bs[k] = s[k]
    return bs                                                    # float32 values exactly representable in fp16

def quant_rows(W, s):
    sd = np.where(s == 0, 1, s)[:, None]; return np.clip(np.round(W / sd), -8, 7).astype(np.int8)

def gptq(W, H, s, damp, block=128, act_order=False):
    """GPTQ with fixed per-row scales s (fp16 values). W [R, K] float32, H [K, K]. Returns int8 q [R, K] in [-8, 7].
    act_order: quantize input columns in order of decreasing diag(H) (per-row scales, so no regrouping needed)."""
    if act_order:
        perm = np.argsort(-np.diag(H)); inv = np.argsort(perm)
        return gptq(W[:, perm], H[np.ix_(perm, perm)], s, damp, block)[:, inv]
    W = W.astype(np.float32).copy(); R, K = W.shape; H = H.astype(np.float64).copy()
    dead = np.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += damp * np.mean(np.diag(H)) * np.eye(K)
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T.astype(np.float32)       # upper Cholesky of H^-1
    sd = np.where(s == 0, 1, s).astype(np.float32); Q = np.zeros((R, K), np.int8)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K); W1 = W[:, i1:i2].copy(); E1 = np.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]; q = np.clip(np.round(w / sd), -8, 7); Q[:, i1 + i] = q
            err = (w - q * sd) / Hi[i, i]; W1[:, i:] -= np.outer(err, Hi[i, i:]); E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q

def pack_q40(q, s):
    """q int8 [R, K] in [-8,7], s fp16-exact float32 [R] -> Q4_0 bytes [R, K/32*18]: d (fp16) + 16 B,
    qs[j] = (q[j]+8) | (q[j+16]+8) << 4 (low nibbles = elements 0-15, high = 16-31)"""
    R, K = q.shape; B = K // 32; u = (q.reshape(R, B, 32) + 8).astype(np.uint8)
    qs = u[..., :16] | (u[..., 16:] << 4)
    d = np.repeat(s.astype(np.float16)[:, None], B, 1).view(np.uint8).reshape(R, B, 2)
    return np.concatenate([d, qs], 2).reshape(R, B * 18)

def silu(a): return a / (1 + np.exp(-a))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bf16", required=True); ap.add_argument("--q4", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="pc_gptq", choices=["pc_mse", "pc_hmse", "pc_gptq"]); ap.add_argument("--calib")
    ap.add_argument("--damp", type=float, default=0.1); ap.add_argument("--act-order", action="store_true"); ap.add_argument("--min-rows", type=int, default=256); ap.add_argument("--layers", default="2-23")
    a = ap.parse_args(); lo, hi = map(int, a.layers.split("-")); layers = range(lo, hi + 1)
    if a.method != "pc_mse" and not a.calib: sys.exit("--calib required for " + a.method)
    RB = gguf.GGUFReader(a.bf16); TB = {t.name: t for t in RB.tensors}
    RQ = gguf.GGUFReader(a.q4); TQ = {t.name: t for t in RQ.tensors}
    route = None
    if a.calib:
        r = np.fromfile(os.path.join(a.calib, "route.bin"), np.int32); T, _, nl, k = r[:4]; route = r[4:4 + T * nl * k].reshape(T, nl, k)
    print(f"copying {a.q4} -> {a.out}", flush=True); shutil.copyfile(a.q4, a.out)
    written = []
    with open(a.out, "r+b") as fo:
        for L in layers:
            t0 = time.time(); X = H13 = None
            if a.calib:
                X = np.fromfile(os.path.join(a.calib, f"x_{L}.f16"), np.float16).astype(np.float32).reshape(-1, 2048)
                H13 = (X.T.astype(np.float64) @ X.astype(np.float64)) / len(X)
            Wb = {g: gguf.quants.dequantize(TB[f"blk.{L}.ffn_{g}_exps.weight"].data, TB[f"blk.{L}.ffn_{g}_exps.weight"].tensor_type).astype(np.float32)
                  for g in GG}                                    # [32, N, K]
            stats = []
            for g in GG:
                tq = TQ[f"blk.{L}.ffn_{g}_exps.weight"]; assert tq.tensor_type == gguf.GGMLQuantizationType.Q4_0, tq.tensor_type
                E, N, K = Wb[g].shape; out = np.empty((E, N, K // 32 * 18), np.uint8); deq = np.empty((E, N, K), np.float32)
                if g in ("gate", "up"):                           # shared input: process all experts' rows at once
                    Wall = Wb[g].reshape(E * N, K)
                    s = row_scales(Wall, np.diag(H13) if a.method == "pc_hmse" else None)
                    q = gptq(Wall, H13, s, a.damp, act_order=a.act_order) if a.method == "pc_gptq" else quant_rows(Wall, s)
                    out[:] = pack_q40(q, s).reshape(E, N, -1); deq[:] = (q * s[:, None]).reshape(E, N, K)
                else:
                    for e in range(E):
                        W = Wb[g][e]; H2 = None
                        if a.method != "pc_mse":
                            rows = X[(route[:, L] == e).any(1)] if route is not None else X
                            if len(rows) < a.min_rows: rows = X
                            A = silu(rows @ Wb["gate"][e].T) * (rows @ Wb["up"][e].T); H2 = (A.T.astype(np.float64) @ A) / len(A)
                        s = row_scales(W, np.diag(H2) if a.method == "pc_hmse" else None)
                        q = gptq(W, H2, s, a.damp, act_order=a.act_order) if a.method == "pc_gptq" else quant_rows(W, s)
                        out[e] = pack_q40(q, s); deq[e] = q * s[:, None]
                assert out.nbytes == tq.n_bytes, (out.nbytes, tq.n_bytes)
                fo.seek(tq.data_offset); assert np.array_equal(np.fromfile(a.q4, np.uint8, 64, offset=tq.data_offset), tq.data.reshape(-1)[:64].view(np.uint8))
                fo.write(out.tobytes()); written.append((tq.name, deq))
                W0 = Wb[g].reshape(-1); D = deq.reshape(-1); stats.append(f"{g} wcos {float(W0 @ D / np.linalg.norm(W0) / np.linalg.norm(D)):.5f}")
            print(f"layer {L}: {', '.join(stats)} ({time.time() - t0:.0f} s)", flush=True)
            if len(written) > 6: verify(a.out, written[:-3]); written = written[-3:]
    verify(a.out, written); print("done", a.out)

def verify(path, items):
    R = gguf.GGUFReader(path); T = {t.name: t for t in R.tensors}
    for name, deq in items:
        d = gguf.quants.dequantize(T[name].data, T[name].tensor_type).reshape(deq.shape)
        md = float(np.abs(d - deq).max()); print(f"  verify {name}: max |gguf dequant - quantizer| = {md}", flush=True)
        assert md == 0.0, name

if __name__ == "__main__": main()
