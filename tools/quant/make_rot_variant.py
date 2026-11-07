"""Opus's deployable rotated per-channel expert (2026-10-31 spec), optionally with GPTQ, scored via the BF16 container.

  python make_rot_variant.py <bf16.gguf> <out.gguf> <method> [stock_q4_0.gguf] [calib_dir]
      method: rot | rot_gptq | gptq   (+nx suffix: non-experts = stock Q4_0/Q6_K dequantized, as in make_eff_variant)
Spec (Opus): d1, d2 = rng(1234).choice([-1, 1], 2048), then 1792, shared by all layers and experts;
  R1 = H2048 diag(d1) / sqrt(2048) on the FFN input (CPU side); R2 = blockdiag(7 x H256) / 16 diag(d2) on the down input
  (d2 folded into the up rows on the device); W1' = W1 R1^T, W3' = diag(d2) W3 R1^T, W2' = W2 R2^T, then per-row int4
  with an MSE fp16 row scale (Opus's grid: 26 clip ratios 0.5..1.0 of max/7). Stored weights are the effective ones
  back in the original basis: W1 = Q(W1') R1, W3 = diag(d2) Q(W3') R1, W2 = Q(W2') R2.
GPTQ is a torch port of lfm25_moe_requant.gptq (act-order, damp 1.0, block 128, row scales fixed first), with
H = X^T X of Opus's calibration inputs in the rotated basis (R H R^T); down uses SiLU(X W1^T)(X W3^T) of routed rows.
"""
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\AI\apps\llama.cpp.tqport\gguf-py")
from gguf import GGUFReader  # noqa: E402

from make_eff_variant import sylvester, wcos, write_bf16, write_nonexperts  # noqa: E402
from make_q4_variant import EXPERT, bf16_rows, pack_q4_0  # noqa: E402

RATIOS = torch.linspace(0.5, 1.0, 26)
DAMP, MIN_ROWS = 1.0, 256


def row_scales(w):
    m = w.abs().amax(1)
    best = torch.full_like(m, float("inf"))
    bs = (m / 7).half().float()
    for r in RATIOS:
        s = (m * r / 7).half().float()
        sd = torch.where(s == 0, torch.ones_like(s), s)[:, None]
        e = ((torch.clamp(torch.round(w / sd), -8, 7) * sd - w) ** 2).sum(1)
        k = e < best
        best = torch.where(k, e, best)
        bs = torch.where(k, s, bs)
    return bs


def rtn(w, s):
    sd = torch.where(s == 0, torch.ones_like(s), s)[:, None]
    return torch.clamp(torch.round(w / sd), -8, 7)


def gptq(w, h, s, block=128):
    """act-order GPTQ with fixed row scales; w [R, K] fp32 cuda, h [K, K] fp64 cuda -> q [R, K] float in [-8, 7]."""
    perm = torch.argsort(-torch.diagonal(h))
    inv = torch.argsort(perm)
    w = w[:, perm].clone()
    h = h[perm][:, perm].clone()
    k = w.shape[1]
    dead = torch.diagonal(h) == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    h += DAMP * torch.diagonal(h).mean() * torch.eye(k, device=h.device, dtype=h.dtype)
    hinv = torch.linalg.cholesky(torch.linalg.inv(h)).T.float()   # upper Cholesky of H^-1
    sd = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.zeros_like(w)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1 = w[:, i1:i2].clone()
        e1 = torch.zeros_like(w1)
        hi = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = w1[:, i]
            qc = torch.clamp(torch.round(col / sd), -8, 7)
            q[:, i1 + i] = qc
            err = (col - qc * sd) / hi[i, i]
            w1[:, i:] -= torch.outer(err, hi[i, i:])
            e1[:, i] = err
        w[:, i2:] -= e1 @ hinv[i1:i2, i2:]
    return q[:, inv]


def rotations(rot):
    rng = np.random.default_rng(1234)
    d1 = torch.tensor(rng.choice([-1.0, 1.0], 2048), dtype=torch.float32).cuda()
    d2 = torch.tensor(rng.choice([-1.0, 1.0], 1792), dtype=torch.float32).cuda()
    if not rot:
        return torch.eye(2048).cuda(), torch.eye(1792).cuda(), torch.ones(1792).cuda()
    r1 = (sylvester(2048).cuda() / 2048 ** 0.5) * d1                       # H diag(d1)
    r2 = torch.block_diag(*[sylvester(256)] * 7).cuda() / 16 * d2         # blockdiag(H256) diag(d2)
    return r1, r2, d2


def quant(w, h, use_gptq):
    """-> (q in [-8, 7] as float, fp16-exact row scales s)"""
    s = row_scales(w)
    q = gptq(w, h, s) if use_gptq else rtn(w, s)
    return q, s


class Q4Export:
    """Q4OUT=<path>: also write the rotated-basis int4 (W1', W3', W2') as per-row Q4_0 blocks into a copy of the stock
    Q4_0 GGUF -- the NPU weight source (not runnable by CPU llama.cpp, whose activations aren't rotated)."""

    def __init__(self, stock_path):
        self.path = os.environ.get("Q4OUT")
        if self.path:
            self.stock = {t.name: t for t in GGUFReader(stock_path).tensors}
            shutil.copyfile(stock_path, self.path)
            self.f = open(self.path, "r+b")

    def write(self, name, q, s):
        if not self.path:
            return
        blob = pack_q4_0(q.to(torch.int8), s.half()[:, None], q.shape[1])
        t = self.stock[name]
        assert blob.nbytes == int(t.n_bytes), (name, blob.nbytes, int(t.n_bytes))
        self.f.seek(t.data_offset)
        self.f.write(blob.tobytes())

    def close(self):
        if self.path:
            self.f.close()
            print("wrote", self.path)


def main(bf16_path, out_path, method, stock_path=None, calib=None):
    method, nx = method.removesuffix("+nx"), method.endswith("+nx")
    use_rot, use_gptq = method in ("rot", "rot_gptq"), method in ("rot_gptq", "gptq")
    assert method in ("rot", "rot_gptq", "gptq"), method
    r1, r2, d2 = rotations(use_rot)
    src = {t.name: t for t in GGUFReader(bf16_path).tensors}
    stock = {t.name: t for t in GGUFReader(stock_path).tensors} if stock_path else {}
    route = None
    if use_gptq:
        r = np.fromfile(os.path.join(calib, "route.bin"), np.int32)
        T, _, nl, k = r[:4]
        route = torch.from_numpy(r[4:4 + T * nl * k].reshape(T, nl, k).copy()).cuda()
    shutil.copyfile(bf16_path, out_path)
    exp = Q4Export(stock_path)
    with open(out_path, "r+b") as out:
        if nx:
            write_nonexperts(out, src, stock_path)
        for layer in range(2, 24):
            n = {g: f"blk.{layer}.ffn_{g}_exps.weight" for g in ("gate", "up", "down")}
            w = {g: bf16_rows(src[n[g]]) for g in n}                     # [32*N, K]
            h13 = None
            x = None
            if use_gptq:
                x = torch.from_numpy(np.fromfile(os.path.join(calib, f"x_{layer}.f16"), np.float16)
                                     .astype(np.float32).reshape(-1, 2048)).cuda()
                xr = x @ r1.T
                h13 = (xr.double().T @ xr.double()) / len(xr)
            q1, s1 = quant(w["gate"] @ r1.T, h13, use_gptq)
            exp.write(n["gate"], q1, s1)
            e1 = (q1 * s1[:, None]) @ r1
            w3r = (w["up"].reshape(32, 1792, 2048) * d2[None, :, None]).reshape(-1, 2048) @ r1.T
            q3, s3 = quant(w3r, h13, use_gptq)
            exp.write(n["up"], q3, s3)
            e3 = ((q3 * s3[:, None]) @ r1).reshape(32, 1792, 2048) * d2[None, :, None]
            wd = w["down"].reshape(32, 2048, 1792)
            e2 = torch.empty_like(wd)
            q2s, s2s = [], []
            for e in range(32):
                h2 = None
                if use_gptq:
                    rows = x[(route[:, layer] == e).any(1)]
                    if len(rows) < MIN_ROWS:
                        rows = x
                    g1 = rows @ w["gate"].reshape(32, 1792, 2048)[e].T
                    a = (g1 * torch.sigmoid(g1)) * (rows @ w["up"].reshape(32, 1792, 2048)[e].T)
                    ar = a @ r2.T
                    h2 = (ar.double().T @ ar.double()) / len(ar)
                q2, s2 = quant(wd[e] @ r2.T, h2, use_gptq)
                q2s.append(q2)
                s2s.append(s2)
                e2[e] = (q2 * s2[:, None]) @ r2
            exp.write(n["down"], torch.cat(q2s), torch.cat(s2s))
            stats = []
            for g, eff in (("gate", e1), ("up", e3.reshape(-1, 2048)), ("down", e2.reshape(-1, 1792))):
                write_bf16(out, src[n[g]], eff)
                stats.append(f"{g} {wcos(eff, w[g]):.5f}")
            print(f"layer {layer} {method}: weight-cos {', '.join(stats)}", flush=True)
            del w, e1, e3, e2, q1, q3, q2s, s2s, x, h13             # free before the next layer allocates (8 GB card)
            torch.cuda.empty_cache()
    exp.close()
    print("wrote", out_path)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6):
        print(__doc__)
        sys.exit(2)
    main(*sys.argv[1:])
