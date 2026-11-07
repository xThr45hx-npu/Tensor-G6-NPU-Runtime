"""Gnarl's own RTN-MSE repack of the LFM2.5 routed experts into Q4_0 layout (pipeline self-test + early read;
Opus's quantizers are the reference, not this).

  python make_q4_variant.py <bf16.gguf> <stock_q4_0.gguf> <out.gguf> <group>
      group = pc (one scale per output row) | 256 | 128 | 32
Per group: symmetric int4 in [-8, 7], scale = argmin MSE over a grid around maxabs/7, rounded to fp16 BEFORE
choosing the ints (so the GGUF and an NPU p1 built from it see the same weights). Non-expert tensors stay stock.
"""
import re
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\AI\apps\llama.cpp.tqport\gguf-py")
from gguf import GGUFReader  # noqa: E402

EXPERT = re.compile(r"blk\.(\d+)\.ffn_(up|gate|down)_exps\.weight")
ALPHAS = torch.linspace(0.70, 1.15, 46)


def bf16_rows(t):
    """[E*N, K] float32 from a BF16 GGUF tensor with ne = [K, N, E]."""
    k = int(t.shape[0])
    u16 = np.asarray(t.data).view(np.uint16).reshape(-1, k)
    return (torch.from_numpy(u16.astype(np.int32)).cuda() << 16).view(torch.float32)


def quantize(w, g):
    """w [rows, K] -> (q int8 [rows, K] in [-8, 7], d fp16 [rows, K // g])."""
    rows, k = w.shape
    wg = w.reshape(rows, k // g, g)
    base = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
    best_err = torch.full_like(base, float("inf"))
    best_s = base.clone()
    for a in ALPHAS:
        s = (base * a).half().float()  # fp16-representable scale first
        q = torch.clamp(torch.round(wg / s), -8, 7)
        err = ((q * s - wg) ** 2).sum(-1, keepdim=True)
        take = err < best_err
        best_err = torch.where(take, err, best_err)
        best_s = torch.where(take, s, best_s)
    q = torch.clamp(torch.round(wg / best_s), -8, 7).to(torch.int8).reshape(rows, k)
    return q, best_s.squeeze(-1).half()


def pack_q4_0(q, d_group, g):
    """q int8 [rows, K], d fp16 [rows, K // g] -> Q4_0 bytes [rows * K / 32, 18]."""
    rows, k = q.shape
    d32 = d_group.repeat_interleave(g // 32, dim=1).reshape(-1)          # one d per 32-block
    nib = (q.reshape(-1, 32) + 8).to(torch.uint8)
    qs = nib[:, :16] | (nib[:, 16:] << 4)                                 # lo = elems 0-15, hi = 16-31
    d_bytes = d32.contiguous().view(torch.uint8).reshape(-1, 2)
    return torch.cat([d_bytes, qs], dim=1).cpu().numpy()


def main(bf16_path, stock_path, out_path, group):
    src = {t.name: t for t in GGUFReader(bf16_path).tensors}
    stock = {t.name: t for t in GGUFReader(stock_path).tensors}
    shutil.copyfile(stock_path, out_path)
    with open(out_path, "r+b") as out:
        for name, s in stock.items():
            if not EXPERT.fullmatch(name):
                continue
            w = bf16_rows(src[name])
            g = w.shape[1] if group == "pc" else int(group)
            q, d = quantize(w, g)
            blob = pack_q4_0(q, d, g)
            assert blob.nbytes == int(s.n_bytes), (name, blob.nbytes, int(s.n_bytes))
            out.seek(s.data_offset)
            out.write(blob.tobytes())
            deq = q.float().reshape(w.shape[0], -1, g) * d.float().unsqueeze(-1)
            cos = torch.nn.functional.cosine_similarity(deq.reshape(-1), w.reshape(-1), dim=0).item()
            print(f"{name:32s} g={g:5d} weight-cos {cos:.5f}", flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(2)
    main(*sys.argv[1:])
