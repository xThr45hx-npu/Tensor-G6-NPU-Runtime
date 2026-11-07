"""Write the *effective* expert weights of an NPU format into a copy of the BF16 GGUF, for formats that Q4_0
cannot hold (16-blocks, rotated bases). Score the result with kld_eval.sh like any other variant.

  python make_eff_variant.py <bf16.gguf> <out.gguf> <method> [seed] [stock_q4_0.gguf]
      method suffix +nx: the non-expert tensors also become the stock file's dequantized Q4_0/Q6_K values
      (= llama-turbo's CPU side); without it they stay BF16 (= expert-format effect in isolation)
      stock   stock Q4_0 experts, dequantized (container check: stock+nx should reproduce 0.268)
      pc      per-row RTN-MSE int4
      bs16    RTN-MSE int4 with one fp16 scale per 16 inputs
      pc_had  per-row RTN-MSE int4 in a randomized-Hadamard basis: store Q(W R^T) R, i.e. what the model computes when
              the CPU feeds R x to the NPU. R = H diag(±1) / sqrt(n); K = 2048 uses one 2048 Hadamard (shared by
              gate/up, which see the same x); K = 1792 (down) uses 7 blocks of 256.
Effective weights are rounded to bf16 for storage (~0.2 % relative, far below the int4 error).
"""
import os
import re
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\AI\apps\llama.cpp.tqport\gguf-py")
from gguf import GGUFReader, quants  # noqa: E402

from make_q4_variant import EXPERT, bf16_rows, quantize  # noqa: E402


def sylvester(n):
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def rotation(k, gen):
    """Orthogonal [k, k]: block-diagonal randomized Hadamard with power-of-two blocks."""
    b = k if k & (k - 1) == 0 else 256
    assert k % b == 0, k
    h = sylvester(b) / b ** 0.5
    blocks = [h * (torch.randint(0, 2, (b,), generator=gen) * 2 - 1).float() for _ in range(k // b)]
    return torch.block_diag(*blocks).cuda()                       # each block = H diag(s)


def effective(w, method, rot):
    k = w.shape[1]
    if method == "pc":
        q, d = quantize(w, k)
        return q.float() * d.float()
    if method == "bs16":
        q, d = quantize(w, 16)
        return (q.float().reshape(w.shape[0], -1, 16) * d.float().unsqueeze(-1)).reshape(w.shape)
    if method == "pc_had":
        r = rot[k]
        q, d = quantize(w @ r.T, k)                               # W x = (W R^T)(R x)
        return (q.float() * d.float()) @ r
    raise SystemExit(f"unknown method {method}")


def layer_rotations(seed, layer):
    """Same R for gate and up (they share x), one for down; reproducible per (seed, layer), whatever the tensor order."""
    gen = torch.Generator().manual_seed(int(seed) * 1000 + layer)
    return {2048: rotation(2048, gen), 1792: rotation(1792, gen)}


def wcos(a, b, chunk=1 << 22):
    """float64 cosine of two same-shape tensors, accumulated in chunks (a full fp64 copy can OOM the 8 GB card)."""
    a, b = a.reshape(-1), b.reshape(-1)
    ab = aa = bb = 0.0
    for i in range(0, a.numel(), chunk):
        x, y = a[i:i + chunk].double(), b[i:i + chunk].double()
        ab += (x @ y).item()
        aa += (x @ x).item()
        bb += (y @ y).item()
    return ab / (aa * bb) ** 0.5


def write_bf16(out, t, x):
    blob = x.to(torch.bfloat16).view(torch.int16).cpu().numpy()
    assert blob.nbytes == int(t.n_bytes), (t.name, blob.nbytes, int(t.n_bytes))
    out.seek(t.data_offset)
    out.write(blob.tobytes())


def dequant_stock(t):
    return torch.from_numpy(quants.dequantize(t.data, t.tensor_type).astype(np.float32)).reshape(-1, int(t.shape[0])).cuda()


def nonexpert_pc(w, bits):
    """per-row symmetric int8 (max/127) or int4 (Opus's 26-ratio MSE grid) with fp32 row scales, as the NPU stores them."""
    if bits == 8:
        s = (w.abs().amax(1) / 127).clamp_min(1e-12)
        return torch.clamp(torch.round(w / s[:, None]), -127, 127) * s[:, None]
    from make_rot_variant import row_scales, rtn                  # local import: make_rot_variant imports this module
    s = row_scales(w)
    return rtn(w, s) * s[:, None]


def write_nonexperts(out, src, stock_path):
    """Replace every non-expert tensor that the stock file quantizes (2-D weights; F32 norms/router/conv stay).
    Source: NX_FMT=pc8|pc4 quantizes the BF16 weight in that NPU format; otherwise the dequantized tensor from
    NX_SRC (default: the stock Q4_0 file, i.e. llama-turbo's CPU side)."""
    stock = {t.name: t for t in GGUFReader(stock_path).tensors}
    fmt = os.environ.get("NX_FMT")
    nxsrc = {t.name: t for t in GGUFReader(os.environ.get("NX_SRC", stock_path)).tensors}
    for name, t in src.items():
        if EXPERT.fullmatch(name) or stock[name].tensor_type.name in ("F32", "F16", "BF16"):
            continue
        f = os.environ.get("NX_HEAD_FMT", fmt) if name == "token_embd.weight" else fmt   # tied: embedding + head
        if f:
            w = bf16_rows(t)                                      # row slices: the 128k-row head is 1 GB in fp32
            bits = {"pc8": 8, "pc4": 4}[f]
            write_bf16(out, t, torch.cat([nonexpert_pc(w[i:i + 32768], bits) for i in range(0, w.shape[0], 32768)]))
            del w
        else:
            write_bf16(out, t, dequant_stock(nxsrc[name]))
    torch.cuda.empty_cache()                                      # GPTQ on the experts comes next and needs the room
    print(f"non-experts: {fmt or os.environ.get('NX_SRC', stock_path)}", flush=True)


def main(bf16_path, out_path, method, seed="0", stock_path=None):
    """method suffix "+nx": also replace the non-expert weights (see write_nonexperts), so the result matches what
    the deployed model runs outside the experts. "stock" = stock Q4_0 experts."""
    method, nx = method.removesuffix("+nx"), method.endswith("+nx")
    src = {t.name: t for t in GGUFReader(bf16_path).tensors}
    stock = {t.name: t for t in GGUFReader(stock_path).tensors} if stock_path else {}
    assert stock or not (nx or method == "stock"), "stock_q4_0.gguf needed for +nx / stock"
    shutil.copyfile(bf16_path, out_path)
    rots = {}                                                     # current layer only (8 GB card)
    with open(out_path, "r+b") as out:
        if nx:
            write_nonexperts(out, src, stock_path)
        for name, t in src.items():
            m = EXPERT.fullmatch(name)
            if not m:
                continue
            if method == "stock":
                write_bf16(out, t, dequant_stock(stock[name]))
                print(f"{name:32s} stock", flush=True)
                continue
            layer = int(m.group(1))
            if method == "pc_had" and layer not in rots:
                rots = {layer: layer_rotations(seed, layer)}
            rot = rots.get(layer)
            w = bf16_rows(t)
            eff = effective(w, method, rot)
            cos = wcos(eff, w)
            write_bf16(out, t, eff)
            print(f"{name:32s} {method} weight-cos {cos:.5f}", flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6):
        print(__doc__)
        sys.exit(2)
    main(*sys.argv[1:])
