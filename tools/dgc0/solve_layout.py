#!/usr/bin/env python3
"""Recover beta's packed weight layout EXACTLY, by bit-probing.

Value-fitting failed: beta's element order is not a re-pairing of CCf's, and with
only 15 code levels a mixed pattern cannot identify 16,384 positions uniquely.

So address each position bitwise instead. For bit j of n (and of k) compile a
model whose code is +7 where the bit is set and -7 where it is clear. Read the
nibble at every packed position; that one bit falls out. 7 probes for n and 7
for k give each position an exact 14-bit (n,k) address -- a complete permutation,
derived rather than guessed.

+7 -> nibble 15, -7 -> nibble 1 (both nonzero, so the blob stays locatable).
"""
import os
import subprocess

import numpy as np
from ai_edge_litert import schema_py_generated as sg

R = os.environ.get("ROSETTA_DIR", "rosetta")   # work dir holding the probe template
TPL = f"{R}/q_128_4_PROBE.tflite"
WORK = f"{R}/bits"
os.makedirs(WORK, exist_ok=True)


def write_model(codes, path):
    buf = bytearray(open(TPL, "rb").read())
    m = sg.ModelT.InitFromObj(sg.Model.GetRootAs(buf, 0))
    sub = m.subgraphs[0]
    t = sub.tensors[1]
    flat = codes.reshape(-1).astype(np.int8)
    lo = (flat[0::2] & 0x0F).astype(np.uint8)
    hi = (flat[1::2] & 0x0F).astype(np.uint8)
    m.buffers[t.buffer].data = list((lo | (hi << 4)).tobytes())
    b = sg.flatbuffers.Builder(0)
    b.Finish(m.Pack(b), b"TFL3")
    open(path, "wb").write(bytes(b.Output()))


def beta_blob(model_path, tag):
    out = f"{WORK}/out_{tag}"
    subprocess.run(
        [os.environ.get("AOT_PYTHON", "python3"), os.environ["AOT_SCRIPT"], model_path, out],   # AOT_SCRIPT compiles <tflite> into <out dir> (beta Tensor SDK)
        capture_output=True, text=True, timeout=900,
        env=os.environ)
    f = [x for x in os.listdir(out) if x.endswith(".tflite")]
    if not f:
        return None
    raw = open(f"{out}/{f[0]}", "rb").read()
    j = raw.find(b"DGC0")
    d = np.frombuffer(raw[j - 4:], np.uint8)
    ok = ((d & 0xF) >= 1) & ((d >> 4) >= 1)
    best = cur = bs = cs = 0
    for i, v in enumerate(ok):
        if v:
            if cur == 0:
                cs = i
            cur += 1
            if cur > best:
                best, bs = cur, cs
        else:
            cur = 0
    return d[bs:bs + best]


n_idx = np.arange(128)[:, None] * np.ones((1, 128), int)
k_idx = np.ones((128, 1), int) * np.arange(128)[None, :]

bits = {}
for which, idx in (("n", n_idx), ("k", k_idx)):
    for j in range(7):
        tag = f"{which}{j}"
        codes = np.where((idx >> j) & 1, 7, -7)
        p = f"{WORK}/m_{tag}.tflite"
        write_model(codes, p)
        blob = beta_blob(p, tag)
        if blob is None or len(blob) != 8192:
            print(f"  {tag}: FAILED (blob={None if blob is None else len(blob)})")
            continue
        nib = np.empty(16384, np.uint8)
        nib[0::2] = blob & 0xF
        nib[1::2] = blob >> 4
        bits[tag] = (nib == 15).astype(np.uint8)
        print(f"  {tag}: ok  ones={int(bits[tag].sum()):,}/16384")

if len(bits) == 14:
    N = sum(bits[f"n{j}"].astype(int) << j for j in range(7))
    K = sum(bits[f"k{j}"].astype(int) << j for j in range(7))
    print(f"\nrecovered addresses: n range {N.min()}..{N.max()}, "
          f"k range {K.min()}..{K.max()}")
    lin = N.astype(np.int64) * 128 + K
    uniq = len(np.unique(lin))
    print(f"distinct (n,k) covered: {uniq:,}/16384  "
          f"{'PERMUTATION COMPLETE' if uniq == 16384 else '*** NOT A PERMUTATION ***'}")
    np.save(f"{R}/beta_layout_N.npy", N)
    np.save(f"{R}/beta_layout_K.npy", K)
    print(f"saved {R}/beta_layout_N.npy / _K.npy")
    print("\nfirst 16 packed positions -> (n,k):")
    print("  " + "  ".join(f"({N[i]},{K[i]})" for i in range(16)))
else:
    print(f"\nonly {len(bits)}/14 probes succeeded")
