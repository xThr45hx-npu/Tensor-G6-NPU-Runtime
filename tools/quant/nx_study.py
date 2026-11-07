"""Per-class study of non-expert formats (what conv / attention / dense FFN / head need once they run on the NPU).

  python nx_study.py build <bf16.gguf> <experts_q4.gguf> <out.gguf>
      mixed container: routed experts copied raw from a Q4_0-layout file (fits the 4060, ~1 min per score), every other
      tensor from the BF16 file, plus a separate output.weight (= token_embd) so the head can change while the embedding
      lookup (CPU side) stays BF16
  python nx_study.py split <variant.gguf> <out.gguf>
      same as build, but every tensor comes from one variant file (e.g. an all-NPU candidate); only output.weight is added
  python nx_study.py apply <container.gguf> <bf16.gguf> <class> <format>
      overwrite one class in place with the effective weights of a format; format bf16 restores it
      class:  conv | attn | dense | head | all
      format: bf16 | pc8 | pc4 | pc4had | bs16 | q4_0
"""
import re
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\AI\apps\llama.cpp.tqport\gguf-py")
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter  # noqa: E402

from make_eff_variant import rotation, write_bf16  # noqa: E402
from make_q4_variant import EXPERT, bf16_rows  # noqa: E402
from make_rot_variant import row_scales, rtn  # noqa: E402

CLASSES = {
    "conv": re.compile(r"blk\.\d+\.shortconv\.(in|out)_proj\.weight"),
    "attn": re.compile(r"blk\.\d+\.attn_(q|k|v|output)\.weight"),
    "dense": re.compile(r"blk\.[01]\.ffn_(gate|up|down)\.weight"),
    "head": re.compile(r"output\.weight"),
    "embd": re.compile(r"token_embd\.weight"),                    # the CPU-side lookup copy (after the split)
}
CLASSES["all"] = re.compile("|".join(p.pattern for k, p in CLASSES.items() if k != "embd"))


def build(bf16_path, q4_path, out_path):
    """q4_path None: copy every tensor from bf16_path (any variant file) and only add the split output.weight."""
    rb = GGUFReader(bf16_path)
    tq = {t.name: t for t in GGUFReader(q4_path).tensors} if q4_path else {t.name: t for t in rb.tensors}
    arch = rb.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = GGUFWriter(out_path, arch=arch, endianess=rb.endianess)
    for f in rb.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    tensors = [(t.name, tq[t.name] if EXPERT.fullmatch(t.name) else t) for t in rb.tensors]
    embd = next(t for t in rb.tensors if t.name == "token_embd.weight")
    tensors.append(("output.weight", embd))
    for name, t in tensors:
        w.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, t in tensors:
        w.write_tensor_data(t.data, tensor_endianess=rb.endianess)
    w.close()
    print("wrote", out_path)


def q4_0_ref(x):
    """ggml quantize_row_q4_0_ref: per 32-block d = (signed max-|x|) / -8, q = min(15, floor(x/d + 8.5))."""
    b = x.reshape(-1, 32)
    idx = b.abs().argmax(1, keepdim=True)
    d = b.gather(1, idx) / -8
    inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
    q = torch.clamp(torch.floor(b * inv + 8.5), max=15) - 8
    return (q * d.half().float()).reshape(x.shape)


def effective(w, fmt, r=None):
    if fmt == "bf16":
        return w
    if fmt == "pc8":
        s = (w.abs().amax(1) / 127).clamp_min(1e-12)
        return torch.clamp(torch.round(w / s[:, None]), -127, 127) * s[:, None]
    if fmt == "pc4":
        s = row_scales(w)
        return rtn(w, s) * s[:, None]
    if fmt == "pc4had":                                           # r: this tensor's input rotation
        wr = w @ r.T
        s = row_scales(wr)
        return (rtn(wr, s) * s[:, None]) @ r
    if fmt == "bs16":
        b = w.reshape(-1, 16)
        s = row_scales(b)
        return (rtn(b, s) * s[:, None]).reshape(w.shape)
    if fmt == "q4_0":
        return q4_0_ref(w)
    raise SystemExit(f"unknown format {fmt}")


def apply(container, bf16_path, cls, fmt):
    src = {t.name: t for t in GGUFReader(bf16_path).tensors}
    src["output.weight"] = src["token_embd.weight"]
    dst = {t.name: t for t in GGUFReader(container).tensors}
    gen = torch.Generator().manual_seed(1234)
    n = 0
    with open(container, "r+b") as out:
        for name, t in dst.items():
            if not CLASSES[cls].fullmatch(name):
                continue
            w = bf16_rows(src[name])
            r = rotation(w.shape[1], gen) if fmt == "pc4had" else None
            # row slices keep the 128k-row head inside the 8 GB card; every format here is per-row or per-block
            eff = torch.cat([effective(w[i:i + 32768], fmt, r) for i in range(0, w.shape[0], 32768)])
            write_bf16(out, t, eff)
            n += 1
    print(f"{cls} <- {fmt}: {n} tensors", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        build(*sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "split":           # split <variant.gguf> <out.gguf>
        build(sys.argv[2], None, sys.argv[3])
    elif len(sys.argv) == 6 and sys.argv[1] == "apply":
        apply(*sys.argv[2:])
    else:
        print(__doc__)
        sys.exit(2)
