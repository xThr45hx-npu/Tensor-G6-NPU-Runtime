"""Check and mix Q4_0-layout LFM2 GGUF variants (pc / kb256 / kb128 repacks of the routed experts).

  python gguf_q4_tools.py verify <stock.gguf> <variant.gguf>
      non-expert tensors must be byte-identical to stock; for each expert tensor, report the scale-sharing
      group (in 32-blocks along K) that the fp16 d values actually follow, and how many blocks differ from stock.
  python gguf_q4_tools.py mix <stock.gguf> <out.gguf> "2-4:pc.gguf,5-21:kb256.gguf"
      copy stock and overwrite the routed-expert tensors of the listed layers in place (same type and shape,
      so the bytes line up; offsets are read per file, so tensor order in the variant doesn't matter).
"""
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, r"D:\AI\apps\llama.cpp.tqport\gguf-py")
from gguf import GGUFReader  # noqa: E402

EXPERT = re.compile(r"blk\.(\d+)\.ffn_(up|gate|down)_exps\.weight")
Q4_0_BLOCK = 18  # fp16 d + 16 bytes of nibbles


def tensors(path):
    return {t.name: t for t in GGUFReader(path).tensors}


def block_scales(t):
    """fp16 d of every Q4_0 block, shaped [rows, blocks_per_row]."""
    k = int(t.shape[0])
    raw = np.asarray(t.data, dtype=np.uint8).reshape(-1, Q4_0_BLOCK)
    return raw[:, :2].copy().view(np.float16).reshape(-1, k // 32)


def scale_group(d):
    """Largest g (in 32-blocks) such that d is constant inside every g-block group along K."""
    bpr = d.shape[1]
    for g in (bpr, 8, 4, 2):
        if bpr % g == 0 and (d.reshape(d.shape[0], -1, g) == d.reshape(d.shape[0], -1, g)[:, :, :1]).all():
            return g
    return 1


def verify(stock_path, var_path):
    stock, var = tensors(stock_path), tensors(var_path)
    if set(stock) != set(var):
        print("tensor set differs:", sorted(set(stock) ^ set(var))[:10])
    bad = 0
    for name, s in stock.items():
        v = var.get(name)
        if v is None:
            continue
        if v.tensor_type != s.tensor_type or list(v.shape) != list(s.shape):
            print(f"MISMATCH {name}: {s.tensor_type.name}{list(s.shape)} vs {v.tensor_type.name}{list(v.shape)}")
            bad += 1
            continue
        same = np.array_equal(np.asarray(s.data), np.asarray(v.data))
        if not EXPERT.fullmatch(name):
            if not same:
                print(f"NON-EXPERT CHANGED {name}")
                bad += 1
            continue
        d = block_scales(v)
        g = scale_group(d)
        changed = (np.asarray(s.data, dtype=np.uint8).reshape(-1, Q4_0_BLOCK)
                   != np.asarray(v.data, dtype=np.uint8).reshape(-1, Q4_0_BLOCK)).any(axis=1).mean()
        label = "per-channel" if g == d.shape[1] else f"kb{32 * g}"
        print(f"{name:32s} K={int(v.shape[0]):5d} scales follow {label:11s} blocks changed {changed:6.1%}")
    print("OK" if bad == 0 else f"{bad} problem(s)")


def parse_spec(spec):
    plan = {}
    for part in spec.split(","):
        layers, path = part.split(":", 1)
        lo, _, hi = layers.partition("-")
        for layer in range(int(lo), int(hi or lo) + 1):
            plan[layer] = path
    return plan


def mix(stock_path, out_path, spec):
    plan = parse_spec(spec)
    stock = tensors(stock_path)
    shutil.copyfile(stock_path, out_path)
    sources = {p: tensors(p) for p in set(plan.values())}
    with open(out_path, "r+b") as out:
        for name, s in stock.items():
            m = EXPERT.fullmatch(name)
            if not m or int(m.group(1)) not in plan:
                continue
            v = sources[plan[int(m.group(1))]][name]
            assert v.tensor_type == s.tensor_type and list(v.shape) == list(s.shape), name
            out.seek(s.data_offset)
            out.write(np.asarray(v.data).tobytes())
    # read back: every overwritten tensor must now equal its source
    mixed = tensors(out_path)
    for layer, path in plan.items():
        for mat in ("up", "gate", "down"):
            name = f"blk.{layer}.ffn_{mat}_exps.weight"
            assert np.array_equal(np.asarray(mixed[name].data), np.asarray(sources[path][name].data)), name
    print(f"wrote {out_path}: {len(plan)} layer(s) replaced")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify" and len(sys.argv) == 4:
        verify(sys.argv[2], sys.argv[3])
    elif cmd == "mix" and len(sys.argv) == 5:
        mix(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
        sys.exit(2)
