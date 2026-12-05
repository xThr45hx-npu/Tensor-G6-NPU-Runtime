# fmap.py: measure where each weight W[n,k] of a G4 bf16 FULLY_CONNECTED program (beta SDK, f32 weights -> bf16 params)
# lives in its params segment, by running probe programs on the NPU (no layout assumptions).
#   probe  <tpl.dgc0> <tag>            write <tag>_p<j>.dgc0: params element i (uint16) = bf16(digit_j(i)), base 256
#   decode <tpl.dgc0> <tag> <out.map>  read s_<tag>_p<j>.bin one-hot sweeps -> uint32 [N*K] element index (row-major n,k)
#   pack   <tpl.dgc0> <map> <W.npy> <out.dgc0>   params[map[n,k]] = bf16(W[n,k]), rest 0
#   check  <W.npy> <sweep.bin>         sweep vs bf16(W)
import os, sys, re, subprocess, numpy as np
G4DESC = os.environ.get("G4DESC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/g4desc"))
def geom(path):
    o = subprocess.run([G4DESC, "parse", path], capture_output=True, text=True).stdout
    m = re.search(r"main_STAND_ALONE_params\S*\s+@(0x[0-9a-f]+) \+(0x[0-9a-f]+)", o)
    K = int(re.search(r"in\[0\]\s+\S+\s+(\d+) B", o)[1]) // 4; N = int(re.search(r"out\[0\]\s+\S+\s+(\d+) B", o)[1]) // 4
    return int(m[1], 16), int(m[2], 16), N, K
def bf16_bits(a):
    u = np.asarray(a, np.float32).view(np.uint32); return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def ndig(E): return max(1, (int(E - 1).bit_length() + 7) // 8)
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "probe":
        po, ps, N, K = geom(sys.argv[2]); E = ps // 2; d = bytearray(open(sys.argv[2], "rb").read()); idx = np.arange(E, dtype=np.int64)
        names = []
        for j in range(ndig(E)):
            d[po:po + ps] = bf16_bits(((idx >> (8 * j)) & 255).astype(np.float32)).tobytes()
            nm = f"{sys.argv[3]}_p{j}.dgc0"; open(nm, "wb").write(d); names.append(nm)
        print(" ".join(names))
    elif c == "decode":
        po, ps, N, K = geom(sys.argv[2]); E = ps // 2; el = np.zeros((N, K), np.int64); ok = np.ones((N, K), bool)
        for j in range(ndig(E)):
            V = np.fromfile(f"s_{sys.argv[3]}_p{j}.bin", np.float32).reshape(K, -1)[:, :N].T
            ok &= (V >= 0) & (V <= 255) & (V == np.round(V)); el += np.clip(np.nan_to_num(np.round(V)), 0, 255).astype(np.int64) << (8 * j)
        ok &= el < E; uniq = len(np.unique(el[ok])) == ok.sum()
        el.astype(np.uint32).tofile(sys.argv[4])
        print(f"{sys.argv[2]}: N={N} K={K} elements={E} valid={ok.mean():.6f} injective={uniq} used={ok.sum()}")
        sys.exit(0 if ok.all() and uniq else 1)
    elif c == "pack":
        po, ps, N, K = geom(sys.argv[2]); M = np.fromfile(sys.argv[3], np.uint32); W = np.load(sys.argv[4]).reshape(-1)
        P = np.zeros(ps // 2, np.uint16); P[M] = bf16_bits(W); d = bytearray(open(sys.argv[2], "rb").read()); d[po:po + ps] = P.tobytes()
        open(sys.argv[5], "wb").write(d)
    elif c == "check":
        W = np.load(sys.argv[2]); N, K = W.shape; V = np.fromfile(sys.argv[3], np.float32).reshape(K, -1)[:, :N].T
        ref = bf16_bits(W).astype(np.uint32) << 16; ref = ref.view(np.float32)
        e = (V == ref).sum(); print(f"{sys.argv[3]}: {e}/{W.size} exact vs bf16(W), max err {np.abs(V - ref).max()}"); sys.exit(0 if e == W.size else 1)
