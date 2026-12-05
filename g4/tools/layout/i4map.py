# i4map.py: measure the params layout of a G4 int4 FULLY_CONNECTED program (beta SDK, INT4 per-tensor scale 1, zero point 8
# in the program): which params nibble each weight W[n,k] reads. Element e = 2*byte + nibble (0 = low, 1 = high).
# Batched (M-row) templates: I4MAP_M=M, sweep with SWEEP_K=K SWEEP_W=4N (row 0 only).
#   probe  <tpl.dgc0> <tag>              write <tag>_p<j>.dgc0: byte b -> both nibbles = 4-bit digit j of b; last = nibble id
#   decode <tpl.dgc0> <tag> <out.map>    read s_<tag>_p<j>.bin sweeps -> uint32 [N*K] element index (row-major n,k)
#   lay    <tpl.dgc0> <full.map> <out.lay>   element(n,k) = base[n] + off[cls[n]][k]: int32 N,K,C, uint32 base[N], cls[N], off[C*K]
#   pack   <tpl.dgc0> <lay> <Q.npy int8 [-8,7]> <out.dgc0>
import os, sys, re, subprocess, numpy as np
G4DESC = os.environ.get("G4DESC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/g4desc"))
def geom(path):
    o = subprocess.run([G4DESC, "parse", path], capture_output=True, text=True).stdout
    m = re.search(r"main_STAND_ALONE_params\S*\s+@(0x[0-9a-f]+) \+(0x[0-9a-f]+)", o)
    K = int(re.search(r"in\[0\]\s+\S+\s+(\d+) B", o)[1]) // 4; N = int(re.search(r"out\[0\]\s+\S+\s+(\d+) B", o)[1]) // 4
    M = int(os.environ.get("I4MAP_M", "1")); return int(m[1], 16), int(m[2], 16), N // M, K // M   # I4MAP_M: rows of a batched template
def ndig(P): return max(1, (int(P - 1).bit_length() + 3) // 4)
def read_lay(path):       # -> N, K, el[N, K]
    b = open(path, "rb").read(); N, K, C = (int(v) for v in np.frombuffer(b[:12], np.int32)); a = np.frombuffer(b[12:], np.uint32).astype(np.int64)
    base, cls, off = a[:N], a[N:2 * N], a[2 * N:].reshape(C, K); return N, K, base[:, None] + off[cls]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "probe":
        po, ps, N, K = geom(sys.argv[2]); d = bytearray(open(sys.argv[2], "rb").read()); idx = np.arange(ps, dtype=np.int64); names = []
        nd = ndig(ps)
        for j in range(nd + 1):
            v = np.full(ps, 0x10, np.uint8) if j == nd else (((idx >> (4 * j)) & 15) * 0x11).astype(np.uint8)   # last: lo 0, hi 1
            d[po:po + ps] = v.tobytes(); nm = f"{sys.argv[3]}_p{j}.dgc0"; open(nm, "wb").write(d); names.append(nm)
        print(" ".join(names))
    elif c == "decode":
        po, ps, N, K = geom(sys.argv[2]); nd = ndig(ps); byte = np.zeros((N, K), np.int64); ok = np.ones((N, K), bool)
        for j in range(nd + 1):
            V = np.fromfile(f"s_{sys.argv[3]}_p{j}.bin", np.float32).reshape(K, -1)[:, :N].T + 8
            ok &= (V >= 0) & (V <= 15) & (V == np.round(V)); v = np.clip(np.nan_to_num(np.round(V)), 0, 15).astype(np.int64)
            if j == nd: nib = v
            else: byte += v << (4 * j)
        ok &= (nib <= 1) & (byte < ps); el = 2 * byte + nib; uniq = len(np.unique(el[ok])) == ok.sum()
        el.astype(np.uint32).tofile(sys.argv[4])
        print(f"{sys.argv[2]}: N={N} K={K} params={ps} valid={ok.mean():.6f} injective={uniq}"); sys.exit(0 if ok.all() and uniq else 1)
    elif c == "lay":      # element(n,k) = base[n] + off[cls[n]][k]; file: int32 N, K, C; uint32 base[N], cls[N], off[C*K]
        po, ps, N, K = geom(sys.argv[2]); M = np.fromfile(sys.argv[3], np.uint32).reshape(N, K).astype(np.int64)
        base = M.min(1); R = M - base[:, None]; U, cls = np.unique(R, axis=0, return_inverse=True); cls = cls.reshape(-1)   # offsets >= 0
        assert ((base[:, None] + U[cls]) == M).all()
        open(sys.argv[4], "wb").write(np.array([N, K, len(U)], np.int32).tobytes() + base.astype(np.uint32).tobytes()
                                      + cls.astype(np.uint32).tobytes() + U.astype(np.uint32).reshape(-1).tobytes())
        print(f"{sys.argv[2]}: {len(U)} row class(es)")
    elif c == "pack":
        po, ps, N, K = geom(sys.argv[2]); n_, k_, el = read_lay(sys.argv[3]); Q = np.load(sys.argv[4]).astype(np.int64)
        el = el.reshape(-1); u = (Q.reshape(-1) + 8).astype(np.uint8)
        P = np.full(ps, 0x88, np.uint8); byte = el >> 1; nib = el & 1
        lo = nib == 0; P[byte[lo]] = (P[byte[lo]] & 0xF0) | u[lo]; hi = ~lo; P[byte[hi]] = (P[byte[hi]] & 0x0F) | (u[hi] << 4)
        d = bytearray(open(sys.argv[2], "rb").read()); d[po:po + ps] = P.tobytes(); open(sys.argv[5], "wb").write(d)
