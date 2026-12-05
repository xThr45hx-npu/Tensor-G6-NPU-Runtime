# colmap.py: G4 bf16 FC template layout = per-row base + k-pair stride, measured from two one-hot columns.
# Layout (verified exact on full maps of 512x2048 and 2048x2048): params element(n, k) = base[n] + (k >> 1) * S + (k & 1)
#   make   <tpl.dgc0> <tag>             write <tag>_p<j>.dgc0 digit probes + e0_<K>.bin / e2_<K>.bin one-hot inputs
#   decode <tpl.dgc0> <tag> <out.lay>   read r0_<tag>_p<j>.bin (x=e0) and r2_<tag>_p<j>.bin (x=e2) -> layout file
#   frommap <tpl.dgc0> <full.map> <out.lay>          layout file from a full fmap.py map (checks the formula)
#   pack   <tpl.dgc0> <lay> <W.npy> <out.dgc0>       params from the layout formula
#   ref    <W.npy> <x.bin> <out.bin>                 reference y = bf16(W) @ bf16(x) (float64 accumulate)
# Layout file: int32 N, K, S, then uint32 base[N].
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fmap import geom, bf16_bits, ndig
def bf(a): return (bf16_bits(a).astype(np.uint32) << 16).view(np.float32)
def write_lay(path, N, K, S, base): open(path, "wb").write(np.array([N, K, S], np.int32).tobytes() + np.asarray(base, np.uint32).tobytes())
def read_lay(path):
    b = open(path, "rb").read(); N, K, S = np.frombuffer(b[:12], np.int32); return int(N), int(K), int(S), np.frombuffer(b[12:], np.uint32).astype(np.int64)
def elements(N, K, S, base): k = np.arange(K, dtype=np.int64); return base[:, None] + (k[None, :] >> 1) * S + (k[None, :] & 1)
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "make":
        po, ps, N, K = geom(sys.argv[2]); E = ps // 2; d = bytearray(open(sys.argv[2], "rb").read()); idx = np.arange(E, dtype=np.int64); names = []
        for j in range(ndig(E)):
            d[po:po + ps] = bf16_bits(((idx >> (8 * j)) & 255).astype(np.float32)).tobytes(); nm = f"{sys.argv[3]}_p{j}.dgc0"; open(nm, "wb").write(d); names.append(nm)
        for kk in (0, 2):
            e = np.zeros(K, np.float32); e[kk] = 1; e.tofile(f"e{kk}_{K}.bin")
        print(" ".join(names))
    elif c == "decode":
        po, ps, N, K = geom(sys.argv[2]); E = ps // 2; col = {}
        for kk in (0, 2):
            v = np.zeros(N, np.int64)
            for j in range(ndig(E)):
                y = np.fromfile(f"r{kk}_{sys.argv[3]}_p{j}.bin", np.float32)[:N]
                assert np.all((y >= 0) & (y <= 255) & (y == np.round(y))), f"bad digits k={kk} j={j}"
                v += np.round(y).astype(np.int64) << (8 * j)
            col[kk] = v
        S = np.unique(col[2] - col[0]); assert len(S) == 1, f"stride not constant: {S[:5]}"
        S = int(S[0]); base = col[0]; el = elements(N, K, S, base)
        ok = el.max() < E and len(np.unique(base)) == N
        write_lay(sys.argv[4], N, K, S, base); print(f"{sys.argv[2]}: N={N} K={K} S={S} rows/part={S // 2} max_el={el.max()} < {E}: {ok}"); sys.exit(0 if ok else 1)
    elif c == "frommap":
        po, ps, N, K = geom(sys.argv[2]); M = np.fromfile(sys.argv[3], np.uint32).reshape(N, K).astype(np.int64)
        S = int(M[0, 2] - M[0, 0]); base = M[:, 0]; assert (elements(N, K, S, base) == M).all(), "formula mismatch"
        write_lay(sys.argv[4], N, K, S, base); print(f"{sys.argv[2]}: formula exact, S={S}")
    elif c == "pack":
        po, ps, N, K = geom(sys.argv[2]); n_, k_, S, base = read_lay(sys.argv[3]); assert (n_, k_) == (N, K)
        W = np.load(sys.argv[4]).astype(np.float32); P = np.zeros(ps // 2, np.uint16); P[elements(N, K, S, base).reshape(-1)] = bf16_bits(W).reshape(-1)
        d = bytearray(open(sys.argv[2], "rb").read()); d[po:po + ps] = P.tobytes(); open(sys.argv[5], "wb").write(d)
    elif c == "ref":
        W = bf(np.load(sys.argv[2])).astype(np.float64); x = bf(np.fromfile(sys.argv[3], np.float32)).astype(np.float64)
        (W @ x).astype(np.float32).tofile(sys.argv[4])
