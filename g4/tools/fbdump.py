# schema-less FlatBuffer walker (analysis only). usage: fbdump.py file [root_off] [maxdepth]
import struct, sys
B = open(sys.argv[1], "rb").read()
base = int(sys.argv[2], 0) if len(sys.argv) > 2 else 0
MAXD = int(sys.argv[3]) if len(sys.argv) > 3 else 6
u8 = lambda o: B[o]; u16 = lambda o: struct.unpack_from("<H", B, o)[0]
u32 = lambda o: struct.unpack_from("<I", B, o)[0]; i32 = lambda o: struct.unpack_from("<i", B, o)[0]
seen = set()
def is_str(o):
    if o + 4 > len(B): return None
    n = u32(o)
    if 0 < n < 512 and o + 4 + n < len(B) and B[o + 4 + n] == 0 and all(32 <= c < 127 for c in B[o + 4:o + 4 + n]):
        return B[o + 4:o + 4 + n].decode()
    return None
def vt_ok(t):
    if t < 0 or t + 4 > len(B): return False
    vt = t - i32(t)
    if vt < 0 or vt + 4 > len(B): return False
    vs, ts = u16(vt), u16(vt + 2)
    return 4 <= vs < 200 and vs % 2 == 0 and 4 <= ts < 2000 and vt + vs <= len(B)
def table(t, d, tag=""):
    ind = "  " * d
    if t in seen: print(f"{ind}{tag}table@0x{t:x} (seen)"); return
    seen.add(t)
    vt = t - i32(t); vs, ts = u16(vt), u16(vt + 2); nf = (vs - 4) // 2
    print(f"{ind}{tag}table@0x{t:x} vt@0x{vt:x} nf={nf} tsize={ts}")
    if d >= MAXD: return
    for i in range(nf):
        fo = u16(vt + 4 + 2 * i)
        if not fo: continue
        a = t + fo; raw = u32(a) if a + 4 <= len(B) else None
        desc = f"f{i}@+{fo} (0x{a:x}) u32=0x{raw:x}" if raw is not None else f"f{i}@+{fo} short"
        tgt = a + raw if raw is not None else None
        if raw and tgt < len(B) and tgt > a:
            s = is_str(tgt)
            if s is not None: print(f"{ind}  {desc} -> str {s!r}"); continue
            n = u32(tgt)
            # vector of tables?
            if 0 < n < 4096 and tgt + 4 + 4 * n <= len(B):
                el = [tgt + 4 + 4 * k + u32(tgt + 4 + 4 * k) for k in range(min(n, 64))]
                if all(e < len(B) and vt_ok(e) for e in el):
                    print(f"{ind}  {desc} -> vec<table>[{n}] @0x{tgt:x}")
                    for k, e in enumerate(el[:16]): table(e, d + 2, f"[{k}] ")
                    continue
                if all(e < len(B) and is_str(e) is not None for e in el):
                    print(f"{ind}  {desc} -> vec<str>[{n}] {[is_str(e) for e in el[:8]]}"); continue
            if vt_ok(tgt):
                table(tgt, d + 1, f"{desc} -> "); continue
            if 0 < n < 0x1000000 and tgt + 4 + n <= len(B):
                body = B[tgt + 4:tgt + 4 + min(n, 24)]
                print(f"{ind}  {desc} -> vec/bytes len={n} data@0x{tgt+4:x} first={body.hex()} id={B[tgt+8:tgt+12]!r}"); continue
        print(f"{ind}  {desc}  (scalar? u8={u8(a)} u16={u16(a) if a+2<=len(B) else 0})")
if len(sys.argv) > 4: table(int(sys.argv[4], 0), 0); sys.exit()
root = base + u32(base)
print(f"root_offset -> 0x{root:x}  file_id={B[base+4:base+8]!r}")
table(root, 0)
