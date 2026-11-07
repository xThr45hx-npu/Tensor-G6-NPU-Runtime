"""List the DarwinnApi2 external parameters (darwinn_external_parameter_k -> p<k>.bin in split_program.py terms) of a
compiled Google Tensor tflite: outer DISPATCH_OP custom options -> bytecode -> inner model -> parameter tensors.
usage: dgc_params.py <compiled.tflite> [...]"""
import mmap, struct, sys
from flatbuffers import flexbuffers


class T:  # flatbuffer table
    def __init__(s, b, pos):
        s.b, s.pos = b, pos
        vt = pos - struct.unpack_from("<i", b, pos)[0]
        s.vt, s.vtlen = vt, struct.unpack_from("<H", b, vt)[0]

    def off(s, f):
        o = 4 + 2 * f
        return struct.unpack_from("<H", s.b, s.vt + o)[0] if o < s.vtlen else 0

    def scalar(s, f, fmt, d=0):
        o = s.off(f)
        return struct.unpack_from(fmt, s.b, s.pos + o)[0] if o else d

    def ref(s, f):
        o = s.off(f)
        return s.pos + o + struct.unpack_from("<I", s.b, s.pos + o)[0] if o else None

    def string(s, f):
        r = s.ref(f)
        return None if r is None else bytes(s.b[r + 4:r + 4 + struct.unpack_from("<I", s.b, r)[0]]).decode()

    def vec(s, f):
        r = s.ref(f)
        return (r + 4, struct.unpack_from("<I", s.b, r)[0]) if r is not None else (0, 0)

    def tables(s, f):
        st, n = s.vec(f)
        return [T(s.b, st + 4 * i + struct.unpack_from("<I", s.b, st + 4 * i)[0]) for i in range(n)]

    def bytes_(s, f):
        st, n = s.vec(f)
        return bytes(s.b[st:st + n])


def model(b, base):
    return T(b, base + struct.unpack_from("<I", b, base)[0])


def buffer_size(b, base, m, idx):
    buf = m.tables(4)[idx]
    st, n = buf.vec(0)
    return n if n else buf.scalar(2, "<Q")          # large models keep data outside: Buffer.offset/size


def main():
    for path in sys.argv[1:]:
        with open(path, "rb") as fh:
            b = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            m = model(b, 0)
            codes = [c.string(1) for c in m.tables(1)]
            sg = m.tables(2)[0]
            ops = sg.tables(3)
            print(f"== {path.replace(chr(92), '/').split('/')[-1]}: {len(ops)} op(s) {[codes[o.scalar(0, '<I')] for o in ops]}")
            for o in ops:
                co = o.bytes_(5)
                if not co:
                    continue
                opts = flexbuffers.Loads(co)
                keys = sorted(opts) if isinstance(opts, dict) else type(opts).__name__
                print(f"   custom options keys: {keys}")
                if not (isinstance(opts, dict) and "bytecode_offset" in opts):
                    continue
                base = opts["bytecode_offset"]
                mi = model(b, base)
                s2 = mi.tables(2)[0]
                tens = s2.tables(0)
                params = sorted((t.string(3), buffer_size(b, base, mi, t.scalar(2, "<I"))) for t in tens
                                if (t.string(3) or "").startswith("darwinn_external_parameter_"))
                ico = s2.tables(3)[0].bytes_(5)
                d = ico.find(b"DGC0")
                print(f"   bytecode {opts['bytecode_size']} B, inner tensors {len(tens)}, desc {len(ico) - d + 4 if d >= 0 else 0} B")
                for name, n in params:
                    print(f"     p{name.rsplit('_', 1)[1]}: {n:>10} B")


main()
