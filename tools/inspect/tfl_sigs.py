"""Print a .tflite's SignatureDefs (inputs/outputs with tensor shape + dtype) without loading the model.
Minimal flatbuffer reader over mmap. usage: tfl_sigs.py <model.tflite|bundle> [--only <sig>] [--offset <byte offset of an embedded tflite>]"""
import mmap, struct, sys

TYPES = {0: "f32", 1: "f16", 2: "i32", 3: "u8", 4: "i64", 6: "bool", 7: "i16", 9: "i8", 17: "i4"}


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

    def table(s, f):
        r = s.ref(f)
        return T(s.b, r) if r is not None else None

    def string(s, f):
        r = s.ref(f)
        if r is None:
            return None
        n = struct.unpack_from("<I", s.b, r)[0]
        return bytes(s.b[r + 4:r + 4 + n]).decode()

    def vec(s, f):  # -> (start, len)
        r = s.ref(f)
        return (r + 4, struct.unpack_from("<I", s.b, r)[0]) if r is not None else (0, 0)

    def tables(s, f):
        st, n = s.vec(f)
        return [T(s.b, st + 4 * i + struct.unpack_from("<I", s.b, st + 4 * i)[0]) for i in range(n)]

    def ints(s, f):
        st, n = s.vec(f)
        return list(struct.unpack_from(f"<{n}i", s.b, st)) if n else []


def main():
    path, only = sys.argv[1], (sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None)
    base = int(sys.argv[sys.argv.index("--offset") + 1]) if "--offset" in sys.argv else 0
    with open(path, "rb") as fh:
        b = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        model = T(b, base + struct.unpack_from("<I", b, base)[0])
        subgraphs = model.tables(2)
        for sd in model.tables(7):
            key, sgi = sd.string(2), sd.scalar(4, "<I")
            if only and key != only:
                continue
            tensors = subgraphs[sgi].tables(0)
            print(f"signature '{key}' (subgraph {sgi})")
            for label, f in (("in ", 0), ("out", 1)):
                for tm in sd.tables(f):
                    t = tensors[tm.scalar(1, "<I")]
                    print(f"  {label} {tm.string(0):32s} {TYPES.get(t.scalar(1, '<b'), t.scalar(1, '<b')):>4} {t.ints(0)}")


main()
