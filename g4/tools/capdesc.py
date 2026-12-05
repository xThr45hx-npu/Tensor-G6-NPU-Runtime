# print MAP_DMABUF + VII command/descriptor summary from a vii_capture log (analysis only)
import re, sys
T = open(sys.argv[1], "rb").read().decode("latin1")
for m in re.finditer(r"\[cap\] region#(\d+) va=(0x[0-9a-f]+) size=(0x[0-9a-f]+)|\[cap\] VII_COMMAND (.*)\n.*\n  VII_DESCRIPTOR \((\d+) B\):\n((?:\s+[0-9a-f]{4}: (?:[0-9a-f]{2} )+\n)+)", T):
    if m.group(1): print(f"  MAP region#{m.group(1)} va={m.group(2)} size={m.group(3)}"); continue
    b = bytes.fromhex("".join(re.sub(r"^\s+[0-9a-f]{4}: ", "", l) for l in m.group(6).splitlines()).replace(" ", ""))
    last = max([i for i, c in enumerate(b) if c] + [0])
    print(f"  VII {m.group(4)}")
    for o in range(0, last + 1, 16): print(f"      {o:04x}: {b[o:o+16].hex(' ')}")
for m in re.finditer(r"nr=0x11 size=40 BEFORE\n  in \(40 B\):\n    0000: (.*)\n    0010: (.*)\n    0020: (.*)\n", T):
    pass
