# Byte-exact check: libnpu_g4 descriptor builders vs descriptors captured from libedgetpu_util.so (vii_capture.c).
# usage: check_desc.py <g4desc binary> <models dir> <caps dir>
import re, subprocess, sys, os
G4DESC, MODELS, CAPS = sys.argv[1:4]
def run(*a): return subprocess.run([G4DESC, *map(str, a)], capture_output=True, text=True, check=True).stdout.strip()
def parse_model(path):
    out = run("parse", path); info = {"in": [], "out": [], "seg": []}
    m = re.search(r"exec=(0x[0-9a-f]+)\+(0x[0-9a-f]+) cluster=(\d+)", out); info["exec_off"], info["exec_size"] = int(m[1], 16), int(m[2], 16)
    for l in out.splitlines():
        if (s := re.match(r"\s+(in|out)\[\d+\]\s+\S+\s+(\d+) B", l)): info[s[1]].append(int(s[2]))
        if (s := re.match(r"\s+seg\[\d+\] val (\d+) \S+\s+(@|scratch )(0x[0-9a-f]+) \+(0x[0-9a-f]+)", l)): info["seg"].append((int(s[1]), None if s[2] != "@" else int(s[3], 16), int(s[4], 16)))
    return info
fails = total = 0
for cap in sorted(os.listdir(CAPS)):
    if not cap.startswith("cap_"): continue
    name = cap[4:-4]; T = open(os.path.join(CAPS, cap), "rb").read().decode("latin1")
    if not os.path.exists(os.path.join(MODELS, name + ".dgc0")): print(f"{name:40s} (model file not here, skipped)"); continue
    info = parse_model(os.path.join(MODELS, name + ".dgc0"))
    ev = []   # ordered: ("map", va, size) / ("vii", seq, desc bytes) / ("resp", seq, retval)
    for m in re.finditer(r"\[cap\] region#\d+ va=(0x[0-9a-f]+) size=(0x[0-9a-f]+)|\[cap\] VII_COMMAND seq=(\d+) .*?\n.*\n  VII_DESCRIPTOR \((\d+) B\):\n((?:\s+[0-9a-f]{4}: (?:[0-9a-f]{2} )+\n)+)|nr=0x24 rc=0 AFTER\n  out \(24 B\):\n    0000: ((?:[0-9a-f]{2} ){16})\n    0010: ((?:[0-9a-f]{2} ){8})", T):
        if m[1]: ev.append(("map", int(m[1], 16), int(m[2], 16)))
        elif m[3]: ev.append(("vii", int(m[3]), bytes.fromhex("".join(re.sub(r"^\s+[0-9a-f]{4}: ", "", l) for l in m[5].splitlines()).replace(" ", ""))))
        else:
            r = bytes.fromhex(m[6].replace(" ", "") + m[7].replace(" ", "")); ev.append(("resp", int.from_bytes(r[0:8], "little"), int.from_bytes(r[16:24], "little")))
    maps = [e for e in ev if e[0] == "map"]; viis = {e[1]: e[2] for e in ev if e[0] == "vii"}; resps = {e[1]: e[2] for e in ev if e[0] == "resp"}
    dgc_va = maps[4][1]   # order: scratch0, scratch1, desc, wake desc, dgc0, ...
    i3 = ev.index(("vii", 3, viis[3])); i4 = ev.index(("vii", 4, viis[4]))
    io_maps = [e for e in ev[i3:i4] if e[0] == "map" and e[2] != 0x1000 or (e[0] == "map" and ev.index(e) > i3)]
    io_maps = [e for e in ev[i3 + 1:i4] if e[0] == "map"]
    nin, nout = len(info["in"]), len(info["out"])
    pad = lambda s: (s + 63) & ~63
    ins = ",".join(f"{io_maps[k][1]:#x}:{pad(info['in'][k]):#x}" for k in range(nin))
    outs = ",".join(f"{io_maps[nin + k][1]:#x}:{pad(info['out'][k]):#x}" for k in range(nout))
    want = {
        0: run("scratch", maps[0][1], maps[0][2]), 1: run("scratch", maps[1][1], maps[1][2]), 2: run("wake"),
        3: run("load", dgc_va + info["exec_off"], info["exec_size"], *[f"{i}:{(dgc_va + o) if o is not None else next(e[1] for e in maps[5:] if e[2] == (s + 4095) & ~4095):#x}:{s:#x}" for i, o, s in info["seg"]]),
        4: run("exec", resps[3], ins, outs)}
    for seq in range(5):
        got = bytes.fromhex(want[seq]); cap_b = viis[seq]; total += 1
        ok = cap_b[:len(got)] == got and not any(cap_b[len(got):])
        if not ok:
            fails += 1; d = next((i for i in range(min(len(got), len(cap_b))) if got[i] != cap_b[i]), None)
            print(f"MISMATCH {name} seq{seq}: built {len(got)} B, first diff at {d}\n  built {got.hex()}\n  vendr {cap_b[:len(got)+16].hex()}")
    print(f"{name:40s} seq0-4 {'OK' if not fails else ''}  (exec desc {len(bytes.fromhex(want[4]))} B, {nin} in / {nout} out, {len(info['seg'])} seg)")
print(f"\n{total - fails}/{total} descriptors byte-identical to the vendor capture")
sys.exit(1 if fails else 0)
