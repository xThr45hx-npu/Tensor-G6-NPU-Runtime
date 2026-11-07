"""Cross-generation DGC0 header survey (G3/G4/G5/G6): for every DGC0 inside each input file, print
version, package_sig, fw_build, chip name, op count, and the non-signature IO port names (dive_*, interpreter, params...).
Reuses the parser from dgc0_walk.py (header-only, no part dumping).
usage: python dgc0_survey.py LABEL=path [LABEL=path ...]"""
import mmap, os, re, sys, tempfile
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dgc0_walk.py"), encoding="utf-8").read()
src = src.split("\ntag = os.path.splitext")[0]           # drop the module-level run
os.environ.setdefault("SRC", "unused")
G = {}; exec(compile(src, "dgc0_walk.py", "exec"), G)
walk = G["walk"]
SIGPORT = re.compile(r"^(decode|prefill|verify|mtp_drafter)_|^(subgraph|unspecified_subgraph|fn)_|^main(\.\d+)?$")
WINDOW = 32 << 20   # header + DWS0 live in the first few KB; 32 MB is plenty

def survey(label, path):
    f = open(path, "rb"); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    pos, found = 0, []
    while True:
        i = m.find(b"DGC0", pos)
        if i < 0: break
        pos = i + 4
        start = i - 4
        if start < 0: continue
        blob = m[start:start + WINDOW]
        try:
            info = walk(blob, f"{label}@{start}", tempfile.mkdtemp(prefix="dgcs_"))
        except Exception:
            continue                                            # random 'DGC0' bytes inside weights
        extra = sorted({p["name"] for p in info["io_ports"] if p["name"] and not SIGPORT.search(p["name"])})
        found.append((start, info, extra))
    print(f"\n===== {label}: {os.path.basename(path)}  ({len(found)} DGC0)")
    seen = set()
    for start, info, extra in found:
        key = (info["version"], info["fw_build"], info.get("chip_name"), tuple(extra))
        dup = key in seen; seen.add(key)
        print(f"  @{start:<12d} ver={info['version']} fw={info['fw_build']} sig={info['package_sig']} chip={info.get('chip_name')}"
              f" graph={info.get('graph_name')} ops={info['counts']['ops']} ports={info['counts']['io_ports']}"
              + ("  (same header as above)" if dup else ""))
        if not dup:
            print("     non-signature ports:", ", ".join(extra) if extra else "-")
            print("     op types:", ", ".join(f"{o['opcode']}:{o['type']}:{o.get('exec_size',0)}B" for o in info["ops"][:6]))

for a in sys.argv[1:]:
    label, path = a.split("=", 1); survey(label, path)
