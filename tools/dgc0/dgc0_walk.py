"""Full DGC0/DWS0 walker (Python port of dgc0_parse.cc + real-block support).

Parses a per-block compiled artifact's DGC0, walks DWS0 -> graph -> ops, and
extracts the opaque per-op inner-Executable blobs + DGD0 + manifest into
<OUT>/<block>/ so the merger can recombine them. Dumps the graph wiring (IO
ports, edges) we must rebuild when fusing N blocks into one chained graph.

Run in litertlm-aot:beta. Env: SRC (compiled tflite), OUT (parts dir).
"""
import os, struct, glob, re, json
from ai_edge_litert import schema_py_generated as sg
from flatbuffers import flexbuffers

SRC = os.environ["SRC"]
OUT = os.environ.get("OUT", "/ws/e4b-npu-crack/merge_parts")


def u16(b, o): return struct.unpack_from("<H", b, o)[0]
def u32(b, o): return struct.unpack_from("<I", b, o)[0]
def i32(b, o): return struct.unpack_from("<i", b, o)[0]


def load_vtable(b, table_off):
    back = i32(b, table_off)
    vt = table_off - back
    if vt < 0 or vt + 4 > len(b):
        return None
    vt_size = u16(b, vt)
    tbl_size = u16(b, vt + 2)
    return (vt, vt_size, tbl_size)


def vtslot(b, vt, idx):
    vt_off, vt_size, _ = vt
    pos = 4 + idx * 2
    if pos + 2 > vt_size:
        return 0
    return u16(b, vt_off + pos)


def tbl_u32(b, table_off, vt, idx, default=0):
    s = vtslot(b, vt, idx)
    return u32(b, table_off + s) if s else default


def resolve_uoffset(b, field_off):
    return field_off + u32(b, field_off)


def tbl_string(b, table_off, vt, idx):
    s = vtslot(b, vt, idx)
    if not s:
        return ""
    tgt = resolve_uoffset(b, table_off + s)
    ln = u32(b, tgt)
    return b[tgt + 4: tgt + 4 + ln].decode("latin1")


def tbl_bytevec(b, table_off, vt, idx):
    """Return (data_offset, length) of a [ubyte] field, or (None, 0)."""
    s = vtslot(b, vt, idx)
    if not s:
        return (None, 0)
    tgt = resolve_uoffset(b, table_off + s)
    ln = u32(b, tgt)
    return (tgt + 4, ln)


def tbl_tablevec(b, table_off, vt, idx):
    """Return list of absolute table offsets for a vector-of-tables field."""
    s = vtslot(b, vt, idx)
    if not s:
        return []
    tgt = resolve_uoffset(b, table_off + s)
    ln = u32(b, tgt)
    data = tgt + 4
    return [resolve_uoffset(b, data + i * 4) for i in range(ln)]


def tbl_subtable(b, table_off, vt, idx):
    s = vtslot(b, vt, idx)
    if not s:
        return None
    return resolve_uoffset(b, table_off + s)


def extract_dgc0(path):
    buf = open(path, "rb").read()
    if buf[4:8] == b"TFL3":
        di = buf.find(b"DGC0")
        return buf[di - 4:]
    return buf


def walk(blob, tag, outdir):
    os.makedirs(outdir, exist_ok=True)
    assert blob[4:8] == b"DGC0", f"{tag}: no DGC0 magic at +4 (got {blob[4:8]!r})"
    root = u32(blob, 0)
    rvt = load_vtable(blob, root)
    info = {"tag": tag, "blob_size": len(blob)}
    # DGC0 root: f0=DWS0[ubyte] f1=DGD0[ubyte] f3=ver f4=sig f5=fw f7=chip_tag
    dws0_off, dws0_len = tbl_bytevec(blob, root, rvt, 0)
    dgd0_off, dgd0_len = tbl_bytevec(blob, root, rvt, 1)
    info["version"] = tbl_u32(blob, root, rvt, 3)
    info["package_sig"] = hex(tbl_u32(blob, root, rvt, 4))
    info["fw_build"] = tbl_u32(blob, root, rvt, 5)
    info["dws0"] = [dws0_off, dws0_len]
    info["dgd0"] = [dgd0_off, dgd0_len]
    open(os.path.join(outdir, "dgd0.bin"), "wb").write(blob[dgd0_off:dgd0_off + dgd0_len])
    dws0 = blob[dws0_off:dws0_off + dws0_len]
    open(os.path.join(outdir, "dws0.bin"), "wb").write(dws0)
    assert dws0[4:8] == b"DWS0", f"{tag}: nested not DWS0 ({dws0[4:8]!r})"
    # Walk DWS0
    droot = u32(dws0, 0)
    dvt = load_vtable(dws0, droot)
    chip_off = tbl_subtable(dws0, droot, dvt, 2)
    if chip_off is not None:
        cvt = load_vtable(dws0, chip_off)
        info["chip_name"] = tbl_string(dws0, chip_off, cvt, 0)
    man_off, man_len = tbl_bytevec(dws0, droot, dvt, 15)
    info["manifest"] = [man_off, man_len]
    if man_off:
        open(os.path.join(outdir, "manifest.bin"), "wb").write(dws0[man_off:man_off + man_len])
    graphs = tbl_tablevec(dws0, droot, dvt, 3)
    info["num_graphs"] = len(graphs)
    g = graphs[0]
    gvt = load_vtable(dws0, g)
    info["graph_name"] = tbl_string(dws0, g, gvt, 4)
    io_ports = tbl_tablevec(dws0, g, gvt, 0)
    input_idx = tbl_tablevec(dws0, g, gvt, 1)
    output_idx = tbl_tablevec(dws0, g, gvt, 2)
    ops = tbl_tablevec(dws0, g, gvt, 3)
    info["counts"] = {"io_ports": len(io_ports), "input_idx": len(input_idx),
                      "output_idx": len(output_idx), "ops": len(ops)}
    # IO ports: f2 = name string (per TIER2)
    ports = []
    for p in io_ports:
        pvt = load_vtable(dws0, p)
        ports.append({"off": p, "name": tbl_string(dws0, p, pvt, 2)})
    info["io_ports"] = ports
    # Ops: f0=opcode f1=payload f3=out_edges f4=in_edges f5=type_name
    op_dump = []
    for k, op in enumerate(ops):
        ovt = load_vtable(dws0, op)
        opcode = tbl_u32(dws0, op, ovt, 0)
        tname = tbl_string(dws0, op, ovt, 5)
        out_e = tbl_tablevec(dws0, op, ovt, 3)
        in_e = tbl_tablevec(dws0, op, ovt, 4)
        rec = {"i": k, "opcode": hex(opcode), "type": tname,
               "n_out_edges": len(out_e), "n_in_edges": len(in_e)}
        # payload f1 -> sub-table; payload.f0 -> inner Executable [ubyte]
        pay = tbl_subtable(dws0, op, ovt, 1)
        if pay is not None:
            pvt = load_vtable(dws0, pay)
            ex_off, ex_len = tbl_bytevec(dws0, pay, pvt, 0)
            rec["exec_size"] = ex_len
            if ex_len:
                open(os.path.join(outdir, f"op{k}_exec.bin"), "wb").write(dws0[ex_off:ex_off + ex_len])
        op_dump.append(rec)
    info["ops"] = op_dump
    json.dump(info, open(os.path.join(outdir, "info.json"), "w"), indent=2)
    return info


tag = os.path.splitext(os.path.basename(SRC))[0]
outdir = os.path.join(OUT, tag)
blob = extract_dgc0(SRC)
info = walk(blob, tag, outdir)
print(json.dumps(info, indent=2))
print("parts ->", outdir)
