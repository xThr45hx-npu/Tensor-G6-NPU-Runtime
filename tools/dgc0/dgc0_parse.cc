// dgc0_parse.cc — minimal DGC0 FlatBuffer parser.
//
// Implements DgcParse() by walking the DGC0 FlatBuffer manually (no
// flatc-generated code). The schema was REd from oneop_add_dgc.bin and is
// documented in TIER2_SCHEMA_DECODED.md.
//
// Layout summary:
//   DGC0 root (8 fields): nested DWS0, nested DGD0, version, sig, fw_build, ...
//   DWS0 root (16 fields): chip, graphs[], proto manifest, ...
//     Graph (5 fields): io_ports[], input_idx[], output_idx[], ops[], name
//       Op (6 fields): opcode, payload, edges_out[], edges_in[], type_name
//         Payload (5 fields): exec_blob[ubyte], param_refs[], ...
//   DGD0 (2 fields): {f0=12, f1=4} — small index, ignored

#include "dgc0_parse.h"

#include <cstdio>
#include <cstring>

namespace darwinn {
namespace dgc0 {

namespace {

// ------- low-level FlatBuffer accessors (no validation, caller must trust) -------

inline uint16_t Rd16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

inline uint32_t Rd32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

inline int32_t RdI32(const uint8_t* p) {
  int32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

// Read a length-prefixed FlatBuffer string at uoffset target.
std::string ReadString(const uint8_t* base, size_t base_size, size_t off) {
  if (off + 4 > base_size) return "";
  uint32_t len = Rd32(base + off);
  if (off + 4 + len > base_size) return "";
  return std::string(reinterpret_cast<const char*>(base + off + 4), len);
}

// Resolve a uoffset stored at field_off → target offset.
size_t ResolveUoffset(const uint8_t* base, size_t field_off) {
  return field_off + Rd32(base + field_off);
}

// Get pointer to the vtable for a table at table_off.
struct VTable {
  const uint8_t* p;        // pointer to vtable
  uint16_t size_bytes;     // total vtable size
  uint16_t table_size;     // size of the table
  size_t   off_in_buf;     // absolute offset of vtable
};

bool LoadVTable(const uint8_t* base, size_t base_size, size_t table_off, VTable* vt) {
  if (table_off + 4 > base_size) return false;
  int32_t back = RdI32(base + table_off);
  // FB soffset is signed: positive = vtable before table, negative = after.
  // When multiple tables share a vtable, some end up with negative back.
  int64_t vt_signed = static_cast<int64_t>(table_off) - static_cast<int64_t>(back);
  if (vt_signed < 0 || static_cast<size_t>(vt_signed) + 4 > base_size) return false;
  size_t vt_off = static_cast<size_t>(vt_signed);
  vt->p = base + vt_off;
  vt->size_bytes = Rd16(vt->p);
  vt->table_size = Rd16(vt->p + 2);
  vt->off_in_buf = vt_off;
  if (vt->size_bytes < 4 || vt->size_bytes > 256) return false;
  if (vt->table_size < 4 || vt->table_size > 4096) return false;
  return true;
}

// Get the byte offset (relative to table) of field `idx`. 0 = absent.
uint16_t VtSlot(const VTable& vt, int idx) {
  size_t slot_pos = 4 + idx * 2;
  if (slot_pos + 2 > vt.size_bytes) return 0;
  return Rd16(vt.p + slot_pos);
}

// Get a u32 field at vtable index idx; returns def if absent.
uint32_t TblGetU32(const uint8_t* base, size_t table_off, const VTable& vt,
                   int idx, uint32_t def = 0) {
  uint16_t s = VtSlot(vt, idx);
  if (s == 0) return def;
  return Rd32(base + table_off + s);
}

// Get a string field at vtable idx.
std::string TblGetString(const uint8_t* base, size_t base_size, size_t table_off,
                         const VTable& vt, int idx) {
  uint16_t s = VtSlot(vt, idx);
  if (s == 0) return "";
  size_t fld = table_off + s;
  size_t target = ResolveUoffset(base, fld);
  return ReadString(base, base_size, target);
}

// Get a [ubyte] vector at vtable idx; returns ptr+size, or nullptr+0.
struct ByteVec {
  const uint8_t* data;
  size_t size;
};

ByteVec TblGetByteVec(const uint8_t* base, size_t base_size, size_t table_off,
                      const VTable& vt, int idx) {
  uint16_t s = VtSlot(vt, idx);
  if (s == 0) return {nullptr, 0};
  size_t fld = table_off + s;
  size_t target = ResolveUoffset(base, fld);
  if (target + 4 > base_size) return {nullptr, 0};
  uint32_t len = Rd32(base + target);
  if (target + 4 + len > base_size) return {nullptr, 0};
  return {base + target + 4, len};
}

// Get a vector of table-uoffsets at vtable idx; returns vector of absolute table_offs.
std::vector<size_t> TblGetTableVec(const uint8_t* base, size_t base_size,
                                   size_t table_off, const VTable& vt, int idx) {
  std::vector<size_t> out;
  uint16_t s = VtSlot(vt, idx);
  if (s == 0) return out;
  size_t fld = table_off + s;
  size_t target = ResolveUoffset(base, fld);
  if (target + 4 > base_size) return out;
  uint32_t len = Rd32(base + target);
  size_t data = target + 4;
  if (data + len * 4 > base_size) return out;
  out.reserve(len);
  for (uint32_t i = 0; i < len; ++i) {
    size_t entry = data + i * 4;
    out.push_back(ResolveUoffset(base, entry));
  }
  return out;
}

// Resolve a sub-table referenced via a uoffset field.
bool TblGetSubTable(const uint8_t* base, size_t base_size, size_t table_off,
                    const VTable& vt, int idx, size_t* out_off) {
  uint16_t s = VtSlot(vt, idx);
  if (s == 0) return false;
  size_t fld = table_off + s;
  *out_off = ResolveUoffset(base, fld);
  return *out_off < base_size;
}

// ------- protobuf varint decoder for DWS0.f15 manifest -------

bool VarintDecode(const uint8_t* buf, size_t buf_size, size_t* off, uint64_t* val) {
  uint64_t result = 0;
  int shift = 0;
  while (*off < buf_size) {
    uint8_t b = buf[*off];
    (*off)++;
    result |= static_cast<uint64_t>(b & 0x7f) << shift;
    if (!(b & 0x80)) {
      *val = result;
      return true;
    }
    shift += 7;
    if (shift >= 64) return false;
  }
  return false;
}

void ParseManifest(const uint8_t* buf, size_t size, OpManifest* m) {
  std::memset(m, 0, sizeof(*m));
  m->raw_proto = buf;
  m->raw_proto_size = size;

  size_t off = 0;
  while (off < size) {
    uint64_t tag;
    if (!VarintDecode(buf, size, &off, &tag)) break;
    int wire = tag & 0x7;
    int fno = tag >> 3;

    if (wire == 0) {  // varint
      uint64_t v;
      if (!VarintDecode(buf, size, &off, &v)) break;
      switch (fno) {
        case 57: m->cycle_budget = static_cast<uint32_t>(v); break;
        case 67: m->num_layers = static_cast<uint32_t>(v); break;
        case 79: m->bits_per_element = static_cast<uint32_t>(v); break;
        case 298: m->bytes_per_tensor = static_cast<uint32_t>(v); break;
      }
    } else if (wire == 1) {  // i64
      if (off + 8 > size) break;
      off += 8;
    } else if (wire == 2) {  // length-delim
      uint64_t len;
      if (!VarintDecode(buf, size, &off, &len)) break;
      if (off + len > size) break;
      // Recurse for f76 (chip-config) and f305 (quant)
      if (fno == 305) {
        size_t inner_off = 0;
        while (inner_off < len) {
          uint64_t inner_tag;
          if (!VarintDecode(buf + off, len, &inner_off, &inner_tag)) break;
          int iw = inner_tag & 0x7;
          int ifn = inner_tag >> 3;
          if (iw == 0) {
            uint64_t iv;
            if (!VarintDecode(buf + off, len, &inner_off, &iv)) break;
            if (ifn == 1) m->quant_zero_point = static_cast<uint32_t>(iv);
          } else if (iw == 5) {
            if (inner_off + 4 > len) break;
            uint32_t fv = Rd32(buf + off + inner_off);
            inner_off += 4;
            if (ifn == 2) std::memcpy(&m->quant_scale, &fv, 4);
          } else {
            break;
          }
        }
      }
      off += len;
    } else if (wire == 5) {  // i32
      if (off + 4 > size) break;
      off += 4;
    } else {
      break;
    }
  }
}

bool ParseLayer(const uint8_t* base, size_t base_size, size_t table_off, LayerInfo* out) {
  VTable vt;
  if (!LoadVTable(base, base_size, table_off, &vt)) return false;
  out->npu_offset = TblGetU32(base, table_off, vt, 0);
  out->byte_size  = TblGetU32(base, table_off, vt, 1);
  out->name       = TblGetString(base, base_size, table_off, vt, 2);
  return true;
}

}  // namespace

bool DgcParse(const uint8_t* buf, size_t len, DgcInfo* out) {
  if (len < 12) return false;
  if (std::memcmp(buf + 4, "DGC0", 4) != 0) {
    std::fprintf(stderr, "DgcParse: bad magic\n");
    return false;
  }

  size_t root_off = Rd32(buf);
  VTable root_vt;
  if (!LoadVTable(buf, len, root_off, &root_vt)) return false;

  // DGC0 root field map (see TIER2_SCHEMA_DECODED.md):
  //   f0 -> [ubyte] DWS0
  //   f1 -> [ubyte] DGD0
  //   f3 -> u32 version
  //   f4 -> u32 package_sig
  //   f5 -> u32 fw_build
  //   f7 -> [u8] chip_type_tag

  ByteVec dws0_v = TblGetByteVec(buf, len, root_off, root_vt, 0);
  ByteVec dgd0_v = TblGetByteVec(buf, len, root_off, root_vt, 1);
  out->dws0_data = dws0_v.data;
  out->dws0_size = dws0_v.size;
  out->dgd0_data = dgd0_v.data;
  out->dgd0_size = dgd0_v.size;

  out->version     = TblGetU32(buf, root_off, root_vt, 3);
  out->package_sig = TblGetU32(buf, root_off, root_vt, 4);
  out->fw_build    = TblGetU32(buf, root_off, root_vt, 5);
  ByteVec chip_tag = TblGetByteVec(buf, len, root_off, root_vt, 7);
  out->chip_type_tag = (chip_tag.size > 0) ? chip_tag.data[0] : 0;

  if (!dws0_v.data || dws0_v.size < 12) return false;
  if (std::memcmp(dws0_v.data + 4, "DWS0", 4) != 0) {
    std::fprintf(stderr, "DgcParse: nested DWS0 magic mismatch\n");
    return false;
  }

  // Walk DWS0 root table.
  const uint8_t* dws0 = dws0_v.data;
  size_t dws0_size = dws0_v.size;
  size_t dws0_root = Rd32(dws0);
  VTable dws0_vt;
  if (!LoadVTable(dws0, dws0_size, dws0_root, &dws0_vt)) return false;

  // f2 -> chip name table, f3 -> graphs[], f15 -> manifest proto
  size_t chip_off;
  if (TblGetSubTable(dws0, dws0_size, dws0_root, dws0_vt, 2, &chip_off)) {
    VTable chip_vt;
    if (LoadVTable(dws0, dws0_size, chip_off, &chip_vt)) {
      out->chip_name = TblGetString(dws0, dws0_size, chip_off, chip_vt, 0);
    }
  }

  ByteVec manifest = TblGetByteVec(dws0, dws0_size, dws0_root, dws0_vt, 15);
  ParseManifest(manifest.data, manifest.size, &out->manifest);

  // f3: vector of graph tables (only [0] expected for our tooling).
  std::vector<size_t> graphs = TblGetTableVec(dws0, dws0_size, dws0_root, dws0_vt, 3);
  if (graphs.empty()) {
    std::fprintf(stderr, "DgcParse: no graphs\n");
    return false;
  }
  size_t graph_off = graphs[0];
  VTable graph_vt;
  if (!LoadVTable(dws0, dws0_size, graph_off, &graph_vt)) return false;

  // graph.f4 -> graph_name "main"
  out->graph_name = TblGetString(dws0, dws0_size, graph_off, graph_vt, 4);

  // graph.f0 -> IO ports vector (3 entries — we'll classify by edge refs later)
  std::vector<size_t> io_ports = TblGetTableVec(dws0, dws0_size, graph_off, graph_vt, 0);

  // graph.f3 -> ops vector
  std::vector<size_t> op_offs = TblGetTableVec(dws0, dws0_size, graph_off, graph_vt, 3);

  for (size_t op_off : op_offs) {
    VTable op_vt;
    if (!LoadVTable(dws0, dws0_size, op_off, &op_vt)) continue;
    OpInfo op;
    op.opcode = TblGetU32(dws0, op_off, op_vt, 0);
    op.type_name = TblGetString(dws0, dws0_size, op_off, op_vt, 5);
    op.executable_data = nullptr;
    op.executable_size = 0;
    // op.f1 -> payload sub-table; payload.f0 -> [ubyte] inner Executable
    size_t payload_off;
    if (TblGetSubTable(dws0, dws0_size, op_off, op_vt, 1, &payload_off)) {
      VTable pld_vt;
      if (LoadVTable(dws0, dws0_size, payload_off, &pld_vt)) {
        ByteVec exec = TblGetByteVec(dws0, dws0_size, payload_off, pld_vt, 0);
        op.executable_data = exec.data;
        op.executable_size = exec.size;
      }
    }
    out->ops.push_back(std::move(op));
  }

  // Classify IO ports as input/output by reading the inner Executable's
  // input_layers/output_layers vectors (Executable.f3 = inputs, .f4 = outputs).
  // For a single tpu_offload op, this is the authoritative answer.
  for (auto& op : out->ops) {
    if (op.opcode != 0x6802 || op.executable_size < 12) continue;
    const uint8_t* eb = op.executable_data;
    size_t es = op.executable_size;
    size_t exec_root = Rd32(eb);  // small wrapper root
    VTable wrap_vt;
    if (!LoadVTable(eb, es, exec_root, &wrap_vt)) continue;

    // The wrapper has only 1 field ("L" tag). The big Executable lives at
    // offset 0x94 in the blob (see schema doc) with a vtable at +0x4e.
    // We locate it by scanning: find the table whose vtable has the most
    // fields (33). Implement a robust scan once we have multiple test DGCs.
    // For now: hardcode the offset for the rio_a0 schema.
    constexpr size_t kRioBigExecOffset = 0x94;
    if (kRioBigExecOffset + 4 > es) continue;
    VTable exec_vt;
    if (!LoadVTable(eb, es, kRioBigExecOffset, &exec_vt)) continue;

    // Executable.f3 -> input_layers, Executable.f4 -> output_layers
    auto in_offs  = TblGetTableVec(eb, es, kRioBigExecOffset, exec_vt, 3);
    auto out_offs = TblGetTableVec(eb, es, kRioBigExecOffset, exec_vt, 4);

    for (size_t lo : in_offs) {
      LayerInfo l;
      if (ParseLayer(eb, es, lo, &l)) out->input_layers.push_back(std::move(l));
    }
    for (size_t lo : out_offs) {
      LayerInfo l;
      if (ParseLayer(eb, es, lo, &l)) out->output_layers.push_back(std::move(l));
    }
    break;  // first tpu_offload op carries the full layer info
  }

  return true;
}

void DgcDump(const DgcInfo& info) {
  std::fprintf(stderr, "DGC0 summary:\n");
  std::fprintf(stderr, "  version=%u  sig=0x%08x  fw_build=%u  chip_tag=0x%02x  chip_name=%s\n",
               info.version, info.package_sig, info.fw_build, info.chip_type_tag,
               info.chip_name.c_str());
  std::fprintf(stderr, "  graph_name=%s  ops=%zu\n",
               info.graph_name.c_str(), info.ops.size());
  for (const auto& op : info.ops) {
    std::fprintf(stderr, "    op opcode=0x%04x type=%s exec_size=%zu\n",
                 op.opcode, op.type_name.c_str(), op.executable_size);
  }
  std::fprintf(stderr, "  inputs=%zu  outputs=%zu\n",
               info.input_layers.size(), info.output_layers.size());
  for (const auto& l : info.input_layers) {
    std::fprintf(stderr, "    IN  %-24s npu_off=0x%08x size=%u\n",
                 l.name.c_str(), l.npu_offset, l.byte_size);
  }
  for (const auto& l : info.output_layers) {
    std::fprintf(stderr, "    OUT %-24s npu_off=0x%08x size=%u\n",
                 l.name.c_str(), l.npu_offset, l.byte_size);
  }
  std::fprintf(stderr, "  manifest: cycles=%u layers=%u bits=%u bytes/tensor=%u quant_scale=%g zp=%u\n",
               info.manifest.cycle_budget, info.manifest.num_layers,
               info.manifest.bits_per_element, info.manifest.bytes_per_tensor,
               info.manifest.quant_scale, info.manifest.quant_zero_point);
}

}  // namespace dgc0
}  // namespace darwinn
