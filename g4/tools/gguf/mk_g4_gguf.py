# mk_g4_gguf.py <base.gguf> <donor.gguf> <out.gguf> <regex> : copy of base with every tensor whose name matches regex taken
# from donor (same shape). G4 build: base = npu-recipe-thinkswitch3 (rotated per-channel Q4_0 experts, BF16 dense + no-think
# edits), donor = stock Q4_0 GGUF, regex '^token_embd\.weight$' (Q6_K tied embedding/output head instead of BF16).
import os, sys, re
if os.environ.get("GGUF_PY"): sys.path.insert(0, os.environ["GGUF_PY"])   # else: pip install gguf
import gguf
A = gguf.GGUFReader(sys.argv[1]); B = gguf.GGUFReader(sys.argv[2]); tb = {t.name: t for t in B.tensors}; rx = re.compile(sys.argv[4])
W = gguf.GGUFWriter(sys.argv[3], arch=A.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=A.endianess)
for f in A.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]; W.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
src = []
for t in A.tensors:
    if rx.search(t.name): u = tb[t.name]; assert list(u.shape) == list(t.shape), t.name; src.append(u); print("donor:", t.name, t.tensor_type.name, "->", u.tensor_type.name)
    else: src.append(t)
for t in src: W.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
W.write_header_to_file(); W.write_kv_data_to_file(); W.write_ti_data_to_file()
for t in src: W.write_tensor_data(t.data, tensor_endianess=A.endianess)
W.close(); print("->", sys.argv[3])
