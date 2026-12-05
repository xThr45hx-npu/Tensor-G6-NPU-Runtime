# mk_hybrid_gguf.py <stock_q4_0.gguf> <recipe_bf16_dense.gguf> <out.gguf>   (recipe = npu-recipe or npu-recipe-thinkswitch3)
# Stock LFM2.5-8B-A1B Q4_0 GGUF with every dense projection (attn q/k/v/o, shortconv in/out, dense ffn gate/up/down)
# replaced by the BF16 tensor from the npu-recipe GGUF (whose dense weights are plain, unrotated: cos 0.996 vs Q4_0).
# Also copies shortconv.conv.weight (F32) from the recipe: the thinkswitch3 weight-space edits touch blk.{9,23}.conv.
# Experts (Q4_0, unrotated) and token_embd (Q6_K) stay stock, so the CPU path stays correct.
import os, sys, re
if os.environ.get("GGUF_PY"): sys.path.insert(0, os.environ["GGUF_PY"])   # else: pip install gguf
import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails
A = gguf.GGUFReader(sys.argv[1]); B = gguf.GGUFReader(sys.argv[2]); tb = {t.name: t for t in B.tensors}
DENSE = re.compile(r"blk\.\d+\.(attn_[qkv]|attn_output|shortconv\.in_proj|shortconv\.out_proj|ffn_gate|ffn_up|ffn_down)\.weight$")
CONV = re.compile(r"blk\.\d+\.shortconv\.conv\.weight$")
arch = A.fields[gguf.Keys.General.ARCHITECTURE].contents()
W = gguf.GGUFWriter(sys.argv[3], arch=arch, endianess=A.endianess)
for f in A.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    W.add_key_value(f.name, f.contents(), vt, sub_type=st)
src = []; n_sw = 0
for t in A.tensors:
    if DENSE.match(t.name) or CONV.match(t.name):
        u = tb[t.name]; assert list(u.shape) == list(t.shape) and (u.tensor_type == gguf.GGMLQuantizationType.BF16 or CONV.match(t.name)), t.name
        src.append(u); n_sw += 1
    else: src.append(t)
for t in src: W.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
W.write_header_to_file(); W.write_kv_data_to_file(); W.write_ti_data_to_file()
for t in src: W.write_tensor_data(t.data, tensor_endianess=A.endianess)
W.close(); print("took", n_sw, "dense (BF16) + conv tensors from the recipe ->", sys.argv[3])
