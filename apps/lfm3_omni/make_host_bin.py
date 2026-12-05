# TEST/BUILD tool: write host.bin for lfm3_npu.c from the LFM3-Omni mmproj GGUF: the host-side tables of the speech generator
#   magic "L3NH" u32 version=1 | f32 mask_embd[1024] | f32 fsq_levels[2016][4] | Q8_0 embd rows [12*2017][1024] | Q8_0 out_embd rows [24204][2048]
import sys, struct, numpy as np
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else '/data/data/com.termux/files/home/agents/claude/workspace/llama-mainline/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as Q
r = GGUFReader(sys.argv[1]); T = {t.name: t for t in r.tensors}
def f32(n): t = T[n]; assert t.tensor_type == Q.F32; return np.asarray(t.data, dtype=np.float32).ravel()
def q8(n, rows, cols):
    t = T[n]; assert t.tensor_type == Q.Q8_0, t.tensor_type
    b = np.asarray(t.data, dtype=np.uint8).reshape(-1); assert b.size == rows * cols // 32 * 34, (b.size, rows, cols); return b
m, cb = f32('a.gen.code.mask_embd'), f32('a.gen.wav.quant.first.codebook.weight')
assert m.size == 1024 and cb.size == 2016 * 4
e, o = q8('a.gen.code.embd.weight', 12 * 2017, 1024), q8('a.gen.code.out_embd.weight', 24204, 2048)
with open(sys.argv[2], 'wb') as f:
    f.write(b'L3NH' + struct.pack('<I', 1)); f.write(m.tobytes()); f.write(cb.tobytes()); f.write(e.tobytes()); f.write(o.tobytes())
print('host.bin:', 8 + m.nbytes + cb.nbytes + e.nbytes + o.nbytes, 'bytes')
