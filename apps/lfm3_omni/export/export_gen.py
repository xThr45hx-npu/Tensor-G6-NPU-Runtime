# export the LFM3 depthformer pass and the codec frame step to TFLite (fixed shapes) + I/O references for NPU parity
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lfm3gen import *
import litert_torch
mm, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
w = load(mm); io = {}
rd = lambda n, dt=np.float32: torch.from_numpy(np.fromfile(f'{ref}/{n}.bin', dtype=dt).copy())
# depthformer: frame 1 pass 1 as the test case
dep = Depth(w).eval()
h = rd('f1_h0').reshape(1, -1); tm = tokmix(w, rd('f1_codes_in1', np.int32).tolist())
with torch.no_grad(): lg = dep(h, tm)
t0 = time.time(); m = litert_torch.convert(dep, (h, tm)); m.export(f'{out}/lfm3_depth.tflite')
o = np.asarray(m(h, tm)[0] if isinstance(m(h, tm), (list, tuple)) else m(h, tm))
print(f'depth: {time.time()-t0:.0f} s, {os.path.getsize(f"{out}/lfm3_depth.tflite")/1e6:.0f} MB, tflite vs torch max|d| {np.abs(o - lg.numpy()).max():.2e}', flush=True)
io.update(depth_h=h.numpy(), depth_tm=tm.numpy(), depth_logits=lg.numpy(), depth_ref=rd('f1_logits1').numpy())
# codec: run calls 0..4 in torch, export with call 5's inputs as the test case
cod = Codec(w).eval(); st = codec_zero_states(cod); base = 0
with torch.no_grad():
    for i in range(6):
        inp = codec_host_inputs(w, np.fromfile(f'{ref}/wav{i}_codes.bin', dtype=np.int32).tolist(), base)
        if i == 5: args = (*inp, *st)
        res = cod(*inp, *st); st = list(res[1:]); base += FS
t0 = time.time(); m = litert_torch.convert(cod, args); m.export(f'{out}/lfm3_codec.tflite')
o = m(*args); o = [np.asarray(t) for t in (o if isinstance(o, (list, tuple)) else [o])]
print(f'codec: {time.time()-t0:.0f} s, {os.path.getsize(f"{out}/lfm3_codec.tflite")/1e6:.0f} MB, {len(o)} outputs, feats max|d| {np.abs(o[0] - res[0].numpy()).max():.2e}', flush=True)
for k, a in enumerate(args): io[f'codec_in{k}'] = a.numpy()
for k, a in enumerate(res): io[f'codec_out{k}'] = a.numpy()
io['codec_ref'] = rd('wav5_feats').numpy()
np.savez(f'{out}/lfm3_gen_io.npz', **io); print('saved io', flush=True)
