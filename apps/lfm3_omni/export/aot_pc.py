# AOT a .tflite for Tensor_G6 on the PC (x86): beta Tensor SDK v2.1 + ai_edge_litert in a Python venv
import sys, time
from ai_edge_litert.aot import aot_compile as aot_lib
from ai_edge_litert.aot.vendors import import_vendor as iv
model, out = sys.argv[1], sys.argv[2]
kw = dict(a.split('=', 1) for a in sys.argv[3:])
tgt = iv.import_vendor("GOOGLE").create({"backend_id": "GOOGLE", "soc_model": "Tensor_G6"}).target
t0 = time.time(); res = aot_lib.aot_compile(model, output_dir=out, target=[tgt], keep_going=True, **kw)
try: print(res.compilation_report())
except AttributeError: pass
for m in res.models: print("[aot] partition_stats:", m.partition_stats)
for be, err in res.failed_backends: print("[aot] FAILED", be, err)
print(f"[aot] {time.time()-t0:.0f} s", flush=True)
