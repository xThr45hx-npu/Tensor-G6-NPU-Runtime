# tfl_info.py <model.tflite> — tensor dtypes + quantization (per-tensor vs per-channel), x86 under FEX
import sys
from ai_edge_litert.interpreter import Interpreter
it = Interpreter(model_path=sys.argv[1])
for t in it.get_tensor_details():
    q = t["quantization_parameters"]; ns = len(q["scales"])
    print("TENSOR", t["name"], t["dtype"].__name__, list(t["shape"]), f"scales={ns}{' (per-channel axis %d)' % q['quantized_dimension'] if ns > 1 else ''}")
