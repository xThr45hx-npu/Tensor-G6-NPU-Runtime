# tfl_ref.py <model.tflite> <x> — CPU reference: run a tflite with every input filled with x, print outputs (x86 under FEX)
import sys, numpy as np
from ai_edge_litert.interpreter import Interpreter
it = Interpreter(model_path=sys.argv[1]); it.allocate_tensors(); x = float(sys.argv[2])
for d in it.get_input_details(): it.set_tensor(d["index"], np.full(d["shape"], x, dtype=d["dtype"]))
it.invoke()
for d in it.get_output_details(): print("REF", d["name"], d["dtype"].__name__, it.get_tensor(d["index"]).ravel()[:16].tolist())
