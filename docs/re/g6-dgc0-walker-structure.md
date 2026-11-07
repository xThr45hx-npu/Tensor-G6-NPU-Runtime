---
name: g6-dgc0-walker-structure
description: "How to walk a raw santafe .dgc0 on-device (no ai_edge_litert), and its structure (santafe_a0 v7, op exec = flatbuffer descriptor, compute code one layer deeper)"
metadata:
  node_type: memory
  type: reference
  originSessionId: 2727ffcd-f5a1-4687-ac50-684d320556c9
  modified: 2026-10-16T12:27:25.774Z
---

**Walk a raw .dgc0 on-device** (ai-edge-litert has NO aarch64 wheel, but isn't needed — it's only for
pulling DGC0 out of a tflite; the walk is pure struct parsing). Stub the import, set SRC/OUT env:
```python
import sys,types,os
m=types.ModuleType("ai_edge_litert"); m.schema_py_generated=types.ModuleType("sg")
sys.modules["ai_edge_litert"]=m
src=open("shape/dgc0_walk.py").read().split("\ntag = os.path.splitext")[0]  # drop __main__
ns={}; exec(compile(src,"w","exec"),ns)   # needs env SRC=x OUT=/tmp/x set
info=ns["walk"](ns["extract_dgc0"](path),"tag","/tmp/out")  # writes op{k}_exec.bin, dgd0.bin, dws0.bin
```
flatbuffers (pure python) pip-installs fine natively; shape/dgc0_walk.py + dgc0_pack.py are the tools
(dgc0_pack = sub-byte WEIGHT packer, NOT a container builder).

**DGC0 structure (all ~90 santafe .dgc0 on device):** chip=`santafe_a0`, **ver=7** (confirms
santafe=v7=tpu7x from firmware side). Root: f0=DWS0(nested) f1=DGD0 f3=ver f4=sig f5=fw. DWS0 →
chip_name, manifest(f15), graphs(f3). graph → io_ports(f0), inputs(f1), outputs(f2), ops(f3). Every
one: graph "main", 6 io_ports, 2 in / 1 out, 2 ops. op0 opcode 0x5802 type "main" exec_size ~512
(embeddinggemma=960, selfie=576); op1 opcode 0x2407 exec_size 0. DGD0 tiny (36B).

**DISPATCH ARCHITECTURE DECODED (2026-10-15) via IO-port names = DIVE VIRTUAL MACHINE.** Every model
(single matmul OR full selfie/embeddinggemma) is ONE "main" op (opcode 0x4c02 or 0x5802) + 0x2407
terminator; tiny exec descriptor (512-960B) just WIRES IO PORTS. The real structure is in the ports:
- `main_STAND_ALONE_dive_vm_ir_*`  = the model compiled to **DIVE VM IR** (bytecode/IR), NOT BarnaCore
  VLIW, NOT raw RISC-V. THIS is the per-model program to author/emit for Bonsai.
- `main_STAND_ALONE_interpreter_*` = the DIVE runtime that executes the VM IR (reusable/standard).
- `main_STAND_ALONE_params_Group_N` = WEIGHTS as separate IO ports (external-weight mechanism;
  embeddinggemma has 5 param groups). = the external-parameter buffer binding.
- `dive_scratch_*` / `scratch_NNN` = working memory (selfie 16MB, embeddinggemma 80MB scratch).
**PATH A VIABLE - DIVE VM OP SET IS COMPLETE (2026-10-15).** The DIVE interpreter is a general
tensor-op VM (src paths: dive/interpreter/operation_registry.h, ops/, kernels/). vm_ir = a flatbuffer
op-graph (NO TFL3 magic, but TFLite-schema-flavored; ~56KB at 0x2040-0x10000 in gate_proj, low
entropy/structured; interpreter CODE is 0x10000-0x95200 high-entropy RISC-V; weights/params after).
OP REGISTRY (from interpreter strings): **DispatchHardwareInstructionOp** (= the MXU/BarnaCore matmul
kick - THE compute bridge), **ElementwiseOp** (silu/gelu/add/scale/rsqrt/exp), **ReductionOp**
(rmsnorm/softmax), **CumsumOp** (SSM scan), ConcatOp, GatherOp, OneHotOp, FillOp, Extract/InsertSliceOp,
CopyOp, LoadOp/StoreOp, PutBitsOp, CacheCleanInvalidateOp, **WriteDmaDescriptorOp/WriteHibDataOp**
(HIB-DMA weight stream, keeps weights 1-bit in transit), IdpStartOp, **BranchOp** (control flow =
layer loop), **RunSerializedModelOp** (nesting), WaitForFenceCompletionOp, UpdatePowerHintOp,
DiveTestOp. ⇒ covers the WHOLE Bonsai forward (matmul/rmsnorm/rope/ssm/softmax/swiglu/residual/stream/
64-layer loop). So the matmul = DispatchHardwareInstructionOp (reconnects path A orchestration + MXU
compute; no raw libtpu VLIW needed if the HW-instruction is a parameterized GEMM descriptor vs a VLIW).
**GEMM DISPATCH DECODED (2026-10-15) = HARDWARE MATRIX UNIT (IDP), NOT RVV. MXU-vs-RVV SETTLED.**
Disassembled gate_proj's matmul kernel (op custom_options RISC-V, ~0x7100-0x8c00 in the dgc0; via
llvm-mc --disassemble --triple=riscv64 --mattr=+v). The kernel does NOT compute the GEMM in RVV
(0 vcpop, 0 vxor, ~5 vector-arith = accumulator init only; the old 0.47-TPS DIVE-RVV-popcount path
is ABSENT). It STAGES data (258 vload / 290 vstore) then DISPATCHES to a hardware matrix unit ("IDP"
per interp strings):
  vsetvli e64,m8 ; vmv.v.i v0/v8/v16/v24,0 (zero matrix accumulators = LMUL8 reg groups)
  li t1,-1; slli t1,63; vsetvl t0,zero,t1   <- CUSTOM matrix-mode vtype (bit 63 set)
  csrw 0x7c1, zero                           <- the dispatch/sync CSR (1985=0x7c1)
  auipc t2,0xC0000000-rel; ld 8(t2); ld 16(t2)   <- GEMM DESCRIPTOR (base 0xC0000000-rel,
                                                     fields @ off 0=status,8,16,80,136=control)
  sw 3,136(t1)                               <- kick (control=3)
  lw;andi t0,2;beqz                          <- poll completion (status bit 1)
⇒ the GEMM is a HARDWARE matrix op (IDP), RISC-V only stages+triggers+waits. 23 GMAC/s was
dispatch/M=1-GEMV overhead, NOT RVV. Honest scope: TRACED the dispatch mechanism + earlier TRACED
bit-exact correctness (on compiled_bitnet_m8); have NOT traced bit-exact FROM this exact gate_proj
kernel nor confirmed IDP==systolic-MXU specifically. AUTHORING Bonsai matmul = replicate this kernel
template (stage data + fill descriptor @0xC0000000-rel with Bonsai dims/addrs + csrw 0x7c1 + poll).
**MATMUL KERNEL IS STOCK + DIM-INDEPENDENT (2026-10-15) = AUTHORING DE-RISKED.** The ~5.6KB matmul
RISC-V kernel (csrw 0x7c1 +/- window) is BYTE-IDENTICAL between gate_proj (2048x5632) and
dgc0_16_2048_2048 (2048x2048) - 0 diffs. So dims/addrs/strides are 100% in the RUNTIME descriptor
(0xC0000000-rel), which the DIVE runtime builds from the vm_ir TENSOR METADATA. One stock kernel =
any matmul shape. (The ~53 diffs between the two DGC0s are in the metadata/adjacent region, NOT the
kernel.) ⇒ HAND-AUTHORING Bonsai (Fork A) is NOT "generate RISC-V" - it is: (1) reuse stock kernels
verbatim (copy bytes into each op's custom_options), (2) author the vm_ir flatbuffer metadata
(tensors w/ Bonsai shapes/dtypes + 64-layer op sequence matmul/rmsnorm/rope/ssm/softmax/swiglu/
residual), (3) bind 1-bit weights as params (buffer=-1 external; proven patchable + ext-param API).
Runtime fills the descriptor from tensor metadata -> correct shapes in = correct GEMM on the IDP.
**VM_IR SCHEMA DECODED (2026-10-15).** PARSER BUG fixed: flatbuffer vector-of-tables elements are
uoffsets relative to EACH ELEMENT's position ((data+4*i)+u32(data+4*i)), NOT relative to vector
start - that drift made the walker wander into code blobs. Clean structure:
root@0x202c (DIVE desc) -> f1=subgraphs[1] 'main' -> subgraph{f0=tensors[14], f3=operators[26], f4=name}.
TENSORS: {f0=shape(ivec), f1=type(u16), f2=name(str), f3=buffer(i32, -1=external param)}. gate_proj:
input_a(0x1807,[1,2048]), output_c(0x1c07,[1,5632]), parameter_0(0x1c02,buf=-1=WEIGHT),
scratchpad(0x1c02), variable_* (0x1c0b/0x200b/0x180b), dive_vm_tensor_address_of.*(0x2c0b).
Type code = [high byte = mem-region/addr-space][low byte = kind: 0x07=I/O activation, 0x02=param/
weight, 0x0b=variable/address]. Full dtype-bit decode = TODO (Gnarl's schema assets).
OPERATORS: 5-field {f0=opcode-ish, f1,f2,f3, f4=custom_options[N]}. opcode low-bytes = 7 types
(0x3b,0x3d,0x2f,0x19,0x32,0x33,0x49). custom_options SMALL (4-105B) = per-op DESCRIPTOR, NOT the
5.6KB kernel -> kernels live in a SHARED code region the ops REFERENCE. Confirms stock-kernel +
per-op-descriptor model: AUTHORING = emit small op descriptors (opcode + tensor refs + dims)
pointing at reused kernels + author tensor table. **OPCODE MAP DECODED (2026-10-15):** op custom_options (f4) = the op LABEL string (not the descriptor).
Correlating opcode (f0 low byte) -> role via labels:
- 0x2f = HW-instruction dispatch + flexible DMA: labels "program_prolog_hw_instruction" (op6 = THE
  matmul/IDP dispatch), "before_flexible_dma", "after_request_flexible" (operand DMA stream).
- 0x19 = Load/tensor-bind: "_tpu_input_from_input", "parameter_0", "4097->5".
- 0x32 = Store/output-bind: "_tpu_output_from_output", "output_c.1.conv::param".
- 0x3b = tensor_address_of / "main".  0x3d = dive_vm_tensor_cache_clean_invalidate.
- 0x33 = control ("fence"=WaitForFence, "halt").  0x49 = "dma_hint_output_c".
gate_proj MATMUL LOWERING (the per-matmul op template to replicate for Bonsai):
  main markers -> cache_clean_invalidate -> tensor_address_of(resolve operand addrs) ->
  program_prolog_hw_instruction (IDP matmul, op6) -> flexible_dma(stream weight/activation) ->
  tpu input/output binds -> fence -> halt.
⇒ AUTHORING RECIPE CONCRETE: per Bonsai matmul emit this op sequence + tensor-table entries for the
operands + reuse stock kernels. OP6 DESCRIPTOR DECODED (2026-10-15): op6 "program_prolog_hw_instructions_0" is MINIMAL - just the HW
kick + label (f0=opcode 0x2f, f1/f2/f3 = small scalars 0x40/0x38/0x30, f4=label). Operands are NOT
in op6; they're bound by the SURROUNDING ops (tensor_address_of op3/4 resolve addrs; tpu_input/
output_from ops bind tensors) and DIMS come from the RUNTIME param binding (operand tensor shapes
show [1,0]=[M,dynamic-N] / [-2]=param-shape-from-binding). TENSOR TYPE CODE = [high byte: mem-region
+ dtype][low byte: role] (role: 0x02=param, 0x07=activation I/O, 0x0b=variable). gate_proj is all
fp16/bf16 so can't isolate the dtype bits alone. DTYPE ENUM = `vmir::TensorType` (interpreter strings:
FLOAT16/32/64, BFLOAT, BOOL, UINT8/16/32/64, kInt64/kInteger + Quantize/dequantize support -> quant/
sub-byte types exist). PROXY now PERSISTENT: runit sv service $PREFIX/var/service/tailscaled (userspace, socks 1055,
auto-restart, starts w/ runsvdir at boot).

**OPCODE ENUM + DTYPE SOLVED (2026-10-15, string pool @0x95ca8 in gate_proj interpreter).** The DIVE
VM op enum (in order from the name pool): NONE(0) BlockEntrance Branch Add ArithmeticLeftShift
ArithmeticRightShift BitwiseAnd BitwiseOr BitwiseXor Cast Div Rem Pow Maximum Minimum Mul Sub Greater
GreaterEqual Less LessEqual LogicalAnd LogicalRightShift NotEqual Copy Select Load Store
ProgramTensorMappingTable WriteTileSramBypassMode Abs Concat CountLeadingZeros Cumsum ExtractSlice
Gather GatherNd InsertSlice OneHot Pad PopCount Reduction Roll ScatterNd Sign TopK
DispatchHardwareInstruction(46) SendInterrupt Multinomial PutBits WaitForFenceCompletion(50)
WriteDmaDescriptor WriteHibData WriteScalarArchRegister DiveTestOp DynamicSliceY CustomOnAddresses
LegacyScalar GetTensorAddress(58) GetTensorShape CacheCleanInvalidate(60) SetTensorShape Epilogue
Prologue Benchmark RunSerializedModel EnableItcTracing DisableItcTracing CustomOnBuffers
UpdatePowerHint Extract Insert IdpStart IdpStop Fill.
**MAPPING: observed op f0-low-byte = enum_index + 1** (confirmed 4x: 0x2f=47->DispatchHardwareInstruction,
0x33=51->WaitForFence[op "fence"], 0x3b=59->GetTensorAddress[op tensor_address_of], 0x3d=61->
CacheCleanInvalidate). Full op set covers all Bonsai prims (Mul/Add/Sub/Reduction/Cumsum/PopCount/
Sign/BitwiseXor/Cast/DispatchHardwareInstruction/WriteDma/WriteHibData/Branch).
**DTYPE = vmir::TensorType name pool = {BOOL, UINT8, UINT16, UINT32, UINT64, FLOAT16, BFLOAT, FLOAT32,
FLOAT64} - NO NATIVE 1-BIT/SUB-BYTE/SIGNED-INT TENSOR TYPE.** ⇒ CORRECTION to "silicon does native
1-bit matmul": the IDP matmul is BF16; 1-bit Bonsai = weight stored as UINT8-packed param (+fp16/bf16
scale param) -> dequant via PopCount/Sign/BitwiseXor/Cast/Mul ops -> BFLOAT -> bf16 IDP matmul (matches
the libtpu unpackbits->bf16 proof). Weights stay ~1-bit in HBM (packed UINT8), dequant on-chip per
tile = memory-bound win holds. ⇒ AUTHORING SPEC COMPLETE; remaining = ASSEMBLE Bonsai's vm_ir.

**ASSEMBLER PROGRESS (2026-10-15):** (1) gate_proj.dgc0 is a ZERO-WEIGHT TEMPLATE (real content only
~668KB: DGC0 hdr 0-0x1000, DGD0@0x1000, DWS0@0x1740(2240B), vm_ir@0x2000, interp@~0x10000; param
buffer pre-alloc'd). (2) DGC0 root (@0xf58) byte-vecs: f0=DWS0, f1=DGD0(36B@0x1000), f3=5120B@0xf6f
= RELOCATION/offset table (contains 0x2000 etc). Buffer offsets stored ABSOLUTELY in header: vm_ir
offset 0x2000 appears @0xfe8 + DWS0 ports @0x1cb0/0x1cb8 + in f3. ⇒ changing vm_ir size needs
relocating these. (3) **VALIDATED on-device IDP path with real Bonsai weights:** baked Bonsai
ffn_gate[0:2048,0:2048] (Q1_0->fp32->fp16 via python struct '<e', cracked layout off=(k&7)|((n&7)<<3)
|((k>>3)<<6)|((n>>3)<<14) @0xae3c0) into dgc0_16_2048_2048, ran -> **max_err 0.0000 bit-exact vs CPU**,
886us tpu. (EARLIER bench_bigtile mismatch was a buggy C float->fp16 encoder; python '<e' is correct.)
Tools: ~/bonsai_engine/asm/{bake16.py,run16.c,map_dgc0.py}. ⇒ authoring-by-injection PRIMITIVE WORKS.
REMAINING for full assembler: (a) decode f3 relocation-table semantics (to resize vm_ir), (b) build
vm_ir flatbuffer w/ Bonsai tensors+ops (flatbuffers py 25.12.19 avail) reusing stock kernels, (c) the
dequant op sequence (UINT8 weight -> PopCount/Sign/BitwiseXor/Cast/Mul -> BFLOAT), (d) 64-layer
assembly + bind Q1_0 weights as params. fp16-embedded path works NOW but = 14x storage; packed-UINT8+
dequant is the final memory-efficient path.

**ASSEMBLER BOUNDARY MAPPED (2026-10-16).** DGC0 = [DGC0-fb header 0-0x1000 | DGD0@0x1000 |
DWS0@0x1740 | VM_IR flatbuffer @0x2000 | STOCK INTERPRETER | PARAMS]. Interpreter is STOCK
(byte-identical across models when aligned at csrw 0x7c1; sits at model-dependent offset since vm_ir
size varies). VM_IR flatbuffer (root @0x202c) = {f1=subgraphs[1]{f0=tensors[14],f3=ops[26]},
f3=BUFFERS[7]}. The 7 buffers are DIM-DEPENDENT but OP-INDEPENDENT (gate_proj 2048x5632 == up_proj
2048x5632 ALL buffers identical; != dgc0_16 2048x2048). **buf[3] = the IDP MATRIX INSTRUCTION**
(compiler-generated hardware program): grows ~2704 B/M (UNROLLED over activation rows; M=1=8208B,
M=16=51248B); nearly N-INDEPENDENT (16 B diff for N 2048->5632, structured as 0x90-byte records with
small per-record fields); K encoding UNKNOWN (no K-variant DGC0 to diff; all templates K=2048).
⇒ ASSEMBLER STATE: vm_ir flatbuffer = rebuildable (flatbuffers py); interpreter = reuse stock;
weights = inject (proven); BUT buf[3] (IDP instr) for NEW dims = the BLOCKER - needs either (a) deep
RE (get a K-variant DGC0, crack M-unroll + K/N field format) or (b) the COMPILER that made these
DGC0s (CCf single-subgraph / beta-SDK multi / agy's toolchain). ⇒ STRATEGIC FORK for the FAST engine.
WORKING-NOW path: reuse existing-dim templates (dgc0_1/16=2048x2048, gate/up=2048x5632, down=5632x2048)
+ inject dequanted Bonsai weight tiles -> correct IDP matmul (VALIDATED bit-exact) but SLOW (per-tile
model reload 58ms + fp16). Tools: ~/bonsai_engine/asm/.

**buf[3] (IDP INSTRUCTION) ENCODING (2026-10-16, K-diff down K=5632 vs dgc0_1 K=2048, same M=1 N=2048):**
234 diff runs, SIZE UNCHANGED -> K is encoded as PER-CHUNK ADDRESSING (not unrolled). Found clean
field: **K/4 @ buf3+0x51** (1408=0x580 for K=5632, 512=0x200 for K=2048). Other ~233 diffs = strides/
addresses (near-0xffff values like 0xfea4 vs 0xff84 = signed offsets) in repeating ~0x41-byte records.
So buf[3] = real IDP hardware program: M unrolled (~2704B/M), K via per-chunk addr (~234 fields, K/4 at
+0x51), N parameterized (16B). **CORRECTION (2026-10-16, was too pessimistic): buf[3] IS GENERATABLE (not a compiler wall).** It's a
REGULAR structured IDP instruction: ~**0x4b-byte records** (53 recurring mod-positions at that period;
K-diff down-vs-dgc0_1 = 315 bytes, span 0xa-0x1ff0), with dim-dependent fields at FIXED intra-record
offsets (clean K/4 @ +0x51). So generating buf[3] for arbitrary dims = crack the per-field formula
(base/stride per record) = BOUNDED RE with strong footholds, NO vendor compiler needed. ⇒ yesterday's
"authorable without vendor tools, just assemble" HOLDS. buf[3] is NOT tpu7x/BarnaCore VLIW (0 hits) =
the IDP's own ISA, but regular/derivable. **FULL FORMULA DERIVATION (2026-10-16):** buf[3] (M=1 decode) dim-dependence =
- **176/234 K-diff runs = CLEAN LINEAR** (unsigned, correct width 16/32-bit; slopes divisible by the
  K-unit 512; verified reconstruct down 21/21 on the simplest). Directly generatable: val(K)=base+
  slope*(K-2048). Examples: @0x0a=K/512-1, @0x1e=2K-128, @0x26(signed)=-4K+256, slope-4 x17 fields,
  words24-25=u32 slope -16. MUST read UNSIGNED + right width (signed/u16-only was the earlier error).
- The repeating 0x90-byte "records" (~19 of them) are IDENTICAL COPIES (fields constant across tile
  index, NOT per-tile addresses) -> the ~58 "dirty" bytes collapse to **~4 DISTINCT packed fields**:
  +0x00(base2815, Kd+4736, Nd+8192=bit13), +0x06(15, Nd-5), +0x10(768, Kd+1024), +0x14(2, Kd-1).
  These are BIT-PACKED (non-integer raw slopes, clean bit-level changes). Have 3 dim-points to
  constrain: dgc0_1(2048,2048) base, down(5632,2048) K, gate(2048,5632) N.
- M-unroll (prefill M>1): records repeat per activation row (~2704B/row); decode M=1 is the compact base.
⇒ buf[3] IS GENERATABLE, no vendor compiler. ~95% mechanical (176 linear + repeat structure); remaining
= bit-decode the 4 packed fields + M-unroll handling, then build generator + assemble + validate.
NEXT: (1) bit-decode the 4 packed fields (3 dim-points), (2) build buf[3] generator for M=1, (3)
generate for a 2048x2048 config + verify byte-match vs a held-out template, (4) then Bonsai dims +
assemble + run bit-exact. SHIP TO GNARL: receiver FIXED by Gnarl (PUT <receiver>/<name>,
returns 201) BUT phone SOCKS proxy <proxy> is DOWN (port closed) -> phone can't reach tailnet;
needs Tailscale/proxy started on phone, then PUT works. Artifacts staged /tmp/handoff/.

⇒ PATH A (refined): emit DIVE VM IR for Bonsai + reuse stock interpreter + bind weights as params.
Interpreter does the MXU kicks. libtpu's BarnaCore VLIW is the WRONG target for edge santafe (device
wants DIVE VM IR). OPEN: decode the DIVE VM IR format (is it op-level? authorable?) - extract
gate_proj's dive_vm_ir buffer (simplest, 1 matmul). gate_proj=23.7MB (params ~23MB + ~672KB
interpreter+vm_ir+meta); dgc0_16 has a "DIVE" block @0x2000 in its 713KB prog region.

**KEY: op0's "exec" blob is a FLATBUFFER DESCRIPTOR, not raw code** — contains I/O port names
(input_b, output_c) + offsets/vtables (disasm as RISC-V = garbage). So the actual DIVE/BarnaCore
compute code is ONE LAYER DEEPER (referenced by that flatbuffer, or in the DWS0/DGD0 bulk / a separate
runtime image). agy's RVV kernels were injected into the DIVE RUNTIME image (matmul_interp_212KB-style,
RISC-V jump-table @0x80000000), not this op descriptor. NEXT: parse op0's flatbuffer to find the
pointer to the actual compute code / DIVE runtime → that's the swap point for injecting a BarnaCore
kick + our tpu7x VLIW. Related: [[g6-libtpu-tpu7x-compile-recipe]], [[g6-matmul-conductor-layout]].
