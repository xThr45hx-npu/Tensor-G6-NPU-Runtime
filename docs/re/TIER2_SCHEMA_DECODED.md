# Tier 2 — DGC0 schema fully decoded for `oneop_add_dgc.bin`

This doc captures the full structural decode of our 14 KB one-op-ADD DGC,
mapping each FlatBuffer field to its semantic role using:
- the open-source DWN1 reference (`libedgetpu_open/executable/executable.fbs`)
- 153 schema accessor names mined from `libdarwinn_hal.so`
- direct structural inspection of the bytes

## 30-second summary

```
DGC0 [14 KB outer FlatBuffer]
├── DWS0 [1920 B nested FB] — graph IR / executable group
│   ├── version, fw_build, chip="rio_a0"
│   ├── main graph (one entry in f3)
│   │   ├── 3 IO ports: PartitionedCall:0 (out), serving_default_a:0,_b:0 (in)
│   │   └── 2 ops:
│   │       ├── dwg_tpu_offload_async (opcode=0x6802) {
│   │       │     inner FlatBuffer [512 B]:
│   │       │     │   33-field Executable table:
│   │       │     │     name, chip, input_layers[2], output_layers[1],
│   │       │     │     scratch sizes (256K/32K/256K/16K), cycle est
│   │       │     │     param token (0x0c6da86904b0d5f4)
│   │       │     │   3× Layer tables: {offset, byte_size, name}
│   │       │     │     PartitionedCall:0  → 0x3fe8/16
│   │       │     │     serving_default_a:0 → 0x3ff0/16
│   │       │     │     serving_default_b:0 → 0x3ff8/16
│   │       │     protobuf [376 B] in DWS0.f15 (chip-config / cycle budgets)
│   │       │ }
│   │       └── dwg_barrier (opcode=0x2807)
│   └── f15 = 376-byte serialized protobuf (compiler manifest)
└── DGD0 [36 B] — chip-config index (f0=12, f1=4)
```

## Outer DGC0 root table (8 fields)

| field | slot | type   | value          | semantic                          |
|-------|------|--------|----------------|-----------------------------------|
| 0     | +4   | [ubyte]| len=1920 DWS0  | nested FB — workload section      |
| 1     | +8   | [ubyte]| len=36 DGD0    | nested FB — data section / index  |
| 3     | +12  | u32    | 5              | version                           |
| 4     | +24  | u32    | 0x1f45d1be     | package signature/hash            |
| 5     | +32  | u32    | 836291931      | **firmware build** (matches kernel) |
| 6     | +16  | u32    | 64             | alignment / scratch base?         |
| 7     | +20  | [u8]   | len=1 [0x0c]   | chip type tag                     |

## DWS0 root table (16 fields)

| field | slot | type   | value          | semantic                          |
|-------|------|--------|----------------|-----------------------------------|
| 0     | +8   | u32    | 5              | version                           |
| 1     | +5   | byte   | 0x05020101     | inner version triple              |
| 2     | +12  | table  | { name="rio_a0" } | chip target                  |
| 3     | +16  | [table]| 1 entry        | **graphs** (each is a "main" graph) |
| 6     | +28  | u32    | 1              | (flag)                            |
| 9     | +6   | byte   | 0x00050201     | version triple                    |
| 10    | +52  | u32    | 836291931      | firmware build (dup of outer.f5)  |
| 11    | +36  | [u8]   | len=1 [0x00]   | flag byte                         |
| 15    | +48  | [u8]   | **len=376**    | **serialized protobuf** (compiler manifest, see below) |

## Graph table (within DWS0.f3[0]) — 5 fields

This is the per-graph structure (DWN1's `MultiExecutable` analogue).

| field | slot | type    | semantic                           |
|-------|------|---------|------------------------------------|
| 0     | +4   | [table] | **IO ports / signatures** (3 entries) |
| 1     | +8   | [table] | input port indices (2 entries)     |
| 2     | +12  | [table] | output port indices (1 entry)      |
| 3     | +16  | [table] | **operations** (2 entries: tpu_offload, barrier) |
| 4     | +20  | string  | "main" — graph name                |

### IO port table (Graph.f0[i]) — 10 fields

| field | slot | type    | meaning                            |
|-------|------|---------|------------------------------------|
| 0     | +8   | [u8]    | flags `[0x01, 0x00]`               |
| 1     | +6   | u32     | offset/index (5243137, 4980993...) |
| 2     | +12  | string  | port name (e.g. "PartitionedCall:0")|
| 3     | +16  | i32     | -1 (sentinel)                      |
| 5     | +7   | u32     | inner offset                       |
| 9     | +20  | table   | { f0:[u8] scale, f1:[u8] zero_pt } |

The IO ports use `cf 00`, `fc fe`, `b9 f7` byte pairs — those look like 8-bit
quantization (scale, zero_point) parameters per port.

### Operation table (Graph.f3[i]) — 6 fields

| field | slot | type    | meaning                            |
|-------|------|---------|------------------------------------|
| 0     | +7   | u32     | **opcode** (0x6802=tpu_offload, 0x2807=barrier) |
| 1     | +8   | table   | op-specific payload (see below)    |
| 3     | +12  | [table] | output edges                       |
| 4     | +16  | [table] | input edges                        |
| 5     | +20  | string  | op type name ("dwg_tpu_offload_async", "dwg_barrier") |

### Op-payload table (Op.f1) — for tpu_offload only

| field | slot | type    | meaning                            |
|-------|------|---------|------------------------------------|
| 0     | +4   | **[u8]** | **the 512-byte Executable** (nested FB) |
| 1     | +8   | [table] | parameter refs (1 entry)           |
| 3     | +12  | u32     | 12 (some count)                    |

## The 512-byte nested Executable FB

This is the **InstructionBitstream + Executable metadata** (DWN1's `Executable`).

### Top-level structure

```
+0x000 : u32 root_offset = 0x3c
+0x004 : 4-byte file_identifier (zero — none)
+0x008..+0x33 : padding
+0x034 : vtable (vts=8, ts=8)  — root vtable (2 fields)
+0x03c : root table  — has only one field: f1 = "L"  (likely a tag)
+0x044 : string("L")
+0x04e : vtable for big Executable (vts=70, ts=76, 33 fields)
+0x094 : the BIG Executable table itself
+0x150 : strings (PartitionedCall:0, serving_default_a:0, serving_default_b:0,
                  rio_a0, dwg_tpu_offload_async_STAND_ALONE_cluster0)
+0x1c4..+0x1ff : zero padding
```

### Big Executable table @+0x94 (33 fields)

| field | slot | type   | value / semantic                            | DWN1 equivalent |
|-------|------|--------|---------------------------------------------|-----------------|
| 0     | +8   | string | "dwg_tpu_offload_async_STAND_ALONE_cluster0" | name           |
| 1     | +12  | string | "rio_a0"                                    | chip            |
| 2     | +16  | string | ""                                          | (model name?)   |
| 3     | +20  | [Layer]| 2 entries → input layers                    | input_layers    |
| 4     | +24  | [Layer]| 1 entry → output layer                      | output_layers   |
| 8     | +28  | string | ""                                          | (compiler ver?) |
| 10    | +32  | u32    | 262144 (256K)                               | scratch_size    |
| 11    | +36  | u32    | 32768 (32K)                                 | (a sub-size)    |
| 12    | +40  | u32    | 262144 (256K)                               | (a sub-size)    |
| 13    | +44  | u32    | 16384 (16K)                                 | parameter_size  |
| 14    | +48  | u32    | 84800                                       | estimated_cycles|
| 17    | +6   | u8     | 0x01                                        | type byte       |
| 18    | +7   | u8     | 0x01                                        | (flag byte)     |
| 20    | +52  | u32    | 32                                          | batch_size?     |
| 22    | +68  | u32    | 0x04b0d5f4                                  | param_token lo  |
| 23    | +56  | u32    | 22304                                       | (cycles other?) |
| 25    | +60  | u32    | 20                                          | (count)         |
| 32    | +64  | u32    | 12                                          | (flag)          |

The `parameter_caching_token` (DWN1 uint64) is split across f22 (lo32) and an
unidentified hi32 — combined 64-bit value `0x0c6da86904b0d5f4`.

### Layer table (3 instances, shared vtable @+0x152) — 3 fields

| field | slot | type   | meaning                            |
|-------|------|--------|------------------------------------|
| 0     | +4   | u32    | **NPU virt offset** (0x3fe8/0x3ff0/0x3ff8) |
| 1     | +8   | u32    | **byte size** (16 — matches our 16-byte INT8 tensors) |
| 2     | +12  | string | name                               |

Layers point to the LAST 24 bytes of a 16K page (0x4000):
- PartitionedCall:0  → offset 0x3fe8 (= 0x4000 - 24), size 16 → output
- serving_default_a:0 → offset 0x3ff0 (= 0x4000 - 16), size 16 → input A
- serving_default_b:0 → offset 0x3ff8 (= 0x4000 - 8),  size 16 → input B

(Wait — 0x3ff8 + 16 = 0x4008 which OVERFLOWS the page. So these aren't
literal absolute addresses but rather low-32-bits of NPU virt that overlap
into adjacent pages. They're the address-LINKING TARGETS — at run time the
HAL writes the ACTUAL allocated NPU virt over these placeholders.)

## The 376-byte protobuf (DWS0.f15) — chip-config / cycle manifest

Decoded as a serialized protobuf (no .proto schema available — fields named
by number). Top-level fields:

```
f1   bytes(0)
f40  varint=1                              flag
f56  varint=1                              flag
f57  varint=60000                          cycle budget (max cycles/op)
f58  varint=1                              flag
f66  varint=1                              flag
f67  varint=3                              num_layers (matches our 3 IO)
f76  ldelim(244)                           NESTED chip-config submessage
f77  i64(0x3fe0000000000000 = 0.5 fp64)    dequant scale or fp constant
f79  varint=8                              bits/element (FIXED_POINT8)
f118 varint=1                              flag
f119 varint=1                              flag
f213 varint=5                              version
f214 varint=1
f215 varint=3
f235 i32(0x3fa66666 = 1.3 fp32)            mul/scale factor
f249 varint=8                              bits/element again
f263 varint=20
f274 varint=1
f298 varint=16                             bytes/tensor (matches!)
f305 ldelim                                {f1=0, f2=i32(0x3f800000=1.0fp32)} — quant scale
f317 ldelim                                {f1=0, f2=32, f3=0, f4=0} — strides?
```

Inside the f76 244-byte submessage:
```
f9   varint=256                            tile/buffer size
f10  varint=4                              num_clusters?
f12  ldelim(33)                            {f2=800000, f3=5000, f4=90000, f27=45000}
                                           cycle estimates per stage
f14  ldelim                                {f1=60000, f2=5000, f3=60000, f17=100, ...}
                                           timing/budget targets
f18  varint=14
f213 varint=3000
f216 ldelim                                {f1=0, f2=1536} sizes
f235 i32(0x3fa66666 = 1.3 fp32)
```

This is a **compiler/scheduler manifest**. It carries:
- Cycle budgets per stage (5K-90K cycles for various phases)
- Timing constraints (60K cycle execution window)
- Per-tensor metadata (16 bytes, INT8 quant)
- Quantization constants (scale=1.0, mul=1.3)

It is **NOT** raw NPU instruction bytes. It tells the runtime/firmware what
budgets and constants to apply when assembling the actual descriptor.

## DGD0 (36 bytes)

Tiny: `{ f0: u32=12, f1: u32=4 }`. Likely a chip-config index reference. May
be irrelevant for execution (the HAL knows how to read this small fixed
structure).

## Where are the instruction bytes?

**For this one-op-ADD DGC, there are no raw NPU instruction bytes.** The DGC
contains only metadata; the firmware ships built-in kernels for primitive
ops (ADD, MUL, MMA), and the HAL/firmware constructs the 4 KB descriptor
at submit time using:

1. Layer offsets (from Executable.input_layers/output_layers)
2. Cycle budgets (from f76 submessage)
3. Quantization params (per-IO `scale, zero_point` byte pairs)
4. Op type (the `dwg_tpu_offload_async` operation invokes a built-in kernel)

For complex models (Gemma3-1B, etc.), the Executable will additionally
contain a non-trivial bitstream that programs the data path. The compiler
emits `instruction_bitstreams[]` only when the operation isn't a built-in.

## Implications for our GGML backend

We have two architectural paths:

### Path A: Use the HAL's descriptor builder in-process

`libdarwinn_hal.so` exports the Executable→4KB-descriptor logic. We can
`dlopen` it like we did with `libedgetpu_tflite_compiler.so` (probe6) and
call its inner functions directly, bypassing the HAL service. This gets us
descriptors for free, complete with the runtime-allocated NPU virt addrs.

### Path B: Replicate the descriptor builder ourselves

For each op type we want to support, we capture the 4 KB descriptor produced
by HAL for a known-good DGC, then template-substitute layer offsets at run
time. This works for the simple ops (ADD, MUL, MMA) but doesn't scale to
arbitrary graphs.

### Recommended: Hybrid

1. Use **Path A** (in-process HAL descriptor builder) as the primary path —
   gets us all op coverage with zero porting work.
2. Cache the produced descriptor per-DGC, so we only call HAL once per
   unique op type.
3. For ggml ops where DGC compilation is too slow, pre-compile at model load
   and cache.

Next concrete step: find the symbol in `libdarwinn_hal.so` that takes a DGC
buffer + dmabuf addresses and emits a 4 KB descriptor. Likely candidates:
- `*BuildExecutable*`
- `*PrepareDescriptor*`
- `*LinkExecutable*`
- something matching the `dive_vm_tensor.write_dma_descriptor` MLIR op

## Scoreboard

| Question                                             | Answer                                          |
|------------------------------------------------------|-------------------------------------------------|
| What's in DGC0? (root)                               | DWS0 + DGD0 + version + fw_build + sig          |
| What's DWS0?                                         | Graph IR with ops + per-op metadata             |
| What's DWS0.f15?                                     | Compiler manifest protobuf (cycle budgets etc.) |
| What's DGD0?                                         | Small index `{12, 4}` — secondary chip config   |
| Where are layers?                                    | Inside per-op 512-byte Executable FB            |
| Where are cycle estimates?                           | Inline in Executable + DWS0.f15 protobuf        |
| Where are NPU virt addresses for I/O?                | Layer.f0 (placeholders, link at run time)       |
| Where are raw NPU instructions?                      | NOT IN this DGC — built-in ops in firmware      |
| Where would they be for a complex model?             | Executable.f? as `[ubyte]` bitstream + field_offsets |
