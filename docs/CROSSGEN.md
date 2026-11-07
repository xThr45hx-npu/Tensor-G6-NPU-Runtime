# Cross-generation Tensor NPU runtime (G3–G6, G7 probe)

**Status:** gnarl, 2026-11-01. Design doc. Sections 1–4 are measured; sections 5–6 are the plan.
**Tools:** `tools/inspect/vendor_api_check.sh` (section 1), `tools/inspect/dgc_params.py` (section 2).
Labels: **[measured]** means checked on artifacts or hardware, with how. **[inference]** means my reasoning, not yet tested.

## Goal

One NPU runtime for every Tensor generation. Programs are AOT-compiled offline per generation, so we never need the other generations' hardware to *build*. We do need it to *verify*.

The runtime ships no Google binaries. It dlopens the phone's own `/vendor/lib64/libedgetpu_util.so` (DarwinnApi2) at run time, as `libnpu_g6` already does.

## 1. The vendor API is the same on every generation [measured]

Method: `tools/inspect/vendor_api_check.sh` (`nm -D --defined-only`) on the four `libedgetpu_util.so` files from Android 17 CP3A factory images (vendor partitions of husky, komodo, mustang and kodiak; kept off-repo).

| gen | SoC | device | NPU config | DGC0 ver | libedgetpu_util | Darwinn exports | libnpu_g6's 27 calls |
|---|---|---|---|---|---|---|---|
| G3 | zuma | husky | rio_a0 | 5 | 10.0 MB | 230 | 27/27 |
| G4 | zumapro | komodo | rio_a0 | 5 | 10.0 MB | 230 | 27/27 |
| G5 | laguna | mustang | buenos_b0 | 6 | 3.6 MB | 230 | 27/27 |
| G6 | malibu | kodiak | santafe_a0 | 7 | 3.6 MB | 230 | 27/27 |

- The export set is **identical** across all four (`comm` diff empty, all `@@VERS_1.0`). The binaries differ (four distinct sha256).
- The set includes generation discovery: `DarwinnApi2_ChipFamilyFromString`, `DarwinnApi2_GetVersionInfo`, `VirtualDevice_ChipIds`, `VirtualDevice_GetViiVersion`. So the runtime can ask the device what it is, instead of trusting system props. **[inference: semantics untested]**
- It also includes both registration styles: `VirtualDevice_RegisterGraph`/`RegisterGraphByBuffer` (monolithic) and `RegisterGraphWithExternalParameter` (what libnpu_g6 uses).
- The G3/G4 library (`libedgetpu_util_rio.so`, 10.0 MB) is bigger because it statically links a TFLite CPU interpreter + kernels and a hetero runtime (CpuTfliteLoadedLibrary, ThrGraph), which can run CPU subgraphs. G5/G6 dropped that. **[measured: strings]**
- ⚠️ **Same names do not mean same ABI.** These are unverified off G6: struct layouts, enum values (power state, memory power state, wake-lock args) and the `CreateVirtualDevice` argument list.

## 2. The program format differs by generation [measured]

Method: the same model (Ani `ob_mb.tflite`, 3 ops) compiled with the **same** toolchain, beta SDK v2.1 (`ai_edge_litert.aot`, GOOGLE vendor), in WSL.

| target | result | program pieces |
|---|---|---|
| Tensor_G4 (rio_a0, v5) | 3/3 ops, 1 partition | **One monolithic DGC0, 128,832 B.** Weights and instructions are inline. No `darwinn_external_parameter_*` tensors. Ports: `main_STAND_ALONE_inst_Group`, `main_STAND_ALONE_params_Group`. No DIVE. |
| Tensor_G6 (santafe_a0, v7) | 3/3 ops, 1 partition | **Externalized:** `desc.bin` 8,192 + `p0` 217,600 (DIVE control image) + `p1` 114,944 (weights + scales) + `p2` 14,080 (instruction stream). Ports add `dive_model_info`, `dive_scratch_20480`. |

Also:
- The older Sep apply_plugin G4 builds (Animates, 09-29) put the raw DGC0 directly in the DISPATCH_OP bytecode, with no inner model, and have up to 4 inst groups. They're still v5 monolithic.
- G5 (buenos, v6) has the same opcodes and ports as G6 (cross-gen survey, 10-01), so it should be externalized like G6. **[inference until compiled + split]**

Consequences:
- **Loader:** two program kinds.
  - v5/rio: one blob, registered with `RegisterGraph*`.
  - v6/v7: desc + p0..pN, registered with `RegisterGraphWithExternalParameter`.
  - Branch on the DGC0 version; don't assume three blobs.
- **Weight swapping:** on G6 the llama.cpp backend packs weights into `p1` at load and swaps them with `Graph_SetExternalParameter`. On rio that only works if one of these pans out:
  - (a) we rewrite the params *inside* the DGC0 (we built a byte-exact G4 DGC0 packer during the CCf work);
  - (b) a compiler option externalizes params on rio (unknown);
  - (c) SetExternalParameter works on a monolithic graph (unlikely).
  - Fixed models (e.g. the Animates / Ani motion sets) are unaffected; they just load and run.
- **p1 layout:** per MXU generation, so the packers are per target. DIVE does not touch weights on G6 (they stream to the MXU), and the G4 firmware has no weight-format concept (sub-byte packing is compiler-only). So any p1 differences come from MXU tiling, not DIVE.

## 3. Compile targets: three cover four chips [measured]

`rio_a0` covers G3 + G4 (their on-device compilers differ by 122 bytes, both stamp rio_a0). Then `buenos_b0` for G5 and `santafe_a0` for G6. These are the only hardware configs embedded in the v2.1 compiler.

## 4. G7 [measured, partial]

- Not compilable with the public SDK v2.1: `soc_model=Tensor_G7` is rejected by the open-source LiteRT plugin
  wrapper (`compiler_plugin.cc`: "Invalid soc model for device type: Tensor_G7"; its table has Tensor_G3–G6).
  Re-check each new SDK drop.

## 5. Proposed architecture [inference]

```
libnpu_tensor.so   one library, dlopens the phone's libedgetpu_util.so, detects the chip family at open
  ├─ program kinds: monolithic (v5) | externalized (v6/v7)
  ├─ per-target packers: p1 layouts (santafe: exists, byte-exact) | in-DGC0 params (rio: G4 packer) | buenos: TBD
  └─ power: MPS + wake-lock values per family (G6: MPS 6, wake lock (6,6); verify the enum per gen)

model bundle ("fatbin"):
  model.tnpu/manifest.txt
  model.tnpu/rio_a0/program.dgc0 + io.txt
  model.tnpu/buenos_b0/desc.bin p0.bin p1.bin p2.bin io.txt
  model.tnpu/santafe_a0/desc.bin p0.bin p1.bin p2.bin io.txt
```

- Per-gen `.so` files (libnpu_tensor_g3..g6) only if hardware testing finds real ABI quirks. Otherwise keep one library with a small per-family table.
- The parked libg6blas plan (shape cache + packers + async ring; llama.cpp / ORT / ExecuTorch / MNN adapters) sits on top of this layer.
- Keep `/data/local/tmp/.npu_lock` and the 64-byte buffer padding rule. Keep Google binaries out of the repo; users compile programs with their own SDK.

## 6. Gates, in order

1. **G4 on hardware:** a v2.1 `Tensor_G4` toy program, loaded through `RegisterGraph*` on the Pixel 9 (if available), matching a CPU reference. This proves the vendor API works off-G6.
2. **G4 weight path:** rewrite params inside the DGC0 and re-run (or find the externalize option).
3. **G5:** compile and split only; untested without hardware.
4. **G7:** closed-compiler probe (section 4).
5. **ABI audit:** power and memory-state enums and wake-lock args per family (`GetVersionInfo`, `GetViiVersion`).
