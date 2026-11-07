# DGC0 across Tensor G3 / G4 / G5 / G6: header survey (2026-10-01)

Tool: `Claude's Workspace/e4b-npu-crack/src/dgc0_survey.py` (reuses `dgc0_walk.py`; header + DWS0 graph only).
Inputs:
- G3 Gemma3-1B (ours)
- G4 Gemma3-1B (ours, published)
- G4 Gemma4-E2B (ours)
- G5 Gemma4-E2B (Google, HF)
- G6 Gemma4-E2B (Google, HF)

## Result: one container format, versioned per generation

| | G3 (ours) | G4 (ours) | G5 (Google) | G6 (Google) |
|---|---|---|---|---|
| DGC0 → DWS0 graph `main`, offload op + barrier | ✓ | ✓ | ✓ | ✓ |
| DGC0 **version** | 5 | 5 | **6** | **7** |
| chip tag | `rio_a0` | `rio_a0` | `buenos_b0` | `santafe_a0` |
| fw_build | 0xFFFFFFFF | 915932825 (E2B) / 0xFFFFFFFF (Gemma3) | 937170865 | 957959869 / 937170865 / 0xFFFFFFFF (mixed per block) |
| instruction groups | many `main_STAND_ALONE_inst_Group_*` (78–254 per DGC) | same | **one** `TPUOffloadFunc_STAND_ALONE_inst_Group` | same as G5 |
| `dive_model_info`, `dive_scratch_N` | — | — | **every DGC** | **every DGC** |
| `dive_vm_ir_Group` + `interpreter_Group` | — | — | drafter, vision adapter, audio adapter | same blocks |

- **G3 = G4 format.** Our G3 Gemma3 compile even carries the `rio_a0` tag and DGC0 version 5. That's consistent with the earlier "G3 vs G4 DGCs differ by 19 bytes" finding.
- **G5 ≈ G6.** The opcodes are identical (`0x37c02`/`0x34c02` prefill/decode `fn_N`, `0x6402` vision, `0xd002` drafter, `0x5802` audio, `0x2407` barrier), and so are the port names and block split. The differences are the version number (6 → 7), the chip tag, and the parameter-group counts: the G6 vision encoder has 35 groups vs 19, and prefill/decode has 2 vs 3.
- **What's new on G5/G6 is DIVE.** Every DGC gets `dive_model_info` and a `dive_scratch` buffer. Blocks with non-matmul control logic (drafter, adapters) also carry a `dive_vm_ir` group plus an `interpreter` group. So on G5/G6 the DIVE side is **VM IR + an interpreter shipped inside the blob**.
  - The interpreter is most likely the RISC-V program that the compiler builds with clang + ld.lld. That's the step that fails for us without the riscv64 sysroot.
  - This means both earlier claims hold: the code the DIVE cores run is a native RISC-V interpreter, and the model logic is VM IR bytecode.
- **G5 prefill/decode blocks have no `dive_vm_ir`.** They are a TPU instruction stream plus DIVE bookkeeping only. That's consistent with the user's report that a G5 prefill runs on G4, while the DIVE-using blocks (drafter, adapters) would not.

## Implications for "prove G6 DGC0"
1. Our parser already reads G6 DGC0s, because the container is the same. Only the version, chip tag and DIVE groups differ.
2. Our G5/G6 compile failure sits exactly at the part that's new: the DIVE interpreter/IR build that needs the RISC-V sysroot.
3. Known-answer target: compile Gemma4-E2B for G6 ourselves and diff it against this bundle and the Nano 4 `/intelligence` set from the kodiak image.
