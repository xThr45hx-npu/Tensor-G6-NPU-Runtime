# DGC Binary Format — Reverse Engineered

**Date:** 2026-05-02
**Sample:** `cache_files/nnapi_cache_infer_npu/AGPACEOAKIBLFMHLJENCDNGBMNCIPNFLCEGHDJOLEHEKKCIGNGGBKNFKCDIEBDGB10` (68,893,560 bytes — Gemma3 NNAPI cache, partition 0)
**Phone equivalent:** `/data/local/tmp/captured_dgc_fd17_68891520.bin` (68,891,520 bytes — pure unwrapped DGC, 2040 bytes shorter)

---

## File layout (the wrapped cache form)

```
0x0000 .. 0x004B    NNAPI cache wrapper (76 bytes)
                    - 0x0000: u32  = 0x44 (header size?)
                    - 0x0004: protobuf-style fields:
                         field 1: length-prefixed string "zpr_tpu_20251124.0.0"
                         field 2: 32-byte payload (signature/hash)
                    - 0x0034: more protobuf footer

0x004C .. 0x004F    u32 LE = 0x0EE8 (3816)        ← root_offset to FlatBuffer root table
0x0050 .. 0x0053    "DGC0"                         ← FlatBuffer file_identifier

0x0054 .. 0x0F1B    zeros (padding to align FlatBuffer schema region)

0x0F1C .. 0x0F1F    vtable: size=0x14 (20), inline_data_size=0x28 (40), 8 fields
0x0F20 .. 0x0F2F    8 × u16 field offsets: {0x04, 0x08, 0x00, 0x0C, 0x18, 0x20, 0x10, 0x14}

0x0F30 .. 0x0F57    Root table (40 bytes):
    +0x00 (0x0F30): i32 = 0x14  ← back-offset to vtable (-20 = 0x0F1C)  ✓
    +0x04 (0x0F34): u32 = 0x8D0  (2256)                    [field 0: ?]
    +0x08 (0x0F38): u32 = 0x10C  (268)                     [field 1: ?]
    +0x0C (0x0F3C): u32 = 5                                [field 3: small int — version?]
    +0x10 (0x0F40): u32 = 0x40   (offset to ?)             [field 6: ?]
    +0x14 (0x0F44): u32 = 0x14   ← OFFSET TO SUBGRAPH VECTOR (relative to slot)
    +0x18 (0x0F48): 16 bytes hash (0x7B6A1672 0x49F80ED3 0x31D8CD5B 0x00000000)  [field 4: SHA-128 fingerprint]
    +0x20 (0x0F50): u32 = ?                                [field 5: ?]

0x0F58 .. 0x0F5B    u32 LE = 8        ← subgraph vector length
0x0F5C .. 0x0F7B    8 × u32 slot offsets, each relative to its own slot:
    slot[0] @ 0x0F5C: rel=0xD0 → table @ 0x102C  (subgraph 0)
    slot[1] @ 0x0F60: rel=0xAC → table @ 0x100C  (subgraph 1)
    slot[2] @ 0x0F64: rel=0x90 → table @ 0x0FF4  (subgraph 2)
    slot[3] @ 0x0F68: rel=0x74 → table @ 0x0FDC  (subgraph 3)
    slot[4] @ 0x0F6C: rel=0x58 → table @ 0x0FC4  (subgraph 4)
    slot[5] @ 0x0F70: rel=0x3C → table @ 0x0FAC  (subgraph 5)
    slot[6] @ 0x0F74: rel=0x20 → table @ 0x0F94  (subgraph 6)
    slot[7] @ 0x0F78: rel=0x04 → table @ 0x0F7C  (subgraph 7)

0x0F7C .. 0x102B    Subgraph entry tables (all share vtable at 0x1024):
    Per-entry layout:  i32 back_offset + u64 file_offset + u64 size = 24 bytes

    Vtable @ 0x1024:
      vtable_size=0x08, inline_data_size=0x18 (24), 2 fields
      field 0: u64 @ table+0x04   (file_offset)
      field 1: u64 @ table+0x0C   (size)
```

---

## Decoded Subgraph Index — 8 partitions, contiguous tile of binary blob

| # | file_offset (hex) | file_offset (dec) | size (hex)  | size (dec)   |
|---|-------------------|-------------------|-------------|--------------|
| 0 | 0x00003000        | 12,288            | 0x0002A600  | 173,568      |
| 1 | 0x0002D600        | 185,856           | 0x01E60440  | 31,851,072   |
| 2 | 0x01E8DA40        | 31,977,536        | 0x00025F60  | 155,488      |
| 3 | 0x01EB39C0        | 32,133,568        | 0x01E60440  | 31,851,072   |
| 4 | 0x03D13E00        | 64,061,952        | 0x00001860  | 6,240        |
| 5 | 0x03D15680        | 64,251,520        | 0x0024D880  | 2,414,720    |
| 6 | 0x03F62F00        | 66,470,656        | 0x00002C00  | 11,264       |
| 7 | 0x03F65B00        | 66,476,800        | 0x0024D880  | 2,414,720    |

- All 8 partitions tile contiguously from 0x3000 to 0x41B3380 (66,937,856 bytes).
- File total = 0x41B3B78 (68,893,560). Trailing 2,040 bytes after the last partition = NNAPI cache trailer.
- Sizes match common transformer-LLM weight bundle sizes:
  - 31.8 MB × 2  → likely Q/K and V/Out projections combined per-layer-block
  - 2.4 MB × 2  → smaller projections / attention norms
  - 173 KB / 155 KB / 11 KB / 6 KB → bootstrap / embedding-fragment / output-head

---

## What this means for WORK_SUBMIT replay

Production HAL submits ONE workload that points at NPU device addr 0xFFEFF000 with size 0x80. That 0x80 bytes is a **command descriptor** at the base of the mapped dmabuf — NOT one of the subgraph offsets. The NPU silicon (or its kernel firmware) presumably:

1. Reads the 0x80-byte descriptor at base+0 of the dmabuf
2. Parses the FlatBuffer schema later in the buffer (starting at 0x0F1C)
3. Loads each subgraph from its (offset, size) into NPU SRAM via DMA
4. Executes the program

Therefore, raw replay of "addr=base+0, size=0x80" has been correct in v22-v25. The reason output stays zero must be one of:
- (a) The 48-byte cmd_queue entry (bytes 32-79 of WORK_SUBMIT ioctl arg) was zeros — production sets specific fields including a userspace ptr at offset 32-39.
- (b) The DGC needs an INPUT and OUTPUT buffer to be passed via the cmd_queue entry. Without them the NPU executes a no-op compute path.
- (c) Mailbox/sof_cmd_queue indices need to advance — the production trace shows incrementing counters at byte 44-45.

## Hypothesis for v26

Replay the FULL 80 bytes from the production trace, preserving bytes 32-79 unchanged for those entries that don't contain unmappable userspace pointers. For entries with userspace ptrs at byte 32 (like submit 0's `0x729d9ec000`), substitute with the userspace addr of an output dmabuf we've allocated.
