# Unleashing Unlocked RTX 4090 (SM89) 660 TFLOPS FP8 Compute for Hy4-Flash (V2)

This guide documents the **2026-12-16 V2 ULTIMATE** kernel & graph upgrades in `flare-hy4flash-sm89`, designed specifically to convert **RTX 4090 (AD102 / SM89)** hardware FP8 Tensor Core throughput (especially on [`gpu-unlock-ada`](https://github.com/JustAResearcher/gpu-unlock-ada)-unlocked 4090s with **660 TFLOPS FP8**, as well as stock 4090s with 330 TFLOPS FP8 vs 165 TFLOPS BF16) into real end-to-end Prefill, Decode, KV-capacity, and multi-image Vision gains.

---

## 1. Why Stock Flare SM89 Only Captured 10–20% of Unlocked 660 TFLOPS

When AD102's factory half-rate `fmla32` fuse is unlocked via `gpu-unlock-ada`, standalone GEMM throughput jumps from `~304–343 TFLOPS` → **`~475–527 TFLOPS`** (`1.53×–1.63×`), yet naive end-to-end inference only gains ~10–20% on Prefill and ~0% on Decode:

1. **Decode is GDDR6X memory-bandwidth bound (`1,008 GB/s`)**: Tensor Core FLOPS doubling does not speed up low-M GEMV. Decode speed requires reducing weight bytes read (e.g., lossless BF16 decode packing, removing UE8M0 scale bitcast overhead) and hiding kernel launch latency via `speculative1x3` DAG overlap.
2. **Dense Prefill projections stayed on BF16 / W8A16**: Both BF16 projections (`o_proj`, `gate_proj`, `q_b`, `shared_down`) and MXFP8 projections (`qkv_a`, `down_proj`, `shared_gate_up`) dequantized to BF16 Tensor Cores instead of feeding FP8 Tensor Cores (`m16n8k32`).
3. **TP4 FP8 MoE Prefill used BF16 MMA + `tl.atomic_add`**: Original `sm89_fp8_moe.py` ran only `~90 TFLOPS` (`5.04 ms/layer`, **`207 ms / 8K chunk`** across 41 layers) due to BF16 dequant + severe L2 FP32 atomic contention across `131,072` routes (`M=8192, topk=16`).
4. **Not every Prefill op benefits from FP8 (verified via isolated microbenchmarks)**:
   - SWA MLA FP8 QK+PV (`0.905 ms` vs `0.858 ms` BF16): register/SMEM bound → **kept BF16**.
   - `BatchedUnquantizedProjection` (`kv_b`): already at 84%–92% DRAM bandwidth roof in BF16 (`1.01×–1.06×` fused FP8) → **kept BF16**.

---

## 2. Three V2 Engineering Pillars

### Pillar 1: Prefill-Only Hybrid FP8 Dense V2 (`SM89_PREFILL_FP8_DENSE=1`)
Implemented in [`sm89_prefill_fp8_dense.py`](../kernels/sm89_prefill_fp8_dense.py) + [`hyperflare-recipes-sm89-v2-fp8-unlock.patch`](../patches/hyperflare-recipes-sm89-v2-fp8-unlock.patch):
- **Single-pass vectorized rowwise quantizers** (`K <= 8192`) for both BF16 and MXFP8 weights (eliminating the second DRAM read).
- **Hybrid precision router**:
  - `K >= 3072, N >= 1536` (`o_proj`, `gate_proj`, `qkv_a`, `down_proj`, `shared_gate_up`) → **`torch._scaled_mm` cuBLASLt FP8 (`use_fast_accum=True`, `out=out`)** (`1.68×–1.87×`, `cos >= 0.9992`).
  - `K < 3072` (`q_b`, `shared_down`, `up_proj`) → **Triton K=128 FP8 GEMM (full FP32 accumulation)** (`1.26×` on `shared_down` after lowering BF16 threshold `14G → 9G`).
- **Zero-leak traced scratch buffers (`mutates_args`)**: Temporary `aq/as_/wq/ws/out` tensors are allocated outside `@torch.library.custom_op` so TorchInductor reuses them across all layers (reclaiming `334 MiB/GPU` vs V1).

### Pillar 2: In-Place `MXFP8 K/32 → K=128` Repack + W8A8 NoAtomic MoE (`SM89_PREFILL_FP8_MOE=1`)
Implemented in [`sm89_fp8_moe.py`](../kernels/sm89_fp8_moe.py) + `weights.py` hook:
- **Zero extra weight VRAM**: `[E, R, K//32] uint8` (MXFP8 UE8M0) and `[E, R, K//128] float32` have the **exact same byte size**. Repacking in-place right after `moe.prepare_weights(...)` keeps `data_ptr()` untouched and matches upstream `128×128` FP8 checkpoint accuracy (`w13 cos = 0.999709`, `w2 cos = 0.999711` on real Hy4 Layer 1 weights).
- **Full `BLOCK_K=128` W8A8 FP8 Tensor Core + NoAtomic `y_route` reduction**:
  - Avoids the 3× DRAM overfetch of `BLOCK_K=32` (`3.67 ms/L` → **`2.48 ms/L`**).
  - Eliminates FP32 `tl.atomic_add` contention via a traced, 41-layer-reused `y_route` buffer (`+142 MiB` net graph pool delta).
  - Real Hy4 Layer 1 microbenchmark (`M=8192, E=512, topk=16, H=1536, I=384`): **`5.041 ms/L → 2.481 ms/L` (`2.03×`, `-105 ms / 8K chunk`, `cos = 0.99827`)**; all buckets `M=128..4096` accelerate **`1.54×–1.66×`**.
- **Cleaner K=128 Decode**: Direct decode kernels read FP32 scales directly (zero UE8M0 shift/bitcast, 4× fewer scale multiplies).

### Pillar 3: 27-Block Double-Buffered Vision DMA Prefetch (TP4 & TP2)
Implemented in [`optimize_tp4_core.py`](../scripts/optimize_tp4_core.py) + [`generate_tp4_placement.py`](../scripts/generate_tp4_placement.py) (`--profile v2-dma`):
- Injects 27 CUDA Graph `memcpy` nodes (`w_arena -> scratch_pool[end-66M..end-2M]`, alternating two 32 MiB buffers) so DMA of Vision block `j` overlaps GPU compute of block `j-1`.
- Offloading all **890 MiB** of Vision weights to host RAM simultaneously:
  1. Reclaims and **surpasses** original TP4 KV capacity: `578.6K / 607.2K` → **`661,504 KV`** (`+54.3K` over `0949-opt`!).
  2. Accelerates **6× `1024×1024` multi-image Vision by 5.57×**: `14.50s` (464 MiB zero-copy) → **`2.605s` (`0.434s/image`)**!

---

## 3. End-to-End V2 Verified Results (450W RTX 4090 48G SM89)

| Profile | Baseline (Pre-V2) | **V2 ULTIMATE** | Delta |
|---|---:|---:|---:|
| **TP2 FP4 Prefill (16K–50K / 100K / 197K)** | `8,409–8,744` / `~8,500` / `~8,300` | **`10,023–10,140`** / **`10,008`** / **`9,680 tok/s`** | **+16%–18% (>10K)** |
| **TP2 FP4 Decode (`spec1x3` / code)** | `~16.2 ms` / `~145 tok/s` | **`14.72 ms`** / **`173.7 tok/s`** | **-9% step time** |
| **TP4 FP8 Prefill (12K / 30K / 60K / 120K / 220K)** | `10,026` / `10,190` / `10,370` / `10,293` / `10,035` | **`12,034`** / **`13,030`** / **`13,166`** / **`12,846`** / **`12,412 tok/s`** | **+20% ~ +28%** |
| **TP4 FP8 Peak 36K / 291K Prefill** | Peak `10,584 tok/s` | **`13,301.5`** / **`12,207.1 tok/s`** (`23.86s` for 291K) | **+25.7% peak** |
| **TP4 FP8 GPU KV Capacity** | `607,232` (`fast-vision-600k`) | **`661,504`** (`v2-dma`, 262 snapshot slots) | **+54,272 KV (+8.9%)** |
| **TP4 FP8 Multi-Image Vision (1 / 2 / 5 / 6 × `1024²`)** | 2-img `~1.0s` (464M no-DMA: 6-img `14.50s`) | **`0.51s` / `0.93s` / `2.17s` / `2.60s`** (`0.43s/img`) | **5.57× faster** |

> **Important Tip**: Always use an isolated `forwards/` directory inside `kernel_cache` (while symlinking `b12x`, `flashinfer`, `triton`) whenever toggling `SM89_PREFILL_FP8_DENSE` or `SM89_PREFILL_FP8_MOE` so `ignition export` never hits stale compiled forwards from a previous build.
