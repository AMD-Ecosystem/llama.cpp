# HIP RDNA4_M (`gfx117x`) Prefill & MMVQ Optimization Guide

This document describes the operator-level **HIP RDNA4_M (`gfx1170` / `gfx1171`) Prefill and MMVQ optimization suite** for AMD RDNA4_M APUs (Wave32, `128 KiB/WGP` LDS, `16x16x16` 128-bit WMMA, `v_dot4_i32_iu8`) and compatible AMD HIP GPUs.

The optimizations are partitioned into **three orthogonal operator groups**, each independently controllable at **both compile time (CMake `-D` options)** and **runtime (environment variables, no rebuild needed)**:

| Group | Scope | Compile-Time CMake Option (Default) | **Runtime Env Var (Default)** |
| :--- | :--- | :--- | :--- |
| **Master Switch** | Governs all three optimization groups | `-DGGML_HIP_RDNA4M_OPT=ON` | `GGML_HIP_RDNA4M_OPT=1` (**ON**) |
| **Group 1: Prefill** | `Q4_K/Q5_K/Q6_K` INT8 WMMA128 MMQ + `SwiGLU`/`ADD` fusion + `GDN WMMA` + dual-pointer `SSM_CONV` fusion | `-DGGML_HIP_RDNA4M_OPT_PREFILL=ON` | `GGML_HIP_RDNA4M_OPT_PREFILL=1` (**ON**) |
| **Group 2: Single-Column ($N=1$) MMVQ** | 2-stage VGPR double-buffered Wave32 `MMVQ` (`Q4_K/Q5_K` `VDR=4`, `Q6_K` `VDR=2`) + `Bias`/`GLU` fusion | `-DGGML_HIP_RDNA4M_OPT_MMVQ=ON` | `GGML_HIP_RDNA4M_OPT_MMVQ=1` (**ON**) |
| **Group 3: Multi-Column ($N=2\dots 8$) MMVQ** | Unpack-Once multi-column `MMVQ` + multi-column `GLU`/`ADD` fusion + $N=5$ `MMQ J=16` crossover | `-DGGML_HIP_RDNA4M_OPT_MMVQ_MC=ON` | `GGML_HIP_RDNA4M_OPT_MMVQ_MC=1` (**ON**) |

---

## 1. Technical Overview

### Group 1: Prefill Optimizations (`GGML_HIP_RDNA4M_OPT_PREFILL`)
1. **`Q4_K` / `Q5_K` INT8 WMMA128 `PairMad24` (`mmq-rdna4m.cuh`)**: `ColOuter` L2-resident grid scheduling pins `J=128` activation tiles inside L2, paired with bank-conflict-free LDS layouts, hoisted zero-point terms, `v_mad_i32_i24` sub-block accumulation, `J = 128/64/32/16` tail tiles, and fused `Gate + Up + SwiGLU` epilogues.
2. **`Q6_K` Symmetric INT8 WMMA128 `QuadMad24` (`mmq-rdna4m-q6k.cuh`)**: Exploits symmetric `q6 - 32` encoding to omit `sums[16]`, preserving `4 WG/WGP` occupancy (`32,608 B <= 32 KiB`) and avoiding `hipBLAS` cold-start overhead.
3. **Graph-Level `MUL_MAT + ADD` Residual Fusion (`ggml-cuda.cu`, `mmq.cu`)**: Accumulates contiguous FP32 residual tensors directly in the `MMQ` epilogue.
4. **Wave32 WMMA128 `Gated Delta Net` (`gated-delta-net-mma-rdna4m.cuh`)**: `16x16x16` BF16 WMMA with `bf162` XOR-swizzled LDS and `SPLIT_PROJECTION` overlap (`0` VGPR spills).
5. **Dual-Pointer `CONCAT + CPY + SSM_CONV (+ Bias + SiLU)` Fusion (`ssm-conv.cu`, `ggml-cuda.cu`)**: Safe node rotation and single-pass dual-pointer convolution eliminating non-contiguous `CONCAT` copies.

### Group 2: Single-Column ($N=1$) Decode MMVQ (`GGML_HIP_RDNA4M_OPT_MMVQ`)
- Dedicated Wave32 `rdna4m_mmvq_q45k_vdr4` (`Q4_K`/`Q5_K`) and `rdna4m_mmvq_q6k_vdr2` (`Q6_K`) kernels for single-token decoding (`ncols_dst == 1`):
  - 16B-aligned `global_load_b128` weight loads, 4-lane quad DPP broadcasts (`__builtin_amdgcn_mov_dpp`), 2-instruction `v_perm_b32` scale unpacking, and unsigned `v_dot4_i32_iu8` dot products.
  - 2-stage ping-pong VGPR software pipelining (`0 B` LDS, `VGPR <= 128` across all 15 single-column kernels, `0` spills) with compile-time `NONE` / `BIAS` / `GATE_UP` specialization.

### Group 3: Multi-Column ($N=2\dots 8$) MMVQ & Crossover (`GGML_HIP_RDNA4M_OPT_MMVQ_MC`)
- **Unpack-Once Multi-Column MMVQ (`rdna4m_mmvq_q45k_mc_vdr4`, `rdna4m_mmvq_q6k_mc_vdr2`)**: Reads and unpacks each quantized weight block once in registers and sweeps across $N=2\dots 8$ `Q8_1` activation columns (`VGPR <= 128`, `0` spills across all 63 multi-column instances), with multi-column `Gate+Up+GLU` and `MUL_MAT+ADD` graph fusions.
- **$N = 5$ Step-Latency Crossover**: Dispatches $N=2\dots 4$ to `rdna4m_mmvq_mc` and switches to INT8 WMMA128 `MMQ J_TILE=16` at $N \ge 5$ when Group 1 `MMQ` is active (falls back to `rdna4m_mmvq_mc` across $N=2\dots 8$ if Group 1 is disabled).

---

## 2. Build & Runtime Switch Usage

### 1. CMake Build-Time Configuration

Default build (all three operator groups compiled in and enabled):
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DLLAMA_CURL=OFF
cmake --build build --target llama-bench llama-server test-backend-ops -j"$(nproc)"
```

Compile-time group stripping (`0` binary size for disabled groups):
```bash
# Strip multi-column (N=2..8) MMVQ kernels; compile only Prefill + N=1 MMVQ
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_MMVQ_MC=OFF

# Strip Prefill optimizations; compile only MMVQ decode optimizations
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_PREFILL=OFF

# Strip N=1 MMVQ decode kernels
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_MMVQ=OFF

# Disable all RDNA4_M optimizations at compile time
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT=OFF
```
> Cross-GPU override: enabled automatically on `gfx117x` (`RDNA4_M`). To enable compatible paths on other RDNA3/RDNA4 HIP GPUs, pass `-DGGML_HIP_RDNA4M_OPT_ALL_TARGETS=ON` at build time or set `GGML_HIP_RDNA4M_OPT_FORCE=1` at runtime.

### 2. Runtime Environment Toggles (No Rebuild Required)

```bash
# Disable all RDNA4_M optimizations (stock baseline):
GGML_HIP_RDNA4M_OPT=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 128 -ngl 99

# Disable only Group 1 (Prefill), keeping MMVQ decode optimizations enabled:
GGML_HIP_RDNA4M_OPT_PREFILL=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 128 -ngl 99

# Disable only Group 2 (N=1 MMVQ), keeping Prefill optimizations enabled:
GGML_HIP_RDNA4M_OPT_MMVQ=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 128 -ngl 99

# Disable only Group 3 (Multi-column N=2..8 MMVQ & N=5 crossover):
GGML_HIP_RDNA4M_OPT_MMVQ_MC=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 2,4,8 -n 0 -ngl 99
```

#### Fine-Grained Group 1 (Prefill) Sub-Toggles (default `1` when `GGML_HIP_RDNA4M_OPT_PREFILL=1`)
- `GGML_HIP_RDNA4M_MMQ=0/1`: Toggle `Q4_K/Q5_K/Q6_K` INT8 WMMA128 MMQ path
- `GGML_HIP_RDNA4M_Q6K=0/1`: Toggle `Q6_K` symmetric `QuadMad24` WMMA path
- `GGML_HIP_RDNA4M_FUSE=0/1`: Toggle `Gate + Up + SwiGLU` MMQ fusion
- `GGML_HIP_RDNA4M_RES_ADD=0/1`: Toggle `MUL_MAT + ADD` residual MMQ fusion
- `GGML_HIP_RDNA4M_GDN_MMA=0/1` (`GGML_HIP_RDNA4M_GDN_MMA_MIN_TOK=64`, `GGML_HIP_RDNA4M_GDN_MMA_SLICE=64|32`): Toggle Wave32 `GDN WMMA`
- `GGML_HIP_RDNA4M_SSM_CONV_FUSE=0/1`: Toggle dual-pointer `CONCAT + CPY + SSM_CONV` fusion

---

## 3. Measured Performance (`gfx1171`, `Qwen3.5-9B-Q4_K_M`, `b12613`)

| Group | `llama-bench` Workload | Stock Baseline (`OPT=0`) | **RDNA4_M Opt (`OPT=1`)** | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Group 1: Prefill** | `pp143` / `pp512` / `pp2048` | `234.60` / `266.66` / `258.13 tok/s` | **`289.81` / `341.08` / `337.70 tok/s`** | **`+23.5%` / `+27.9%` / `+30.8%`** |
| **Group 2: Decode ($N=1$)** | `tg32` / `tg128` | `11.98` / `12.03 tok/s` | **`15.11` / `15.11 tok/s`** | **`+26.1%` / `+25.6%`** |
| **Group 3: Multi-Column ($N=2\dots 8$)** | `pp2` / `pp3` / `pp4` / `pp8` | `16.39` / `21.59` / `23.81` / `28.15 tok/s` | **`22.48` / `35.86` / `37.88` / `70.14 tok/s`** | **`+37.2%` / `+66.1%` / `+59.1%` / `+149.2%`** |
