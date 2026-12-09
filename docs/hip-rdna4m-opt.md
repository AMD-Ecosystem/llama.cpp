# HIP RDNA4_M (`gfx117x`) Prefill, MMVQ & Speculative Decode Optimization Guide

This document describes the **HIP RDNA4_M (`gfx1170` / `gfx1171`) Prefill, Single/Multi-Column MMVQ, and Speculative Decode optimization suite** for AMD RDNA4_M APUs (Wave32, `128 KiB/WGP` LDS, `16x16x16` 128-bit WMMA, `v_dot4_i32_iu8`) and compatible AMD HIP GPUs.

The optimizations are partitioned into **four orthogonal functional groups** plus optional zero-sync ROCTx profiling markers, each independently controllable at **both compile time (CMake `-D` options)** and **runtime (environment variables, no rebuild needed)**:

| Group | Scope | Compile-Time CMake Option (Default) | **Runtime Env Var (Default)** |
| :--- | :--- | :--- | :--- |
| **Master Switch** | Governs all four RDNA4_M optimization groups | `-DGGML_HIP_RDNA4M_OPT=ON` | `GGML_HIP_RDNA4M_OPT=1` (**ON**) |
| **Group 1: Prefill** | `Q4_K/Q5_K/Q6_K` INT8 WMMA128 MMQ + `SwiGLU`/`ADD` fusion + `GDN WMMA` + dual-pointer `SSM_CONV` (+ multi-slot `SET_ROWS`) fusion | `-DGGML_HIP_RDNA4M_OPT_PREFILL=ON` | `GGML_HIP_RDNA4M_OPT_PREFILL=1` (**ON**) |
| **Group 2: Single-Column ($N=1$) MMVQ** | 2-stage VGPR double-buffered Wave32 `MMVQ` (`Q4_K/Q5_K` `VDR=4`, `Q6_K` `VDR=2`) + `Bias`/`GLU` fusion | `-DGGML_HIP_RDNA4M_OPT_MMVQ=ON` | `GGML_HIP_RDNA4M_OPT_MMVQ=1` (**ON**) |
| **Group 3: Multi-Column ($N=2\dots 8$) Envelope** | LDS-staged multi-column `MMVQ` + multi-col `GLU`/`ADD` fusion + $N=5$ `MMQ J=16` crossover + prefill (`n_tokens > K`) rollback snapshot trimming | `-DGGML_HIP_RDNA4M_OPT_MMVQ_MC=ON` | `GGML_HIP_RDNA4M_OPT_MMVQ_MC=1` (**ON**) |
| **Group 4: Model-Free N-Gram Speculative** | On-device GDN `n_rs_seq` rollback (`<= 16`) for `ngram-*` + `llama-server` auto `ngram-cache` (`n_parallel=1`) + host cache cap | `-DGGML_HIP_RDNA4M_OPT_SPEC=ON` | `GGML_HIP_RDNA4M_OPT_SPEC=0` (**OFF**) |
| **ROCTx Profiling** | Zero-sync ROCTx graph/op/fusion JSON markers for `rocprofv3` | `-DGGML_HIP_ROCTX=ON` | `GGML_ROCTX_PROFILE=0` (**OFF**) |

---

## 1. Technical Overview

### Group 1: Prefill & Recurrent State Optimizations (`GGML_HIP_RDNA4M_OPT_PREFILL`)
1. **`Q4_K` / `Q5_K` INT8 WMMA128 `PairMad24` (`mmq-rdna4m.cuh`)**: `ColOuter` L2-resident grid scheduling pins `J=128` activation tiles inside L2, paired with bank-conflict-free LDS layouts, hoisted zero-point terms, `v_mad_i32_i24` sub-block accumulation, `J = 128/64/32/16` tail tiles, and fused `Gate + Up + SwiGLU` epilogues.
2. **`Q6_K` Symmetric INT8 WMMA128 `QuadMad24` (`mmq-rdna4m-q6k.cuh`)**: Exploits symmetric `q6 - 32` encoding to omit `sums[16]`, preserving `4 WG/WGP` occupancy (`32,608 B <= 32 KiB`) and avoiding `hipBLAS` cold-start overhead.
3. **Graph-Level `MUL_MAT + ADD` Residual Fusion (`ggml-cuda.cu`, `mmq.cu`)**: Accumulates contiguous FP32 residual tensors directly in the `MMQ` epilogue.
4. **Wave32 WMMA128 `Gated Delta Net` (`gated-delta-net-mma-rdna4m.cuh`)**: `16x16x16` BF16 WMMA with `bf162` XOR-swizzled LDS, packed 32-bit `store_transposed` (`store2`), LDS-only chunk barriers (`s_waitcnt lgkmcnt(0); s_barrier`), and `SPLIT_PROJECTION` overlap (`0` VGPR spills).
5. **Dual-Pointer `CONCAT + CPY / SET_ROWS + SSM_CONV (+ Bias + SiLU)` Fusion (`ssm-conv.cu`, `ggml-cuda.cu`)**: Safe node rotation and single-pass dual-pointer convolution eliminating non-contiguous `CONCAT` copies on prefill (`CPY`), plus compile-time `multi_slot` specialization fusing the 6-node recurrent rollback subgraph (`CONCAT + ARANGE + SCALE + CAST + VIEW + SET_ROWS`) when `n_tokens <= K` (e.g., MTP / speculative verification).

### Group 2: Single-Column ($N=1$) Decode MMVQ (`GGML_HIP_RDNA4M_OPT_MMVQ`)
- Dedicated Wave32 `rdna4m_mmvq_q45k_vdr4` (`Q4_K`/`Q5_K`) and `rdna4m_mmvq_q6k_vdr2` (`Q6_K`) kernels for single-token decoding (`ncols_dst == 1`):
  - 16B-aligned `global_load_b128` weight loads, 4-lane quad DPP broadcasts (`__builtin_amdgcn_mov_dpp`), 2-instruction `v_perm_b32` scale unpacking, and unsigned `v_dot4_i32_iu8` dot products.
  - 2-stage ping-pong VGPR software pipelining (`0 B` LDS, `VGPR <= 128` across all 15 single-column kernels, `0` spills) with compile-time `NONE` / `BIAS` / `GATE_UP` specialization.

### Group 3: Multi-Column ($N=2\dots 8$) Envelope & Rollback Trim (`GGML_HIP_RDNA4M_OPT_MMVQ_MC`)
- **LDS-Staged Multi-Column MMVQ (`rdna4m_mmvq_q45k_mc_vdr4`, `rdna4m_mmvq_q6k_mc_vdr2`)**: Stages `Q8_1` `y` activations cooperatively in bank-conflict-free LDS with exact `int32` pre-reductions while keeping double-buffered DDR5 weight loads in flight across barriers (`0` VGPR spills across all 63 multi-column instances), paired with multi-column `Gate+Up+GLU` and `MUL_MAT+ADD` graph fusions.
- **$N = 5$ Step-Latency Crossover**: Dispatches $N=2\dots 4$ to `rdna4m_mmvq_mc` and switches to INT8 WMMA128 `MMQ J_TILE=16` at $N \ge 5$ when Group 1 `MMQ` is active (falls back to `rdna4m_mmvq_mc` across $N=2\dots 8$ if Group 1 is disabled).
- **Prefill (`n_tokens > K`) Rollback Snapshot Trimming**: Writes only slot 0 on prefill ubatches where `n_tokens > K` so neural MTP (`--spec-type draft-mtp`) and speculative verification preserve full prefill `GATED_DELTA_NET + CPY` and `CONCAT + CPY + SSM_CONV` fusions with 0% prefill regression.

### Group 4: Opt-In Model-Free N-Gram Speculative Decode (`GGML_HIP_RDNA4M_OPT_SPEC`, Runtime Default OFF)
- **Zero-Copy On-Device Recurrent Rollback (`n_rs_seq <= 16`)**: Allocates bounded GPU recurrent state snapshot slots for model-free `ngram-*` modes (`COMMON_CONTEXT_SEQ_RM_TYPE_RS`) without CPU state checkpointing or replay.
- **Zero-Flag `llama-server` Activation & Memory Cap**: Setting `GGML_HIP_RDNA4M_OPT_SPEC=1` at runtime auto-enables `ngram-cache` with `n_parallel = 1` (unless `-np N` is explicitly passed) and caps `ngram_cache_context` at `262,144` unique entries (`~25 MiB` host RAM, overridable via `GGML_HIP_RDNA4M_NGRAM_MAX`).

---

## 2. Build & Runtime Switch Usage

### 1. CMake Build-Time Configuration

Default build (all four groups + ROCTx compiled in; Groups 1–3 active by default, Group 4 & ROCTx off at runtime until enabled via env var):
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DLLAMA_CURL=OFF
cmake --build build --target llama-bench llama-server llama-speculative-simple test-backend-ops -j"$(nproc)"
```

Compile-time group stripping (`0` binary size for disabled groups):
```bash
# Strip Group 4 (model-free ngram speculative policy) at build time
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_SPEC=OFF

# Strip Group 3 (multi-column N=2..8 MMVQ & snapshot trim)
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_MMVQ_MC=OFF

# Strip Group 1 (Prefill optimizations)
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_PREFILL=OFF

# Strip Group 2 (N=1 MMVQ decode kernels)
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT_MMVQ=OFF

# Disable all RDNA4_M optimizations at compile time
cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1171 -DGGML_HIP_RDNA4M_OPT=OFF
```
> Cross-GPU override: enabled automatically on `gfx117x` (`RDNA4_M`). To enable compatible paths on other RDNA3/RDNA4 HIP GPUs, pass `-DGGML_HIP_RDNA4M_OPT_ALL_TARGETS=ON` at build time or set `GGML_HIP_RDNA4M_OPT_FORCE=1` at runtime.

### 2. Runtime Environment Toggles (No Rebuild Required)

```bash
# Default mode (Prefill + N=1 MMVQ + Multi-column envelope ON; N-gram spec OFF):
./build/bin/llama-server -m Qwen3.5-9B-Q4_K_M.gguf -c 8192 -ngl 99

# Neural MTP speculative decoding (uses Group 3 LDS multi-column MMVQ + multi-slot SSM_CONV automatically):
./build/bin/llama-server -m Qwen3.5-9B-Q4_K_M-mtp.gguf -c 8192 -ngl 99 --spec-type draft-mtp

# Enable Group 4 (opt-in model-free ngram-cache speculative decoding):
GGML_HIP_RDNA4M_OPT_SPEC=1 ./build/bin/llama-server -m Qwen3.5-9B-Q4_K_M.gguf -c 8192 -ngl 99

# Disable all RDNA4_M optimizations (stock baseline for A/B comparison):
GGML_HIP_RDNA4M_OPT=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 128 -ngl 99

# Toggle individual groups for A/B testing:
GGML_HIP_RDNA4M_OPT_PREFILL=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 128 -ngl 99
GGML_HIP_RDNA4M_OPT_MMVQ=0    ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 128 -ngl 99
GGML_HIP_RDNA4M_OPT_MMVQ_MC=0 ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 2,4,8 -n 0 -ngl 99

# Enable zero-sync ROCTx markers under rocprofv3:
GGML_ROCTX_PROFILE=1 rocprofv3 --marker-trace --kernel-trace -- ./build/bin/llama-bench -m Qwen3.5-9B-Q4_K_M.gguf -p 512 -n 32 -ngl 99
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

### `llama-bench` (`-b 2048 -ub 512 -t 8 -ngl 99 -fa 1 -r 3`)

| Group | Workload | Stock Baseline (`OPT=0`) | **RDNA4_M Opt (`OPT=1`)** | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Group 1: Prefill** | `pp143` / `pp512` / `pp2048` | `234.94` / `268.15` / `253.49 tok/s` | **`289.84` / `340.08` / `337.94 tok/s`** | **`+23.4%` / `+26.8%` / `+33.3%`** |
| **Group 2: Decode ($N=1$)** | `tg32` / `tg128` | `11.93` / `12.02 tok/s` | **`15.12` / `15.15 tok/s`** | **`+26.7%` / `+26.0%`** |
| **Group 3: Multi-Column ($N=2\dots 8$)** | `pp2` / `pp3` / `pp4` / `pp8` | `16.37` / `21.79` / `23.69` / `27.98 tok/s` | **`24.42` / `40.00` / `48.00` / `69.86 tok/s`** | **`+49.2%` / `+83.6%` / `+102.6%` / `+149.7%`** |

### `llama-server` End-to-End (`-c 8192 -ngl 99`)

| Mode | Model & Flags | Prefill (`1.7k–7.0k` tok) | Decode (`TG`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Default (`SPEC=0`)** | `Qwen3.5-9B-Q4_K_M.gguf` | **`321.5–329.3 tok/s`** | **`14.3–15.0 tok/s`** | `n_parallel=4`, standard decode |
| **Neural MTP (`SPEC=0`)** | `Qwen3.5-9B-Q4_K_M-mtp.gguf --spec-type draft-mtp -np 1` | **`311.7–315.6 tok/s`** (vs `223.8` stock) | **`18.3–21.9 tok/s`** (vs `10.9–13.7` stock) | **`+59.6%–+61.6%`** decode, `9.7x` faster 1st-req TTFT |
| **Opt-In N-Gram (`SPEC=1`)** | `GGML_HIP_RDNA4M_OPT_SPEC=1` (`Qwen3.5-9B-Q4_K_M.gguf`) | **`319.8–331.3 tok/s`** (`0%` regression) | **`26.1–58.5 tok/s`** (`49.5–52.7` on code refactor) | **`1.8x–3.9x`** model-free speedup (`+0 B` draft weights) |
