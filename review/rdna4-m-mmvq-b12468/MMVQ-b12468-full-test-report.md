# RDNA4_M MMVQ decode patch: full test report on b12468 (gfx1171)

- Patch under test: `RDNA4_M-mmvq-decode-a2c942dcf.patch` (touches only `ggml/src/ggml-cuda/mmvq.cu`, +14/−2; applies cleanly to b12468 with −4/+4 line offsets)
- Baseline: llama.cpp tag **b12468** (`140a27987`, unmodified)
- What the patch does: adds a dedicated MMVQ parameter table for RDNA4_M (gfx117X). It **only affects the single-column path (`ncols_dst == 1`, i.e. single-token decode)**:
  - 2 rows per block (except NVFP4, which stays at 1 row)
  - Q6_K uses 2 warps, all other types 1 warp
  - For `ncols_dst ≥ 2` the parameters are identical to the baseline (the RDNA2 table also returns 1 warp / 1 row); `small_k` and `halve_iters` are disabled on RDNA, so they are unaffected

## 0. Summary

| Item | Result |
|---|---|
| Correctness | The upstream MUL_MAT family (5588 cases, 3 rounds) and the full test-backend-ops suite (20457 cases) **all pass** on both base and patch. |
| Known defect (must be disclosed with the PR) | In locally added "odd row count" cases, the patched build **consistently fails 24 MUL_MAT_ID cases (n=1, odd row count) + 1 fused case**; base passes all of them. With the upstream, not yet merged **PR #31333** (2-line guard fix) applied on top, everything passes. In other words, **this patch depends on #31333** (not merged in b12468). Expert matrices in real models have even row counts, so none of the tested models are affected. |
| Accuracy | Models without Q6_K weights inside the layers (Q4_0, Q1_0/Q2_0, Q2_K, Q3_K_M, IQ*, Q4_1, Q5_0/1, Q8_0, MXFP4, …) are **bit-identical** to base (KLD = 0, top-1 100%). Models with Q6_K (Q4_K_M/Q5_K_M/Q6_K, …) differ slightly because the 2-warp Q6_K changes the summation order: PPL changes by −0.12% to +0.67% (both directions, far below the PPL standard error), and the KLD is of the same order as upstream's own `-ub 1` vs `-ub 2` difference. |
| Kernel performance (n=1) | MUL_MAT (4096×14336), 27 quant types, geometric mean **×1.135** (best ×1.26 for Q8_0; NVFP4 ×1.000 as expected); MUL_MAT_ID / fused, 30 cases, **×1.184**; DeepSeek shapes, 20 cases, **×1.178**. Controls (n=2/8, MoE n=4/8, code path unchanged): **×1.002**. |
| End-to-end decode | 21 models (16 architectures), tg128 geometric mean about **+10.5%** (+1.7% to +19.3%); Llama-3.1-8B in 24 quant types **+8.7%** (+3.0% to +17.2%); 4K context +6.6% to +12.3%. Prefill (pp512) ×1.001 overall, unaffected. |
| Real use cases (llama-server) | Decode speed +3.8% to +17.8% across 9 configurations (MTP speculative decoding +1.1% to +1.5%); prompt processing unchanged. |
| Regressions | No reproducible regression. The first-pass DeepSeek-V2-Lite tg128 −3.5% did not reproduce on re-test (+5.1% / +6.6% at 4K, 5 rounds). |

## 1. Test environment

| Item | Details |
|---|---|
| Hardware | AMD APU gfx1171, (board Juniper-MDS2) |
| OS / driver | Windows 11 Pro 26200, graphics driver 32.0.33000.12027 (the driver's own HIP 10.0.3683 is **not used**), power plan Balanced (unchanged) |
| Build | ROCm SDK nightly **10.2.0a20261022** (`MDS_Venv_10.2.0a20261022-nightly-build`), AMD clang 24.0.0git; CMake + Ninja, Release, `GGML_HIP=ON`, `GPU_TARGETS=gfx1171`, everything else at upstream defaults (`GGML_HIP_GRAPHS=ON`, FA on) |
| Runtime | **ROCm SDK runtime**: the SDK's `amdhip64_7.dll` (10.0.3686), `amd_comgr.dll`, `rocm_kpack.dll` and hiprtc are copied into every bin directory; hipBLAS/rocBLAS load from the SDK `_rocm_sdk_libraries\bin`. Load paths and versions were confirmed from the process module list and cross-checked by the 44841 MiB VRAM figure (characteristic of the SDK runtime) |
| A/B setup | `bin-base` = full b12468 build; `bin-mmvq` = full copy of `bin-base` with **only the patched `ggml-hip.dll` replaced** (MD5 comparison confirms this is the only differing file); `bin-mmvqfix` = patch + #31333 (used only for the odd-row correctness tests) |

## 2. Test methods (the "Method" column in each table refers to these IDs)

General rules for all timed items:
- **No cold starts**: (1) every test item is first run once with each build as a full warm-up (model into page cache, GPU clocks up, HIP code objects loaded) and the result is discarded; (2) the tools add their own untimed warm-up (llama-bench warmup, one untimed graph per test-backend-ops case, two discarded warm-up requests after every server start); (3) before each measurement the script waits for CPU load ≤ 15%; (4) during the timing phases (06:30–19:03) **nothing else runs on the machine** (quantization, correctness and accuracy runs were scheduled before the timing phases).
- **Rounds**: 3 rounds per item in ABBA order (r1 base→patch, r2 patch→base, r3 base→patch); the **median** is reported.
- **Re-tests**: items whose spread exceeds the threshold get 2 extra rounds, at most twice (7 rounds total). Thresholds: end-to-end / server 3% (or in-run CV > 5%); kernel level 5% (10% when the median is < 100 µs). The "Rounds" column gives the actual count.

| ID | Method |
|---|---|
| **M1** Kernel level | `test-backend-ops perf -b ROCm0 -o <OP> -p <filter>`; per case 1 untimed graph + ≥1 s of back-to-back timed runs, metric us/run; each case set runs as a whole (n=1 main set, n=2/8 control set, MoE main and control sets, DeepSeek shape set) |
| **M1-ds** | Same as M1, using locally added real DeepSeek-V2-Lite decode shapes (`local-deepseek-perf-cases-b12468.diff`, local testing only, not part of the patch) |
| **M2** End-to-end | `llama-bench -m <model> -ngl 99 -fa 1 -p 0 -n 128 -d 0 -r 3 -o csv` (tg128) / `-p 512 -n 0` (pp512); each round takes the mean of 3 repetitions, the median is taken across rounds |
| **M3** Long context | Same as M2 with `-d 4096` (4096 tokens prefilled untimed, then 128 decode tokens timed) |
| **M4** Real use | `llama-server -ngl 99 -fa on -c 8192 -np 1 --cache-ram 0`, OpenAI `/v1/chat/completions`, greedy (temperature 0, top_k 1, seed 1), `ignore_eos` for a fixed output length, `cache_prompt=false`; 3 requests: chat (~700-token project intro → 256-token summary), long (~3700-token document → 128-token answer), code (short instruction → 384 tokens of code); metrics are the prompt/predicted speeds from the server `timings`; the server is restarted every round |
| **M5** MTP | Same as M4 with `Qwen3.5-9B-Q4_K_M-mtp.gguf` + `--spec-type draft-mtp --spec-draft-n-max 1` |
| **C1** | `test-backend-ops test -b ROCm0 -o "MUL_MAT.*"` (all matmul-related ops, compared against the CPU backend, random inputs every round), 3 rounds per build |
| **C2** | C1 + local odd-row cases (`local-odd-row-tail-tests-b12468.diff`: MUL_MAT with m=63/64/65 for 14 types, MUL_MAT_ID with m=63/65, fused cases with bias); base / patch / patch+#31333, 3 rounds each |
| **C3** | Full `test-backend-ops test -b ROCm0`, 1 round per build |
| **A1** Accuracy | `llama-perplexity -f wiki.test.raw -c 512 -b 512 -ub 1 --chunks N -fa on -ngl 99` (`-ub 1` sends every token through the single-column MMVQ path); base stores its logits (`--kl-divergence-base`), patch is compared token by token with `--kl-divergence`; 5 models get an extra base re-run to check determinism |
| **A2** Yardstick | KLD of the base build between `-ub 1` and `-ub 2` (upstream itself uses different kernels and summation orders for 1 vs 2 columns), used to judge the size of the patch's numerical differences |
| **Q** Quantization | Llama-3.1-8B-Instruct BF16 (unsloth) → `llama-quantize`; the imatrix is computed from Q8_0 on wiki.train (128×512 tokens) and used for every type |

## 3. Correctness

| Test | base | patch | patch + #31333 | Method |
|---|---|---|---|---|
| MUL_MAT.* (upstream cases) | 5588/5588 ×3 rounds | 5588/5588 ×3 rounds | – | C1 |
| MUL_MAT.* + odd-row cases | 5708/5708 ×3 rounds | **5683 / 5686 / 5683** (3 rounds) | 5708/5708 ×3 rounds | C2 |
| Full test-backend-ops | 20457/20457 | 20457/20457 | – | C3 |

All failures on the patched build are `MUL_MAT_ID(n_mats=4, n_used=2, m=63 or 65, n=1, k=256)` (covering Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/MXFP4/Q2_K–Q6_K/IQ2_XS/IQ4_XS) plus one `MUL_MAT_FUSION(q4_0, n=63, use_id=1)`. Cause: the row-tail guard of the single-column MUL_MAT_ID path uses `stride_col_dst` (= rows × used experts), so with 2 rows per block the tail row of an odd-row matrix is written into the next expert slot. Upstream #31333 (still open, head `bcc4b2258`) fixes this; with it applied everything passes. NVFP4 keeps 1 row and is unaffected.

## 4. Accuracy (PPL / KLD)

### 4.1 Main models (A1; 8 chunks, 4 for >9B models and DeepSeek)

| Model | Weight mix | PPL base | PPL patch | ΔPPL | Mean KLD | Same top-1 | Base re-run KLD / top-1 | Method |
|---|---|---:|---:|---:|---:|---:|---|---|
| Qwen2.5-0.5B Q4_K_M | Q5_0/Q8_0/Q6_K/Q4_K | 16.1963 | 16.1890 | −0.045% | 0.00130 | 97.70% | – | A1 |
| Llama-3.2-1B Q4_K_M | Q4_K/Q6_K | 14.7544 | 14.7583 | +0.026% | 0.00059 | 98.92% | – | A1 |
| Gemma-3-1B Q4_K_M | Q5_0/Q8_0/Q4_K/Q6_K | 30.9208 | 30.9139 | −0.022% | 0.00194 | 98.24% | – | A1 |
| LFM2-1.2B Q4_K_M | Q4_K/Q6_K | 15.4121 | 15.4420 | +0.194% | 0.00060 | 98.78% | – | A1 |
| RWKV7-1.5B Q4_K_M | Q4_K/Q6_K | 10.2872 | 10.2872 | 0.000% | 0.00000 | 100% | – | A1 |
| Qwen3-1.7B Q4_0 | Q4_0/Q6_K | 19.0160 | 19.0160 | 0.000% | 0.00000 | 100% | 0 / 100% | A1 |
| Qwen3-1.7B Q4_K_M | Q4_K/Q6_K | 17.3940 | 17.3862 | −0.045% | 0.00178 | 97.84% | – | A1 |
| Phi-3.5-mini Q4_K_M | Q4_K/Q5_K/Q6_K | 6.9180 | 6.9247 | +0.098% | 0.00086 | 98.19% | – | A1 |
| Qwen3-4B Q4_0 | Q4_0/Q6_K | 14.9492 | 14.9492 | 0.000% | 0.00000 | 100% | – | A1 |
| Qwen3-4B Q4_K_M | Q4_K/Q6_K | 15.1345 | 15.1404 | +0.039% | 0.00094 | 99.22% | 0 / 100% | A1 |
| Gemma-4-E4B Q4_0 | Q4_0/Q8_0 | 37.6971 | 37.6971 | 0.000% | 0.00000 | 100% | – | A1 |
| OLMoE-1B-7B Q4_K_M (MoE) | Q4_K/Q6_K | 9.7035 | 9.7116 | +0.084% | 0.00270 | 98.09% | – | A1 |
| Granite-4.0-H-Tiny Q4_K_M (Mamba2+MoE) | Q4_K/Q6_K | 8.5467 | 8.5466 | −0.001% | 0.00437 | 97.01% | – | A1 |
| LFM2.5-8B-A1B Q4_K_M (MoE) | Q4_K/Q6_K | 28.3294 | 28.3402 | +0.038% | 0.01955 | 94.22% | – | A1 |
| Llama-3.1-8B Q4_K_M | Q4_K/Q6_K | 6.3703 | 6.3672 | −0.049% | 0.00044 | 98.92% | 0 / 100% | A1 |
| Qwen3.5-9B Q4_K_M (GDN hybrid) | Q4_K/Q6_K/Q5_K | 7.5896 | 7.6072 | +0.232% | 0.00052 | 99.12% | – | A1 |
| DeepSeek-V2-Lite Q4_K_M (MLA+MoE) | Q4_K/Q5_0/Q8_0/Q6_K | 6.7275 | 6.7621 | +0.515% | 0.00401 | 97.26% | – | A1 |
| gpt-oss-20B MXFP4 (MoE) | MXFP4/Q8_0 | 439.2577 | 439.2577 | 0.000% | 0.00000 | 100% | 0 / 100% | A1 |
| Qwen3-30B-A3B Q4_K_M (MoE) | Q4_K/Q6_K | 8.0955 | 8.1501 | +0.674% | 0.00401 | 97.16% | – | A1 |
| Qwen3.6-27B Q4_K_M (GDN hybrid) | Q4_K/Q6_K | 5.6951 | 5.6885 | −0.117% | 0.00050 | 99.12% | – | A1 |
| Qwen3.6-35B-A3B UD-Q4_K_M (hybrid MoE) | Q4_K/Q5_K/Q8_0/Q6_K | 5.1428 | 5.1428 | 0.000% | 0.00000 | 100% | 0 / 100% | A1 |

Notes: gpt-oss has a very high PPL on raw wikitext (a chat-template model continuing raw text); this is unrelated to the test and the number is only used for the A/B comparison. The PPL statistical error is about ±6% to ±10% (e.g. ±0.79 for Qwen3-30B-A3B); every ΔPPL above is far below it and the signs are mixed.

### 4.2 Size of the numerical difference (A2: upstream base `-ub 1` vs `-ub 2`)

| Model | patch vs base: KLD / top-1 | base `-ub 2` vs `-ub 1`: KLD / top-1 | base `-ub 2` ΔPPL | Method |
|---|---|---|---:|---|
| Qwen3-1.7B Q4_K_M | 0.00178 / 97.84% | 0.00188 / 98.33% | −0.29% | A1 / A2 |
| Llama-3.2-1B Q4_K_M | 0.00059 / 98.92% | 0.00064 / 98.68% | +0.02% | A1 / A2 |
| LFM2.5-8B-A1B | 0.01955 / 94.22% | 0.01938 / 94.12% | +0.31% | A1 / A2 |
| DeepSeek-V2-Lite | 0.00401 / 97.26% | 0.00439 / 97.16% | +0.61% | A1 / A2 |
| Qwen3-30B-A3B | 0.00401 / 97.16% | 0.00418 / 97.16% | +0.05% | A1 / A2 |
| Granite-4.0-H-Tiny | 0.00437 / 97.01% | 0.00000 / 100% | 0.00% | A1 / A2 |

Conclusion: the numerical deviation caused by the patch is of the same order as upstream's own deviation between batch sizes (MoE models have naturally larger KLD because routing is sensitive to tiny numerical changes). The difference comes only from the changed FP32 summation order of the 2-warp Q6_K: every model without in-layer Q6_K is bit-identical (see 4.3).

### 4.3 Llama-3.1-8B, all quant types (combined table in section 6.3)

Of the 24 quant types, all except Q4_K_M / Q5_K_M / Q6_K (which have in-layer Q6_K) give **KLD = 0, top-1 100%, identical PPL**; for those 3 types ΔPPL is −0.049% / +0.079% / +0.034% and KLD is about 0.00044–0.00047.

## 5. Kernel-level performance (n=1, lower is better)

### 5.1 MUL_MAT, m=4096 n=1 k=14336 (Llama-3-8B ffn_down shape)

| Type | base (µs) | patch (µs) | Speedup | Rounds | Method |
|---|---:|---:|---:|---:|---|
| Q4_0 | 443.4 | 363.8 | ×1.219 | 7 | M1 |
| Q4_1 | 450.1 | 380.4 | ×1.183 | 7 | M1 |
| Q5_0 | 525.8 | 483.6 | ×1.087 | 7 | M1 |
| Q5_1 | 550.3 | 497.2 | ×1.107 | 7 | M1 |
| Q8_0 | 809.7 | 643.2 | ×1.259 | 7 | M1 |
| Q1_0 | 327.3 | 296.1 | ×1.105 | 7 | M1 |
| Q2_0 | 332.6 | 316.7 | ×1.050 | 7 | M1 |
| MXFP4 | 451.9 | 376.1 | ×1.202 | 7 | M1 |
| NVFP4 (excluded by the patch, still 1 row) | 417.9 | 417.8 | ×1.000 | 7 | M1 |
| Q2_K | 347.4 | 318.7 | ×1.090 | 7 | M1 |
| Q3_K | 448.1 | 398.8 | ×1.124 | 7 | M1 |
| Q4_K | 547.6 | 489.6 | ×1.118 | 14 | M1 |
| Q5_K | 632.4 | 534.3 | ×1.184 | 7 | M1 |
| Q6_K (2 warps + 2 rows) | 589.5 | 537.6 | ×1.097 | 7 | M1 |
| IQ1_S | 425.8 | 363.0 | ×1.173 | 7 | M1 |
| IQ1_M | 443.2 | 363.6 | ×1.219 | 7 | M1 |
| IQ2_XXS | 542.8 | 527.6 | ×1.029 | 7 | M1 |
| IQ2_XS | 603.1 | 541.6 | ×1.114 | 7 | M1 |
| IQ2_S | 644.8 | 621.8 | ×1.037 | 7 | M1 |
| IQ3_XXS | 621.6 | 605.4 | ×1.027 | 7 | M1 |
| IQ3_S | 662.3 | 656.3 | ×1.009 | 7 | M1 |
| IQ4_NL | 465.4 | 398.3 | ×1.168 | 7 | M1 |
| IQ4_XS | 367.8 | 351.7 | ×1.046 | 7 | M1 |
| F32 / F16 / BF16 / F8_E4M3 (not MMVQ, controls) | 2737 / 2360 / 2424 / 5511 | 2743 / 2353 / 2425 / 5569 | ×0.998 / ×1.003 / ×1.000 / ×0.989 | 7 | M1 |

Other Q4_K shapes (k=4096): m=4096 ×1.227, m=6144 ×1.231, m=6272 ×1.233, m=14336 ×1.241 (all 7 rounds, M1). Geometric mean over the quant types **×1.135** (excluding NVFP4). TQ1_0/TQ2_0 are not supported by the ROCm backend, so there is no data for them.

### 5.2 MUL_MAT_ID (MoE, n=1)

| Shape (experts/used, m×k) | Type | MUL_MAT_ID base→patch (µs) | Speedup | MUL_MAT_ID_FUSION base→patch (µs) | Speedup | Rounds | Method |
|---|---|---|---:|---|---:|---|---|
| 128/8, 768×2048 (Qwen3-30B-A3B) | Q4_0 | 111.3 → 88.4 | ×1.259 | 111.4 → 89.2 | ×1.250 | 3/3 | M1 |
| | Q8_0 | 187.8 → 146.5 | ×1.282 | 185.4 → 149.7 | ×1.239 | 3/3 | M1 |
| | Q2_K | 98.7 → 87.1 | ×1.132 | 98.9 → 86.9 | ×1.138 | 3/3 | M1 |
| | Q3_K | 110.7 → 90.6 | ×1.222 | 110.9 → 90.8 | ×1.221 | 3/3 | M1 |
| | Q4_K | 140.3 → 113.0 | ×1.242 | 139.9 → 113.1 | ×1.237 | 7/7 | M1 |
| | Q6_K | 140.1 → 129.6 | ×1.081 | 140.8 → 130.0 | ×1.083 | 3/7 | M1 |
| | IQ2_XS | 149.0 → 138.2 | ×1.078 | 149.3 → 137.9 | ×1.083 | 3/3 | M1 |
| | IQ4_XS | 100.5 → 86.1 | ×1.166 | 100.0 → 86.5 | ×1.156 | 3/3 | M1 |
| 32/4, 1792×2048 | Q4_0 | 127.3 → 99.1 | ×1.284 | 126.8 → 99.1 | ×1.279 | 7/7 | M1 |
| | Q8_0 | 216.2 → 167.9 | ×1.288 | 212.2 → 171.3 | ×1.239 | 7/3 | M1 |
| | Q4_K | 160.1 → 129.6 | ×1.236 | 160.3 → 128.6 | ×1.247 | 3/7 | M1 |
| | Q6_K | 159.5 → 149.5 | ×1.067 | 159.2 → 147.1 | ×1.082 | 7/7 | M1 |
| | IQ2_XS | 170.4 → 158.1 | ×1.078 | 171.0 → 158.3 | ×1.080 | 3/7 | M1 |
| | IQ4_XS | 114.4 → 93.4 | ×1.225 | 114.1 → 93.2 | ×1.224 | 3/3 | M1 |
| 32/4, 2880×2880 (gpt-oss-20B) | MXFP4 | 288.3 → 240.7 | ×1.198 | 291.7 → 241.2 | ×1.210 | 3/3 | M1 |
| Controls: F16 / F32 (not MMVQ) | – | ×0.978 to ×1.005 | – | ×0.992 to ×1.005 | – | 3 | M1 |

Geometric mean over the 30 quantized cases **×1.184**.

### 5.3 Real DeepSeek-V2-Lite decode shapes (M1-ds, 7 rounds each)

| Op | Shape (m×k) | Type | base (µs) | patch (µs) | Speedup |
|---|---|---|---:|---:|---:|
| MUL_MAT (output) | 102400×2048 | Q4_K / Q6_K | 2279.1 / 2318.9 | 1807.6 / 2141.7 | ×1.261 / ×1.083 |
| MUL_MAT (shared experts / attention) | 2048×2048 | Q4_K / Q6_K | 45.9 / 43.4 | 42.0 / 38.4 | ×1.092 / ×1.131 |
| | 2048×2816 | Q4_K / Q6_K | 66.2 / 59.3 | 55.6 / 52.7 | ×1.190 / ×1.125 |
| | 2816×2048 | Q4_K / Q6_K | 64.5 / 57.9 | 53.3 / 51.7 | ×1.211 / ×1.119 |
| | 3072×2048 | Q4_K / Q6_K | 69.2 / 66.9 | 57.0 / 59.9 | ×1.216 / ×1.117 |
| | 576×2048 (MLA kv_a) | Q4_K / Q6_K | 14.0 / 11.9 | 13.1 / 11.6 | ×1.071 / ×1.025 |
| MUL_MAT (MLA per head, 16 heads batched) | 512×128 | Q5_0 / Q8_0 | 45.1 / 48.1 | 37.4 / 30.6 | ×1.204 / ×1.574 |
| | 128×512 | Q5_0 / Q8_0 | 16.2 / 23.5 | 14.7 / 19.0 | ×1.099 / ×1.238 |
| MUL_MAT_ID 64/6 | 1408×2048 (gate/up) | Q4_K / Q6_K | 189.5 / 190.0 | 154.1 / 173.6 | ×1.229 / ×1.095 |
| | 2048×1408 (down) | Q5_0 / Q8_0 | 199.0 / 275.3 | 155.3 / 211.9 | ×1.281 / ×1.299 |

Geometric mean **×1.178**; no shape got slower.

### 5.4 Controls (n ≥ 2, code path unchanged)

| Case set | Cases | Geometric mean | Range | Method |
|---|---:|---:|---|---|
| MUL_MAT n=2 / n=8 (all types) | 62 | ×1.002 | ×0.973 to ×1.034 | M1, 7 rounds |
| MUL_MAT_ID / FUSION n=4 / n=8 | 76 | ×1.002 | ×0.931 to ×1.100 | M1, 3–7 rounds |

5 MoE control cases fall outside ±5% (in both directions, with round-to-round spreads of up to 13%–40%). These cases run the multi-token MoE kernel, whose code is identical before and after the patch, so this is measurement noise on this machine. It follows that per-case kernel-level differences within ±5% on this machine should not be read as real changes.

## 6. End-to-end performance (llama-bench, t/s, higher is better)

### 6.1 Models across architectures (tg128 / pp512, depth 0)

| Model (architecture) | Weight mix | tg128 base | tg128 patch | Δtg | Rounds | pp512 Δ | Rounds | Method |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B (qwen2) | Q5_0/Q8_0/Q6_K/Q4_K | 96.26 | 114.81 | **+19.3%** | 7 | +0.7% | 7 | M2 |
| Llama-3.2-1B (llama) | Q4_K/Q6_K | 59.31 | 63.57 | +7.2% | 3 | −0.3% | 7 | M2 |
| Gemma-3-1B (gemma3) | Q5_0/Q8_0/Q4_K/Q6_K | 51.94 | 60.59 | +16.7% | 3 | +0.6% | 7 | M2 |
| LFM2-1.2B (lfm2, conv hybrid) | Q4_K/Q6_K | 62.56 | 68.27 | +9.1% | 3 | −0.0% | 7 | M2 |
| RWKV7-1.5B (rwkv7) | Q4_K/Q6_K | 21.91 | 22.64 | +3.3% | 7 | −0.1% | 3 | M2 |
| Qwen3-1.7B Q4_0 (qwen3) | Q4_0/Q6_K | 48.03 | 53.44 | +11.3% | 3 | −2.9%¹ | 7 | M2 |
| Qwen3-1.7B Q4_K_M | Q4_K/Q6_K | 42.49 | 46.96 | +10.5% | 3 | +0.1% | 7 | M2 |
| Phi-3.5-mini (phi3) | Q4_K/Q5_K/Q6_K | 21.45 | 24.78 | +15.5% | 3 | +1.2% | 3 | M2 |
| Qwen3-4B Q4_0 | Q4_0/Q6_K | 25.31 | 28.27 | +11.7% | 3 | +0.9% | 7 | M2 |
| Qwen3-4B Q4_K_M | Q4_K/Q6_K | 21.87 | 24.02 | +9.9% | 3 | −0.1% | 7 | M2 |
| Gemma-4-E4B Q4_0 (gemma4) | Q4_0/Q8_0 | 19.87 | 23.30 | +17.2% | 3 | +1.8% | 7 | M2 |
| OLMoE-1B-7B (olmoe, 64 experts) | Q4_K/Q6_K | 57.31 | 62.63 | +9.3% | 3 | +0.3% | 3 | M2 |
| Granite-4.0-H-Tiny (Mamba2+MoE) | Q4_K/Q6_K | 24.54 | 24.96 | +1.7% | 7 | +0.4% | 3 | M2 |
| LFM2.5-8B-A1B (lfm2moe) | Q4_K/Q6_K | 43.46 | 48.48 | +11.6% | 3 | +0.4% | 3 | M2 |
| Llama-3.1-8B Q4_K_M (llama) | Q4_K/Q6_K | 13.37 | 14.62 | +9.3% | 3 | −1.9%¹ | 7 | M2 |
| Qwen3.5-9B (qwen35, GDN hybrid) | Q4_K/Q6_K/Q5_K | 11.59 | 12.73 | +9.8% | 3 | +0.5% | 7 | M2 |
| DeepSeek-V2-Lite (deepseek2, MLA+MoE) | Q4_K/Q5_0/Q8_0/Q6_K | 10.34 | 10.87 | +5.1%² | 5 | +1.2% | 7 | M2 (re-test) |
| gpt-oss-20B (gpt-oss, MXFP4 MoE) | MXFP4/Q8_0 | 20.69 | 22.39 | +8.2% | 3 | +0.4% | 3 | M2 |
| Qwen3-30B-A3B (qwen3moe, 128 experts) | Q4_K/Q6_K | 20.73 | 23.51 | +13.4% | 3 | −0.4% | 3 | M2 |
| Qwen3.6-27B (qwen35, dense) | Q4_K/Q6_K | 3.80 | 4.19 | +10.4% | 3 | +0.4% | 7 | M2 |
| Qwen3.6-35B-A3B (qwen35moe, 256 experts) | Q4_K/Q5_K/Q8_0/Q6_K | 19.19 | 21.74 | +13.3% | 7 | −0.3% | 3 | M2 |

¹ pp512 runs through MMQ, which the patch does not change (per 512 tokens only the final 1-column output layer goes through MMVQ, which can only get faster); the round-to-round spread of these two items is 4%–4.5%, so this is noise.
² The first-pass 3 rounds gave 10.45 → 10.09 (−3.5%). Per the anomaly re-test rule it was re-warmed and run for 5 ABBA rounds: the patch was faster in all 5 rounds, median 10.34 → 10.87 (+5.1%, with a large in-run CV); the 4K context measured at the same time went 5.49 → 5.85 (+6.6%, spread ≤ 4%). All DeepSeek kernel shapes (section 5.3) are faster and the server measurements (section 7) show +3.8% to +5.6%, so the first-pass −3.5% is judged a non-reproducible outlier.

Models with smaller tg gains: Granite (dominated by the Mamba2 scan and many small ops) and RWKV7 (dominated by the wkv7 recurrence); weight GEMVs are a small share of single-token time there.

### 6.2 Long-context decode (tg128, depth 4096)

| Model | base | patch | Δ | Rounds | Method |
|---|---:|---:|---:|---:|---|
| Qwen3-4B Q4_K_M | 17.29 | 18.71 | +8.2% | 3 | M3 |
| Llama-3.1-8B Q4_K_M | 11.57 | 12.57 | +8.7% | 3 | M3 |
| gpt-oss-20B | 19.24 | 20.90 | +8.6% | 3 | M3 |
| Qwen3-30B-A3B | 18.95 | 20.44 | +7.9% | 7 | M3 |
| Qwen3.6-35B-A3B | 18.52 | 20.79 | +12.3% | 3 | M3 |
| DeepSeek-V2-Lite (re-test) | 5.49 | 5.85 | +6.6% | 5 | M3 |

### 6.3 Llama-3.1-8B-Instruct, all quant types (performance + accuracy)

| Type | tg128 base | tg128 patch | Δtg | Rounds | PPL base | PPL patch | KLD | Top-1 | Method |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Q1_0¹ | 22.34 | 24.29 | +8.7% | 3 | 132739 | 132739 | 0 | 100% | Q + M2 + A1 |
| Q2_0¹ | 20.08 | 22.22 | +10.6% | 3 | 6683781 | 6683781 | 0 | 100% | Q + M2 + A1 |
| IQ1_S | 16.68 | 19.18 | +15.0% | 3 | 42.4328 | 42.4328 | 0 | 100% | Q + M2 + A1 |
| IQ1_M | 15.98 | 18.73 | +17.2% | 3 | 20.4289 | 20.4289 | 0 | 100% | Q + M2 + A1 |
| IQ2_XXS | 13.86 | 14.52 | +4.8% | 3 | 12.5428 | 12.5428 | 0 | 100% | Q + M2 + A1 |
| IQ2_XS | 13.24 | 14.12 | +6.7% | 3 | 9.8175 | 9.8175 | 0 | 100% | Q + M2 + A1 |
| IQ2_S | 12.78 | 13.60 | +6.4% | 3 | 9.0773 | 9.0773 | 0 | 100% | Q + M2 + A1 |
| IQ2_M | 12.21 | 12.69 | +3.9% | 3 | 8.4531 | 8.4531 | 0 | 100% | Q + M2 + A1 |
| Q2_K | 17.04 | 19.41 | +13.9% | 3 | 8.1101 | 8.1101 | 0 | 100% | Q + M2 + A1 |
| IQ3_XXS | 12.63 | 13.81 | +9.4% | 3 | 7.1468 | 7.1468 | 0 | 100% | Q + M2 + A1 |
| IQ3_XS | 12.52 | 13.26 | +5.9% | 3 | 7.0443 | 7.0443 | 0 | 100% | Q + M2 + A1 |
| IQ3_S | 12.08 | 12.56 | +4.0% | 3 | 6.8615 | 6.8615 | 0 | 100% | Q + M2 + A1 |
| IQ3_M | 12.08 | 12.55 | +3.9% | 3 | 6.8293 | 6.8293 | 0 | 100% | Q + M2 + A1 |
| Q3_K_M | 14.68 | 16.27 | +10.8% | 3 | 6.7942 | 6.7942 | 0 | 100% | Q + M2 + A1 |
| IQ4_NL | 14.42 | 16.02 | +11.1% | 3 | 6.4445 | 6.4445 | 0 | 100% | Q + M2 + A1 |
| IQ4_XS | 17.04 | 18.94 | +11.1% | 3 | 6.4728 | 6.4728 | 0 | 100% | Q + M2 + A1 |
| Q4_0 | 15.45 | 16.80 | +8.8% | 3 | 6.5608 | 6.5608 | 0 | 100% | Q + M2 + A1 |
| Q4_1 | 15.55 | 16.64 | +7.0% | 3 | 6.4423 | 6.4423 | 0 | 100% | Q + M2 + A1 |
| Q4_K_M | 13.37 | 14.62 | +9.3% | 3 | 6.3703 | 6.3672 | 0.00044 | 98.92% | Q + M2 + A1 |
| Q5_0 | 12.67 | 14.08 | +11.1% | 3 | 6.2953 | 6.2953 | 0 | 100% | Q + M2 + A1 |
| Q5_1 | 12.69 | 14.22 | +12.1% | 3 | 6.2494 | 6.2494 | 0 | 100% | Q + M2 + A1 |
| Q5_K_M | 12.07 | 13.21 | +9.4% | 3 | 6.2459 | 6.2508 | 0.00044 | 98.33% | Q + M2 + A1 |
| Q6_K | 12.36 | 12.72 | +3.0% | 3 | 6.2380 | 6.2401 | 0.00047 | 98.53% | Q + M2 + A1 |
| Q8_0 | 9.09 | 9.80 | +7.8% | 3 | 6.2200 | 6.2200 | 0 | 100% | Q + M2 + A1 |

¹ Q1_0 / Q2_0 make an ordinary model unusable (extremely high PPL); they are included only to cover these two MMVQ types for performance and consistency. Geometric mean tg gain over the 24 types is +8.7%, all positive. PPL uses 4 chunks (2048 tokens).

## 7. Real use cases (llama-server, t/s)

| Config | Request | Prompt tokens | Prompt Δ | Decode base | Decode patch | Decode Δ | Spread base/patch | Output identical to base | Rounds | Method |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| Llama-3.1-8B Q4_K_M | chat | 691 | −0.2% | 12.65 | 13.82 | +9.3% | 2.5% / 1.4% | No¹ | 3 | M4 |
| | long | 3649 | −0.2% | 11.51 | 12.58 | +9.3% | 2.2% / 1.0% | No¹ | 3 | M4 |
| | code | 71 | −0.7% | 12.94 | 14.12 | +9.1% | 1.3% / 1.3% | No¹ | 3 | M4 |
| Qwen3-4B Q4_K_M | chat | 700 | −2.7% | 19.66 | 21.63 | +10.0% | 0.3% / 0.2% | No¹ | 3 | M4 |
| | long | 3662 | −3.3% | 17.20 | 18.62 | +8.3% | 0.6% / 0.2% | No¹ | 3 | M4 |
| | code | 44 | +0.5% | 20.54 | 22.55 | +9.8% | 0.6% / 0.5% | No¹ | 3 | M4 |
| Gemma-4-E4B Q4_0 | chat | 792 | +2.8% | 17.79 | 20.89 | +17.4% | 3.1% / 4.4% | Yes | 7 | M4 |
| | long | 3999 | +0.7% | 17.37 | 20.27 | +16.7% | 2.8% / 2.9% | Yes | 7 | M4 |
| | code | 52 | −0.2% | 18.23 | 21.48 | +17.8% | 2.9% / 3.3% | Yes | 7 | M4 |
| Qwen3.5-9B | chat | 710 | −0.3% | 11.09 | 12.31 | +11.0% | 3.8% / 4.7% | Yes | 7 | M4 |
| | long | 3738 | −0.1% | 10.98 | 12.10 | +10.2% | 4.6% / 4.6% | Yes | 7 | M4 |
| | code | 46 | +1.0% | 11.19 | 12.36 | +10.5% | 4.0% / 4.5% | No¹ | 7 | M4 |
| Qwen3.5-9B + MTP | chat | 710 | −0.2% | 13.35 | 13.50 | +1.1% | 4.2% / 2.8% | Yes (acceptance 89.6% / 89.6%) | 7 | M5 |
| | long | 3738 | +0.1% | 13.72 | 13.93 | +1.5% | 3.8% / 4.2% | Yes (96.9% / 96.9%) | 7 | M5 |
| | code | 46 | +1.6% | 13.72 | 13.91 | +1.4% | 3.1% / 4.2% | Yes (92.9% / 92.9%) | 7 | M5 |
| DeepSeek-V2-Lite | chat | 823 | +0.5% | 8.66 | 9.14 | +5.6% | 7.0% / 3.7% | No¹ | 7 | M4 |
| | long | 4086 | +0.2% | 5.41 | 5.69 | +5.2% | 6.8% / 3.3% | Yes | 7 | M4 |
| | code | 43 | +1.5% | 10.66 | 11.06 | +3.8% | 5.4% / 7.5% | No¹ | 7 | M4 |
| gpt-oss-20B | chat | 718 | +0.4% | 20.06 | 21.79 | +8.6% | 4.9% / 1.1% | Yes | 7 | M4 |
| | long | 3726 | +0.0% | 19.19 | 20.67 | +7.8% | 4.7% / 4.8% | Yes | 7 | M4 |
| | code | 103 | +1.8% | 20.52 | 22.28 | +8.6% | 3.8% / 0.8% | Yes | 7 | M4 |
| Qwen3-30B-A3B | chat | 700 | +0.2% | 21.24 | 23.28 | +9.6% | 12.7% / 6.6% | No¹ | 7 | M4 |
| | long | 3662 | −1.4% | 19.06 | 20.83 | +9.3% | 12.6% / 6.6% | No¹ | 7 | M4 |
| | code | 44 | +2.1% | 21.88 | 24.35 | +11.3% | 12.0% / 7.2% | No¹ | 7 | M4 |
| Qwen3.6-35B-A3B | chat | 710 | +1.8% | 18.71 | 21.13 | +12.9% | 6.4% / 3.8% | Yes | 7 | M4 |
| | long | 3738 | +0.8% | 18.44 | 20.77 | +12.6% | 7.9% / 2.7% | Yes | 7 | M4 |
| | code | 46 | +9.8%² | 18.86 | 21.23 | +12.6% | 6.3% / 3.7% | Yes | 7 | M4 |

¹ Each build produces exactly the same output in all of its rounds (deterministic), but the two builds diverge after some token: these models have in-layer Q6_K, and the changed summation order makes greedy decoding take a different branch at a near-tie; this matches the KLD results in section 4. Models without in-layer Q6_K (Gemma-4, gpt-oss, Qwen3.6-35B, …) produce word-for-word identical output.
² Processing the 46-token prompt takes only tens of milliseconds, so the timer granularity makes it noisy; all other prompt-processing Δ values are within ±3.3% (prompt processing runs through MMQ and is unrelated to the patch).
The MTP gain is small: the main model verifies 2 tokens per step (n=2, code unchanged), and only the draft head goes through the single-column path. Server decode spreads were generally slightly above 3% after 3 rounds and were extended to 7 rounds; the table shows the 7-round median with the spread as measured, and the patch is faster on every request of every configuration.