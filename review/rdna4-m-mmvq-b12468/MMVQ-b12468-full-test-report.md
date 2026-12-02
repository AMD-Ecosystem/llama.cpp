# RDNA4_M MMVQ decode patch: full test report on b12468 (gfx1171)

- Patch under test: `RDNA4_M-mmvq-decode-a2c942dcf.patch` (touches only `ggml/src/ggml-cuda/mmvq.cu`, +14/−2; applies cleanly to b12468 with −4/+4 line offsets)
- Baseline: llama.cpp tag **b12468** (`140a27987`, unmodified)
- What the patch does: adds a dedicated MMVQ parameter table for RDNA4_M (gfx117X). It **only affects the single-column path (`ncols_dst == 1`, i.e. single-token decode)**:
  - 2 rows per block (except NVFP4, which stays at 1 row)
  - Q6_K uses 2 warps, all other types 1 warp
  - For `ncols_dst ≥ 2` the parameters are identical to the baseline (the RDNA2 table also returns 1 warp / 1 row); `small_k` and `halve_iters` are disabled on RDNA, so they are unaffected

Performance is reported as a speedup. For kernel timing, divide the baseline time by the patch time. For decode and prefill, divide the patch throughput by the baseline throughput. ×1.000 is parity. Values below ×1.000 indicate a measured slowdown.

## 0. Summary

| Item | Result |
| --- | --- |
| Correctness | Both builds pass the upstream matmul and full backend suites. The patch alone fails additional odd-row MoE tests. Adding the row-tail fix from PR #31333 resolves those failures in the tested build. |
| Accuracy | Tested models without in-layer Q6_K weights match the baseline bit for bit. Some Q6_K models show small numerical differences. |
| Kernel performance | Geometric mean speedups are ×1.135 for single-column MUL_MAT, ×1.184 for single-column MoE and fused cases, and ×1.178 for the DeepSeek shape set. Multi-column controls average ×1.002. |
| End-to-end decode | Across models, tg128 averages approximately ×1.105 (geometric mean), ranging from ×1.017 to ×1.193. Across Llama-3.1-8B quantizations, the geometric mean is ×1.087. Decode after a 4K-token context ranges from ×1.066 to ×1.123. Prefill averages ×1.001. |
| llama-server | Decode ranges from ×1.038 to ×1.178 in ordinary generation and from ×1.011 to ×1.015 with MTP. |
| DeepSeek re-test | A first-pass tg128 slowdown (×0.965) did not reproduce. The re-test measured ×1.051 at depth zero and ×1.066 after a 4K-token context. |

## 1. Test environment

| Item | Details |
|---|---|
| Hardware | AMD APU gfx1171, (board Juniper-MDS2) |
| OS / driver | Windows 11 Pro 26200, graphics driver 32.0.33000.12027 (the driver's own HIP 10.0.3683 is **not used**), power plan Balanced (unchanged) |
| Build | ROCm SDK nightly **10.2.0a20261022** (`MDS_Venv_10.2.0a20261022-nightly-build`), AMD clang 24.0.0git; CMake + Ninja, Release, `GGML_HIP=ON`, `GPU_TARGETS=gfx1171`, everything else at upstream defaults (`GGML_HIP_GRAPHS=ON`, FA on) |
| Runtime | **ROCm SDK runtime**: the SDK's `amdhip64_7.dll` (10.0.3686), `amd_comgr.dll`, `rocm_kpack.dll` and hiprtc are copied into every bin directory; hipBLAS/rocBLAS load from the SDK `_rocm_sdk_libraries\bin`. Load paths and versions were confirmed from the process module list |
| A/B setup | `bin-base` = full b12468 build; `bin-mmvq` = full copy of `bin-base` with **only the patched `ggml-hip.dll` replaced** (MD5 comparison confirms this is the only differing file); `bin-mmvqfix` = patch + #31333 (used only for the odd-row correctness tests) |

## 2. Test methods

Each build was warmed up before measurement. Tests ran on an otherwise idle machine. Each item started with three paired rounds, alternating which build ran first. Ratios use the per-build medians. Cases with unstable timings received extra rounds.

| ID | Method |
|---|---|
| **M1** Kernel level | `test-backend-ops perf -b ROCm0 -o <OP> -p <filter>`; per case an untimed graph followed by back-to-back timed runs; each case set runs as a whole (n=1 main set, n=2/8 control set, MoE main and control sets, DeepSeek shape set) |
| **M1-ds** | Same as M1, using locally added real DeepSeek-V2-Lite decode shapes (`local-deepseek-perf-cases-b12468.diff`, local testing only, not part of the patch) |
| **M2** End-to-end | `llama-bench -m <model> -ngl 99 -fa 1 -p 0 -n 128 -d 0 -r 3 -o csv` (tg128) / `-p 512 -n 0` (pp512); each round takes the mean of 3 repetitions, the median is taken across rounds |
| **M3** Long context | Same as M2 with `-d 4096` (4096 tokens prefilled untimed, then 128 decode tokens timed) |
| **M4** Real use | `llama-server -ngl 99 -fa on -c 8192 -np 1 --cache-ram 0`, OpenAI `/v1/chat/completions`, greedy (temperature 0, top_k 1, seed 1), `ignore_eos` for a fixed output length, `cache_prompt=false`; 3 requests: chat (project summary), long (document question), code (code generation); metrics are the prompt/predicted speeds from the server `timings`; the server is restarted every round |
| **M5** MTP | Same as M4 with `Qwen3.5-9B-Q4_K_M-mtp.gguf` + `--spec-type draft-mtp --spec-draft-n-max 1` |
| **C1** | `test-backend-ops test -b ROCm0 -o "MUL_MAT.*"` (all matmul-related ops, compared against the CPU backend, random inputs every round), 3 rounds per build |
| **C2** | C1 + local odd-row cases (`local-odd-row-tail-tests-b12468.diff`: MUL_MAT with m=63/64/65 for 14 types, MUL_MAT_ID with m=63/65, fused cases with bias); base / patch / patch+#31333, 3 rounds each |
| **C3** | Full `test-backend-ops test -b ROCm0`, 1 round per build |
| **A1** Accuracy | `llama-perplexity -f wiki.test.raw -c 512 -b 512 -ub 1 --chunks N -fa on -ngl 99` (`-ub 1` sends every token through the single-column MMVQ path); base stores its logits (`--kl-divergence-base`), patch is compared token by token with `--kl-divergence`; 5 models get an extra base re-run to check determinism |
| **A2** Yardstick | KLD of the base build between `-ub 1` and `-ub 2` (upstream itself uses different kernels and summation orders for 1 vs 2 columns), used to judge the size of the patch's numerical differences |
| **Q** Quantization | Llama-3.1-8B-Instruct BF16 (unsloth) → `llama-quantize`; the imatrix is computed from Q8_0 on wiki.train (128×512 tokens) and used for every type |

## 3. Correctness

| Test | Baseline | MMVQ patch | MMVQ patch with #31333 |
| --- | --- | --- | --- |
| Upstream MUL_MAT family | Pass | Pass | — |
| Extended suite with odd-row cases | Pass | Fail | Pass |
| Full test-backend-ops suite | Pass | Pass | — |

The patch exposes a row-tail bounds issue in single-column MoE execution. The added tests exercise odd-row MUL_MAT_ID and a fused Q4_0 case. The guard uses `stride_col_dst` as a row bound. With two rows per block, the tail row can write into the next expert slot. NVFP4 uses one row per block. The tested real models did not exhibit this failure. The patch-only build still needs a bounds correction for general use. The combined build used the external fix from [PR #31333](https://github.com/ggml-org/llama.cpp/pull/31333).

## 4. Accuracy

The accuracy checks compared perplexity, token distributions and top-1 predictions with the baseline. Tested models without in-layer Q6_K weights were bit-identical. The two-warp Q6_K path changes the FP32 summation order. Some tested Q6_K models showed small perplexity changes in either direction, and greedy decoding could diverge at a near-tie. The baseline comparison across microbatch settings also showed numerical variation on several models. For the Llama-3.1-8B quantization sweep, observed differences were confined to Q4_K_M, Q5_K_M and Q6_K.

## 5. Kernel-level performance

### 5.1 MUL_MAT, m=4096 n=1 k=14336 (Llama-3-8B ffn_down shape)

| Type | Speedup | Method |
| --- | --- | --- |
| Q4_0 | ×1.219 | M1 |
| Q4_1 | ×1.183 | M1 |
| Q5_0 | ×1.087 | M1 |
| Q5_1 | ×1.107 | M1 |
| Q8_0 | ×1.259 | M1 |
| Q1_0 | ×1.105 | M1 |
| Q2_0 | ×1.050 | M1 |
| MXFP4 | ×1.202 | M1 |
| NVFP4 (excluded by the patch, still 1 row) | ×1.000 | M1 |
| Q2_K | ×1.090 | M1 |
| Q3_K | ×1.124 | M1 |
| Q4_K | ×1.118 | M1 |
| Q5_K | ×1.184 | M1 |
| Q6_K (2 warps + 2 rows) | ×1.097 | M1 |
| IQ1_S | ×1.173 | M1 |
| IQ1_M | ×1.219 | M1 |
| IQ2_XXS | ×1.029 | M1 |
| IQ2_XS | ×1.114 | M1 |
| IQ2_S | ×1.037 | M1 |
| IQ3_XXS | ×1.027 | M1 |
| IQ3_S | ×1.009 | M1 |
| IQ4_NL | ×1.168 | M1 |
| IQ4_XS | ×1.046 | M1 |
| F32 / F16 / BF16 / F8_E4M3 (not MMVQ, controls) | ×0.998 / ×1.003 / ×1.000 / ×0.989 | M1 |

Other Q4_K shapes at k=4096 measured ×1.227 (m=4096), ×1.231 (m=6144), ×1.233 (m=6272) and ×1.241 (m=14336). The reported geometric mean over the quantized types is ×1.135, excluding NVFP4. The ROCm backend did not support TQ1_0 or TQ2_0 for this test.

### 5.2 MUL_MAT_ID (MoE, n=1)

| Shape (experts/used, m×k) | Type | MUL_MAT_ID speedup | Fused speedup | Method |
| --- | --- | --- | --- | --- |
| 128/8, 768×2048 (Qwen3-30B-A3B) | Q4_0 | ×1.259 | ×1.250 | M1 |
|  | Q8_0 | ×1.282 | ×1.239 | M1 |
|  | Q2_K | ×1.132 | ×1.138 | M1 |
|  | Q3_K | ×1.222 | ×1.221 | M1 |
|  | Q4_K | ×1.242 | ×1.237 | M1 |
|  | Q6_K | ×1.081 | ×1.083 | M1 |
|  | IQ2_XS | ×1.078 | ×1.083 | M1 |
|  | IQ4_XS | ×1.166 | ×1.156 | M1 |
| 32/4, 1792×2048 | Q4_0 | ×1.284 | ×1.279 | M1 |
|  | Q8_0 | ×1.288 | ×1.239 | M1 |
|  | Q4_K | ×1.236 | ×1.247 | M1 |
|  | Q6_K | ×1.067 | ×1.082 | M1 |
|  | IQ2_XS | ×1.078 | ×1.080 | M1 |
|  | IQ4_XS | ×1.225 | ×1.224 | M1 |
| 32/4, 2880×2880 (gpt-oss-20B) | MXFP4 | ×1.198 | ×1.210 | M1 |
| Controls: F16 / F32 (not MMVQ) | – | ×0.978 to ×1.005 | ×0.992 to ×1.005 | M1 |

The reported geometric mean across quantized cases is ×1.184.

### 5.3 DeepSeek-V2-Lite decode shapes (M1-ds)

| Op | Shape (m×k) | Type | Speedup |
| --- | --- | --- | --- |
| MUL_MAT (output) | 102400×2048 | Q4_K / Q6_K | ×1.261 / ×1.083 |
| MUL_MAT (shared experts / attention) | 2048×2048 | Q4_K / Q6_K | ×1.092 / ×1.131 |
|  | 2048×2816 | Q4_K / Q6_K | ×1.190 / ×1.125 |
|  | 2816×2048 | Q4_K / Q6_K | ×1.211 / ×1.119 |
|  | 3072×2048 | Q4_K / Q6_K | ×1.216 / ×1.117 |
|  | 576×2048 (MLA kv_a) | Q4_K / Q6_K | ×1.071 / ×1.025 |
| MUL_MAT (MLA per head, 16 heads batched) | 512×128 | Q5_0 / Q8_0 | ×1.204 / ×1.574 |
|  | 128×512 | Q5_0 / Q8_0 | ×1.099 / ×1.238 |
| MUL_MAT_ID 64/6 | 1408×2048 (gate/up) | Q4_K / Q6_K | ×1.229 / ×1.095 |
|  | 2048×1408 (down) | Q5_0 / Q8_0 | ×1.281 / ×1.299 |

The geometric mean is ×1.178. All measured shapes were faster with the patch.

### 5.4 Multi-column controls

| Case set | Geometric mean | Range | Method |
| --- | --- | --- | --- |
| MUL_MAT n=2 / n=8 (all types) | ×1.002 | ×0.973 to ×1.034 | M1 |
| MUL_MAT_ID / FUSION n=4 / n=8 | ×1.002 | ×0.931 to ×1.100 | M1 |

The multi-token MoE kernel uses the same code in both builds. The measured control ratios fall on both sides of parity and vary between runs.

## 6. End-to-end performance (llama-bench)

### 6.1 Models across architectures (tg128 / pp512, depth 0)

| Model (architecture) | Weight mix | tg128 throughput ratio | pp512 throughput ratio | Method |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B (qwen2) | Q5_0/Q8_0/Q6_K/Q4_K | ×1.193 | ×1.007 | M2 |
| Llama-3.2-1B (llama) | Q4_K/Q6_K | ×1.072 | ×0.997 | M2 |
| Gemma-3-1B (gemma3) | Q5_0/Q8_0/Q4_K/Q6_K | ×1.167 | ×1.006 | M2 |
| LFM2-1.2B (lfm2, conv hybrid) | Q4_K/Q6_K | ×1.091 | ×1.000 | M2 |
| RWKV7-1.5B (rwkv7) | Q4_K/Q6_K | ×1.033 | ×0.999 | M2 |
| Qwen3-1.7B Q4_0 (qwen3) | Q4_0/Q6_K | ×1.113 | ×0.971¹ | M2 |
| Qwen3-1.7B Q4_K_M | Q4_K/Q6_K | ×1.105 | ×1.001 | M2 |
| Phi-3.5-mini (phi3) | Q4_K/Q5_K/Q6_K | ×1.155 | ×1.012 | M2 |
| Qwen3-4B Q4_0 | Q4_0/Q6_K | ×1.117 | ×1.009 | M2 |
| Qwen3-4B Q4_K_M | Q4_K/Q6_K | ×1.099 | ×0.999 | M2 |
| Gemma-4-E4B Q4_0 (gemma4) | Q4_0/Q8_0 | ×1.172 | ×1.018 | M2 |
| OLMoE-1B-7B (olmoe, 64 experts) | Q4_K/Q6_K | ×1.093 | ×1.003 | M2 |
| Granite-4.0-H-Tiny (Mamba2+MoE) | Q4_K/Q6_K | ×1.017 | ×1.004 | M2 |
| LFM2.5-8B-A1B (lfm2moe) | Q4_K/Q6_K | ×1.116 | ×1.004 | M2 |
| Llama-3.1-8B Q4_K_M (llama) | Q4_K/Q6_K | ×1.093 | ×0.981¹ | M2 |
| Qwen3.5-9B (qwen35, GDN hybrid) | Q4_K/Q6_K/Q5_K | ×1.098 | ×1.005 | M2 |
| DeepSeek-V2-Lite (deepseek2, MLA+MoE) | Q4_K/Q5_0/Q8_0/Q6_K | ×1.051² | ×1.012 | M2 (re-test) |
| gpt-oss-20B (gpt-oss, MXFP4 MoE) | MXFP4/Q8_0 | ×1.082 | ×1.004 | M2 |
| Qwen3-30B-A3B (qwen3moe, 128 experts) | Q4_K/Q6_K | ×1.134 | ×0.996 | M2 |
| Qwen3.6-27B (qwen35, dense) | Q4_K/Q6_K | ×1.104 | ×1.004 | M2 |
| Qwen3.6-35B-A3B (qwen35moe, 256 experts) | Q4_K/Q5_K/Q8_0/Q6_K | ×1.133 | ×0.997 | M2 |

¹ Prefill primarily uses MMQ. These pp512 differences were within the observed run-to-run variability.

² DeepSeek-V2-Lite measured ×0.965 in the first tg128 pass. After a fresh warm-up, every paired re-test favored the patch. The median ratio was ×1.051, and the long-context ratio was ×1.066. The server decode ratios for this model were ×1.038 to ×1.056.

Granite and RWKV7 showed smaller tg128 gains. The Mamba2 scan and small operations in Granite, and the recurrence in RWKV7, limit the share of decode time spent in weight GEMVs.

### 6.2 Long-context decode (tg128, depth 4096)

| Model | Throughput ratio | Method |
| --- | --- | --- |
| Qwen3-4B Q4_K_M | ×1.082 | M3 |
| Llama-3.1-8B Q4_K_M | ×1.087 | M3 |
| gpt-oss-20B | ×1.086 | M3 |
| Qwen3-30B-A3B | ×1.079 | M3 |
| Qwen3.6-35B-A3B | ×1.123 | M3 |
| DeepSeek-V2-Lite (re-test) | ×1.066 | M3 |

### 6.3 Llama-3.1-8B-Instruct quantization sweep

| Type | tg128 throughput ratio | Method |
| --- | --- | --- |
| Q1_0¹ | ×1.087 | Q + M2 |
| Q2_0¹ | ×1.106 | Q + M2 |
| IQ1_S | ×1.150 | Q + M2 |
| IQ1_M | ×1.172 | Q + M2 |
| IQ2_XXS | ×1.048 | Q + M2 |
| IQ2_XS | ×1.067 | Q + M2 |
| IQ2_S | ×1.064 | Q + M2 |
| IQ2_M | ×1.039 | Q + M2 |
| Q2_K | ×1.139 | Q + M2 |
| IQ3_XXS | ×1.094 | Q + M2 |
| IQ3_XS | ×1.059 | Q + M2 |
| IQ3_S | ×1.040 | Q + M2 |
| IQ3_M | ×1.039 | Q + M2 |
| Q3_K_M | ×1.108 | Q + M2 |
| IQ4_NL | ×1.111 | Q + M2 |
| IQ4_XS | ×1.111 | Q + M2 |
| Q4_0 | ×1.088 | Q + M2 |
| Q4_1 | ×1.070 | Q + M2 |
| Q4_K_M | ×1.093 | Q + M2 |
| Q5_0 | ×1.111 | Q + M2 |
| Q5_1 | ×1.121 | Q + M2 |
| Q5_K_M | ×1.094 | Q + M2 |
| Q6_K | ×1.030 | Q + M2 |
| Q8_0 | ×1.078 | Q + M2 |

¹ Q1_0 and Q2_0 were included for kernel coverage. Both delivered poor model quality on this workload. The geometric mean throughput ratio across the sweep is ×1.087. Section 4 describes the accuracy checks.

## 7. Real use cases (llama-server)

| Config | Request | Prompt throughput ratio | Decode throughput ratio | Output identical to baseline | Method |
| --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B Q4_K_M | chat | ×0.998 | ×1.093 | No¹ | M4 |
|  | long | ×0.998 | ×1.093 | No¹ | M4 |
|  | code | ×0.993 | ×1.091 | No¹ | M4 |
| Qwen3-4B Q4_K_M | chat | ×0.973 | ×1.100 | No¹ | M4 |
|  | long | ×0.967 | ×1.083 | No¹ | M4 |
|  | code | ×1.005 | ×1.098 | No¹ | M4 |
| Gemma-4-E4B Q4_0 | chat | ×1.028 | ×1.174 | Yes | M4 |
|  | long | ×1.007 | ×1.167 | Yes | M4 |
|  | code | ×0.998 | ×1.178 | Yes | M4 |
| Qwen3.5-9B | chat | ×0.997 | ×1.110 | Yes | M4 |
|  | long | ×0.999 | ×1.102 | Yes | M4 |
|  | code | ×1.010 | ×1.105 | No¹ | M4 |
| Qwen3.5-9B + MTP | chat | ×0.998 | ×1.011 | Yes (same acceptance rate) | M5 |
|  | long | ×1.001 | ×1.015 | Yes (same acceptance rate) | M5 |
|  | code | ×1.016 | ×1.014 | Yes (same acceptance rate) | M5 |
| DeepSeek-V2-Lite | chat | ×1.005 | ×1.056 | No¹ | M4 |
|  | long | ×1.002 | ×1.052 | Yes | M4 |
|  | code | ×1.015 | ×1.038 | No¹ | M4 |
| gpt-oss-20B | chat | ×1.004 | ×1.086 | Yes | M4 |
|  | long | ×1.000 | ×1.078 | Yes | M4 |
|  | code | ×1.018 | ×1.086 | Yes | M4 |
| Qwen3-30B-A3B | chat | ×1.002 | ×1.096 | No¹ | M4 |
|  | long | ×0.986 | ×1.093 | No¹ | M4 |
|  | code | ×1.021 | ×1.113 | No¹ | M4 |
| Qwen3.6-35B-A3B | chat | ×1.018 | ×1.129 | Yes | M4 |
|  | long | ×1.008 | ×1.126 | Yes | M4 |
|  | code | ×1.098² | ×1.126 | Yes | M4 |

¹ Within each build, repeated greedy requests produced the same output. On some models the baseline and patch diverged at a near-tie, consistent with the Q6_K numerical behavior in section 4.

² The short code prompt is sensitive to timer granularity. Interpret its prompt ratio alongside the longer requests for the same model.

MTP showed smaller decode gains. The main model verifies two tokens per step on the multi-column path. Only the draft head uses single-column MMVQ.
