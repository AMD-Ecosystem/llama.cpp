# RDNA4_M MMVQ Decode Review on b12468

This directory documents the RDNA4_M MMVQ optimization on the `zhenglin/llama.cpp-b12468-upstream-review` branch. It records the code commit, reported test evidence, and known limitations for review of this branch.

**Known correctness limitation:** the optimization exposes a row-tail bounds issue in additional single-column odd-row MoE tests. The fix from [ggml-org/llama.cpp#31333](https://github.com/ggml-org/llama.cpp/pull/31333) is not included in the code commit documented here.

## Code and evidence

| Item | Value |
|---|---|
| Repository | `AMD-Ecosystem/llama.cpp` |
| Review branch | `zhenglin/llama.cpp-b12468-upstream-review` |
| Community baseline | `b12468` |
| Baseline commit | `140a27987441a4d78804fff1183b6365b0ec8197` |
| Optimization commit | `1faaa36e4d118751f36084eab2f4463d6749d4d6` |
| Changed source file | [`ggml/src/ggml-cuda/mmvq.cu`](../../ggml/src/ggml-cuda/mmvq.cu) |
| Code diff | 14 insertions, 2 deletions, one source file |
| Reported test date | 2026-12-01 |
| Tested platform | gfx1171, Windows 11, HIP backend |
| Full test report | [MMVQ-b12468-full-test-report.md](./MMVQ-b12468-full-test-report.md) |

The report identifies the tested candidate as unmodified b12468 plus `RDNA4_M-mmvq-decode-a2c942dcf.patch`. The optimization commit above records the corresponding parameter changes. The test measurements predate the creation of that commit.

Source patch SHA-256:

```text
4ACD8FA8E28071B2B3DF83E302BD8D086581D7250494A5560A701D92643AA237
```

## What changes

The code adds a dedicated RDNA4_M MMVQ parameter table and selects it in both the device-side and host-side architecture paths. RDNA4_M previously used the RDNA2 table.

The parameter changes are limited to single-column execution (`ncols_dst == 1`), used for single-token decode:

| Path / type | Warps per block | Rows per block |
|---|---:|---:|
| Single-column Q6_K | 2 | 2 |
| Single-column NVFP4 | 1 | 1 |
| Other single-column MMVQ types | 1 | 2 |
| Multi-column RDNA4_M execution | 1 | 1 |

Multi-column parameters match the baseline. Other architecture tables are unchanged by this optimization commit. The report also records that the RDNA `small_k` and `halve_iters` paths are unaffected.

## Known correctness issue and external fix

The existing single-column MoE row-tail guard uses `stride_col_dst` as a row bound. With two rows per block, an odd-row matrix can cause a tail row to be written into the next expert slot.

The additional tests reported failures in `MUL_MAT_ID` cases with `n_mats=4`, `n_used=2`, `m=63` or `65`, `n=1`, and `k=256`, plus a fused Q4_0 case. The three rounds had 25, 22, and 25 failures, respectively.

The report documents a separate build containing the MMVQ patch plus the fix from #31333. That combination passed all 5,708 cases in each of three rounds. Those combined-build results do not describe the patch-only commit on this branch.

As checked on 2026-12-02, #31333 was open and unmerged, with head `bcc4b2258a158491cf1800a66748d04948768ef7`. Reviewers should verify its current status if they use that fix in a separate validation build.

The tested real-model configurations did not exhibit this odd-row failure. That observation does not establish correctness for every supported tensor shape. The row-tail issue remains unresolved in the optimization commit and needs the external fix or an equivalent correction for general integration.

## Reported correctness results

| Test | Unmodified b12468 | MMVQ patch only |
|---|---|---|
| Upstream MUL_MAT family | 5,588 / 5,588 in each of 3 rounds | 5,588 / 5,588 in each of 3 rounds |
| Full test-backend-ops suite | 20,457 / 20,457, 1 round | 20,457 / 20,457, 1 round |
| Suite including additional odd-row cases | 5,708 / 5,708 in each of 3 rounds | 5,683 / 5,708; 5,686 / 5,708; 5,683 / 5,708 |

The standard suites pass, while the additional odd-row cases reveal the known issue above. This is not an all-tests-pass result.

## Reported performance

The following values are taken from the full test report and compare the MMVQ patch with unmodified b12468 on the tested gfx1171 platform.

| Measurement | Reported result |
|---|---|
| End-to-end decode | tg128 geometric mean approximately **+10.5%** across 21 model configurations covering 16 architectures; individual gains **+1.7% to +19.3%** |
| Llama-3.1-8B decode across 24 quantization configurations | tg128 geometric mean **+8.7%**; individual gains +3.0% to +17.2% |
| Decode after a 4K-token context | +6.6% to +12.3% in the reported configurations |
| Single-column MUL_MAT kernel measurements | Reported geometric speedup 1.135x |
| Single-column MoE / fused kernel measurements | Reported geometric speedup 1.184x |
| Real DeepSeek decode shapes | Reported geometric speedup 1.178x |
| Multi-column controls | Reported overall ratios near 1.002x; parameters unchanged |
| Prefill | Reported overall ratio near 1.001x |
| llama-server decode | +3.8% to +17.8%; MTP configurations +1.1% to +1.5% |

The report uses warm-ups, repeated paired A/B measurements, medians, and additional measurements for unstable cases. It gives the actual rounds and variability for individual results.

Performance findings apply to the tested platform and configurations. In particular, small differences in unchanged control paths should be read together with their measurement spread. See the report for individual measurements and the DeepSeek re-test.

## Numerical behavior

The two-warp Q6_K path changes the FP32 reduction order. Some tested models therefore show small PPL/KLD differences and different greedy continuations. Reported PPL changes across the main-model comparisons range from approximately -0.12% to +0.67%.

In the reported tests, models without Q6_K weights inside their layers were bit-identical to the baseline. That result should not be generalized to every model or path containing Q6_K.

The report includes the baseline `-ub 1` versus `-ub 2` comparison as a numerical reference. A PPL difference smaller than the reported standard error alone does not establish numerical equivalence.

## Reviewing and reproducing the evidence

Inspect the recorded code commit directly:

```powershell
git show --stat 1faaa36e4d118751f36084eab2f4463d6749d4d6
git diff b12468 1faaa36e4d118751f36084eab2f4463d6749d4d6 -- ggml/src/ggml-cuda/mmvq.cu
```

These commands inspect the optimization independently of any later documentation commits.

The [full test report](./MMVQ-b12468-full-test-report.md) provides the build/runtime setup, test methods, per-model measurements, correctness counts, and accuracy results. Reproducing the extended odd-row and DeepSeek cases requires the local test-case diffs and scripts named in that report; obtain those artifacts from the test author.

Keep validation results for the patch-only build separate from results for any build containing #31333 or another bounds fix. Any source, build, or runtime changes require corresponding validation before the earlier results can be applied to the new configuration.
