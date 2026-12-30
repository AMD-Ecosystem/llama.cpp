# CK FMHA for gfx11 Qwen vision

This branch adds an experimental Composable Kernel Flash Attention path for the
Qwen3.5 vision prefill shape used on gfx1171:

- Q: F32; K/V: F16; output: F32
- head dimension: 72, padded through the CK D128 kernel
- sequence length: 4096; heads: 16; batch: 1
- no mask, bias, softcap, LSE, dropout, qscale, or sink

The runtime gate is intentionally narrow. Unsupported devices, tensor layouts,
types, shapes, or scales fall back to the existing llama.cpp implementation.

## Dependency

Composable Kernel is provided by the `third_party/rocm-libraries` Git
submodule. The gitlink is pinned to the following commit, not a branch name:

```text
5d4c7a9ca5ced26bcfab931b310baf90cfbeadb4
```

On Windows, enable long paths before initializing this large monorepo. A sparse
checkout is optional but avoids materializing unrelated ROCm projects:

```powershell
git config core.longpaths true
git submodule update --init --depth 1 third_party/rocm-libraries
git -C third_party/rocm-libraries sparse-checkout init --cone
git -C third_party/rocm-libraries sparse-checkout set projects/composablekernel
git -C third_party/rocm-libraries checkout --detach 5d4c7a9ca5ced26bcfab931b310baf90cfbeadb4
```

## Build

Configure the HIP backend for gfx1171. `GGML_HIP_CK_PATH` defaults to the
submodule's `projects/composablekernel` directory and normally does not need an
override:

```powershell
cmake -S . -B build-ck-fa -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_HIP=ON `
  -DGGML_HIP_CK_FA=ON `
  -DGPU_TARGETS=gfx1171 `
  -DGGML_HIP_GRAPHS=OFF `
  -DGGML_HIP_NO_VMM=ON `
  -DGGML_BACKEND_DL=ON `
  -DGGML_NATIVE=OFF `
  -DLLAMA_BUILD_SERVER=ON

cmake --build build-ck-fa --target llama-server -j 8
```

The Windows ROCm SDK build also requires its `bin`, `lib`, LLVM `bin`, and the
Windows SDK `x64` directory containing `mt.exe` on `PATH`.

## Optimized launch

Enable CK FMHA at runtime with `GGML_HIP_CK_FA=1`:

```powershell
$env:GGML_HIP_CK_FA = '1'

build-ck-fa\bin\llama-server.exe `
  -m C:\Jing\test\model\Qwen3.5-9B-Q4_K_M.gguf `
  --mmproj C:\Jing\test\model\mmproj-F16.gguf `
  -c 8192 -ngl 99 `
  --host 127.0.0.1 --port 8191 `
  --reasoning off --no-cache-prompt
```

Unset `GGML_HIP_CK_FA` to run the native llama.cpp baseline. A successful CK
dispatch prints:

```text
ggml_hip: using CK Flash Attention for Qwen vision D72/S4096/H16
```

## Benchmark

The same model, projector, image, prompt (`describe this image`), and three
uncached requests were used for both modes. Both modes used the same
CK-capable binary; only the `GGML_HIP_CK_FA` runtime setting changed. The first
request was treated as warm-up, and the relative results below use the mean of
the remaining two steady-state requests:

| Metric | Relative change with CK FMHA |
| --- | ---: |
| Steady-state prefill throughput | +9.74% (`1.097x`) |
| Steady-state prompt latency | -8.88% |
| Steady-state decode throughput | -1.76% |

Excluding the warm-up request, mean prefill throughput improved by **9.74%**
(`1.097x`) and mean prompt latency fell by **8.88%**. Decode throughput changed
by **-1.76%**, which was treated as no material change.

Each mode produced stable output across its three runs with zero cached prompt
tokens. CK-off and CK-on answers had equivalent image descriptions, but they
were not byte-for-byte identical. A layer-by-layer comparison of all 27 vision
attention outputs against the native WMMA path exceeded 30 dB SNR for every
layer and in aggregate.