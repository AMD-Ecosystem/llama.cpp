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
uncached requests were used for both modes:

| Mode | Three prefill results (tok/s) | Mean (tok/s) |
| --- | --- | ---: |
| CK off | 96.315, 105.981, 106.080 | 102.792 |
| CK on | 137.906, 155.878, 155.456 | 149.747 |

The three-run prefill mean improved from **102.792 to 149.747 tok/s**, a
**45.7% increase** (`1.457x`). Mean prompt latency fell by 31.27%. Decode was
essentially unchanged (11.462 versus 11.311 tok/s).

Each mode produced stable output across its three runs with zero cached prompt
tokens. CK-off and CK-on answers had the same token counts and equivalent image
descriptions, but they were not byte-for-byte identical. Earlier isolated
comparison measured NMSE around 0.001496, above llama.cpp's usual 0.0005
threshold, so this performance result does not establish strict numerical
equivalence.