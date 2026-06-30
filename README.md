# Unified GPU Acceleration Framework for Post-Quantum Lattice Signatures

## Overview

This repository contains a CUDA batch-processing framework for post-quantum lattice signatures. It implements a unified GPU acceleration skeleton for ML-DSA and Aigis-sig while preserving scheme-specific semantics through compile-time specialization.

The implementation supports six signature variants:

| Executable | Signature scheme | Compile-time selection |
| --- | --- | --- |
| `mldsa44.exe` | ML-DSA-44 | `-DALGORITHM=1 -DPARAM_MODE=2` |
| `mldsa65.exe` | ML-DSA-65 | `-DALGORITHM=1 -DPARAM_MODE=3` |
| `mldsa87.exe` | ML-DSA-87 | `-DALGORITHM=1 -DPARAM_MODE=5` |
| `aigis1.exe` | Aigis-sig1 | `-DALGORITHM=2 -DPARAM_MODE=1` |
| `aigis2.exe` | Aigis-sig2 | `-DALGORITHM=2 -DPARAM_MODE=2` |
| `aigis3.exe` | Aigis-sig3 | `-DALGORITHM=2 -DPARAM_MODE=3` |

Each executable performs:

1. A single-instance correctness test: key generation, signing, verification, and tamper rejection.
2. Batched GPU benchmarking for `Keygen`, `Sign`, and `Verify`.
3. Optional batch-size sweeps and throughput CSV generation.

## Features

- Supports ML-DSA-44/65/87 and Aigis-sig1/2/3.
- Uses compile-time specialization instead of runtime algorithm dispatch.
- Shares the GPU hot path for Keccak, forward NTT, matrix-vector multiplication, Montgomery multiplication, and coefficient reduction.
- Keeps scheme-specific logic separate for challenge generation, rounding, norm checks, signature packing, and verification predicates.
- Uses Structure-of-Arrays (SoA) memory layout for batched public keys, secret keys, signatures, and intermediate buffers.
- Provides staged batch pipelines for Keygen and Verify.
- Provides multiple Sign paths, including precomputed monolithic, warp-level, and decomposed pipeline strategies.
- Includes benchmark modes for shared key/message/precomputation measurements and independent real-batch measurements.

## Repository Layout

```text
.
└── cuAML_DSA/
    ├── src/
    │   ├── build_all.bat          # Builds all six CUDA executables
    │   ├── cuda_build_env.bat     # CUDA/MSVC build environment helper
    │   ├── main.cu                # CLI, correctness test, benchmark driver
    │   ├── config.h               # Algorithm selection macros
    │   ├── params.h               # Unified ML-DSA/Aigis-sig parameters
    │   ├── sign.cuh               # Signature API and scheme-specific logic
    │   ├── batch_keygen.cuh       # Batched Keygen pipeline
    │   ├── batch_sign.cuh         # Batched Sign pipeline
    │   ├── batch_sign_warp.cuh    # Warp-level Sign path
    │   ├── batch_verify.cuh       # Batched Verify pipeline
    │   ├── batch_ntt.cuh          # Batched NTT helpers
    │   ├── batch_ops.cuh          # Batched polynomial/vector operators
    │   ├── ntt.cuh                # NTT implementation
    │   ├── poly.cuh               # Polynomial operations
    │   ├── polyvec.cuh            # Polynomial-vector operations
    │   ├── packing.cuh            # Key/signature packing
    │   ├── rounding.cuh           # Rounding and hint logic
    │   ├── reduce.cuh             # Modular reduction
    │   ├── symmetric.cuh          # Symmetric hash/XOF wrappers
    │   ├── fips202.cuh            # SHAKE/SHA3 implementation
    │   └── build/
    │       └── bin/               # Generated executables after build_all.bat
```

## Requirements

- Windows
- NVIDIA GPU
- CUDA Toolkit with `nvcc`
- NVIDIA driver compatible with the installed CUDA Toolkit
- Microsoft Visual Studio Build Tools or Visual Studio with the C++ workload
- `cl.exe` available in the current shell, or discoverable by `cuda_build_env.bat`

The build helper can auto-detect the GPU compute capability through `nvidia-smi`. If detection fails, it defaults to `sm_89`.

## Build

From the repository root:

```bat
cd cuAML_DSA\src
.\build_all.bat
```

This recompiles all six executables into:

```text
cuAML_DSA/src/build/bin/
```

The build helper tries to detect the GPU compute capability automatically. For an RTX 4090/4090D or other Ada GPU, the explicit form is:

```bat
.\build_all.bat sm_89
```

For an Ampere GPU such as `sm_86`, use:

```bat
.\build_all.bat sm_86
```

The build script supports four build modes:

```bat
.\build_all.bat [sm_86|sm_89] [auto|native|native-fast|ptx]
```

Mode summary:

| Mode | Description |
| --- | --- |
| `auto` | Default mode. Uses `native` for `sm_89`, otherwise `native-fast`. |
| `native` | Native SASS build with the normal NVCC optimization flags. |
| `native-fast` | Native SASS build with faster compilation settings for smaller/local GPUs. |
| `ptx` | PTX-only fallback for environments where native assembly is problematic. |

The script builds all six variants:

```text
mldsa44.exe
mldsa65.exe
mldsa87.exe
aigis1.exe
aigis2.exe
aigis3.exe
```

## Run

Use the generated executable for the target parameter set. After building from `cuAML_DSA\src`, run binaries from `.\build\bin\`.

Example: run Aigis-sig2 with batch size `16384`:

```bat
.\build\bin\aigis2.exe --batch 16384
```

Run all six variants with batch size `16384`:

```bat
.\build\bin\mldsa44.exe --batch 16384
.\build\bin\mldsa65.exe --batch 16384
.\build\bin\mldsa87.exe --batch 16384

.\build\bin\aigis1.exe --batch 16384
.\build\bin\aigis2.exe --batch 16384
.\build\bin\aigis3.exe --batch 16384
```

General usage:

```bat
<executable> [--batch N] [--sweep] [--throughput] [--sample-only] [--keygen-compare] [--bench-paper] [--bench-independent] [--profile] [--quiet]
```

Options:

| Option | Description |
| --- | --- |
| `--batch N` | Set the batch size. Default: `4096`. |
| `--sweep` | Sweep batch sizes from `64` to `32768`. |
| `--throughput` | Run a throughput scan from `256` to `32768`, average 10 runs, and write CSV output. |
| `--sample-only` | Run sample-only microbenchmarks and skip NTT, MatVec, packing, signing, and verification. |
| `--keygen-compare` | Compare the old and active Keygen paths, then exit. |
| `--bench-paper` | Shared key/message/precomputation benchmark mode. This is the default. |
| `--bench-independent` | Independent real-batch mode with independent Keygen seeds. |
| `--profile` | Print lightweight pipeline/profile annotations. |
| `--quiet` | Suppress Phase 1 hex dumps while keeping benchmark output. |

## Example Workflows

Run the default benchmark for ML-DSA-44:

```bat
.\build\bin\mldsa44.exe
```

Run the shared-precomputation benchmark at batch size 16384:

```bat
.\build\bin\aigis1.exe --batch 16384
```

Run an independent real-batch benchmark:

```bat
.\build\bin\mldsa65.exe --batch 4096 --bench-independent
```

Run a batch sweep:

```bat
.\build\bin\aigis2.exe --sweep
```

Generate throughput CSV data:

```bat
.\build\bin\mldsa87.exe --throughput
```

The throughput scan writes:

```text
figure/throughput.csv
```

relative to the process working directory.

## Output

A normal run prints target information, correctness status, and throughput rows. The benchmark reports each operation separately:

```text
Operation        Batch    Time(ms)    Throughput
---------        -----    --------    ----------
Keygen           ...      ...         ... ops/s
Sign             ...      ...         ... ops/s
Verify           ...      ...         ... ops/s
```

The correctness phase checks:

- Keypair generation.
- Signature generation.
- Signature verification.
- Tamper rejection after flipping one signature bit.

## Benchmark Scope

The reported benchmark configuration uses an NVIDIA RTX 4090D in shared key/message/precomputation mode. The benchmark unit is operation throughput for batched `Keygen`, `Sign`, and `Verify`.

Representative results at batch size `16384`:

| Target | Keygen ops/s | Sign ops/s | Verify ops/s |
| --- | ---: | ---: | ---: |
| ML-DSA-44 | 2,391,343 | 1,330,539 | 4,016,896 |
| ML-DSA-65 | 1,567,243 | 765,422 | 4,000,024 |
| ML-DSA-87 | 1,336,771 | 368,774 | 2,863,375 |
| Aigis-sig1 | 2,470,668 | 2,445,062 | 7,050,962 |
| Aigis-sig2 | 1,957,234 | 1,746,839 | 5,189,298 |
| Aigis-sig3 | 1,698,550 | 771,352 | 4,180,466 |

Actual results depend on GPU model, CUDA version, driver version, clock behavior, build mode, and system load.

## Notes

- This code is intended for research and performance evaluation.
- It has not undergone an independent security audit.
- The benchmark uses randomized test material for correctness and performance experiments; review and adapt randomness handling before any production use.
- The default benchmark mode uses shared key/message/precomputation. Use `--bench-independent` when measuring independent real-batch behavior.
- Sign throughput is more sensitive than Keygen and Verify because rejection sampling creates tail-latency and path-selection effects.
