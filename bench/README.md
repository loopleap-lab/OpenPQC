# Benchmarks

Programs that measure OpenPQC on CPUs and on SYCL devices, the script that runs them all, and the scripts that
turn their CSV output into tables and figures. They are built with the project (`OPENPQC_BUILD_BENCHMARKS`).

## Files

| Path | Contents |
| --- | --- |
| `run_benchmarks.sh` | Runs the CPU and GPU benchmarks and writes their output to one directory |
| `cpu/bench_*_cpu_mt.cpp` | CPU throughput on 1 to T threads: OpenPQC against the reference implementations, their AVX2 code included where built |
| `gpu/bench_*_sycl.cpp` | Throughput and latency of each scheme on a SYCL device, per parameter set and batch size |
| `gpu/bench_primitives_sycl.cpp` | The math core's Keccak-f[1600], SHA-2 and NTTs as stand-alone GPU kernels |
| `gpu/profile_stages_sycl.cpp`, `gpu/profile_*_stages_sycl.cpp` | Time per stage of each scheme's GPU pipeline |
| `gpu/bench_latency_sycl.cpp` | Latency of a small example program, step by step |
| `gpu/*.cu` | Optional NVIDIA cuPQC baselines (`OPENPQC_CUPQC_DIR`) |
| `gpu/exp_*_sycl.cpp`, `cpu/exp_drbg_rate.cpp` | Experiments on the path between the host and the kernels (`OPENPQC_PERF_EXPERIMENTS`): overlapped copies, launch sizes, host randomness, the team sizes of SLH-DSA's Verify |
| `compare_gpu.py`, `compare_latency.py` | Tables from the CSV files |
| `plot_cpu_vs_gpu.py`, `plot_platforms.py`, `plot_latency.py` | Figures from the CSV files |
| `bench_common.hpp` | Statistics, timing and GPU monitoring shared by the benchmarks |
| `CMakeLists.txt` | The benchmark targets, built with `OPENPQC_BUILD_BENCHMARKS` |
| [`hipergator/`](hipergator/README.md) | Scripts and results for HiPerGator (University of Florida) |

## Use it

The benchmark suite measures CPU latency and throughput, GPU batch throughput, and pipeline stages.
On Linux, collect CPU measurements from a build with benchmarks enabled:

```sh
cmake -S . -B build -DOPENPQC_BUILD_BENCHMARKS=ON
cmake --build build -j
bench/run_benchmarks.sh results/local
```

For GPU runs, configure `SYCL_RUNS` with the build directory and device index as described in
[run_benchmarks.sh](run_benchmarks.sh). Record the compiler, device, batch size, and transfer
costs when comparing results; batch throughput and single-operation latency measure different things.

## Results

- [ML-DSA results and methodology](../src/ML/DSA/README.md#performance)
- [SLH-DSA results and methodology](../src/SLH/DSA/README.md#performance)
- [HiPerGator runs and results](hipergator/README.md) for Intel Xeon, AMD EPYC, NVIDIA L4, and NVIDIA B200
- [Cross-platform plotting script](plot_platforms.py)
- The GPU designs, with the experiments behind them: [ML-KEM](../src/ML/KEM/README.md#gpu-backend-sycl),
  [ML-DSA](../src/ML/DSA/README.md#gpu-backend-sycl) and [SLH-DSA](../src/SLH/DSA/README.md#gpu-backend-sycl);
  the measurements and the comparison with published GPU work in
  [docs/GPU_ACCELERATION.md](../docs/GPU_ACCELERATION.md)
- The HiPerGator plots are in [figures/](../figures/), next to the logo.

## The launch variants on a device

Until December 2026 a build with `OPENPQC_PERF_EXPERIMENTS` held launch variants of the three SYCL backends, which a
context ran on request. The library has since taken those that gained: ML-KEM's stages side by side and its PRF
outputs in one launch ([ML-KEM](../src/ML/KEM/README.md#gpu-backend-sycl)), ML-DSA's shared KeyGen launch and
Verify's shared and in-step launches ([ML-DSA](../src/ML/DSA/README.md#experiments)), and SLH-DSA's Verify with a
team of work-items per signature in launches of its own size ([SLH-DSA](../src/SLH/DSA/README.md#experiments)).
ML-DSA's shared launch and in-step challenge for Sign gained 0 to 4 % and were left out. Every device takes them,
whatever its vendor; nothing in the backends asks which GPU it is. The sizes at which ML-DSA's launches switch follow
the number of compute units that the device reports; the constants in them were fitted on one GPU. The programs that
compared the variants with the earlier kernels (`exp_mlkem_launch_sycl`, `exp_mldsa_launch_sycl` and
`measure_variants.py`) are in the history before the change (commit dc5f6a6); `exp_slhdsa_verify_sycl` remains, for
Verify's team sizes.

Measured on 2026-11-29 on one machine, kernels only, medians: every operation of every parameter set (SLH-DSA
Verify: SHA2-128s with SHA2-128f under DPC++, with SHAKE-256f under AdaptiveCpp) on each variant, in calls of 1 to
32,768 operations on the GPU (ML-DSA and SLH-DSA: to 4,096) and of 1, 32, 512 and 4,096 on the CPU device. A cell is
the time on a variant as a multiple of the time on the library's kernels in the same run, from the smallest to the
largest over all those calls, for variant 1 / variant 2 / both:

| Device | ML-KEM | ML-DSA | SLH-DSA Verify |
| --- | --- | --- | --- |
| RTX 2080 SUPER, DPC++ | 0.94–1.02 / 0.48–1.05 / 0.45–1.04 | 0.61–1.04 / 0.77–1.02 / 0.45–1.04 | 0.008–1.00 / 0.08–0.18 / 0.004–0.18 |
| RTX 2080 SUPER, AdaptiveCpp | 0.94–1.02 / 0.51–1.10 / 0.48–1.10 | 0.66–1.06 / 0.52–1.03 / 0.34–1.06 | 0.009–1.00 / 0.05–0.22 / 0.005–0.22 |
| OpenMP host device, AdaptiveCpp | 0.72–1.04 / 0.69–2.50 / 0.64–2.50 | 0.76–1.10 / 0.88–1.08 / 0.77–1.39 | 0.034–1.03 / 0.13–1.11 / 0.038–1.11 |

On the GPU a variant made these calls slower by more than 3 %, the same in two passes: ML-KEM-512 KeyGen of 4,096
with stages side by side (1.03 under DPC++, 1.10 under AdaptiveCpp), ML-KEM-1024 Encaps of 768 with the same
(1.05, 1.04), and ML-DSA-65 and -87 KeyGen of 768 with shared launches (1.04 to 1.06). 768 is the largest call
whose launches are shared on that card (16 operations per compute unit): for the larger parameter sets the size
at which the variants switch is a little too high, and the sizes are not yet fitted again. On the CPU device
SLH-DSA's team of work-items per signature made the verification of one signature 6 and 11 % slower and calls of
32 and more several times faster.

On an H100 (the campaign of December 2026, DPC++) no variant was slower than the earlier kernels at any size
measured: SLH-DSA's Verify 4 to 25 times as fast, ML-KEM's Decaps 1.6 to 2.2 and Encaps 1.3 to 1.7 times and ML-DSA's
Verify 1.4 to 2.3 times up to 1,024 operations, ML-DSA's KeyGen 5 to 21 % and Sign 0 to 4 %. No GPU of another vendor
has been measured with them yet.

## Limits

NVIDIA's evaluation licence treats cuPQC's benchmark results as confidential, so this repository does not publish
them: keep the output of the `gpu/*.cu` programs out of public places.
