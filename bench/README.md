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
| `gpu/exp_*_sycl.cpp`, `cpu/exp_drbg_rate.cpp` | Experiments on the path between the host and the kernels (`OPENPQC_PERF_EXPERIMENTS`): overlapped copies, launch variants and sizes, host randomness, ML-DSA's variants, SLH-DSA verification |
| `compare_gpu.py`, `compare_latency.py` | Tables from the CSV files |
| `measure_variants.py` | Times the backends' launch variants against the library's kernels on one device, and says whether any is slower ([Device classes](#device-classes-of-the-launch-variants)) |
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

## Device classes of the launch variants

A build with `OPENPQC_PERF_EXPERIMENTS` holds launch variants of the three SYCL backends
([ML-KEM](../src/ML/KEM/sycl/openpqc_mlkem_sycl.h), [ML-DSA](../src/ML/DSA/README.md#gpu-backend-sycl),
[SLH-DSA](../src/SLH/DSA/README.md#experiments)). The sizes at which they change what they launch were fitted on one
GPU, so a context takes a variant only on a device of a class on which the variant was measured and kept; on
every other device it keeps the library's kernels, whatever variant it is asked for. The classes are those of `device_class` (`src/Core/sycl/opqc_sycl_runtime.hpp`): a GPU of
NVIDIA, a CPU device, and `other`. Each backend's table is `experiment::measured_on` in its source:

| Class | ML-KEM | ML-DSA | SLH-DSA Verify | Measured on |
| --- | --- | --- | --- | --- |
| NVIDIA GPU | both variants | both | both | An RTX 2080 SUPER, under DPC++ and under AdaptiveCpp |
| CPU device | 1 (the PRF outputs in one launch) | none | 1 (Verify's own launch size) | AdaptiveCpp's OpenMP host device, 32 virtual cores |
| `other` (the GPUs of other vendors, accelerators) | none | none | none | Not measured |

To measure a device, build with `OPENPQC_PERF_EXPERIMENTS` and the benchmarks, and run

```sh
python3 bench/measure_variants.py build --device 0     # the index that the GPU tests print for the device
```

It runs the three experiment programs, which take the variants on any device
(`opqc_sycl_<scheme>_testing_set_any_device`), and writes for every size of call the time on each variant as a
multiple of the time on the library's kernels, and for every variant whether any call was slower (by more than 5 %).
A variant that is no slower anywhere may be added for that class in `measured_on`; a new class (the GPUs of another
vendor) also needs its line in `device_class`, and its row here. The test case "device classes" of the fault-injection tests then
checks what a context of the device takes.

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
at which the variants switch is a little too high. The variants are kept on the class all the same; the sizes are
not yet fitted again. On the CPU device a variant is kept only where no call was slower by more than 5 %.

The RTX 2080 SUPER is the only GPU measured. Another NVIDIA GPU takes the variants because of its class, with
sizes that follow its count of compute units; nothing has shown yet that they gain there.

## Limits

NVIDIA's evaluation licence treats cuPQC's benchmark results as confidential, so this repository does not publish
them: keep the output of the `gpu/*.cu` programs out of public places.
