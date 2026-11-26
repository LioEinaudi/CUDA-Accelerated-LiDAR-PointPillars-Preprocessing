# CUDA-Accelerated LiDAR PointPillars Preprocessing

A C++17/CUDA implementation of the LiDAR point-cloud-to-BEV preprocessing pipeline for PointPillars-style 3D object detection. Rather than treating GPU acceleration as an isolated kernel exercise, this project investigates the full systems bottleneck path—progressing from a standalone CPU reference and modular CUDA kernel wrappers to a profiling-guided, GPU-resident pipeline with reusable device workspaces.

> **Project Scope (`v1.0`)**: This repository focuses strictly on the geometric and data-parallel preprocessing path from raw KITTI Velodyne `.bin` point clouds to dense Bird's-Eye-View (BEV) pseudo-image tensors (`[9, 496, 432]`). Learned neural network components (the Pillar Feature Network linear/max-pooling layers and the 2D CNN detection backbone) are intentionally excluded; BEV construction uses deterministic channel-wise mean pooling so every stage can be numerically validated end-to-end against the CPU baseline.

---

## Performance Highlights

Evaluated on an **NVIDIA GeForce RTX 4060 Laptop GPU** using a 120,000-point KITTI frame (`17,353` in-range points, `16,645` non-empty pillars, `max_pillars = 20000`):

| Implementation Tier | End-to-End Latency | Speedup vs. Modular CUDA | Key Architectural Characteristic |
| --- | ---: | ---: | --- |
| **CPU Reference** | `39.36 ms` | — | Single-threaded C++17 baseline (`std::unordered_map` scatter + contiguous tensor buffers) |
| **CUDA Modular Wrappers (V4)** | `62.09 ms` | `1.00x` | Independent per-stage wrappers owning `cudaMalloc`/`cudaFree`, H2D/D2H transfers, and host `std::vector` materialization |
| **CUDA GPU-Resident Pipeline (V4)** | `3.70 ms` | `16.79x` | End-to-end device-resident intermediates; eliminates inter-stage CPU/GPU round trips |
| **CUDA Workspace Pipeline (V4)** | **`0.485 ms`** | **`128.07x`** *(7.79x vs. V4)* | Pre-allocated reusable device workspace across frames + elided redundant feature-buffer `cudaMemset` |

### Key Takeaways & Validation Summary

- **Why Naive GPU Wrappers Lost to CPU**: Fine-grained timing (`benchmark_cuda_timing`) and Nsight Systems profiling revealed that CUDA kernels accounted for **only `0.6%`** of the modular GPU timeline (e.g., `0.057 ms` kernel time vs. `30.17 ms` wrapper latency in feature generation), with `99.4%` spent in intermediate H2D/D2H copies and host output allocation.
- **Data-Movement Elimination**: Keeping intermediate buffers on the GPU in Pipeline V4 cut Device-to-Host (`DtoH`) timeline share from **`51.6%` to `1.9%`**, reducing single-call latency from `62.09 ms` to `3.70 ms`.
- **Sub-Millisecond Steady-State Execution**: Pre-allocating all 17 device buffers in `CudaPreprocessWorkspace` and removing unnecessary full-tensor `d_features` zeroing brought steady-state per-frame latency down to **`0.485 ms`** (20-run average, **`~81x` faster** than the `39.36 ms` CPU baseline).
- **Numerical Accuracy**: Full-frame debug validation (`validate_cuda_pipelinev4_kitti`) copies all `1,928,448` (`9 × 496 × 432`) BEV values back to host memory and verifies a maximum absolute difference of **`3.8147e-06`** against the CPU reference (tolerance `1e-3`).
- **Workload Scaling**: Across a 10-frame synthetic workload gradient (`60k → 150k` points, `3.2k → 17.5k` pillars), GPU-resident Pipeline V4 maintains stable latency (`3.65 ms` avg, `3.39–4.01 ms` range), achieving an **`8.24x` average speedup** (up to **`13.53x`** at 150k points) over modular CUDA wrappers.

### Measurement Boundaries

To keep performance claims transparent and reproducible:
1. **GPU-Resident Output Retention**: In production 3D detection pipelines, the preprocessed BEV tensor is consumed directly on GPU by a downstream backbone (e.g., TensorRT). Accordingly, the `V3`, `V4`, and `Workspace V4` benchmark paths keep the feature and BEV tensors in device memory and copy back only compact validation summaries (`filtered_count`, `num_pillars`, `stored_points`). Host-visible BEV export is isolated in `cudaPreprocessPipelineV4Debug`.
2. **Workspace Lifecycle Accounting**: The `0.485 ms` Workspace V4 figure measures steady-state per-frame latency across repeated calls after `createCudaPreprocessWorkspace`. One-time workspace allocation and `destroyCudaPreprocessWorkspace` cleanup are treated as lifecycle costs outside the per-frame loop.

---

## Pipeline Architecture & Operator Design

### End-to-End Dataflow

```text
KITTI .bin Point Cloud  [N × 4 float32: x, y, z, intensity]
   │
   ▼  1. Range Filtering
Filtered Points         [M × PointXYZI]                     x ∈ [0, 69.12), y ∈ [-39.68, 39.68), z ∈ [-3, 1)
   │
   ▼  2. Pillar Coordinate Mapping
Grid Coordinates        [M × PillarCoord (x, y)]            432 × 496 BEV grid (0.16 m × 0.16 m voxels)
   │
   ▼  3. Pillar Scatter (Grouping)
Unique Active Pillars   [P × PillarInfo] + [M] index map    P ≤ max_pillars, deduplicated via grid table
   │
   ▼  4. Fixed-Size Pillar Point Storage
Dense Pillar Buffer     [P, 100, PointXYZI]                 Truncated/zero-padded to max_points_per_pillar = 100
   │
   ▼  5. 9D Pillar Feature Generation
Pillar Feature Tensor   [P, 100, 9]                         (x, y, z, i, Δx_mean, Δy_mean, Δz_mean, Δx_center, Δy_center)
   │
   ▼  6. BEV Pseudo-Image Scatter
Dense BEV Tensor        [9, 496, 432]                       Contiguous [C, H, W] layout, channel-wise pillar mean
```

### Default Configuration (`include/config.hpp`)

| Parameter | Default Value | Notes |
| --- | --- | --- |
| Point Cloud Range (`x`, `y`, `z`) | `[0.0, 69.12)`, `[-39.68, 39.68)`, `[-3.0, 1.0)` m | Exclusive upper bounds prevent out-of-range grid indices |
| Pillar Voxel Size (`voxel_x`, `voxel_y`, `voxel_z`) | `0.16 m`, `0.16 m`, `4.0 m` | Produces a `432 × 496` (`grid_x × grid_y`) BEV grid |
| `max_points_per_pillar` | `100` | Excess points per pillar are truncated; unfilled slots are zero-padded |
| `max_pillars` | `12000` (`20000` in full-frame benchmarks) | Raised to `20000` in benchmarks so CPU and CUDA pillar counts match without capacity clipping |

### Stage-by-Stage CPU vs. CUDA Implementation

1. **Range Filtering (`cpu_range_filter.cpp` / `cuda_range_filter.cu`)**
   - **CPU**: Sequential scan appending in-range `PointXYZI` elements to `std::vector`.
   - **CUDA**: Implements two variants—an **atomic compaction** kernel (`atomicAdd` on a global counter, unordered output) and an **order-preserving stream compaction** path (`markValidKernel` → `thrust::exclusive_scan` → `scatterValidKernel`). The prefix-sum variant preserves deterministic input ordering and is used throughout the main benchmarks and GPU-resident pipelines.

2. **Pillar Coordinate Mapping (`cpu_pillar.cpp` / `cuda_pillar_coord.cu`)**
   - Computes discrete BEV indices `pillar_x = floorf((x - min_x) / voxel_x)` and `pillar_y = floorf((y - min_y) / voxel_y)`.
   - Maps `1 CUDA thread → 1 filtered point` with direct coalesced writes (`M` inputs → `M` coordinates, no atomics required).

3. **Pillar Scatter (`cpu_pillar_scatter.cpp` / `cuda_pillar_scatter.cu`)**
   - **CPU**: Hashes `key = pillar_y * grid_x + pillar_x` via `std::unordered_map<int, int>` to assign sequential pillar indices.
   - **CUDA**: Uses a dense BEV lookup table `d_key_to_pillar[grid_y * grid_x]` initialized to `-1` with a 3-state synchronization protocol:
     - `atomicCAS(&key_to_pillar[key], -1, -2)` claims exclusive ownership of a newly touched grid cell (`-2` = reservation in progress).
     - The winning thread allocates `pillar_index = atomicAdd(num_pillars, 1)`, initializes `pillars[pillar_index]`, issues `__threadfence()`, and publishes the index via `atomicExch`.
     - Concurrent threads hitting `-2` spin-wait (`atomicAdd(..., 0)`) until the valid index is published, then increment `pillars[pillar_index].point_count` via `atomicAdd`.

4. **Fixed-Size Pillar Point Storage (`cpu_pillar_storage.cpp` / `cuda_pillar_storage.cu`)**
   - Packs variable-length point groups into a flat `[max_pillars * max_points_per_pillar]` buffer indexed by `pillar_index * max_points_per_pillar + offset`.
   - Each CUDA thread reserves a slot via `offset = atomicAdd(&raw_point_count[pillar_index], 1)`. Only threads with `offset < max_points_per_pillar` write the point and increment `pillar_point_count[pillar_index]`, matching CPU truncation semantics.

5. **9D Pillar Feature Generation (`cpu_feature.cpp` / `cuda_feature.cu`)**
   - Generates a `[num_pillars, max_points_per_pillar, 9]` feature tensor encoding raw `(x, y, z, intensity)`, offsets to the pillar's arithmetic point mean `(x - mean_x, y - mean_y, z - mean_z)`, and offsets to the geometric voxel center `(x - center_x, y - center_y)`.
   - Executed as a two-kernel sequence: `ComputePillarMeanKernel` (`1 thread → 1 pillar` reducing stored points) followed by `GeneratePillarFeatureKernel` (`1 thread → 1 (pillar, point_offset)` slot).

6. **BEV Pseudo-Image Construction (`cpu_bev.cpp` / `cuda_bev.cu`)**
   - Scatters sparse pillar features into a dense `[9, 496, 432]` (`[C, H, W]`) tensor indexed by `(channel * height + y) * width + x`.
   - Because Pillar Scatter guarantees unique coordinates per active pillar, `BuildBevPseudoImageKernel` maps `1 thread → 1 (pillar_index, channel)` pair and writes the channel mean directly to global memory with zero atomic contention.

---

## Optimization Journey & Experimental Analysis

All single-frame experiments below use the same 120,000-point KITTI frame (`17,353` filtered points, `16,645` pillars, `1,928,448` BEV elements) on an NVIDIA GeForce RTX 4060 Laptop GPU after CUDA context warmup.

### 1. Baseline Diagnosis: Why Modular CUDA Wrappers Were Slower Than CPU

In the initial modular design (`include/cuda_preprocess.cuh`), each stage was wrapped as a self-contained C++ function taking and returning `std::vector`-backed host structures. While early stages beat the CPU, the end-to-end wrapper pipeline was slower (`50.62 ms` vs. `39.36 ms`):

| Stage | CPU Baseline (`ms`) | CUDA Modular Wrapper (`ms`) |
| --- | ---: | ---: |
| Range Filter | 1.555 | 0.623 |
| Pillar Coord | *(fused in scatter)* | 0.192 |
| Pillar Scatter | 3.731 | 0.319 |
| Pillar Storage | 7.634 | 9.972 |
| Pillar Feature (9D) | 21.416 | 29.062 |
| BEV Construction | 5.024 | 10.453 |
| **Total** | **39.361** | **50.620** |

### 2. Wrapper-Level Timing Breakdown (`benchmark_cuda_timing`)

Instrumenting the modular wrappers with fine-grained host/device timers exposed the root cause—kernel execution took well under `0.2 ms` across the entire pipeline, whereas host vector allocation/zero-initialization, PCIe round trips, and per-stage `cudaFree` calls dominated latency:

| Stage | Total Wrapper (`ms`) | H2D (`ms`) | Kernel / GPU (`ms`) | Host Alloc (`ms`) | D2H (`ms`) | `cudaFree` (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Range Filter** | 0.855 | 0.127 | `0.045` *(flag 0.010 + scan 0.029 + scatter 0.006)* | 0.020 | 0.066 | 0.154 |
| **Pillar Storage** | 8.390 | 0.058 | **`0.016`** | 4.867 | 2.655 | 0.687 |
| **Pillar Feature** | 30.168 | 2.721 | **`0.057`** *(mean 0.013 + feat 0.044)* | **19.523** | 6.225 | 1.486 |
| **BEV Pseudo-Image** | 9.220 | 5.750 | **`0.032`** | 1.004 | 0.822 | 1.351 |

In the 9D feature stage alone (`16,645 × 100 × 9 = 14,980,500` floats, `~57.1 MB`), the two CUDA kernels completed in **`0.057 ms`**, while materializing the host `std::vector<float>` and copying it over PCIe consumed **`25.75 ms`**.

### 3. Progressive GPU-Resident Pipeline Fusion (`V1 → V4`)

To eliminate intermediate host materialization, `cudaPreprocessPipelineV1` through `V4` progressively fused stages onto a single GPU-resident execution path:

| Pipeline Version | Fused GPU-Resident Stages | Modular Wrapper (`ms`) | GPU-Resident (`ms`) | Speedup |
| --- | --- | ---: | ---: | ---: |
| **Pipeline V1** | Range Filter + Coord + Scatter | 0.983 | 0.624 | `1.58x` |
| **Pipeline V2** | V1 + Pillar Point Storage | 12.133 | 1.635 | `7.42x` |
| **Pipeline V3** | V2 + 9D Pillar Features *(GPU-resident)* | 44.212 | 4.105 | `10.77x` |
| **Pipeline V4** | V3 + BEV Pseudo-Image *(GPU-resident)* | 62.091 | **3.698** | **`16.79x`** |

### 4. Reusable Pre-Allocated Workspace (`Workspace V4`)

Although `Pipeline V4` removed intermediate PCIe traffic, each call still executed 17 `cudaMalloc`/`cudaFree` pairs and zeroed the entire `d_features` buffer (`max_pillars × 100 × 9` floats). `CudaPreprocessWorkspace` hoists all allocations out of the per-frame path and removes the `d_features` `cudaMemset` (safe because `BuildBevPseudoImageKernel` strictly iterates over `[0, pillar_point_count[p])` written by the current frame):

| Metric (20-Repeat Steady-State Average) | Per-Call Pipeline V4 | Workspace Pipeline V4 |
| --- | ---: | ---: |
| **Average Latency** | `3.775 ms` | **`0.485 ms`** |
| Filtered / Pillars / Stored Points | `17353 / 16645 / 17353` | `17353 / 16645 / 17353` |
| **Speedup** | `1.00x` | **`7.79x`** |

### 5. Nsight Systems GPU Timeline Verification

Captured over 5 repeated iterations on the RTX 4060 Laptop GPU (`profile_cuda_modular_v4`, `profile_cuda_pipeline_v4`, and `benchmark_cuda_workspace_v4`):

| Profile Target | Kernel Share | Memory Op Share | HtoD Share | DtoH Share | Primary Bottleneck Shift |
| --- | ---: | ---: | ---: | ---: | --- |
| **CUDA Modular V4** | `0.6%` | `99.4%` | `47.0%` | `51.6%` | Dominated by per-stage H2D/D2H copies and host memory churn |
| **CUDA Pipeline V4** | `21.7%` | `78.3%` | `34.4%` | `1.9%` | Intermediate D2H eliminated; per-call `cudaMalloc` and `cudaMemset` remain |
| **CUDA Workspace V4** | `25.6%` | `74.4%` | `48.7%` | `2.7%` | Dynamic allocations removed; remaining memory time is input H2D + per-frame grid/BEV `cudaMemset` |

### 6. Multi-Frame Synthetic Workload Gradient (`benchmark_multi_frame`)

`make_data.py` generates a deterministic 10-frame workload gradient (`data/synthetic/000000.bin` to `000009.bin`) scaling total points (`60k → 150k`), in-range ratio (`35% → 80%`), and clustered point density (`10% → 55%`):

| Frame | Input Points | Filtered | Active Pillars | CPU Full (`ms`) | CUDA Modular V4 (`ms`) | CUDA Pipeline V4 (`ms`) | Speedup vs. Modular |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `000000.bin` | 60,000 | 21,000 | 3,263 | 12.675 | 14.255 | 3.389 | `4.21x` |
| `000001.bin` | 70,000 | 28,000 | 4,337 | 15.362 | 17.254 | 3.463 | `4.98x` |
| `000002.bin` | 80,000 | 36,000 | 5,560 | 19.326 | 20.481 | 3.448 | `5.94x` |
| `000003.bin` | 90,000 | 45,000 | 6,963 | 21.196 | 22.027 | 3.560 | `6.19x` |
| `000004.bin` | 100,000 | 55,000 | 8,470 | 24.291 | 25.947 | 3.601 | `7.21x` |
| `000005.bin` | 110,000 | 66,000 | 10,133 | 29.235 | 29.960 | 3.659 | `8.19x` |
| `000006.bin` | 120,000 | 78,000 | 11,928 | 34.295 | 35.062 | 3.663 | `9.57x` |
| `000007.bin` | 130,000 | 91,000 | 13,758 | 39.543 | 39.411 | 3.773 | `10.45x` |
| `000008.bin` | 140,000 | 105,000 | 15,527 | 52.334 | 47.964 | 3.941 | `12.17x` |
| `000009.bin` | 150,000 | 120,000 | 17,460 | 56.027 | 54.226 | 4.007 | `13.53x` |
| **Average** | **105,000** | **64,500** | **9,740** | **30.428** | **30.659** | **3.650** | **`8.24x`** |

---

## Getting Started

### Prerequisites

- **OS**: Linux
- **Build System**: CMake `>= 3.16`
- **Compilers**: C++17 host compiler (`g++` / `clang++`) and NVIDIA CUDA Toolkit (`nvcc` + bundled Thrust; configured with `CMAKE_CUDA_ARCHITECTURES "native"`)
- **Optional**: Python 3 (standard library only, for `make_data.py` synthetic point-cloud generation) and NVIDIA Nsight Systems (`nsys`, for timeline profiling)

### Build

```bash
cmake -S . -B build
cmake --build build -j
```

### Run Unit & Integration Tests

All unit tests use deterministic synthetic point clouds and require no external dataset files. If run in an environment without a visible CUDA device, CUDA test binaries gracefully skip and exit with code `0`.

```bash
# CPU stage unit tests
./build/test_cpu_range_filter
./build/test_cpu_pillar
./build/test_cpu_pillar_scatter
./build/test_cpu_pillar_storage
./build/test_cpu_feature
./build/test_cpu_bev

# CUDA operator unit tests (validated against CPU reference)
./build/test_cuda_range_filter
./build/test_cuda_range_filter_prefix
./build/test_cuda_pillar_coord
./build/test_cuda_pillar_scatter
./build/test_cuda_pillar_storage
./build/test_cuda_feature
./build/test_cuda_bev

# GPU-resident pipeline & workspace integration tests
./build/test_cuda_pipelinev1
./build/test_cuda_pipelinev2
./build/test_cuda_pipelinev3
./build/test_cuda_pipelinev4
./build/test_cuda_workspace_v4
```

To run full-frame numerical BEV validation on a KITTI `.bin` point cloud (`float32 x, y, z, intensity`):

```bash
./build/validate_cuda_pipelinev4_kitti data/000000.bin
```

### Run Benchmarks & Profiling

```bash
# 1. Stage-wise CPU vs. modular CUDA wrapper latency & timing breakdown
./build/benchmark data/000000.bin
./build/benchmark_cuda_timing data/000000.bin

# 2. Progressive GPU-resident pipelines (V1-V4) & reusable Workspace V4
./build/benchmark_cuda_pipelinev1 data/000000.bin
./build/benchmark_cuda_pipelinev2 data/000000.bin
./build/benchmark_cuda_pipelinev3 data/000000.bin
./build/benchmark_cuda_pipelinev4 data/000000.bin
./build/benchmark_cuda_workspace_v4 data/000000.bin 20

# 3. Synthetic 10-frame workload gradient benchmark
python3 make_data.py
./build/benchmark_multi_frame data/synthetic

# 4. Nsight Systems timeline capture
mkdir -p results/nsight
nsys profile -o results/nsight/profile_cuda_modular_v4 ./build/profile_cuda_modular_v4 data/000000.bin 5
nsys profile -o results/nsight/profile_cuda_pipeline_v4 ./build/profile_cuda_pipeline_v4 data/000000.bin 5
nsys profile -o results/nsight/benchmark_cuda_workspace_v4 ./build/benchmark_cuda_workspace_v4 data/000000.bin 20
```

---

## Repository Structure

```text
.
├── CMakeLists.txt                       # Build definitions for CPU/CUDA operators, tests, benchmarks, and profilers
├── make_data.py                         # Zero-dependency generator for 10-frame synthetic KITTI workload gradients
├── include/
│   ├── point.hpp                        # PointXYZI data structure
│   ├── config.hpp                       # RangeConfig & PillarConfig defaults
│   ├── kitti_reader.hpp                 # Binary KITTI Velodyne (.bin) point cloud loader
│   ├── cpu_preprocess.hpp               # CPU range filter interface
│   ├── cpu_pillar.hpp                   # Grid dimension helpers & PillarCoord mapping
│   ├── cpu_pillar_scatter.hpp           # CPU hash-map pillar grouping structures & API
│   ├── cpu_pillar_storage.hpp           # Fixed-capacity per-pillar point buffer structures & API
│   ├── cpu_feature.hpp                  # 9D pillar feature tensor structures & API
│   ├── cpu_bev.hpp                      # Dense [C, H, W] BEV pseudo-image structures & API
│   ├── cuda_preprocess.cuh              # Modular per-stage CUDA wrapper interfaces
│   ├── cuda_pipeline.cuh                # GPU-resident pipelines (V1-V4) & V4 debug validation API
│   └── cuda_workspace.cuh               # Pre-allocated CudaPreprocessWorkspace lifecycle & execution API
├── src/
│   ├── kitti_reader.cpp                 # KITTI .bin reader implementation
│   ├── main.cpp                         # Minimal CLI entry point (point loading + CPU range filter sanity check)
│   ├── cpu_*.cpp                        # Standalone CPU reference implementations for all 6 stages
│   ├── cuda_range_filter.cu             # Atomic & Thrust exclusive-scan CUDA range filters
│   ├── cuda_pillar_coord.cu             # Elementwise CUDA coordinate projection kernel
│   ├── cuda_pillar_scatter.cu           # Lock-free/spin-wait atomicCAS grid scatter kernel
│   ├── cuda_pillar_storage.cu           # Dual-counter per-pillar point storage & truncation kernel
│   ├── cuda_feature.cu                  # Two-pass pillar mean + 9D feature generation kernels
│   ├── cuda_bev.cu                      # Contention-free (pillar, channel) BEV scatter kernel
│   ├── cuda_pipelinev1..v4.cu           # Incremental GPU-resident fused pipelines (V1 through V4)
│   ├── cuda_workspace.cu                # Reusable device buffer workspace implementation for Pipeline V4
│   ├── benchmark*.cpp / .cu             # Single-frame, timing-breakdown, workspace, and multi-frame benchmarks
│   ├── profile_cuda_*.cpp               # Isolated Nsight Systems profiling targets
│   └── validate_cuda_pipelinev4_kitti.cpp # Full-frame numerical CPU vs. GPU BEV validator
└── tests/
    ├── test_cpu_*.cpp                   # Deterministic unit tests for every CPU stage
    ├── test_cuda_*.cpp                  # Operator-level CUDA correctness tests against CPU reference
    └── test_cuda_pipeline*.cpp / workspace_v4.cpp # End-to-end pipeline & workspace correctness tests
```

*(Note: Local point clouds under `data/` and profiling reports under `results/` are git-ignored by default.)*

---

## Known Limitations & Future Work

With `v1.0` wrapping up the core preprocessing and workspace optimization loop, several natural extensions remain for future iterations:

1. **Sparse Buffer Reset**: Nsight Systems shows that after workspace pre-allocation, per-frame `cudaMemset` calls on `d_key_to_pillar` (`432 × 496 × 4 B ≈ 857 KB`) and `d_bev` (`9 × 496 × 432 × 4 B ≈ 7.7 MB`) represent a meaningful fraction of remaining GPU memory activity. Resetting only active pillar keys/cells from the previous frame—or using a frame generation counter—would further trim sub-millisecond latency.
2. **Pinned Host Memory & Asynchronous Streams**: Replacing pageable `std::vector` inputs with page-locked host memory (`cudaMallocHost`) and running kernels/resets on non-default `cudaStream_t` handles would allow overlapping H2D point-cloud upload with device-side buffer clearing, and enable explicit benchmarking of optional async D2H BEV export.
3. **Kernel Fusion & Shared-Memory Reduction**: Fusing `ComputePillarMean`, `GeneratePillarFeature`, and `BuildBevPseudoImage` into a single block-per-pillar kernel using warp-level (`__shfl_down_sync`) reductions would eliminate global-memory round trips through `d_mean_*` and `d_features`.
4. **End-to-End PointPillars Integration**: Replacing the simplified channel-mean BEV scatter with the learned Pillar Feature Network (`Linear + BatchNorm + ReLU + MaxPool` over `max_points_per_pillar`) and feeding `workspace.d_bev` zero-copy into a TensorRT 2D RPN backbone on full multi-sequence KITTI datasets.
