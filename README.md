# CUDA-Accelerated LiDAR PointPillars Preprocessing

A C++17 library and CLI for turning XYZI LiDAR frames into nine-channel, mean-pooled PointPillars BEV tensors. The CPU and CUDA BEV APIs accept contiguous point buffers and configurable ranges, voxel sizes and capacity limits. The KITTI configuration produces a `[9, 496, 432]` float32 tensor.

## Fused BEV performance

Measured on an RTX 4060 Laptop GPU with CUDA 13.1, a Release build targeting SM 89, and 200 timed calls after warmup. Evaluated on a 120,000-point KITTI frame (`data/000000.bin`), which produced 17,353 filtered points, 16,645 pillars and 17,353 stored points with a 20,000-pillar cap.

| Path | Mean (ms) | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| V4 workspace, pageable host input | 0.342 | 0.338 | 0.361 |
| Fused BEV, pageable host input | 0.264 | 0.263 | 0.275 |
| Fused BEV, pinned host input | 0.239 | 0.241 | 0.243 |
| Fused BEV, device input | 0.074 | 0.074 | 0.077 |

Wall time includes preprocessing and synchronous summary retrieval. Host-input timings include the per-frame upload. The pinned and device measurements start with the frame already in the indicated memory. Workspace setup, file I/O and full BEV download are outside timing. With pageable input the fused path was **1.29× faster** than the V4 workspace on this frame. The maximum absolute difference across all 1,928,448 BEV values was `3.8147e-6`. On the ten local synthetic frames (60k–150k points, 50 repeats each), the pageable-input speedup ranged from 1.16× to 1.35×.

The CUDA processor stably groups point indices by cell and ranks occupied cells by their first input position. A fused kernel computes the nine channel means directly from the retained points. The CPU path uses a cell lookup table and two passes over the points. Both paths retain the first occupied cells and the first points per retained cell when limits bind. Both paths work directly on retained indices and point data, with memory proportional to frame capacity and grid area.

## Historical V1–V4 performance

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
1. **GPU-Resident Output Retention**: In production 3D detection pipelines, the preprocessed BEV tensor is consumed directly on GPU by a downstream backbone (e.g., TensorRT). Accordingly, the `V3`, `V4`, and `Workspace V4` benchmark paths keep the feature and BEV tensors in device memory and copy back only compact validation summaries (`filtered_count`, `num_pillars`, `stored_points`). The V4 debug entry point and the fused processor’s `copyBev()` provide host-visible output.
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
   - `getPillarGrid` validates range/voxel/capacity parameters and computes BEV dimensions (including partial XY cells at the upper edge).
   - For in-range points, both CPU and CUDA share `PillarGrid::locate()`, projecting `(x - min_x) / voxel_x` and `(y - min_y) / voxel_y` with upper-edge clamping (`width - 1`, `height - 1`) so floating-point rounding near exclusive bounds never produces out-of-range indices.
   - Maps `1 CUDA thread → 1 filtered point` with direct coalesced writes (`M` inputs → `M` coordinates, no atomics required).

3. **Pillar Scatter (`cpu_pillar_scatter.cpp` / `cuda_pillar_scatter.cu`)**
   - **CPU**: Validates XY bounds, hashes `key = pillar_y * grid_x + pillar_x` via `std::unordered_map<int, int>`, enforces `max_pillars` in input order, and marks excluded points with `-1` so downstream storage skips them safely.
   - **CUDA**: Uses a dense BEV lookup table `d_key_to_pillar[grid_y * grid_x]` initialized to `-1` with a 3-state synchronization protocol:
     - `atomicCAS(&key_to_pillar[key], -1, -2)` claims exclusive ownership of a newly touched grid cell (`-2` = reservation in progress).
     - The winning thread allocates `pillar_index = atomicAdd(num_pillars, 1)`, initializes `pillars[pillar_index]`, issues `__threadfence()`, and publishes the index via `atomicExch`.
     - Concurrent threads hitting `-2` spin-wait (`atomicAdd(..., 0)`) until the valid index is published, then increment `pillars[pillar_index].point_count` via `atomicAdd`.

4. **Fixed-Size Pillar Point Storage (`cpu_pillar_storage.cpp` / `cuda_pillar_storage.cu`)**
   - Packs variable-length point groups into a flat `[max_pillars * max_points_per_pillar]` buffer indexed by `pillar_index * max_points_per_pillar + offset`.
   - Each CUDA thread reserves a slot via `offset = atomicAdd(&raw_point_count[pillar_index], 1)`. Only threads with `offset < max_points_per_pillar` write the point and increment `pillar_point_count[pillar_index]`. In this legacy atomic path, scheduling determines which points survive truncation.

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

### Build and test

Use CMake 3.18 or later and a C++17 compiler. The CUDA backend also requires an NVIDIA toolkit with CUB and Thrust. CMake detects the CUDA compiler and respects `CMAKE_CUDA_ARCHITECTURES`. Set it explicitly for a deployment GPU, for example `-DCMAKE_CUDA_ARCHITECTURES=89` for Ada. Python 3 is optional for generating example frames.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest --output-on-failure)

# CPU-only installation
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DPOINTPILLARS_ENABLE_CUDA=OFF
cmake --build build/cpu -j
(cd build/cpu && ctest --output-on-failure)
cmake --install build/cpu --prefix "$PWD/build/install-cpu"
```

Use `-DBUILD_TESTING=OFF -DPOINTPILLARS_BUILD_BENCHMARKS=OFF` for a library and CLI build. Tests generate their own inputs. Release test targets keep assertions enabled, and `ctest` marks CUDA tests as skipped when no CUDA device or driver is available.

### Process a frame

```bash
python3 make_data.py
./build/pointpillars_preprocess data/synthetic/000000.bin --backend cpu
./build/pointpillars_preprocess data/synthetic/000000.bin --backend cuda \
    --range -40 40 -32 32 -3 2 --voxel 0.2 0.25 \
    --max-pillars 16000 --max-points-per-pillar 32 --bev frame.f32
```

Input records contain four consecutive float32 values in KITTI order `x, y, z, intensity`. The CLI defaults to CPU and prints the three counts and output shape. `--bev` writes contiguous float32 in `[channel, y, x]` order, without a header. The example above produces `[9, 256, 400]`. All range upper bounds are exclusive. A partial XY cell at an upper edge is included. Z bounds filter the points in each vertical pillar.

### Embed the library

Install with `cmake --install build --prefix /your/prefix` and configure the consumer with `-DCMAKE_PREFIX_PATH=/your/prefix`. The same targets are available through `add_subdirectory`.

```cmake
find_package(PointPillars REQUIRED COMPONENTS cpu)
target_link_libraries(my_app PRIVATE PointPillars::cpu)
```

Call `cpuPreprocessBev(points, count, range, pillar)` from `bev_pipeline.hpp`. The returned `BevResult` owns its CHW tensor and summary. For CUDA, request the `cuda` component and link `PointPillars::cuda`. A C++ consumer can include the CUDA API header in a normal `.cpp` file.

```cpp
#include "cuda_bev_processor.cuh"

// stream and the device input belong to the caller.
CudaBevProcessor processor(max_points, range, pillar, stream);
processor.enqueueDevice(device_points, count);
const float* chw = processor.deviceBev();
// Enqueue the downstream consumer of chw on stream before submitting another frame.
```

Construct one processor per concurrent stream on its CUDA device. Keep the stream alive for the processor’s lifetime and keep the input alive until the stream has finished reading it. For host buffers use `enqueueHost` with pageable or pinned memory. Pinned input supports asynchronous uploads. Each processor reuses its output on the next frame. `summary()` and `copyBev()` synchronize the stream for host access. An empty frame produces a zero-filled tensor of the configured shape. A frame larger than the declared capacity raises `std::invalid_argument`.

To run full-frame numerical BEV validation on a KITTI `.bin` point cloud (`float32 x, y, z, intensity`):

```bash
./build/validate_cuda_pipelinev4_kitti data/000000.bin
```

### Run Benchmarks & Profiling

```bash
# 1. Stage-wise CPU vs. modular CUDA wrapper latency & timing breakdown
./build/benchmark data/000000.bin
./build/benchmark_cuda_timing data/000000.bin

# 2. V1–V4 and fused BEV with pageable, pinned and device-resident input
./build/benchmark_cuda_pipelinev1 data/000000.bin
./build/benchmark_cuda_pipelinev2 data/000000.bin
./build/benchmark_cuda_pipelinev3 data/000000.bin
./build/benchmark_cuda_pipelinev4 data/000000.bin
./build/benchmark_cuda_workspace_v4 data/000000.bin 20

# 3. Synthetic 10-frame workload gradient benchmark
python3 make_data.py
./build/benchmark_multi_frame data/synthetic

# 4. Nsight Systems timeline capture (benchmark_cuda_workspace_v4 runs V4, Workspace V4, CPU check, and fused BEV paths)
mkdir -p results/nsight
nsys profile -o results/nsight/profile_cuda_modular_v4 ./build/profile_cuda_modular_v4 data/000000.bin 5
nsys profile -o results/nsight/profile_cuda_pipeline_v4 ./build/profile_cuda_pipeline_v4 data/000000.bin 5
nsys profile -o results/nsight/benchmark_cuda_workspace_v4 ./build/benchmark_cuda_workspace_v4 data/000000.bin 20
```

---

## Repository Structure

```text
.
├── CMakeLists.txt                       # Build, CTest, and install definitions for CPU/CUDA libraries, CLI, tests, and benchmarks
├── PointPillarsConfig.cmake.in          # CMake package config template exporting PointPillars::cpu and PointPillars::cuda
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
│   ├── bev_pipeline.hpp                 # CPU BEV and shared summary
│   ├── cuda_bev_processor.cuh           # Stream-bound CUDA BEV processor
│   ├── cuda_preprocess.cuh              # Modular per-stage CUDA wrapper interfaces
│   ├── cuda_pipeline.cuh                # GPU-resident pipelines (V1-V4) & V4 debug validation API
│   └── cuda_workspace.cuh               # Pre-allocated CudaPreprocessWorkspace lifecycle & execution API
├── src/
│   ├── kitti_reader.cpp                 # KITTI .bin reader implementation
│   ├── main.cpp                         # Configurable CPU/CUDA preprocessing CLI and raw BEV export
│   ├── cpu_*.cpp                        # Standalone CPU reference implementations for all 6 stages
│   ├── cuda_range_filter.cu             # Atomic & Thrust exclusive-scan CUDA range filters
│   ├── cuda_pillar_coord.cu             # Elementwise CUDA coordinate projection kernel
│   ├── cuda_pillar_scatter.cu           # Lock-free/spin-wait atomicCAS grid scatter kernel
│   ├── cuda_pillar_storage.cu           # Dual-counter per-pillar point storage & truncation kernel
│   ├── cuda_feature.cu                  # Two-pass pillar mean + 9D feature generation kernels
│   ├── cuda_bev.cu                      # Contention-free (pillar, channel) BEV scatter kernel
│   ├── cuda_pipelinev1..v4.cu           # Incremental GPU-resident fused pipelines (V1 through V4)
│   ├── bev_pipeline.cpp                 # Direct CPU pooling
│   ├── cuda_bev_processor.cu            # Stable grouping and fused CUDA pooling
│   ├── cuda_workspace.cu                # Reusable device buffer workspace implementation for Pipeline V4
│   ├── benchmark*.cpp / .cu             # Single-frame, timing-breakdown, workspace, and multi-frame benchmarks
│   ├── profile_cuda_*.cpp               # Isolated Nsight Systems profiling targets
│   └── validate_cuda_pipelinev4_kitti.cpp # Full-frame numerical CPU vs. GPU BEV validator
└── tests/
    ├── test_cpu_*.cpp                   # Deterministic unit tests for every CPU stage
    ├── test_bev_pipeline.cpp            # End-to-end deterministic CPU BEV & grid boundary/validation tests
    ├── test_cuda_*.cpp                  # Operator-level CUDA correctness tests against CPU reference
    ├── test_cuda_bev_processor.cpp      # End-to-end stream-bound CUDA fused BEV tests (host, device, sparse clear)
    └── test_cuda_pipeline*.cpp / workspace_v4.cpp # End-to-end V1-V4 pipeline & workspace correctness tests
```

*(Note: Local point clouds under `data/` and profiling reports under `results/` are git-ignored by default.)*

---

## Integration limits

The BEV channels are arithmetic means of geometric features. Integrating a learned PointPillars encoder requires feeding point features into its trained network. The modular stage APIs expose the padded features for that use case. The fused BEV API produces the pooled image directly.

The V1–V4 CUDA experiments use atomic slot assignment. When capacity limits bind, GPU scheduling can change which cells or points survive in those implementations. The fused CPU and CUDA APIs use input order for both limits. Floating-point rounding can still produce small differences across backends.
