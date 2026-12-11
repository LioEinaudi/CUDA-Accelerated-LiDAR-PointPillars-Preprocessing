#include "cuda_bev_processor.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

template<class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    void allocate(std::size_t count) {
        if (count) check(cudaMalloc(&ptr, sizeof(T) * count), "allocate CUDA BEV workspace");
    }
    T* get() const { return ptr; }
private:
    T* ptr = nullptr;
};

constexpr int threads = 256;

__global__ void computeKeys(const PointXYZI* points, int n, RangeConfig range,
                            PillarConfig pillar, PillarGrid grid, int* keys, int* indices) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto p = points[i];
    int key = grid.width * grid.height; // sorts excluded points to the end
    if (p.x >= range.min_x && p.x < range.max_x && p.y >= range.min_y && p.y < range.max_y &&
        p.z >= range.min_z && p.z < range.max_z) {
        const auto coord = grid.locate(p, range, pillar);
        key = coord.y * grid.width + coord.x;
    }
    keys[i] = key;
    indices[i] = i;
}

__global__ void markCellHeads(const int* keys, const int* indices, int n, int area,
                              int* heads, PreprocessSummary* summary) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int key = keys[i];
    heads[indices[i]] = key != area && (i == 0 || keys[i - 1] != key);
    if (key != area && (i == n - 1 || keys[i + 1] == area)) summary->filtered_count = i + 1;
}

// Stable sort puts each cell's points in input order. The prefix sum of cell
// heads in ORIGINAL order gives the first-seen pillar rank even under saturation.
__global__ void poolCells(const PointXYZI* points, const int* keys, const int* indices,
                          const int* ranks, int n, PillarGrid grid, RangeConfig range,
                          PillarConfig pillar, float* bev, int* active_keys, PreprocessSummary* summary) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) summary->num_pillars = min(ranks[n - 1], pillar.max_pillars);
    const int key = keys[i];
    const int area = grid.width * grid.height;
    if (key == area || (i && keys[i - 1] == key) || ranks[indices[i]] > pillar.max_pillars) return;

    const int limit = i + min(n - i, pillar.max_points_per_pillar);
    const auto first = points[indices[i]];
    PointXYZI mean = first;
    int end = i + 1;
    while (end < limit && keys[end] == key) {
        const auto p = points[indices[end++]];
        mean.x += p.x;
        mean.y += p.y;
        mean.z += p.z;
        mean.intensity += p.intensity;
    }
    const int count = end - i;
    mean.x /= count;
    mean.y /= count;
    mean.z /= count;
    mean.intensity /= count;
    const float center_x = range.min_x + (key % grid.width + 0.5f) * pillar.voxel_x;
    const float center_y = range.min_y + (key / grid.width + 0.5f) * pillar.voxel_y;
    float dx = first.x - mean.x, dy = first.y - mean.y, dz = first.z - mean.z;
    float cx = first.x - center_x, cy = first.y - center_y;
    for (int j = i + 1; j < end; ++j) {
        const auto p = points[indices[j]];
        dx += p.x - mean.x;
        dy += p.y - mean.y;
        dz += p.z - mean.z;
        cx += p.x - center_x;
        cy += p.y - center_y;
    }
    bev[key] = mean.x;
    bev[area + key] = mean.y;
    bev[2 * area + key] = mean.z;
    bev[3 * area + key] = mean.intensity;
    bev[4 * area + key] = dx / count;
    bev[5 * area + key] = dy / count;
    bev[6 * area + key] = dz / count;
    bev[7 * area + key] = cx / count;
    bev[8 * area + key] = cy / count;
    if (active_keys) active_keys[ranks[indices[i]] - 1] = key;
#if __CUDA_ARCH__ >= 800
    const unsigned lanes = __activemask();
    const int stored = __reduce_add_sync(lanes, count);
    if (int(threadIdx.x % warpSize) == __ffs(lanes) - 1) atomicAdd(&summary->stored_points, stored);
#else
    atomicAdd(&summary->stored_points, count);
#endif
}

__global__ void clearActiveCells(float* bev, const int* active_keys, int area,
                                 const PreprocessSummary* previous) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= previous->num_pillars) return;
    const int key = active_keys[i];
    for (int c = 0; c < kPillarFeatureDim; ++c) bev[c * area + key] = 0;
}
} // namespace

struct CudaBevProcessor::Impl {
    std::size_t capacity;
    RangeConfig range;
    PillarConfig pillar;
    PillarGrid grid;
    int area;
    int key_bits = 0;
    cudaStream_t stream;
    DeviceBuffer<PointXYZI> upload;
    DeviceBuffer<int> keys, sorted_keys, indices, sorted_indices;
    DeviceBuffer<unsigned char> scratch;
    DeviceBuffer<float> bev;
    DeviceBuffer<int> active_keys;
    int active_capacity;
    DeviceBuffer<PreprocessSummary> counters;
    std::size_t scratch_size = 0;

    Impl(std::size_t capacity, const RangeConfig& range, const PillarConfig& pillar, cudaStream_t stream)
        : capacity(capacity), range(range), pillar(pillar), grid(getPillarGrid(range, pillar)),
          area(grid.width * grid.height), stream(stream) {
        if (capacity > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("point capacity exceeds 32-bit indexing");
        }
        for (int v = area; v; v >>= 1) ++key_bits;
        active_capacity = std::min({static_cast<int>(capacity), pillar.max_pillars, area});
        // A scattered store may touch an entire memory sector. Use sparse clearing
        // only when the maximum occupancy is a small fraction of the grid.
        if (active_capacity <= area / 32) active_keys.allocate(active_capacity);
        bev.allocate(std::size_t(area) * kPillarFeatureDim);
        counters.allocate(1);
        upload.allocate(capacity);
        keys.allocate(capacity);
        sorted_keys.allocate(capacity);
        indices.allocate(capacity);
        sorted_indices.allocate(capacity);
        if (capacity) {
            std::size_t sort_bytes = 0, scan_bytes = 0;
            cub::DoubleBuffer<int> cell_keys(keys.get(), sorted_keys.get());
            cub::DoubleBuffer<int> order(indices.get(), sorted_indices.get());
            sort(nullptr, sort_bytes, cell_keys, order, static_cast<int>(capacity));
            scan(nullptr, scan_bytes, keys.get(), indices.get(), static_cast<int>(capacity));
            scratch_size = std::max({sort_bytes, scan_bytes, std::size_t{1}});
            scratch.allocate(scratch_size);
        }
        clearDense();
        clearCounters();
    }

    void sort(void* temp, std::size_t& bytes, cub::DoubleBuffer<int>& cell_keys,
              cub::DoubleBuffer<int>& order, int n) {
        check(cub::DeviceRadixSort::SortPairs(temp, bytes, cell_keys, order, n, 0, key_bits, stream),
              "sort point keys");
    }
    void scan(void* temp, std::size_t& bytes, const int* heads, int* ranks, int n) {
        check(cub::DeviceScan::InclusiveSum(temp, bytes, heads, ranks, n, stream), "rank occupied pillars");
    }
    void validate(const PointXYZI* points, std::size_t n) const {
        if (n > capacity || (n && !points)) throw std::invalid_argument("invalid point buffer or frame exceeds capacity");
    }
    void clearDense() {
        check(cudaMemsetAsync(bev.get(), 0, std::size_t(area) * kPillarFeatureDim * sizeof(float), stream),
              "clear BEV");
    }
    void clearCounters() {
        check(cudaMemsetAsync(counters.get(), 0, sizeof(PreprocessSummary), stream), "clear summary");
    }
    void run(const PointXYZI* points, int n) {
        if (active_keys.get()) {
            const int blocks = 1 + (active_capacity - 1) / threads;
            clearActiveCells<<<blocks, threads, 0, stream>>>(bev.get(), active_keys.get(), area, counters.get());
            check(cudaGetLastError(), "clear previous BEV cells");
        } else {
            clearDense();
        }
        clearCounters();
        if (n == 0) return;
        const int blocks = 1 + (n - 1) / threads;
        computeKeys<<<blocks, threads, 0, stream>>>(points, n, range, pillar, grid, keys.get(), indices.get());
        check(cudaGetLastError(), "compute pillar keys");
        cub::DoubleBuffer<int> cell_keys(keys.get(), sorted_keys.get());
        cub::DoubleBuffer<int> order(indices.get(), sorted_indices.get());
        auto bytes = scratch_size;
        sort(scratch.get(), bytes, cell_keys, order, n);
        // Reuse the inactive sort buffers for flags and first-seen ranks.
        int* heads = cell_keys.Alternate();
        int* ranks = order.Alternate();
        markCellHeads<<<blocks, threads, 0, stream>>>(cell_keys.Current(), order.Current(), n, area,
                                                     heads, counters.get());
        check(cudaGetLastError(), "mark cell heads");
        bytes = scratch_size;
        scan(scratch.get(), bytes, heads, ranks, n);
        poolCells<<<blocks, threads, 0, stream>>>(points, cell_keys.Current(), order.Current(),
            ranks, n, grid, range, pillar, bev.get(), active_keys.get(), counters.get());
        check(cudaGetLastError(), "pool BEV");
    }
};

CudaBevProcessor::CudaBevProcessor(std::size_t capacity, const RangeConfig& range,
                                   const PillarConfig& pillar, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(capacity, range, pillar, stream)) {}
CudaBevProcessor::~CudaBevProcessor() = default;

void CudaBevProcessor::enqueueHost(const PointXYZI* points, std::size_t n) {
    impl_->validate(points, n);
    if (n) check(cudaMemcpyAsync(impl_->upload.get(), points, sizeof(PointXYZI) * n,
                                 cudaMemcpyHostToDevice, impl_->stream), "upload points");
    impl_->run(impl_->upload.get(), static_cast<int>(n));
}
void CudaBevProcessor::enqueueDevice(const PointXYZI* points, std::size_t n) {
    impl_->validate(points, n);
    impl_->run(points, static_cast<int>(n));
}
const float* CudaBevProcessor::deviceBev() const { return impl_->bev.get(); }
PillarGrid CudaBevProcessor::grid() const { return impl_->grid; }

PreprocessSummary CudaBevProcessor::summary() const {
    PreprocessSummary result;
    check(cudaMemcpyAsync(&result, impl_->counters.get(), sizeof(result), cudaMemcpyDeviceToHost,
                          impl_->stream), "download BEV summary");
    check(cudaStreamSynchronize(impl_->stream), "finish BEV summary");
    return result;
}
BevPseudoImage CudaBevProcessor::copyBev() const {
    BevPseudoImage result{std::vector<float>(std::size_t(impl_->area) * kPillarFeatureDim),
                          kPillarFeatureDim, impl_->grid.height, impl_->grid.width};
    check(cudaMemcpyAsync(result.data.data(), deviceBev(), sizeof(float) * result.data.size(),
                          cudaMemcpyDeviceToHost, impl_->stream), "download BEV");
    check(cudaStreamSynchronize(impl_->stream), "finish BEV download");
    return result;
}
