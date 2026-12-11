#include "cuda_bev_processor.cuh"
#include <cuda_runtime.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void compare(const CudaBevProcessor& processor, const BevResult& reference) {
    const auto summary = processor.summary();
    assert(summary.filtered_count == reference.summary.filtered_count);
    assert(summary.stored_points == reference.summary.stored_points);
    assert(summary.num_pillars == reference.summary.num_pillars);
    const auto bev = processor.copyBev();
    assert(bev.width == reference.bev.width && bev.height == reference.bev.height &&
           bev.channels == reference.bev.channels && bev.data.size() == reference.bev.data.size());
    for (std::size_t i = 0; i < bev.data.size(); ++i) {
        assert(std::abs(bev.data[i] - reference.bev.data[i]) < 1e-4f);
    }
}
} // namespace

int main() {
    int devices = 0;
    auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
        std::cout << "skipped: no CUDA device\n";
        return 0;
    }
    check(status);
    RangeConfig range{-2, 2.25f, -2, 2, -1, 1};
    PillarConfig pillar{1, 0.5f, 2, 3, 19};
    std::vector<PointXYZI> points;
    for (int i = 0; i < 1025; ++i) {
        points.push_back({float(i % 5) - 1.9f, float((i / 5) % 8) * 0.5f - 2,
                          float(i % 10) / 10, float(i)});
    }
    points[0].x = std::numeric_limits<float>::quiet_NaN();
    points[2].x = range.max_x;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        CudaBevProcessor processor(points.size(), range, pillar, stream);
        const auto reference = cpuPreprocessBev(points.data(), points.size(), range, pillar);
        processor.enqueueHost(points.data(), points.size());
        compare(processor, reference);
        const auto empty = cpuPreprocessBev(nullptr, 0, range, pillar);
        processor.enqueueHost(nullptr, 0);
        compare(processor, empty);
        processor.enqueueHost(points.data(), 1); // all filtered
        compare(processor, empty);

        PointXYZI* device = nullptr;
        check(cudaMalloc(&device, points.size() * sizeof(PointXYZI)));
        check(cudaMemcpyAsync(device, points.data(), points.size() * sizeof(PointXYZI),
                              cudaMemcpyHostToDevice, stream));
        processor.enqueueDevice(device, points.size());
        compare(processor, reference);
        check(cudaFree(device));

        bool rejected = false;
        try { processor.enqueueHost(points.data(), points.size() + 1); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
        compare(processor, reference);
        auto sparse_range = range;
        sparse_range.max_x = 128;
        CudaBevProcessor sparse(8, sparse_range, pillar, stream);
        sparse.enqueueHost(points.data(), 8);
        compare(sparse, cpuPreprocessBev(points.data(), 8, sparse_range, pillar));
        sparse.enqueueHost(points.data() + 14, 6);
        compare(sparse, cpuPreprocessBev(points.data() + 14, 6, sparse_range, pillar));
        sparse.enqueueDevice(nullptr, 0);
        compare(sparse, cpuPreprocessBev(nullptr, 0, sparse_range, pillar));

        CudaBevProcessor zero(0, range, pillar, stream);
        zero.enqueueDevice(nullptr, 0);
        compare(zero, empty);
    }
    check(cudaStreamDestroy(stream));
}
