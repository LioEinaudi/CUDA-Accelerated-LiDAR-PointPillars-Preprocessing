#include "cuda_bev_processor.cuh"
#include "cuda_workspace.cuh"
#include "kitti_reader.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;

struct Latency {
    double average, p50, p95;
};

template<class Process>
Latency measure(int repeats, Process process) {
    process(); // warm up each path outside timing
    std::vector<double> samples(repeats);
    for (auto& sample : samples) {
        const auto start = Clock::now();
        process();
        sample = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return {std::accumulate(samples.begin(), samples.end(), 0.0) / repeats,
            samples[(samples.size() - 1) / 2], samples[std::size_t(std::ceil(repeats * 0.95)) - 1]};
}

void report(const char* name, Latency latency, PreprocessSummary summary) {
    std::cout << '\n' << name << ":\navg:            " << latency.average << " ms\n"
              << "p50:            " << latency.p50 << " ms\np95:            " << latency.p95 << " ms\n"
              << "filtered count: " << summary.filtered_count << "\npillars:        " << summary.num_pillars
              << "\nstored points:  " << summary.stored_points << '\n';
}

int parseRepeats(const std::string& arg) {
    int repeats = 0;
    auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), repeats);
    if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || repeats <= 0) {
        throw std::invalid_argument("repeats must be a positive integer");
    }
    return repeats;
}

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

float validate(const CudaBevProcessor& processor, const BevResult& reference) {
    const auto summary = processor.summary();
    const auto bev = processor.copyBev();
    if (summary.num_pillars != reference.summary.num_pillars ||
        summary.filtered_count != reference.summary.filtered_count ||
        summary.stored_points != reference.summary.stored_points ||
        bev.channels != reference.bev.channels || bev.width != reference.bev.width ||
        bev.height != reference.bev.height || bev.data.size() != reference.bev.data.size()) {
        throw std::runtime_error("fused BEV summary or shape mismatch");
    }
    float max_error = 0;
    for (std::size_t i = 0; i < bev.data.size(); ++i) {
        const float diff = std::fabs(bev.data[i] - reference.bev.data[i]);
        if (!(diff <= 1e-3f)) throw std::runtime_error("fused BEV numerical mismatch at " + std::to_string(i));
        max_error = std::max(max_error, diff);
    }
    return max_error;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: benchmark_cuda_workspace_v4 FRAME.bin [repeats]\n";
        return 1;
    }
    try {
        const auto points = readKittiBin(argv[1]);
        if (points.size() > std::numeric_limits<int>::max()) throw std::invalid_argument("frame too large");
        RangeConfig range;
        PillarConfig pillar;
        pillar.max_pillars = 20000;
        const int repeats = argc == 3 ? parseRepeats(argv[2]) : 20;
        std::cout << "Loaded points: " << points.size() << "\nRepeats: " << repeats << '\n';

        PreprocessSummary normal_summary;
        auto normal = measure(repeats, [&] { normal_summary = cudaPreprocessPipelineV4(points, range, pillar); });
        report("Normal pipeline V4", normal, normal_summary);

        auto workspace = createCudaPreprocessWorkspace(std::max(1, static_cast<int>(points.size())), range, pillar);
        PreprocessSummary workspace_summary;
        Latency legacy;
        try {
            legacy = measure(repeats, [&] {
                workspace_summary = cudaPreprocessPipelineV4Workspace(points, range, pillar, workspace);
            });
        } catch (...) {
            destroyCudaPreprocessWorkspace(workspace);
            throw;
        }
        destroyCudaPreprocessWorkspace(workspace);
        if (normal_summary.num_pillars != workspace_summary.num_pillars ||
            normal_summary.filtered_count != workspace_summary.filtered_count ||
            (normal_summary.num_pillars < pillar.max_pillars && normal_summary.stored_points != workspace_summary.stored_points)) {
            throw std::runtime_error("legacy workspace summary mismatch");
        }
        report("Workspace pipeline V4", legacy, workspace_summary);
        std::cout << "Speedup over normal pipeline V4: " << normal.average / legacy.average << "x\n";

        const auto reference = cpuPreprocessBev(points.data(), points.size(), range, pillar);
        CudaBevProcessor processor(points.size(), range, pillar);
        PreprocessSummary summary;
        auto host = measure(repeats, [&] {
            processor.enqueueHost(points.data(), points.size());
            summary = processor.summary();
        });
        report("Deterministic fused BEV (host input)", host, summary);
        const float host_error = validate(processor, reference);
        std::cout << "max abs diff:   " << host_error << "\nSpeedup over workspace V4: "
                  << legacy.average / host.average << "x\n";

        PointXYZI* pinned_raw = nullptr;
        if (!points.empty()) check(cudaMallocHost(&pinned_raw, points.size() * sizeof(PointXYZI)));
        std::unique_ptr<PointXYZI, decltype(&cudaFreeHost)> pinned(pinned_raw, cudaFreeHost);
        if (pinned_raw) std::copy(points.begin(), points.end(), pinned.get());
        auto pinned_host = measure(repeats, [&] {
            processor.enqueueHost(pinned.get(), points.size());
            summary = processor.summary();
        });
        report("Deterministic fused BEV (pinned host input)", pinned_host, summary);
        const float pinned_error = validate(processor, reference);
        std::cout << "max abs diff:   " << pinned_error << '\n';

        PointXYZI* raw = nullptr;
        if (!points.empty()) check(cudaMalloc(&raw, points.size() * sizeof(PointXYZI)));
        std::unique_ptr<PointXYZI, decltype(&cudaFree)> device(raw, cudaFree);
        if (raw) check(cudaMemcpy(raw, points.data(), points.size() * sizeof(PointXYZI), cudaMemcpyHostToDevice));
        auto resident = measure(repeats, [&] {
            processor.enqueueDevice(device.get(), points.size());
            summary = processor.summary();
        });
        report("Deterministic fused BEV (device input)", resident, summary);
        const float device_error = validate(processor, reference);
        std::cout << "max abs diff:   " << device_error << '\n';
    } catch (const std::exception& error) {
        if (std::string(error.what()).find("no CUDA-capable device") != std::string::npos) {
            std::cout << "benchmark_cuda_workspace_v4 skipped: no CUDA-capable device\n";
            return 0;
        }
        std::cerr << error.what() << '\n';
        return 1;
    }
}
