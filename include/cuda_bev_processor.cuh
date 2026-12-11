#pragma once

#include "bev_pipeline.hpp"
#include <cuda_runtime_api.h>
#include <memory>

// One processor per concurrent stream, on the current CUDA device. The stream
// is borrowed and must outlive the processor. Enqueues reuse the same buffers.
class CudaBevProcessor {
public:
    CudaBevProcessor(std::size_t capacity, const RangeConfig& range, const PillarConfig& pillar,
                     cudaStream_t stream = nullptr);
    ~CudaBevProcessor();

    // Keep input alive until the stream passes this frame. Use pinned host memory
    // for asynchronous uploads. A zero-length frame produces an all-zero BEV.
    void enqueueHost(const PointXYZI* points, std::size_t count);
    void enqueueDevice(const PointXYZI* points, std::size_t count);

    // CHW float32 output. Consume on the same stream before the next enqueue.
    const float* deviceBev() const;
    PillarGrid grid() const;
    // These host accessors synchronize the processor's stream.
    PreprocessSummary summary() const;
    BevPseudoImage copyBev() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
