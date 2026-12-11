#pragma once
#include"point.hpp"
#include"config.hpp"
#include "bev_pipeline.hpp"
#include<vector>

using CudaPipelineSummary = PreprocessSummary;

struct CudaPipelineV4DebugResult{
    CudaPipelineSummary summary;
    BevPseudoImage bev;
};

CudaPipelineSummary cudaPreprocessPipelineV1(
    const std::vector<PointXYZI> &points,
    const RangeConfig &range,
    const PillarConfig &pillar);

CudaPipelineSummary cudaPreprocessPipelineV2(
    const std::vector<PointXYZI> &points,
    const RangeConfig &range,
    const PillarConfig &pillar);

CudaPipelineSummary cudaPreprocessPipelineV3(
    const std::vector<PointXYZI> &points,
    const RangeConfig &range,
    const PillarConfig &pillar);

CudaPipelineSummary cudaPreprocessPipelineV4(
    const std::vector<PointXYZI> &points,
    const RangeConfig &range,
    const PillarConfig &pillar);

CudaPipelineV4DebugResult cudaPreprocessPipelineV4Debug(
    const std::vector<PointXYZI> &points,
    const RangeConfig &range,
    const PillarConfig &pillar);
