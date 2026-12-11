#pragma once 
#include"cpu_feature.hpp"
#include"config.hpp" 
#include"cpu_pillar_storage.hpp"
#include<vector>
struct BevPseudoImage
{
    std::vector<float> data;
    int channels = 0;
    int height = 0;
    int width = 0;
};

int getBevIndex(
    int channel,
    int y,
    int x,
    int height,
    int width);

BevPseudoImage cpuBuildBevPseudoImage(
    const PillarFeatureTensor &features,
    const PillarPointStorage &storage,
    const RangeConfig &range,
    const PillarConfig &pillar);
