#pragma once

#include "config.hpp"
#include "point.hpp"

struct PillarCoord {
    int x;
    int y;
};

struct PillarGrid {
    int width;
    int height;

    // Only for points that passed the half-open range filter. Float arithmetic
    // near an upper endpoint can round an in-range coordinate up to the grid size.
#ifdef __CUDACC__
    __host__ __device__
#endif
    PillarCoord locate(const PointXYZI& point, const RangeConfig& range,
                       const PillarConfig& pillar) const {
        int x = static_cast<int>((point.x - range.min_x) / pillar.voxel_x);
        int y = static_cast<int>((point.y - range.min_y) / pillar.voxel_y);
        return {x < width ? x : width - 1, y < height ? y : height - 1};
    }
};

PillarGrid getPillarGrid(const RangeConfig& range, const PillarConfig& pillar);
int getGridX(const RangeConfig& range, const PillarConfig& pillar);
int getGridY(const RangeConfig& range, const PillarConfig& pillar);
PillarCoord computePillarCoord(const PointXYZI& point, const RangeConfig& range,
                              const PillarConfig& pillar);
