#pragma once

#include "cpu_bev.hpp"
#include <cstddef>

struct PreprocessSummary {
    int filtered_count = 0;
    int num_pillars = 0;
    int stored_points = 0;
};

struct BevResult {
    PreprocessSummary summary;
    BevPseudoImage bev;
};

// Caps retain the first occupied cells and the first points per cell in input order.
BevResult cpuPreprocessBev(const PointXYZI* points, std::size_t count,
                           const RangeConfig& range, const PillarConfig& pillar);
