#include "cpu_pillar.hpp"
#include "cpu_feature.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
int axisCells(float low, float high, float voxel) {
    if (!std::isfinite(low) || !std::isfinite(high) || low >= high ||
        !std::isfinite(voxel) || voxel <= 0) {
        throw std::invalid_argument("expected finite increasing bounds and a positive voxel size");
    }
    float cells = (high - low) / voxel;
    if (!std::isfinite(cells) || cells >= float(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("grid axis exceeds 32-bit indexing");
    }
    // Decimal configurations such as 69.12 / 0.16 can round one ULP above
    // an integer. Keep that endpoint in the last cell and cover partial cells.
    const float whole = std::floor(cells);
    const bool aligned = std::nextafter(cells, 0.0f) <= whole;
    return std::max(1, static_cast<int>(aligned ? whole : whole + 1));
}
} // namespace

PillarGrid getPillarGrid(const RangeConfig& range, const PillarConfig& pillar) {
    if (!std::isfinite(range.min_z) || !std::isfinite(range.max_z) || range.min_z >= range.max_z ||
        pillar.max_points_per_pillar <= 0 || pillar.max_pillars <= 0) {
        throw std::invalid_argument("expected finite increasing Z bounds and positive pillar capacities");
    }
    PillarGrid grid{axisCells(range.min_x, range.max_x, pillar.voxel_x),
                   axisCells(range.min_y, range.max_y, pillar.voxel_y)};
    if (grid.width > std::numeric_limits<int>::max() / kPillarFeatureDim / grid.height) {
        throw std::invalid_argument("BEV exceeds 32-bit indexing");
    }
    return grid;
}

int getGridX(const RangeConfig& range, const PillarConfig& pillar) {
    return getPillarGrid(range, pillar).width;
}

int getGridY(const RangeConfig& range, const PillarConfig& pillar) {
    return getPillarGrid(range, pillar).height;
}

PillarCoord computePillarCoord(const PointXYZI& point, const RangeConfig& range,
                              const PillarConfig& pillar) {
    if (point.x >= range.min_x && point.x < range.max_x &&
        point.y >= range.min_y && point.y < range.max_y) {
        return getPillarGrid(range, pillar).locate(point, range, pillar);
    }
    return {static_cast<int>(std::floor((point.x - range.min_x) / pillar.voxel_x)),
            static_cast<int>(std::floor((point.y - range.min_y) / pillar.voxel_y))};
}
