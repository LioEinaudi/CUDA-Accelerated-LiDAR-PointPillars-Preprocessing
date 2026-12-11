#include "bev_pipeline.hpp"
#include "cpu_preprocess.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace {
struct Cell {
    int key;
    int count;
    float channels[kPillarFeatureDim];
    float center_x, center_y;
};
} // namespace

BevResult cpuPreprocessBev(const PointXYZI* points, std::size_t count,
                           const RangeConfig& range, const PillarConfig& pillar) {
    if ((count && !points) || count > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("invalid point buffer or count");
    }
    const auto grid = getPillarGrid(range, pillar);
    const int area = grid.width * grid.height;
    BevResult result;
    result.bev = {std::vector<float>(kPillarFeatureDim * area), kPillarFeatureDim,
                  grid.height, grid.width};
    if (count == 0) return result;

    std::vector<int> lookup(area, -1);
    std::vector<int> membership(count, -1);
    std::vector<Cell> cells;
    cells.reserve(std::min({static_cast<int>(count), pillar.max_pillars, area}));
    for (std::size_t i = 0; i < count; ++i) {
        const auto& p = points[i];
        if (!isInRangeConfig(p, range)) continue;
        ++result.summary.filtered_count;
        const auto coord = grid.locate(p, range, pillar);
        const int key = coord.y * grid.width + coord.x;
        int& id = lookup[key];
        if (id < 0) {
            if (static_cast<int>(cells.size()) == pillar.max_pillars) continue;
            id = static_cast<int>(cells.size());
            cells.push_back({key, 0, {}, range.min_x + (coord.x + 0.5f) * pillar.voxel_x,
                                         range.min_y + (coord.y + 0.5f) * pillar.voxel_y});
        }
        auto& cell = cells[id];
        if (cell.count == pillar.max_points_per_pillar) continue;
        membership[i] = id;
        ++cell.count;
        ++result.summary.stored_points;
        cell.channels[0] += p.x;
        cell.channels[1] += p.y;
        cell.channels[2] += p.z;
        cell.channels[3] += p.intensity;
    }

    for (auto& cell : cells) {
        for (int c = 0; c < 4; ++c) cell.channels[c] /= cell.count;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (membership[i] < 0) continue;
        auto& cell = cells[membership[i]];
        const auto& p = points[i];
        cell.channels[4] += p.x - cell.channels[0];
        cell.channels[5] += p.y - cell.channels[1];
        cell.channels[6] += p.z - cell.channels[2];
        cell.channels[7] += p.x - cell.center_x;
        cell.channels[8] += p.y - cell.center_y;
    }
    for (const auto& cell : cells) {
        for (int c = 0; c < kPillarFeatureDim; ++c) {
            result.bev.data[c * area + cell.key] =
                c < 4 ? cell.channels[c] : cell.channels[c] / cell.count;
        }
    }
    result.summary.num_pillars = static_cast<int>(cells.size());
    return result;
}
