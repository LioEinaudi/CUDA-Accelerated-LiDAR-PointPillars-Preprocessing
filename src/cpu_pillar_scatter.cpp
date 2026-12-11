#include "cpu_pillar_scatter.hpp"
#include <unordered_map>

int makePillarKey(const PillarCoord& coord, int grid_x) {
    return coord.y * grid_x + coord.x;
}

PillarScatterResult cpuPillarScatter(const std::vector<PointXYZI>& points, const RangeConfig& range,
                                    const PillarConfig& pillar) {
    const auto grid = getPillarGrid(range, pillar);
    std::unordered_map<int, int> key_to_pillar;
    PillarScatterResult result;
    result.point_to_pillar.resize(points.size(), -1);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& point = points[i];
        if (!(point.x >= range.min_x && point.x < range.max_x &&
              point.y >= range.min_y && point.y < range.max_y)) continue;
        const auto coord = grid.locate(point, range, pillar);
        const auto key = makePillarKey(coord, grid.width);
        auto it = key_to_pillar.find(key);
        if (it == key_to_pillar.end()) {
            if (result.pillars.size() == static_cast<std::size_t>(pillar.max_pillars)) continue;
            it = key_to_pillar.emplace(key, result.pillars.size()).first;
            result.pillars.push_back({coord, 0});
        }
        ++result.pillars[it->second].point_count;
        result.point_to_pillar[i] = it->second;
    }
    return result;
}
