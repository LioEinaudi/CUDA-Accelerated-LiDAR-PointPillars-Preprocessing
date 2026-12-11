#include "bev_pipeline.hpp"
#include "cpu_preprocess.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    RangeConfig range{0, 2.25f, -2, 0, -1, 1};
    PillarConfig pillar{1, 1, 2, 2, 2};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<PointXYZI> points{
        {2.2f, -1, 0, 5}, {0.2f, -2, -1, 10}, {2.25f, -1, 0, 1},
        {1.0f, -2, 0, 3}, {2.1f, -1, 0.5f, 7}, {2.1f, -1, 0.9f, 9},
        {0, 0, 0, 1}, {0, -1, 1, 1}, {nan, -1, 0, 1}};
    const auto filtered = cpuRangeFilter(points, range);
    const auto scatter = cpuPillarScatter(filtered, range, pillar);
    const auto storage = cpuBuildPillarPointStorage(filtered, scatter, pillar);
    const auto features = cpuGeneratePillarFeatures(storage, range, pillar);
    const auto reference = cpuBuildBevPseudoImage(features, storage, range, pillar);
    const auto result = cpuPreprocessBev(points.data(), points.size(), range, pillar);
    assert(scatter.point_to_pillar == std::vector<int>({0, 1, -1, 0, 0}));
    assert(result.summary.filtered_count == 5 && result.summary.num_pillars == 2 &&
           result.summary.stored_points == 3);
    assert(result.bev.width == 3 && result.bev.height == 2);
    assert(result.bev.data == reference.data);
    assert(result.bev.data[getBevIndex(3, 1, 2, 2, 3)] == 6);
    const auto empty = cpuPreprocessBev(nullptr, 0, range, pillar);
    assert(empty.bev.data == std::vector<float>(54));

    range = RangeConfig{};
    pillar = PillarConfig{};
    PointXYZI edge{std::nextafter(range.max_x, range.min_x),
                   std::nextafter(range.max_y, range.min_y), 0, 1};
    auto coord = computePillarCoord(edge, range, pillar);
    assert(coord.x == 431 && coord.y == 495);

    for (float voxel : {0.0f, -1.0f, nan, 1e-30f}) {
        pillar.voxel_x = voxel;
        bool rejected = false;
        try { cpuPreprocessBev(nullptr, 0, range, pillar); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
}
