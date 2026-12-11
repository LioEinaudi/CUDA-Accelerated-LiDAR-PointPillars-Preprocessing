#include "bev_pipeline.hpp"
#include "kitti_reader.hpp"
#ifdef POINTPILLARS_HAS_CUDA
#include "cuda_bev_processor.cuh"
#endif

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr char usage[] =
    "Usage: pointpillars_preprocess FRAME.bin [--backend cpu|cuda]\n"
    "       [--range MIN_X MAX_X MIN_Y MAX_Y MIN_Z MAX_Z] [--voxel X Y]\n"
    "       [--max-pillars N] [--max-points-per-pillar N] [--bev OUTPUT.f32]\n";

struct Options {
    RangeConfig range;
    PillarConfig pillar;
    std::string backend = "cpu";
    std::string output;
};

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing argument to " + option);
            return argv[i];
        };
        auto number = [&]() {
            const auto arg = value();
            std::size_t consumed = 0;
            float result = std::stof(arg, &consumed);
            if (consumed != arg.size() || !std::isfinite(result)) {
                throw std::invalid_argument("expected a finite number for " + option);
            }
            return result;
        };
        auto capacity = [&]() {
            const auto arg = value();
            int result = 0;
            auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), result);
            if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || result <= 0) {
                throw std::invalid_argument("expected a positive integer for " + option);
            }
            return result;
        };
        if (option == "--range") {
            options.range = {number(), number(), number(), number(), number(), number()};
        } else if (option == "--voxel") {
            options.pillar.voxel_x = number();
            options.pillar.voxel_y = number();
        } else if (option == "--max-pillars") {
            options.pillar.max_pillars = capacity();
        } else if (option == "--max-points-per-pillar") {
            options.pillar.max_points_per_pillar = capacity();
        } else if (option == "--bev") {
            options.output = value();
        } else if (option == "--backend") {
            options.backend = value();
            if (options.backend != "cuda" && options.backend != "cpu") {
                throw std::invalid_argument("expected --backend cpu or cuda");
            }
        } else {
            throw std::invalid_argument("unknown option " + option);
        }
    }
    return options;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << usage; return 1; }
    if (std::string(argv[1]) == "--help") { std::cout << usage; return 0; }
    try {
        const auto options = parseOptions(argc, argv);
        const auto grid = getPillarGrid(options.range, options.pillar);
        if (!options.output.empty() && std::filesystem::exists(options.output) &&
            std::filesystem::equivalent(argv[1], options.output)) {
            throw std::invalid_argument("input and BEV output refer to the same file");
        }
        const auto points = readKittiBin(argv[1]);
        BevResult result;
        if (options.backend == "cpu") {
            result = cpuPreprocessBev(points.data(), points.size(), options.range, options.pillar);
        } else {
#ifdef POINTPILLARS_HAS_CUDA
            CudaBevProcessor processor(points.size(), options.range, options.pillar);
            processor.enqueueHost(points.data(), points.size());
            result.summary = processor.summary();
            if (!options.output.empty()) result.bev = processor.copyBev();
#else
            throw std::runtime_error("CUDA backend unavailable in this build");
#endif
        }
        if (!options.output.empty()) {
            std::ofstream out(options.output, std::ios::binary);
            out.write(reinterpret_cast<const char*>(result.bev.data.data()),
                      result.bev.data.size() * sizeof(float));
            out.close();
            if (!out) throw std::runtime_error("failed to write " + options.output);
        }
        std::cout << "Loaded Points: " << points.size() << "\nFiltered Points: " << result.summary.filtered_count
                  << "\nPillars: " << result.summary.num_pillars << "\nStored Points: " << result.summary.stored_points
                  << "\nBEV [C,H,W]: " << kPillarFeatureDim << ',' << grid.height << ',' << grid.width << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
