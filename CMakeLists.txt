cmake_minimum_required(VERSION 3.18)
project(pointpillars_preprocess VERSION 1.1.0 LANGUAGES CXX)

include(CTest)
include(CheckLanguage)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(POINTPILLARS_ENABLE_CUDA "Build CUDA targets when a CUDA compiler is available" ON)
option(POINTPILLARS_BUILD_BENCHMARKS "Build benchmarks, profilers and dataset validator" ON)

add_library(pointpillars_cpu STATIC
    src/kitti_reader.cpp src/cpu_range_filter.cpp src/cpu_pillar.cpp
    src/cpu_pillar_scatter.cpp src/cpu_pillar_storage.cpp src/cpu_feature.cpp
    src/cpu_bev.cpp src/bev_pipeline.cpp)
add_library(PointPillars::cpu ALIAS pointpillars_cpu)
set_target_properties(pointpillars_cpu PROPERTIES EXPORT_NAME cpu POSITION_INDEPENDENT_CODE ON)
target_compile_features(pointpillars_cpu PUBLIC cxx_std_17)
target_include_directories(pointpillars_cpu PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/pointpillars>")

set(pointpillars_has_cuda OFF)
if(POINTPILLARS_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        add_library(pointpillars_cuda STATIC
            src/cuda_range_filter.cu src/cuda_pillar_coord.cu src/cuda_pillar_scatter.cu
            src/cuda_pillar_storage.cu src/cuda_feature.cu src/cuda_bev.cu
            src/cuda_pipelinev1.cu src/cuda_pipelinev2.cu src/cuda_pipelinev3.cu
            src/cuda_pipelinev4.cu src/cuda_workspace.cu src/cuda_bev_processor.cu)
        add_library(PointPillars::cuda ALIAS pointpillars_cuda)
        set_target_properties(pointpillars_cuda PROPERTIES EXPORT_NAME cuda POSITION_INDEPENDENT_CODE ON
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_link_libraries(pointpillars_cuda PUBLIC pointpillars_cpu CUDA::cudart)
        set(pointpillars_has_cuda ON)
    else()
        message(STATUS "CUDA compiler unavailable. Building CPU targets.")
    endif()
endif()

add_executable(pointpillars_preprocess src/main.cpp)
target_link_libraries(pointpillars_preprocess PRIVATE pointpillars_cpu)
if(pointpillars_has_cuda)
    target_link_libraries(pointpillars_preprocess PRIVATE pointpillars_cuda)
    target_compile_definitions(pointpillars_preprocess PRIVATE POINTPILLARS_HAS_CUDA)
endif()

function(pointpillars_test target source library)
    add_executable(${target} tests/${source}.cpp)
    target_link_libraries(${target} PRIVATE ${library})
    # The stage tests use assert(), including in Release builds.
    if(MSVC)
        target_compile_options(${target} PRIVATE /UNDEBUG)
    else()
        target_compile_options(${target} PRIVATE -UNDEBUG)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    if("${library}" STREQUAL "pointpillars_cuda")
        set_tests_properties(${target} PROPERTIES SKIP_REGULAR_EXPRESSION "skipped: no CUDA")
    endif()
endfunction()

if(BUILD_TESTING)
    foreach(stage range_filter pillar pillar_scatter pillar_storage feature bev)
        pointpillars_test(test_cpu_${stage} test_cpu_${stage} pointpillars_cpu)
    endforeach()
    pointpillars_test(test_bev_pipeline test_bev_pipeline pointpillars_cpu)
    if(pointpillars_has_cuda)
        foreach(stage range_filter range_filter_prefix pillar_coord pillar_scatter
                pillar_storage feature bev pipelinev2 pipelinev3 pipelinev4 workspace_v4 bev_processor)
            pointpillars_test(test_cuda_${stage} test_cuda_${stage} pointpillars_cuda)
        endforeach()
        pointpillars_test(test_cuda_pipelinev1 test_cuda_pipeline pointpillars_cuda)
    endif()
endif()

if(POINTPILLARS_BUILD_BENCHMARKS AND pointpillars_has_cuda)
    foreach(target benchmark benchmark_cuda_pipelinev1 benchmark_cuda_pipelinev2
            benchmark_cuda_pipelinev3 benchmark_cuda_pipelinev4 benchmark_cuda_workspace_v4
            benchmark_multi_frame profile_cuda_modular_v4 profile_cuda_pipeline_v4
            validate_cuda_pipelinev4_kitti)
        add_executable(${target} src/${target}.cpp)
        target_link_libraries(${target} PRIVATE pointpillars_cuda)
    endforeach()
    add_executable(benchmark_cuda_timing src/benchmark_cuda_timing.cu)
    set_target_properties(benchmark_cuda_timing PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(benchmark_cuda_timing PRIVATE pointpillars_cuda)
endif()

install(TARGETS pointpillars_cpu EXPORT PointPillarsCpuTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS pointpillars_preprocess RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pointpillars
    FILES_MATCHING PATTERN "*.hpp")
if(pointpillars_has_cuda)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pointpillars
        FILES_MATCHING PATTERN "*.cuh")
endif()
set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/PointPillars)
install(EXPORT PointPillarsCpuTargets NAMESPACE PointPillars:: DESTINATION ${package_dir})
if(pointpillars_has_cuda)
    install(TARGETS pointpillars_cuda EXPORT PointPillarsCudaTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(EXPORT PointPillarsCudaTargets NAMESPACE PointPillars:: DESTINATION ${package_dir})
endif()
configure_package_config_file(PointPillarsConfig.cmake.in PointPillarsConfig.cmake
    INSTALL_DESTINATION ${package_dir})
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PointPillarsConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PointPillarsConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PointPillarsConfigVersion.cmake" DESTINATION ${package_dir})
