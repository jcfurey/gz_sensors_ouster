// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0

#include "gz_gpu_ouster_lidar/ray_processor.hpp"
#include "conformance_v1.hpp"
#include "ouster_lidar_profile.hpp"
#include <gtest/gtest.h>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace gz_gpu_ouster_lidar {
namespace {
class OpticalConformance : public testing::TestWithParam<const char *> {
protected:
    // The production processor on the requested backend, or nullptr when
    // this build/device lacks it.
    static std::unique_ptr<RayProcessor> makeProcessor(const char * backend)
    {
        const char * old = std::getenv("GZ_OUSTER_BACKEND");
        const std::string previous = old ? old : "";
        setenv("GZ_OUSTER_BACKEND", backend, 1);
        auto processor = std::make_unique<RayProcessor>(42);
        if (old) {
            setenv("GZ_OUSTER_BACKEND", previous.c_str(), 1);
        } else {
            unsetenv("GZ_OUSTER_BACKEND");
        }
        if (std::string(processor->backendName()) != backend) return nullptr;
        return processor;
    }
};

TEST_P(OpticalConformance, ProductionBackendMatchesSharedNoiselessContract)
{
    const auto processor = makeProcessor(GetParam());
    if (!processor) {
        GTEST_SKIP() << GetParam() << " is unavailable on this build/device";
    }
    RayProcessParams params{};
    params.H = params.W = 1;
    params.base_signal = 800;
    params.base_reflectivity = 50;
    params.min_range = .1f;
    params.max_range = 120;
    params.range_resolution = .001f;
    const ouster_sim_core::OpticalChannelModel reference(
        ouster_sim_core::OpticalChannelModelConfig{});
    for (const auto & fixture : ouster_sim_core::conformance_v1::opticalCases) {
        SCOPED_TRACE(fixture.name);
        const float depth = fixture.depth > 0 ? static_cast<float>(fixture.depth) :
            std::numeric_limits<float>::infinity();
        const float retro = static_cast<float>(fixture.reflectance.value_or(0));
        const float ambient = static_cast<float>(fixture.ambient.value_or(0));
        uint32_t range;
        uint16_t signal, nearir;
        uint8_t reflectivity;
        processor->processDepth(&depth, fixture.reflectance ? &retro : nullptr,
            &range, &signal, &reflectivity, &nearir, params,
            fixture.ambient ? &ambient : nullptr);
        const auto expected = reference.process(fixture.input(), {});
        EXPECT_EQ(range, expected.range_mm);
        EXPECT_EQ(signal, expected.signal);
        EXPECT_EQ(reflectivity, expected.reflectivity);
        EXPECT_EQ(nearir, expected.near_ir);
    }
    // With product detection enabled, a present black surface is dropped;
    // missing material retains its fallback detection response.
    params.detection_range_10 = 45;
    params.detection_range_80 = 90;
    params.detection_rolloff = .15f;
    const float depth = 10, black = 0;
    uint32_t range;
    uint16_t signal, nearir;
    uint8_t reflectivity;
    processor->processDepth(&depth, &black, &range, &signal, &reflectivity, &nearir, params);
    EXPECT_EQ(range, 0u);
    EXPECT_EQ(signal, 0u);
    EXPECT_EQ(reflectivity, 0u);
    EXPECT_EQ(nearir, 0u);
}

TEST_P(OpticalConformance, PacketRangesMatchReferenceOnEveryProductGrid)
{
    const auto processor = makeProcessor(GetParam());
    if (!processor) GTEST_SKIP() << GetParam() << " is unavailable on this build/device";

    RayProcessParams params{};
    params.H = 1;
    params.W = 4096;
    params.min_range = .8f;
    params.max_range = 120;
    std::vector<float> depth(params.W);
    std::vector<uint32_t> range(params.W);
    std::vector<uint16_t> signal(params.W), nearir(params.W);
    std::vector<uint8_t> reflectivity(params.W);
    // Include 1.017 m, a Gen1 bin that loses 1 mm if converted through
    // float metres, and the float neighbours of many 8 mm half-steps.
    for (int i = 0; i < params.W; ++i) depth[i] = (900 + i) / 1000.f;
    for (int step : {1, 3, 8}) {
        params.range_resolution = step / 1000.f;
        processor->processDepth(depth.data(), nullptr, range.data(), signal.data(),
                                reflectivity.data(), nearir.data(), params);
        ouster_sim_core::OpticalChannelModelConfig config;
        config.range_resolution_m = step / 1000.0;
        config.minimum_range_m = .8;
        config.maximum_range_m = 120;
        const ouster_sim_core::OpticalChannelModel reference(config);
        ouster_sim_core::NormalizedOpticalReturn hit;
        hit.geometric_hit = true;
        hit.return_kind = ouster_sim_core::OpticalReturnKind::kSurface;
        for (int i = 0; i < params.W; ++i) {
            hit.path_length_m = hit.reported_range_m = depth[i];
            ASSERT_EQ(range[i], reference.process(hit, {}).range_mm)
                << "depth " << depth[i] << " m, step " << step << " mm";
        }
    }
}

TEST_P(OpticalConformance, RejectsFalseAlarmsRoundedOutsideTheRangeWindow)
{
    const auto processor = makeProcessor(GetParam());
    if (!processor) GTEST_SKIP() << GetParam() << " is unavailable on this build/device";
    RayProcessParams params{};
    params.H = params.W = 1;
    params.base_reflectivity = 50;
    params.range_resolution = .008f;
    params.false_alarm_rate = 1;
    const float miss = std::numeric_limits<float>::infinity();
    uint32_t range;
    uint16_t signal, nearir;
    uint8_t reflectivity;
    const auto check = [&](float low, float high, uint32_t expected) {
        params.min_range = low;
        params.max_range = high;
        processor->processDepth(&miss, nullptr, &range, &signal, &reflectivity, &nearir, params);
        EXPECT_EQ(range, expected);
        EXPECT_EQ(signal, expected ? 1u : 0u);
        EXPECT_EQ(reflectivity, expected ? 50u : 0u);
        EXPECT_EQ(nearir, 0u);
    };
    // Every possible random draw in each interval maps to the same bin.
    check(.800f, .801f, 800u);
    check(.8001f, .801f, 0u);
    check(.999f, 1.0f, 0u);
}

TEST_P(OpticalConformance, ProductionBackendMatchesMeasuredSignalResponse)
{
    const auto processor = makeProcessor(GetParam());
    if (!processor) {
        GTEST_SKIP() << GetParam() << " is unavailable on this build/device";
    }
    OusterProfileRequest request;
    request.prod_line = "OS1-64";
    request.hardware_revision = "rev07";
    request.firmware_major = 3;
    request.firmware_minor = 2;
    request.beam_count = 64;
    const auto profile = resolveOusterLidarProfile(request);
    ASSERT_TRUE(profile.signal_response.measured());

    // 2048x10 gathers half the recordings' shots per measurement.
    RayProcessParams params{};
    params.H = params.W = 1;
    params.base_signal = 800;
    params.base_reflectivity = 50;
    params.min_range = .1f;
    params.max_range = 120;
    params.range_resolution = .001f;
    params.signal_response =
        signalResponseParams(profile.signal_response, 2048, 10.0);
    ouster_sim_core::OpticalChannelModelConfig config;
    config.signal_response = profile.signal_response;
    config.signal_mode_gain =
        ouster_sim_core::signalModeGain(profile.signal_response, 2048, 10.0);
    const ouster_sim_core::OpticalChannelModel reference(config);

    // Across the held near field, the knots, the far field and saturation.
    // Reflectances are exact in float, so both sides see the same value.
    for (const float depth : {0.4f, 1.5f, 2.3f, 3.2f, 4.5f, 8.7f, 15.0f, 40.0f, 110.0f}) {
        for (const float retro : {0.03125f, 0.25f, 0.875f, 40.0f}) {
            SCOPED_TRACE(testing::Message() << depth << " m, reflectance " << retro);
            uint32_t range;
            uint16_t signal, nearir;
            uint8_t reflectivity;
            processor->processDepth(&depth, &retro, &range, &signal,
                                    &reflectivity, &nearir, params);
            ouster_sim_core::NormalizedOpticalReturn input;
            input.return_kind = ouster_sim_core::OpticalReturnKind::kSurface;
            input.geometric_hit = true;
            input.path_length_m = input.reported_range_m = depth;
            input.apparent_reflectance = retro;
            const auto expected = reference.process(input, {});
            EXPECT_EQ(range, expected.range_mm);
            // Float kernels against the double reference: one count.
            EXPECT_NEAR(signal, expected.signal, 1.0);
            EXPECT_EQ(reflectivity, expected.reflectivity);
        }
    }
}

TEST_P(OpticalConformance, ProductionBackendReportsAMediumReturnAtItsRange)
{
    const auto processor = makeProcessor(GetParam());
    if (!processor) {
        GTEST_SKIP() << GetParam() << " is unavailable on this build/device";
    }
    RayProcessParams params{};
    params.H = 1;
    params.W = 2;
    params.base_signal = 800;
    params.base_reflectivity = 50;
    params.min_range = .1f;
    params.max_range = 120;
    params.range_resolution = .001f;
    // The raycaster marks a return from smoke, dust or fog with a negative
    // range. Every backend must report it like a surface at that range.
    const float depth[2] = {12.5f, -12.5f};
    const float retro[2] = {0.25f, 0.25f};
    uint32_t range[2];
    uint16_t signal[2], nearir[2];
    uint8_t reflectivity[2];
    processor->processDepth(depth, retro, range, signal, reflectivity, nearir, params);
    EXPECT_EQ(range[0], 12500u);
    EXPECT_EQ(range[1], range[0]);
    EXPECT_GT(signal[0], 0u);
    EXPECT_EQ(signal[1], signal[0]);
    EXPECT_EQ(reflectivity[1], reflectivity[0]);
    EXPECT_EQ(nearir[1], nearir[0]);
}

INSTANTIATE_TEST_SUITE_P(Backends, OpticalConformance,
                        testing::Values("cpu", "cuda", "hip", "sycl"));
}  // namespace
}  // namespace gz_gpu_ouster_lidar
