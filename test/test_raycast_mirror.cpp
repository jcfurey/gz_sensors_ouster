// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0
//
// RaycastMirror on the CPU backend against a hand-stepped ECM: a wall driven
// toward the sensor while scans sweep it, to check that each column group
// sees it where it was when that group was acquired.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/components/Geometry.hh>
#include <gz/sim/components/Link.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/sim/components/Static.hh>
#include <gz/sim/components/Visual.hh>
#include <gz/sim/components/World.hh>
#include <sdf/Box.hh>
#include <sdf/Geometry.hh>
#include <sdf/Mesh.hh>

#include "frame_exchange.hpp"
#include "gz_gpu_ouster_lidar/ray_processor.hpp"
#include "raycast_mirror.hpp"

namespace gz_gpu_ouster_lidar {
namespace {

namespace components = ::gz::sim::components;

// gz-sim clears component change flags after every step; the test steps by
// hand, so it clears them itself.
class SteppedEcm : public ::gz::sim::EntityComponentManager {
public:
    void endStep() { SetAllComponentsUnchanged(); }
};

constexpr int kW = 64;
constexpr int kGroups = 16;
constexpr int64_t kPeriodMs = 100;     // 10 Hz
constexpr double kFront0 = 10.0;       // m, wall face at t = 0
constexpr double kSpeed = 5.0;         // m/s toward the sensor
constexpr double kHalfThickness = 0.1;

double front(int64_t t_ms) { return kFront0 - kSpeed * 1e-3 * static_cast<double>(t_ms); }

// The first tick at or after the middle of column group g's timestamps, for
// the scan ending at scan_end_ms (column m is stamped
// scan_end - T + (m + 1) T / W, and a group holds W / kGroups columns).
int64_t groupCaptureMs(int64_t scan_end_ms, int g, int groups)
{
    const int64_t period_ns = kPeriodMs * 1000000;
    const auto stamp = [&](int m) {
        return scan_end_ms * 1000000 - period_ns + (m + 1) * period_ns / kW;
    };
    const int first = g * kW / groups;
    const int last = (g + 1) * kW / groups - 1;
    const int64_t mid = (stamp(first) + stamp(last)) / 2;
    return (mid + 999999) / 1000000;
}

::gz::sim::Entity addBoxModel(SteppedEcm & ecm, ::gz::sim::Entity world,
                              const std::string & name, bool is_static,
                              const ::gz::math::Pose3d & pose,
                              const ::gz::math::Vector3d & size)
{
    const auto model = ecm.CreateEntity();
    ecm.CreateComponent(model, components::Model());
    ecm.CreateComponent(model, components::Name(name));
    ecm.CreateComponent(model, components::ParentEntity(world));
    ecm.CreateComponent(model, components::Pose(pose));
    ecm.CreateComponent(model, components::Static(is_static));
    const auto link = ecm.CreateEntity();
    ecm.CreateComponent(link, components::Link());
    ecm.CreateComponent(link, components::Name("link"));
    ecm.CreateComponent(link, components::ParentEntity(model));
    ecm.CreateComponent(link, components::Pose(::gz::math::Pose3d::Zero));
    const auto visual = ecm.CreateEntity();
    ::sdf::Box box;
    box.SetSize(size);
    ::sdf::Geometry geometry;
    geometry.SetType(::sdf::GeometryType::BOX);
    geometry.SetBoxShape(box);
    ecm.CreateComponent(visual, components::Visual());
    ecm.CreateComponent(visual, components::Name("visual"));
    ecm.CreateComponent(visual, components::ParentEntity(link));
    ecm.CreateComponent(visual, components::Pose(::gz::math::Pose3d::Zero));
    ecm.CreateComponent(visual, components::Geometry(geometry));
    return model;
}

class RaycastMirrorSweep : public ::testing::Test {
protected:
    void SetUp() override
    {
        ::setenv("GZ_OUSTER_BACKEND", "cpu", 1);
        proc_ = std::make_unique<RayProcessor>(123u);
        world_ = ecm_.CreateEntity();
        ecm_.CreateComponent(world_, components::World());
        ecm_.CreateComponent(world_, components::Name("world"));
        // A wide wall ahead, straddling the scan's seam (columns 0 and W-1),
        // so the scan meets it both first and last.
        wall_ = addBoxModel(ecm_, world_, "wall", false, wallPose(0),
                            {2 * kHalfThickness, 100.0, 4.0});
        // Static posts behind the sensor: enough instances for top-level BVHs.
        for (int i = 0; i < 8; ++i) {
            addBoxModel(ecm_, world_, "post" + std::to_string(i), true,
                        {-30.0, -14.0 + 4.0 * i, 0.0, 0.0, 0.0, 0.0},
                        {0.5, 0.5, 4.0});
        }
        ecm_.endStep();

        pp_.H = 1;
        pp_.W = kW;
        pp_.base_signal = 800.0f;
        pp_.base_reflectivity = 50.0f;
        pp_.max_range = 120.0f;
        pp_.min_range = 0.3f;
    }

    void TearDown() override { mirror_.stop(); }

    static ::gz::math::Pose3d wallPose(int64_t t_ms)
    {
        return {front(t_ms) + kHalfThickness, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    void addMesh(const std::string & name, bool center, const ::gz::math::Pose3d & pose)
    {
        ::sdf::Mesh mesh;
        mesh.SetUri(GZ_TEST_MESH_DIR "/walls.obj");
        mesh.SetSubmesh(name);
        mesh.SetCenterSubmesh(center);
        mesh.SetScale({1.5, 1.0, 1.0});
        ::sdf::Geometry geometry;
        geometry.SetType(::sdf::GeometryType::MESH);
        geometry.SetMeshShape(mesh);
        const auto visual = ecm_.CreateEntity();
        ecm_.CreateComponent(visual, components::Visual());
        ecm_.CreateComponent(visual, components::Name(name));
        ecm_.CreateComponent(visual, components::ParentEntity(world_));
        ecm_.CreateComponent(visual, components::Pose(pose));
        ecm_.CreateComponent(visual, components::Geometry(geometry));
    }

    void start(int samples, bool sensor_carries_wall, double sensor_speed = 0.0)
    {
        RaycastMirror::Params params;
        params.H = 1;
        params.W = kW;
        params.lidar_hz = 1000.0 / static_cast<double>(kPeriodMs);
        params.object_motion_samples = samples;
        sensor_speed_ = sensor_speed;
        params.motion_distortion = sensor_speed != 0.0;
        params.sensor_model = sensor_carries_wall ? wall_ : ::gz::sim::kNullEntity;
        params.beam_alt_f = &beam_deg_;
        params.beam_az_f = &beam_deg_;
        mirror_.start(params, proc_.get(), &exchange_);
    }

    // One simulation step to t_ms, with the wall where it is at t_ms.
    void step(int64_t t_ms)
    {
        ecm_.SetComponentData<components::Pose>(wall_, wallPose(t_ms));
        ::gz::sim::UpdateInfo info;
        info.simTime = std::chrono::milliseconds(t_ms);
        info.dt = std::chrono::milliseconds(1);
        const auto sweep = gate_.advance(info.simTime, std::chrono::milliseconds(kPeriodMs));
        const ::gz::math::Pose3d sensor_pose{
            sensor_speed_ * 1e-3 * t_ms, 0.0, 0.0, 0.0, 0.0, 0.0};
        mirror_.postUpdate(info, ecm_, sensor_pose, sweep, 0, pp_);
        ecm_.endStep();
    }

    void steps(int64_t from_ms, int64_t to_ms)
    {
        for (int64_t t = from_ms; t <= to_ms; ++t) step(t);
    }

    // Step to t_ms, where a scan triggers, and return its ranges (mm).
    std::vector<uint32_t> scanAt(int64_t t_ms, int64_t deadline_ms = -1)
    {
        step(t_ms);
        std::vector<uint32_t> range;
        std::vector<uint16_t> signal, nearir;
        std::vector<uint8_t> reflectivity;
        int n = 0;
        FrameMetadata metadata;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!exchange_.take(range, signal, reflectivity, nearir, n, metadata)) {
            if (std::chrono::steady_clock::now() > deadline) {
                ADD_FAILURE() << "no scan at " << t_ms << " ms";
                return {};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(n, kW);
        EXPECT_EQ(metadata.scan_end_ns, (deadline_ms < 0 ? t_ms : deadline_ms) * 1000000);
        return range;
    }

    // Intersect each beam with the wall at the time of its group capture.
    template <typename When>
    int expectWall(const std::vector<uint32_t> & scan, When when)
    {
        if (scan.size() != static_cast<size_t>(kW)) {
            ADD_FAILURE() << "missing scan";
            return 0;
        }
        int checked = 0;
        for (int m = 0; m < kW; ++m) {
            const double cosine = std::cos(m * 2.0 * std::numbers::pi / kW);
            if (cosine < 0.5) continue;  // within 60 degrees of the normal
            const double expected = 1000.0 * front(when(m)) / cosine;
            EXPECT_NEAR(scan[m], expected, 2.5) << "column " << m;
            ++checked;
        }
        return checked;
    }

    SteppedEcm ecm_;
    ::gz::sim::Entity world_ = ::gz::sim::kNullEntity;
    ::gz::sim::Entity wall_ = ::gz::sim::kNullEntity;
    std::vector<float> beam_deg_{0.0f};
    RayProcessParams pp_{};
    double sensor_speed_ = 0.0;
    SimTimeGate gate_;
    std::unique_ptr<RayProcessor> proc_;
    ProcessedFrameExchange exchange_;
    RaycastMirror mirror_{"test"};
};

TEST_F(RaycastMirrorSweep, EachColumnGroupSeesTheWallWhereItWasWhenSwept)
{
    start(kGroups, false);
    steps(0, kPeriodMs - 1);
    const auto swept = scanAt(kPeriodMs);
    EXPECT_GT(expectWall(swept, [](int m) {
        return groupCaptureMs(kPeriodMs, m * kGroups / kW, kGroups);
    }), 20);
    // The first and last columns, either side of straight ahead, are captured
    // 94 ms apart: 0.47 m of travel, where one capture would put the last
    // column 46 mm further (5.6 deg off the normal).
    ASSERT_EQ(swept.size(), kW);
    ASSERT_GT(swept[0], 0u);
    ASSERT_GT(swept[kW - 1], 0u);
    EXPECT_GT(static_cast<double>(swept[0]) - swept[kW - 1], 300.0);
}

TEST_F(RaycastMirrorSweep, OneSampleCapturesMovingObjectsMidScan)
{
    start(1, false);
    steps(0, kPeriodMs - 1);
    EXPECT_GT(expectWall(scanAt(kPeriodMs), [](int) {
        return groupCaptureMs(kPeriodMs, 0, 1);
    }), 20);
}

TEST_F(RaycastMirrorSweep, TheSensorsOwnModelStaysWithTheSensorPose)
{
    // Without motion_distortion the sensor casts from its pose at the
    // trigger, so a model carrying it is captured there too.
    start(kGroups, true);
    steps(0, kPeriodMs - 1);
    EXPECT_GT(expectWall(scanAt(kPeriodMs), [](int) { return kPeriodMs; }), 20);
}

TEST_F(RaycastMirrorSweep, ARewindRestartsTheSweepFromTheNewTime)
{
    start(kGroups, false);
    steps(0, kPeriodMs - 1);
    scanAt(kPeriodMs);
    // Halfway through the next scan, rewind to 20 ms (a world reset): the
    // start a new complete sweep and discard the previous captures.
    steps(kPeriodMs + 1, kPeriodMs + 50);
    const int64_t rewound = 20;
    steps(rewound, rewound + kPeriodMs - 1);
    EXPECT_GT(expectWall(scanAt(rewound + kPeriodMs), [](int m) {
        return groupCaptureMs(rewound + kPeriodMs, m * kGroups / kW, kGroups);
    }), 20);
}

TEST_F(RaycastMirrorSweep, LateTickAlsoCapturesTheStartOfTheNextSweep)
{
    // With 7 ms physics steps the tick at 105 ms closes the first frame
    // and is already past the first group midpoint of the next frame.
    start(kGroups, false);
    for (int t = 0; t < kPeriodMs; t += 7) step(t);
    ASSERT_EQ(scanAt(105, 100).size(), kW);
    for (int t = 112; t < 2 * kPeriodMs; t += 7) step(t);
    EXPECT_GT(expectWall(scanAt(203, 200), [](int m) {
        const auto capture = groupCaptureMs(200, m * kGroups / kW, kGroups);
        return 7 * ((capture + 6) / 7);
    }), 20);
}

TEST_F(RaycastMirrorSweep, InterpolatesSensorAtColumnTimesWhenTriggerIsLate)
{
    constexpr double speed = 10.0;
    start(kGroups, false, speed);
    for (int t = 0; t < kPeriodMs; t += 3) step(t);
    const auto scan = scanAt(102, kPeriodMs);
    ASSERT_EQ(scan.size(), kW);
    for (int m : {0, kW - 1}) {
        const auto capture = groupCaptureMs(kPeriodMs, m * kGroups / kW, kGroups);
        const double wall_x = front(3 * ((capture + 2) / 3));
        const double sensor_x = speed * (m + 1) * 0.1 / kW;
        const double cosine = std::cos(m * 2.0 * std::numbers::pi / kW);
        EXPECT_NEAR(scan[m], 1000.0 * (wall_x - sensor_x) / cosine, 2.5);
    }
}

TEST_F(RaycastMirrorSweep, KeepsSubmeshSelectionAndCenteringSeparateForOneUri)
{
    addMesh("far_wall", false, {5, 0, 0, 0, 0, 0});
    addMesh("near_wall", false, {-5, 0, 0, 0, 0, 0});
    addMesh("far_wall", true, {0, 5, 0, 0, 0, std::numbers::pi / 2});
    addMesh("missing", false, {4, 0, 0, 0, 0, 0});
    start(1, false);
    steps(0, kPeriodMs - 1);
    const auto scan = scanAt(kPeriodMs);
    ASSERT_EQ(scan.size(), kW);
    EXPECT_NEAR(scan[0], 8000, 1);
    EXPECT_NEAR(scan[kW / 2], 8000, 1);
    EXPECT_NEAR(scan[3 * kW / 4], 5000, 1);
}

}  // namespace
}  // namespace gz_gpu_ouster_lidar
