// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0
//
// Exercise the plugin lifecycle, ROS executor and model-scoped sensor
// selection without launching a Gazebo server or a rendering engine.

#include <gtest/gtest.h>

#include <rclcpp/rclcpp.hpp>

#include "gz_gpu_ouster_lidar/gz_gpu_ouster_lidar_system.hpp"
#include "imu_lookup.hpp"
#include "ros_interface.hpp"

#include <gz/sim/components/Model.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/Sensor.hh>
#include <gz/sim/components/World.hh>

namespace gz_gpu_ouster_lidar {

// Share the ROS context across the interface lifecycle checks.
class LifecycleEnv : public ::testing::Environment
{
public:
    void SetUp() override
    {
        if (!rclcpp::ok()) {
            rclcpp::init(0, nullptr);
        }
    }
    void TearDown() override
    {
        if (rclcpp::ok()) {
            rclcpp::shutdown();
        }
    }
};
// gtest takes ownership; raw new is the documented idiom.
::testing::Environment * const kLifecycleEnv =
    ::testing::AddGlobalTestEnvironment(new LifecycleEnv);

TEST(Lifecycle, ConstructAndDestructWithoutConfigure)
{
    // All members are POD or default-constructible; the destructor must
    // tolerate the never-Configured case (null gpu_rays_, unjoinable
    // threads, never-spun executor).
    GzGpuOusterLidarSystem plugin;
    SUCCEED();  // reaching here without abort/crash is the assertion
}

TEST(Lifecycle, RepeatedConstructDestruct)
{
    // Catches accumulation bugs in any static state (e.g. plugin
    // registration tables) that survive instances.
    for (int i = 0; i < 16; ++i) {
        GzGpuOusterLidarSystem plugin;
        (void)plugin;
    }
    SUCCEED();
}

TEST(Lifecycle, GazeboCanResetAnUnconfiguredPluginInPlace)
{
    GzGpuOusterLidarSystem plugin;
    ::gz::sim::EntityComponentManager ecm;
    ::gz::sim::ISystemReset & reset = plugin;
    reset.Reset({}, ecm);
    reset.Reset({}, ecm);
}

TEST(Lifecycle, ImmediateShutdownOfConfiguredInterface)
{
    RosInterfaceConfig config;
    config.sensor_name = "/ouster_shutdown_test";
    for (int i = 0; i < 16; ++i) {
        RosInterface ros;
        ros.init(config, {});
        ros.shutdown();
        ros.shutdown();
    }
}

TEST(Lifecycle, ImuSelectionChecksComponentAndOwningModel)
{
    namespace sim = ::gz::sim;
    namespace components = sim::components;
    sim::EntityComponentManager ecm;
    const auto world = ecm.CreateEntity();
    ecm.CreateComponent(world, components::World());
    auto makeModel = [&]() {
        const auto model = ecm.CreateEntity();
        ecm.CreateComponent(model, components::Model());
        ecm.CreateComponent(model, components::ParentEntity(world));
        return model;
    };
    auto makeSensor = [&](sim::Entity model, const std::string & name, bool imu) {
        const auto sensor = ecm.CreateEntity();
        ecm.CreateComponent(sensor, components::ParentEntity(model));
        ecm.CreateComponent(sensor, components::Name(name));
        ecm.CreateComponent(sensor, components::Sensor());
        if (imu) ecm.CreateComponent(sensor, components::Imu());
        return sensor;
    };
    const auto red = makeModel();
    const auto blue = makeModel();
    const auto red_imu = makeSensor(red, "lidar0_imu", true);
    makeSensor(blue, "imu_camera", false);
    EXPECT_TRUE(imuCandidates(ecm, blue, "auto").empty());
    EXPECT_TRUE(imuCandidates(ecm, blue, "imu_camera").empty());
    EXPECT_TRUE(imuCandidates(ecm, blue, "lidar0_imu").empty());
    const auto blue_imu = makeSensor(blue, "lidar0_imu", true);
    for (const auto & requested : {"auto", "lidar0_imu"}) {
        const auto a = imuCandidates(ecm, red, requested);
        const auto b = imuCandidates(ecm, blue, requested);
        ASSERT_EQ(a.size(), 1u);
        ASSERT_EQ(b.size(), 1u);
        EXPECT_EQ(a.front().second, red_imu);
        EXPECT_EQ(b.front().second, blue_imu);
    }
}

}  // namespace gz_gpu_ouster_lidar
