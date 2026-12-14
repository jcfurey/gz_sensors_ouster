// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0

#include <core/ouster_metadata.hpp>
#include <core/packet_encoder.hpp>
#include <core/ros_interface.hpp>
#include <gz_gpu_ouster_lidar/panel_layout.hpp>
#include <gz_gpu_ouster_lidar/raycast_scene.hpp>
#include <ouster_sim_core/imu_packet_pipeline.hpp>

int main()
{
    gz_gpu_ouster_lidar::rc::Scene scene;
    gz_gpu_ouster_lidar::PacketEncoder encoder;
    return scene.instanceCount() == 0 && encoder.publishedBatches() == 0 ? 0 : 1;
}
