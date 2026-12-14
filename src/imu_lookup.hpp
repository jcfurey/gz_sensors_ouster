// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Imu.hh>
#include <gz/sim/components/Name.hh>

#include <string>
#include <utility>
#include <vector>

namespace gz_gpu_ouster_lidar {

// Names are local to a model. Both lookup modes must select actual IMUs.
inline std::vector<std::pair<std::string, ::gz::sim::Entity>> imuCandidates(
    const ::gz::sim::EntityComponentManager & ecm, ::gz::sim::Entity owner,
    const std::string & requested)
{
    namespace sim = ::gz::sim;
    std::vector<std::pair<std::string, sim::Entity>> candidates;
    const auto model = sim::topLevelModel(owner, ecm);
    if (model == sim::kNullEntity) return candidates;
    ecm.Each<sim::components::Name, sim::components::Imu>(
        [&](const sim::Entity & entity, const sim::components::Name * name,
            const sim::components::Imu *) {
            if ((requested == "auto" || requested == name->Data()) &&
                sim::topLevelModel(entity, ecm) == model) {
                candidates.emplace_back(name->Data(), entity);
            }
            return true;
        });
    return candidates;
}

}  // namespace gz_gpu_ouster_lidar
