// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "gz_gpu_ouster_lidar/sim_time_scheduler.hpp"

#include <chrono>
#include <limits>
#include <vector>

namespace gz_gpu_ouster_lidar {
namespace {
using std::chrono_literals::operator""ms;
using std::chrono_literals::operator""ns;
}

TEST(SimTimeScheduler, ConvertsRatesSafely)
{
    EXPECT_EQ(periodFromHz(100.0), 10ms);
    EXPECT_EQ(periodFromHz(10.0), 100ms);
    EXPECT_EQ(periodFromHz(0.0), 0ns);
    EXPECT_EQ(periodFromHz(-1.0), 0ns);
    EXPECT_EQ(periodFromHz(std::numeric_limits<double>::infinity()), 0ns);
    EXPECT_EQ(periodFromHz(std::numeric_limits<double>::quiet_NaN()), 0ns);
}

TEST(SimTimeScheduler, LidarGatePreservesAverageRateAcrossPhysicsTicks)
{
    SimTimeGate gate;
    std::vector<std::chrono::nanoseconds> captures;
    for (auto now = 0ms; now <= 40ms; now += 4ms) {
        if (gate.advance(now, 10ms).due) captures.push_back(now);
    }
    const std::vector<std::chrono::nanoseconds> expected{
        12ms, 20ms, 32ms, 40ms};
    EXPECT_EQ(captures, expected);
}

TEST(SimTimeScheduler, ImuDeadlinesAreExactAcrossPhysicsTicks)
{
    PeriodicDeadlineScheduler scheduler;
    std::vector<std::chrono::nanoseconds> samples;
    for (auto now = 0ms; now <= 40ms; now += 4ms) {
        const auto batch = scheduler.advance(now, 10ms);
        samples.insert(samples.end(), batch.deadlines.begin(),
                       batch.deadlines.begin() + batch.size);
    }
    const std::vector<std::chrono::nanoseconds> expected{
        0ms, 10ms, 20ms, 30ms, 40ms};
    EXPECT_EQ(samples, expected);
}

TEST(SimTimeScheduler, RewindStartsANewTimeEpochImmediately)
{
    PeriodicDeadlineScheduler scheduler;
    EXPECT_TRUE(scheduler.advance(100ms, 10ms).reset);
    EXPECT_EQ(scheduler.advance(110ms, 10ms).size, 1u);

    const auto rewound = scheduler.advance(20ms, 10ms);
    ASSERT_TRUE(rewound.reset);
    ASSERT_EQ(rewound.size, 1u);
    EXPECT_EQ(rewound.deadlines[0], 20ms);
}

TEST(SimTimeScheduler, LargeJumpBoundsCatchupAndSkipsOldest)
{
    PeriodicDeadlineScheduler scheduler;
    scheduler.advance(0ms, 1ms);
    const auto batch = scheduler.advance(100ms, 1ms);
    EXPECT_EQ(batch.size, PeriodicDeadlineScheduler::kMaxDeadlines);
    EXPECT_EQ(batch.skipped, 68u);
    EXPECT_EQ(batch.deadlines.front(), 69ms);
    EXPECT_EQ(batch.deadlines[batch.size - 1], 100ms);
}

TEST(SimTimeScheduler, LateImuJoinsTheOriginalGridWithoutBackfilling)
{
    PeriodicDeadlineScheduler scheduler;
    EXPECT_EQ(scheduler.advance(32ms, 10ms, 5ms).size, 0u);
    const auto batch = scheduler.advance(46ms, 10ms);
    ASSERT_EQ(batch.size, 2u);
    EXPECT_EQ(batch.deadlines[0], 35ms);
    EXPECT_EQ(batch.deadlines[1], 45ms);
    EXPECT_EQ(scheduler.advance(46ms, 10ms).size, 0u);

    scheduler.reset();
    const auto limit = std::chrono::nanoseconds::max();
    EXPECT_EQ(scheduler.advance(limit - 5ns, 10ns, limit - 10ns).size, 0u);
    const auto final = scheduler.advance(limit, 10ns);
    ASSERT_EQ(final.size, 1u);
    EXPECT_EQ(final.deadlines[0], limit);
    EXPECT_EQ(scheduler.advance(limit, 10ns).size, 0u);
}

TEST(SimTimeScheduler, LidarGateExposesTheFrameBeingSwept)
{
    SimTimeGate gate;
    EXPECT_FALSE(gate.initialized());
    EXPECT_FALSE(gate.advance(1000ms, 100ms).due);
    EXPECT_TRUE(gate.initialized());
    EXPECT_EQ(gate.nextDeadline(), 1100ms);
    EXPECT_FALSE(gate.advance(1050ms, 100ms).due);
    EXPECT_EQ(gate.nextDeadline(), 1100ms);
    EXPECT_TRUE(gate.advance(1100ms, 100ms).due);
    EXPECT_EQ(gate.nextDeadline(), 1200ms);
    gate.reset();
    EXPECT_FALSE(gate.initialized());
}

TEST(SimTimeScheduler, SweepIdentityUsesDeadlinesAcrossJitterJumpsAndRewinds)
{
    SimTimeGate gate;
    const auto start = gate.advance(3ms, 100ms);
    EXPECT_TRUE(start.reset);
    EXPECT_FALSE(start.due);
    EXPECT_EQ(start.deadline, 103ms);
    const auto first = gate.advance(105ms, 100ms);
    ASSERT_TRUE(first.due);
    EXPECT_EQ(first.deadline, 103ms);
    EXPECT_EQ(first.revolution, 0u);
    EXPECT_FALSE(gate.advance(105ms, 100ms).due);
    const auto next = gate.advance(204ms, 100ms);
    EXPECT_EQ(next.deadline, 203ms);
    EXPECT_EQ(next.revolution, 1u);
    const auto jump = gate.advance(557ms, 100ms);
    EXPECT_EQ(jump.deadline, 503ms);
    EXPECT_EQ(jump.skipped, 2u);
    EXPECT_EQ(jump.revolution, 4u);
    EXPECT_EQ(gate.nextDeadline(), 603ms);
    EXPECT_TRUE(gate.advance(4ms, 100ms).reset);
    const auto reset = gate.advance(105ms, 100ms);
    ASSERT_TRUE(reset.due);
    EXPECT_EQ(reset.deadline, 104ms);
    EXPECT_EQ(reset.revolution, 0u);
}

}  // namespace gz_gpu_ouster_lidar
