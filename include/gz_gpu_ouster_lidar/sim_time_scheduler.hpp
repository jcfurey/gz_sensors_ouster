// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0
//
// Allocation-free sim-time cadence helpers. The simulation thread schedules
// complete sweeps and IMU samples on the same timeline, independent of
// physics tick jitter, rendering latency and dropped worker jobs.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace gz_gpu_ouster_lidar {

inline std::chrono::nanoseconds periodFromHz(double hz)
{
    if (!std::isfinite(hz) || hz <= 0.0) {
        return std::chrono::nanoseconds::zero();
    }
    const long double ns = 1.0e9L / static_cast<long double>(hz);
    if (ns >= static_cast<long double>(
            std::chrono::nanoseconds::max().count())) {
        return std::chrono::nanoseconds::max();
    }
    const auto rounded = static_cast<int64_t>(std::llround(ns));
    return std::chrono::nanoseconds(std::max<int64_t>(1, rounded));
}

struct FrameMetadata {
    int64_t scan_end_ns = 0;
    uint64_t epoch = 0;
    uint64_t revolution = 0;
};

class SimTimeGate {
public:
    struct Result {
        bool due = false;
        bool reset = false;
        uint64_t skipped = 0;
        // End of the sweep to capture this tick, or the one in progress.
        std::chrono::nanoseconds deadline{0};
        uint64_t revolution = 0;

        FrameMetadata metadata(uint64_t epoch) const
        {
            return {deadline.count(), epoch, revolution};
        }
    };

    Result advance(std::chrono::nanoseconds now,
                   std::chrono::nanoseconds period)
    {
        Result out;
        if (period <= std::chrono::nanoseconds::zero()) return out;

        if (!initialized_ || now < last_observed_) {
            initialized_ = true;
            // Start with a complete revolution. A partial startup frame
            // would consume the ID of the first full IMU sample group.
            origin_ = now;
            completed_ = 0;
            out.reset = true;
        }
        last_observed_ = now;
        const auto elapsed = now - origin_;
        const auto complete = static_cast<uint64_t>(elapsed / period);
        const auto end = now - elapsed % period;
        const auto maximum = std::chrono::nanoseconds::max();
        next_deadline_ = end > maximum - period ? maximum : end + period;
        out.due = complete > completed_;
        out.skipped = out.due ? complete - completed_ - 1 : 0;
        out.deadline = out.due ? end : next_deadline_;
        out.revolution = out.due ? complete - 1 : complete;
        completed_ = complete;
        return out;
    }

    void reset() { initialized_ = false; }

    /// Whether advance() has set a deadline yet (and none was reset since).
    bool initialized() const { return initialized_; }

    /// The deadline the next due tick will meet, once initialized(): the end
    /// of the frame now being swept.
    std::chrono::nanoseconds nextDeadline() const { return next_deadline_; }

private:
    bool initialized_ = false;
    std::chrono::nanoseconds origin_{0};
    uint64_t completed_ = 0;
    std::chrono::nanoseconds last_observed_{0};
    std::chrono::nanoseconds next_deadline_{0};
};

class PeriodicDeadlineScheduler {
public:
    static constexpr size_t kMaxDeadlines = 32;

    struct Batch {
        std::array<std::chrono::nanoseconds, kMaxDeadlines> deadlines{};
        size_t size = 0;
        uint64_t skipped = 0;
        bool reset = false;
    };

    Batch advance(std::chrono::nanoseconds now,
                  std::chrono::nanoseconds period,
                  std::optional<std::chrono::nanoseconds> first = std::nullopt)
    {
        Batch out;
        if (period <= std::chrono::nanoseconds::zero()) return out;

        if (initialized_ && now == last_observed_) return out;
        if (!initialized_ || now < last_observed_) {
            initialized_ = true;
            first_deadline_ = first.value_or(now);
            out.reset = true;
        }
        // A late sensor can only sample at or after its first state. On
        // subsequent ticks the eligible interval is (last_observed_, now].
        const auto earliest = out.reset ? now : std::max(
            first_deadline_, last_observed_ + std::chrono::nanoseconds(1));
        last_observed_ = now;
        if (now < first_deadline_) return out;
        // Work backwards from the newest deadline to avoid forming a
        // future timestamp beyond the representable simulation clock.
        const auto latest = now - (now - first_deadline_) % period;
        if (latest < earliest) return out;
        const auto total_due = static_cast<uint64_t>((latest - earliest) / period) + 1;
        out.size = static_cast<size_t>(
            std::min<uint64_t>(total_due, kMaxDeadlines));
        out.skipped = total_due - out.size;
        for (size_t i = 0; i < out.size; ++i) {
            out.deadlines[i] = latest - period * static_cast<int64_t>(out.size - 1 - i);
        }
        return out;
    }

    void reset() { initialized_ = false; }

private:
    bool initialized_ = false;
    std::chrono::nanoseconds last_observed_{0};
    std::chrono::nanoseconds first_deadline_{0};
};

}  // namespace gz_gpu_ouster_lidar
