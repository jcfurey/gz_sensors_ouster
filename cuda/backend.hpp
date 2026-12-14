// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0
//
// Internal backend interface for RayProcessor. Each vendor path (CUDA
// for NVIDIA, HIP for AMD, SYCL for Intel) implements this, plus an
// always-available CPU backend used as a fallback when no GPU is present.
//
// Runtime preference order is decided by the dispatcher in
// ray_processor_dispatch.cpp: CUDA → HIP → SYCL → CPU, each factory
// returning nullptr if the backend is not compiled in or no usable device
// is detected.
//
// This header is NOT part of the public API — it lives in cuda/ rather
// than include/.

#pragma once

#include "gz_gpu_ouster_lidar/ray_processor.hpp"
#include "raycast_scene.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>
#include <unistd.h>  // getpid

namespace gz_gpu_ouster_lidar {

class Backend {
public:
    virtual ~Backend() = default;

    virtual void processRaw(
        const float * raw_host,
        const float * beam_alt_host,
        const float * beam_az_host,
        const ResampleParams & rp,
        uint32_t *    range_out,
        uint16_t *    signal_out,
        uint8_t *     reflectivity_out,
        uint16_t *    nearir_out,
        const RayProcessParams & pp) = 0;

    /// Noise/channel stage only, for callers that already hold exact
    /// per-beam ranges (the full-raycast mode): depth_host is H×W metres
    /// (+inf miss), retro_host is an optional H×W laser_retro array
    /// (nullptr → base_reflectivity / unit intensity).
    virtual void processDepth(
        const float * depth_host,
        const float * retro_host,
        uint32_t *    range_out,
        uint16_t *    signal_out,
        uint8_t *     reflectivity_out,
        uint16_t *    nearir_out,
        const RayProcessParams & pp,
        const float * nir_host) = 0;

    /// Full per-beam raycast: cast every Ouster beam exactly against the
    /// flat scene (shared rcCastOneRay — identical math on every backend).
    /// `scene_version` is the caller's monotonically increasing scene id:
    /// GPU backends cache the uploaded geometry arrays and re-upload only
    /// when it changes; per-scan transforms upload every call.
    ///
    /// range_out[H×W]: reported Ouster range in metres (+inf miss; negated
    /// for a return from a participating medium, rpmath::isMediumRange);
    /// retro_out[H×W]: laser_retro of the nearest hit (0 on miss/unset).
    virtual void castScan(
        const rc::SceneView & scene,
        uint64_t scene_version,
        const rc::InstanceXform * xforms,
        const float * beam_alt_deg,
        const float * beam_az_deg,
        const float sensor_r[9],
        const float sensor_t[3],
        const rc::ScanParams & sp,
        float * range_out,
        float * retro_out,
        const float * col_r,
        const float * col_t,
        float * nir_out) = 0;

    /// Fused entry. The default is the exact two-stage host path, so every
    /// backend remains correct; discrete GPU backends override this to keep
    /// intermediate float planes resident on-device.
    virtual void castScanProcessed(
        const rc::SceneView & scene,
        uint64_t scene_version,
        const rc::InstanceXform * xforms,
        const float * beam_alt_deg,
        const float * beam_az_deg,
        const float sensor_r[9],
        const float sensor_t[3],
        const rc::ScanParams & sp,
        uint32_t * range_out,
        uint16_t * signal_out,
        uint8_t * reflectivity_out,
        uint16_t * nearir_out,
        const RayProcessParams & pp,
        float * depth_scratch,
        float * retro_scratch,
        float * nir_scratch,
        const float * col_r,
        const float * col_t)
    {
        castScan(scene, scene_version, xforms,
                 beam_alt_deg, beam_az_deg, sensor_r, sensor_t, sp,
                 depth_scratch, retro_scratch, col_r, col_t, nir_scratch);
        processDepth(depth_scratch, retro_scratch,
                     range_out, signal_out, reflectivity_out, nearir_out,
                     pp, nir_scratch);
    }

    /// castScanProcessed with `xform_sets` consecutive transform sets of
    /// scene.n_instances each, captured as the sensor swept successive
    /// column groups; column m uses set rc::columnSet(m, W, xform_sets).
    /// Backends without grouped kernels use a host reference cast.
    virtual void castScanProcessedGrouped(
        const rc::SceneView & scene,
        uint64_t scene_version,
        const rc::InstanceXform * xforms,
        int xform_sets,
        const float * beam_alt_deg,
        const float * beam_az_deg,
        const float sensor_r[9],
        const float sensor_t[3],
        const rc::ScanParams & sp,
        uint32_t * range_out,
        uint16_t * signal_out,
        uint8_t * reflectivity_out,
        uint16_t * nearir_out,
        const RayProcessParams & pp,
        float * depth_scratch,
        float * retro_scratch,
        float * nir_scratch,
        const float * col_r,
        const float * col_t);

    virtual void castOpaquePairProcessed(
        Backend & other,
        const rc::ScanLayer & first, const rc::ScanLayer & second,
        const float * beam_alt_deg, const float * beam_az_deg,
        const rc::ScanParams & sp,
        uint32_t * range_out, uint16_t * signal_out,
        uint8_t * reflectivity_out, uint16_t * nearir_out,
        const RayProcessParams & pp);

    virtual const char * name() const = 0;

private:
    void castLayerOnHost(const rc::ScanLayer & layer,
                         const float * alt, const float * az,
                         const rc::ScanParams & sp,
                         float * depth, float * retro, float * nir);
    std::vector<rc::Tlas> tlas_sets_;
    std::vector<float> pair_scratch_;
};

// Factories. Return nullptr if the backend is not compiled in OR if it is
// compiled in but no usable device is detected at runtime. Implementations
// of the non-compiled-in backends live in backend_stubs.cpp.
[[nodiscard]] std::unique_ptr<Backend> makeCudaBackend(uint64_t seed);
[[nodiscard]] std::unique_ptr<Backend> makeHipBackend(uint64_t seed);
[[nodiscard]] std::unique_ptr<Backend> makeSyclBackend(uint64_t seed);
[[nodiscard]] std::unique_ptr<Backend> makeCpuBackend(uint64_t seed);

/// True if any noise/dropout/edge-suppression term is non-zero. Backends
/// use this to skip RNG state allocation and the curand/hiprand init
/// kernel when the user has fully disabled noise.
inline bool noiseEnabled(const RayProcessParams & p)
{
    return p.range_noise_min_std > 0.f || p.range_noise_max_std > 0.f ||
           p.signal_noise_scale > 0.f || p.nearir_noise_scale > 0.f ||
           p.dropout_rate_close > 0.f || p.dropout_rate_far > 0.f ||
           (p.detection_range_10 > 0.f && p.detection_range_80 > 0.f) ||
           p.false_alarm_rate > 0.f || p.edge_discon_threshold > 0.f;
}

/// Mix steady_clock + pid + this-pointer into a 64-bit non-deterministic
/// seed. Replaces clock() / time(nullptr) which both have low resolution
/// (10 ms / 1 s respectively) and produce identical seeds across multiple
/// sensors constructed in the same tick — leading to perfectly correlated
/// noise across LiDARs in multi-sensor configurations.
///
/// Tests that need reproducible output should pass a non-zero seed
/// directly to RayProcessor; this is only used when seed=0.
inline uint64_t deriveNonDeterministicSeed(const void * salt)
{
    const uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t p = static_cast<uint64_t>(::getpid());
    const uint64_t a = reinterpret_cast<uintptr_t>(salt);
    // SplitMix64 finaliser, three independent inputs xored in.
    uint64_t x = t ^ (p * 0xBF58476D1CE4E5B9ULL) ^ (a * 0x94D049BB133111EBULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

}  // namespace gz_gpu_ouster_lidar
