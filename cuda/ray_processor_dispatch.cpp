// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0
//
// Runtime dispatcher for RayProcessor. Owns a Backend chosen at
// construction time by probing each vendor path in order.
//
// Preference order:
//   1. CUDA  (NVIDIA, via ray_processor_cuda.cu)
//   2. HIP   (AMD discrete + APUs, via ray_processor_hip.cpp)
//   3. SYCL  (Intel iGPU/Arc, via ray_processor_sycl.cpp)
//   4. CPU   (always present, OpenMP-parallelised)
//
// The env var GZ_OUSTER_BACKEND (one of cuda|hip|sycl|cpu) can force a
// specific backend for testing; if the requested backend is unavailable
// the dispatcher falls through to the default order with a warning.
//
// The class is `RayProcessor`. A `using CudaRayProcessor = RayProcessor`
// alias lives in cuda_ray_processor.hpp for source-compat with pre-rename
// callers; new code should include ray_processor.hpp directly.

#include "gz_gpu_ouster_lidar/ray_processor.hpp"
#include "backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace gz_gpu_ouster_lidar {

namespace {

enum class Pref { kAuto, kCuda, kHip, kSycl, kCpu };

Pref readPrefEnv()
{
    const char * env = std::getenv("GZ_OUSTER_BACKEND");
    if (!env || !*env) return Pref::kAuto;
    if (std::strcmp(env, "cuda") == 0) return Pref::kCuda;
    if (std::strcmp(env, "hip")  == 0) return Pref::kHip;
    if (std::strcmp(env, "sycl") == 0) return Pref::kSycl;
    if (std::strcmp(env, "cpu")  == 0) return Pref::kCpu;
    std::fprintf(stderr,
        "[gz_gpu_ouster_lidar] Unknown GZ_OUSTER_BACKEND='%s'; using auto.\n",
        env);
    return Pref::kAuto;
}

std::unique_ptr<Backend> tryBackend(Pref p, uint64_t seed)
{
    switch (p) {
        case Pref::kCuda: return makeCudaBackend(seed);
        case Pref::kHip:  return makeHipBackend(seed);
        case Pref::kSycl: return makeSyclBackend(seed);
        case Pref::kCpu:  return makeCpuBackend(seed);
        default:          return nullptr;
    }
}

std::unique_ptr<Backend> pickBackend(uint64_t seed)
{
    const Pref pref = readPrefEnv();

    // If the caller forced a specific backend via env var, try it first.
    if (pref != Pref::kAuto) {
        auto forced = tryBackend(pref, seed);
        if (forced) return forced;
        std::fprintf(stderr,
            "[gz_gpu_ouster_lidar] GZ_OUSTER_BACKEND requested backend is "
            "unavailable on this system; falling back to auto selection.\n");
    }

    // Default preference order.
    for (Pref p : {Pref::kCuda, Pref::kHip, Pref::kSycl, Pref::kCpu}) {
        auto b = tryBackend(p, seed);
        if (b) return b;
    }

    // Should never happen — CPU backend is always available.
    throw std::runtime_error(
        "gz_gpu_ouster_lidar: no backend available (CPU backend missing?)");
}

}  // namespace

// ── RayProcessor ────────────────────────────────────────────────────────────

RayProcessor::RayProcessor(uint64_t seed)
    : seed_(seed), backend_(pickBackend(seed))
{
    std::fprintf(stderr,
        "[gz_gpu_ouster_lidar] Using %s backend.\n",
        backend_ ? backend_->name() : "none");
}

RayProcessor::~RayProcessor() = default;

void RayProcessor::processRaw(
    const float * raw_host,
    const float * beam_alt_host,
    const float * beam_az_host,
    const ResampleParams & rp,
    uint32_t *    range_out,
    uint16_t *    signal_out,
    uint8_t *     reflectivity_out,
    uint16_t *    nearir_out,
    const RayProcessParams & pp)
{
    backend_->processRaw(raw_host, beam_alt_host, beam_az_host, rp,
                         range_out, signal_out, reflectivity_out, nearir_out,
                         pp);
}

void RayProcessor::processDepth(
    const float * depth_host,
    const float * retro_host,
    uint32_t *    range_out,
    uint16_t *    signal_out,
    uint8_t *     reflectivity_out,
    uint16_t *    nearir_out,
    const RayProcessParams & pp,
    const float * nir_host)
{
    backend_->processDepth(depth_host, retro_host,
                           range_out, signal_out, reflectivity_out,
                           nearir_out, pp, nir_host);
}

void RayProcessor::castScan(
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
    float * nir_out)
{
    backend_->castScan(scene, scene_version, xforms,
                       beam_alt_deg, beam_az_deg, sensor_r, sensor_t,
                       sp, range_out, retro_out, col_r, col_t, nir_out);
}

void RayProcessor::castScanProcessed(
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
    const float * col_t,
    int xform_sets)
{
    if (xform_sets > 1) {
        backend_->castScanProcessedGrouped(
            scene, scene_version, xforms, xform_sets,
            beam_alt_deg, beam_az_deg, sensor_r, sensor_t, sp,
            range_out, signal_out, reflectivity_out, nearir_out, pp,
            depth_scratch, retro_scratch, nir_scratch, col_r, col_t);
        return;
    }
    backend_->castScanProcessed(
        scene, scene_version, xforms,
        beam_alt_deg, beam_az_deg, sensor_r, sensor_t, sp,
        range_out, signal_out, reflectivity_out, nearir_out, pp,
        depth_scratch, retro_scratch, nir_scratch, col_r, col_t);
}

void RayProcessor::castOpaquePairProcessed(
    RayProcessor & other,
    const rc::ScanLayer & first, const rc::ScanLayer & second,
    const float * beam_alt_deg, const float * beam_az_deg,
    const rc::ScanParams & sp,
    uint32_t * range_out, uint16_t * signal_out,
    uint8_t * reflectivity_out, uint16_t * nearir_out,
    const RayProcessParams & pp)
{
    if (&other == this || sp.n_obscurants != 0 || sp.H <= 0 || sp.W <= 0 ||
        pp.H != sp.H || pp.W != sp.W)
        throw std::invalid_argument("Opaque casts require two processors, matching dimensions and no volumes");
    for (const auto * layer : {&first, &second}) {
        if (layer->sets <= 0 || layer->sets > sp.W ||
            !layer->sensor_r || !layer->sensor_t ||
            ((layer->col_r == nullptr) != (layer->col_t == nullptr)) ||
            (layer->scene.n_instances && !layer->xforms))
            throw std::invalid_argument("Invalid opaque layer transforms");
        for (int i = 0; i < layer->scene.n_instances; ++i) {
            const auto & inst = layer->scene.instances[i];
            if (inst.transmit > 0 || inst.response_offset >= 0)
                throw std::invalid_argument("Opaque casts require non-transmissive scalar materials");
            if (inst.spec >= rc::kRcMirrorMin)
                throw std::invalid_argument("Mirrors require a single scene for reflected rays");
        }
    }
    backend_->castOpaquePairProcessed(*other.backend_, first, second,
        beam_alt_deg, beam_az_deg, sp, range_out, signal_out,
        reflectivity_out, nearir_out, pp);
}

bool RayProcessor::usesCpuFallback() const
{
    return backend_ && std::strcmp(backend_->name(), "cpu") == 0;
}

const char * RayProcessor::backendName() const
{
    return backend_ ? backend_->name() : "none";
}

}  // namespace gz_gpu_ouster_lidar
