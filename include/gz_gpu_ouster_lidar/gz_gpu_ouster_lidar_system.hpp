// Copyright 2026 John C. Furey
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gz_gpu_ouster_lidar/sim_time_scheduler.hpp"

#include <gz/sim/System.hh>
#include <gz/common/Event.hh>
#include <gz/math/Pose3.hh>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace gz_gpu_ouster_lidar {

// Plugin-internal components (src/*.hpp, not installed). The plugin holds
// them through unique_ptr + the out-of-line destructor, so this public
// header needs only forward declarations.
class FrameExchange;
class ProcessedFrameExchange;
struct ImuSample;
struct ImuStepResult;
struct ObscurantConfig;
class OusterImuSampler;
class OusterMetadata;
class PacketEncoder;
class PanelRig;
class RayProcessor;
struct RayProcessParams;
class RaycastMirror;
class RosInterface;

/// Gazebo Harmonic system plugin that models the Ouster beam geometry
/// directly — a rig of perspective depth panels (cylindrical sectors for
/// OS0/1/2, plus a zenith cap for OSDome), or exact per-beam raycasting
/// against an ECM scene mirror — and encodes the scan into Ouster
/// PacketMsg on the active compute backend (CUDA/HIP/SYCL/CPU).
///
/// This class is a thin orchestrator: SDF parsing/validation, the gz-sim
/// callbacks, entity tracking and teardown ordering. The work lives in
/// focused components (src/):
///   OusterMetadata — metadata loading + validation (beams, ranges, scan rate)
///   OusterImuSampler — IMU deadlines, noise model, native IMU packets
///   PanelRig       — panel layout + depth cameras + frame assembly
///   RaycastMirror  — ECM scene mirror + cast worker thread
///   PacketEncoder  — packet building + paced drain thread
///   RosInterface   — node/publishers/parameters + noise-param store
///   FrameExchange  — producer/consumer scan-frame triple buffer
class GzGpuOusterLidarSystem
        : public ::gz::sim::System,
            public ::gz::sim::ISystemConfigure,
            public ::gz::sim::ISystemReset,
            public ::gz::sim::ISystemPostUpdate
{
public:
    GzGpuOusterLidarSystem();
    ~GzGpuOusterLidarSystem() override;

    // ISystemConfigure — called once when the plugin is loaded
    void Configure(
        const ::gz::sim::Entity & entity,
        const std::shared_ptr<const sdf::Element> & sdf,
        ::gz::sim::EntityComponentManager & ecm,
        ::gz::sim::EventManager & event_mgr) override;

    // Keep the render-thread resources alive across a world reset.
    void Reset(const ::gz::sim::UpdateInfo & info,
               ::gz::sim::EntityComponentManager & ecm) override;

    // ISystemPostUpdate — called every sim step (read-only, parallel-safe)
    void PostUpdate(
        const ::gz::sim::UpdateInfo & info,
        const ::gz::sim::EntityComponentManager & ecm) override;

private:
    // ── SDF configuration ────────────────────────────────────────────────────
    std::string metadata_path_;
    std::string sensor_name_;
    std::string world_name_;
    // Resolved in Configure: an explicit SDF value, else the metadata's
    // frame rate (data_format.fps / lidar_mode), else 10 Hz.
    double lidar_hz_ = 10.0;
    std::optional<double> lidar_hz_sdf_;
    uint32_t visibility_mask_ = 0xFFFFFFFFu;
    std::string ray_mode_ = "raycast";        // "raycast" | "panels"
    // Rolling-shutter motion distortion (raycast mode only): cast each
    // column from the sensor pose at its acquisition time.
    bool motion_distortion_ = false;
    // Captures of moving objects per scan (raycast mode only), one per
    // column group at its acquisition time.
    int object_motion_samples_ = 16;
    double panel_oversample_ = 2.0;          // clamped 1..4
    std::string panel_sampling_ = "bilinear";  // "bilinear" | "nearest"
    std::string image_qos_ = "reliable";
    std::string imu_qos_ = "sensor_data";
    bool publish_native_images_ = false;     // os_image is the sim image source
    std::string hardware_revision_ = "auto"; // auto | gen1 | revC...rev08
    double max_range_ = 120.0;               // metres, default OS1
    bool max_range_explicit_ = false;        // set via SDF (don't auto-derive)
    double min_range_ = 0.3;
    bool min_range_explicit_ = false;
    double detection_range_10_d90_ = 0.0;
    double detection_range_80_d90_ = 0.0;
    double detection_range_10_d50_ = 0.0;
    double detection_range_80_d50_ = 0.0;
    double detection_rolloff_ = 0.15;
    double range_resolution_ = 0.001;
    double range_noise_reference_range_ = 120.0;
    double mode_range_scale_ = 1.0;
    double mode_precision_scale_ = 1.0;
    // Smoke / dust / fog obscuration (raycast mode only): mirrored gz
    // <particle_emitter>s plus any authored <obscurant> volumes. Held by
    // pointer like the other src/-private types so this header stays free of
    // the uninstalled definition; outlives the mirror that borrows it.
    std::unique_ptr<ObscurantConfig> obscurants_;

    // Noise model SDF defaults (live store sits in RosInterface; these hold
    // the parsed + clamped initial values handed over at init).
    double range_noise_min_std_ = 0.003;
    double range_noise_max_std_ = 0.015;
    bool range_noise_min_std_explicit_ = false;
    bool range_noise_max_std_explicit_ = false;
    double signal_noise_scale_ = 1.0;
    double nearir_noise_scale_ = 1.0;
    double dropout_rate_close_ = 0.0005;
    double dropout_rate_far_ = 0.03;
    double false_alarm_rate_ = 0.0;
    double edge_discon_threshold_ = 0.15;
    double base_signal_ = 800.0;
    double base_reflectivity_ = 50.0;
    // SIGNAL model: "auto" uses the product's measured response when its
    // profile has one, "measured" asks for it (warning when there is none)
    // and "inverse_square" keeps base_signal·ρ/r². Resolved in Configure.
    std::string signal_model_ = "auto";
    bool measured_signal_ = false;

    // ── IMU configuration (SDF-optional) ─────────────────────────────────────
    std::string imu_name_;
    // Effective IMU sample rate. With IMU packets enabled it is fixed by the
    // metadata's IMU packet profile (LEGACY: 100 Hz; ACCEL32_GYRO32_NMEA:
    // fps x measurements per frame); an SDF <imu_hz> only applies when the
    // profile has no packet layout.
    double imu_hz_ = 100.0;
    bool imu_hz_explicit_ = false;
    bool imu_enabled_ = false;
    bool publish_imu_msg_ = true;
    double gyro_noise_std_ = 1.75e-4;   // rad/s/√Hz
    double accel_noise_std_ = 2.3e-3;   // m/s²/√Hz
    double gyro_bias_walk_ = 1.0e-6;    // rad/s²/√Hz
    double accel_bias_walk_ = 1.0e-5;   // m/s³/√Hz

    // IMU sampling, noise/bias state and native packet encoding (sim thread
    // only), plus its reusable per-step output.
    std::unique_ptr<OusterImuSampler> imu_sampler_;
    std::unique_ptr<ImuStepResult> imu_step_;
    // World gravity vector (world frame), read once in Configure from the
    // world's Gravity component. Used to turn kinematic acceleration into the
    // proper acceleration a real accelerometer reports. Defaults to standard
    // gravity as a fallback if the component is absent.
    ::gz::math::Vector3d world_gravity_{0.0, 0.0, -9.80665};

    // ── Components ───────────────────────────────────────────────────────────
    std::unique_ptr<OusterMetadata> meta_;
    std::unique_ptr<RosInterface> ros_;
    std::unique_ptr<PanelRig> rig_;
    std::unique_ptr<RaycastMirror> mirror_;
    std::unique_ptr<PacketEncoder> encoder_;
    std::unique_ptr<FrameExchange> exchange_;
    std::unique_ptr<ProcessedFrameExchange> processed_exchange_;

    // ── Ray processor (vendor-neutral; CUDA/HIP/SYCL/CPU at runtime) ────────
    std::unique_ptr<RayProcessor> ray_processor_;

    // ── Channel buffers (filled by the backend, consumed by the encoder) ────
    std::vector<uint32_t> range_buf_;
    std::vector<uint16_t> signal_buf_;
    std::vector<uint8_t> reflectivity_buf_;
    std::vector<uint16_t> nearir_buf_;
    std::vector<float> process_buf_;   // sim-thread scratch from exchange_
    bool memory_logged_ = false;       // true after first GPU-buffer report

    // ── Entity tracking ──────────────────────────────────────────────────────
    ::gz::sim::Entity sensor_entity_{::gz::sim::kNullEntity};
    std::string lidar_frame_name_;
    ::gz::sim::Entity lidar_frame_entity_{::gz::sim::kNullEntity};
    bool lidar_frame_found_ = false;
    std::mutex pose_mtx_;
    ::gz::math::Pose3d cached_pose_;
    std::optional<FrameMetadata> pending_panel_scan_;
    ::gz::sim::Entity imu_entity_{::gz::sim::kNullEntity};
    bool imu_entity_found_ = false;
    std::string image_frame_id_;
    std::string imu_frame_id_;

    // ── Rendering-thread event ───────────────────────────────────────────────
    // Non-owning. The EventManager is owned by the gz-sim server and outlives
    // this plugin; we only borrow it (in Configure) to register the render
    // callback. Do not delete.
    ::gz::sim::EventManager * event_mgr_{nullptr};
    gz::common::ConnectionPtr render_conn_;
    // events::RenderTeardown fires on the render thread when gz-sim tears the
    // render engine down (server shutdown / world reload). We destroy the
    // panel rig's OGRE2 depth cameras there so their GL resources are freed on
    // the thread that owns the GL context — never from the dtor on the server
    // thread (thread-affine GL teardown → corruption/segfault otherwise).
    gz::common::ConnectionPtr render_teardown_conn_;
    // Guards the rig teardown against running twice (RenderTeardown vs the
    // dtor fallback). Written on the render thread (OnRenderTeardown) and the
    // main thread (dtor), both under render_busy_mtx_.
    bool rig_destroyed_ = false;
    // Both ray modes and the IMU use the simulation thread's sweep origin.
    SimTimeGate scan_gate_;
    // The simulation thread owns these. A reset or clock rewind starts a new
    // epoch; producer metadata prevents pre-reset work crossing that boundary.
    std::chrono::nanoseconds last_post_sim_time_{-1};
    uint64_t sim_epoch_ = 0;
    // Sim time of this plugin's first PostUpdate (or of the last reset): the
    // start of the wait before a sensor entity that is still missing is
    // reported. A model can be spawned long after sim time zero.
    std::chrono::nanoseconds entity_search_start_{-1};
    // Paused state published by PostUpdate for OnRender: scan renders are
    // skipped while paused (PostUpdate won't consume a frame until unpause,
    // and a mid-pause render could capture a half-edited GUI scene that then
    // publishes as the first post-resume cloud). Starts true so nothing
    // renders before the first unpaused sim tick.
    std::atomic<bool> paused_{true};
    std::atomic<bool> sensor_initialized_{false};
    // Counts OnRender() entries; stays 0 when the Sensors system never
    // starts rendering (no rendering sensor in the world); PostUpdate()
    // uses it to emit a one-shot diagnostic.
    std::atomic<uint64_t> onrender_entries_{0};
    bool no_render_warned_{false};

    std::atomic<bool> shutdown_{false};

    // ── Render-thread shutdown barrier ───────────────────────────────────────
    // gz::common::Connection::reset() does NOT wait for in-flight callbacks:
    // EventT::Disconnect() flips an atomic flag that prevents future Signal
    // dispatches but immediately destroys the held std::function while a
    // concurrent Signal call may still be inside the callback (UB by the
    // letter of the standard, racy in practice). Without an explicit
    // barrier, the dtor can race the render thread, freeing components out
    // from under an in-flight OnRender. OnRender locks this for the
    // duration of its work, and the dtor takes it once after disconnect()
    // to flush any in-flight callback before tearing down the rest.
    //
    // MUST be recursive: gz-rendering signals the NewDepthFrame event
    // synchronously from inside Ogre2DepthCamera::PostRender(), so the
    // rig's panel callbacks run nested on the SAME render thread, inside
    // OnRender() which already holds this lock. The dtor still takes the
    // lock from a different thread, so it blocks until the render thread
    // has fully unwound — the barrier guarantee is preserved.
    mutable std::recursive_mutex render_busy_mtx_;

    // ── Private methods ──────────────────────────────────────────────────────
    void OnRender();
    void OnRenderTeardown();
    void resetAcquisition();
    /// Parse the <obscurant> volumes and the particle-mirroring knobs into
    /// obscurants_. Called from Configure once the SDF is available.
    void parseObscurants(const std::shared_ptr<const sdf::Element> & sdf);
    void encodeAndPublish(const FrameMetadata & scan, const float * raw_data, int raw_n);
    RayProcessParams makeRayProcessParams() const;
    void publishChannels(const FrameMetadata & scan);
    void publishImu(const ::gz::sim::UpdateInfo & info,
                    const ::gz::sim::EntityComponentManager & ecm);
    void publishImuMsg(const ImuSample & sample);
};

}  // namespace gz_gpu_ouster_lidar
