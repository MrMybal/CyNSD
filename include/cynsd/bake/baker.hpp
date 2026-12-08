// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Offline baker: ground-truth posed meshes -> .cynsd asset.
//
//   1. rest-space deltas      dp = T_i^-1 p_gt - p_rest, dn (restSpaceDeltas, LBS or DQS)
//   2. sparse mask (optional) vertices whose largest training delta is below a threshold get no slot
//   3. Mode 1: randomized-SVD PCA of the position deltas (K modes), least-squares normal basis on
//              the PCA scores, MLP pose features -> scores / sigma (CyNNL, CPU or GPU training)
//      Mode 2: per-vertex MLP (rest position, pose features) -> (dp, dn) / scale
//   4. FP16 quantisation of the basis (per-row scales), network serialised as .cynnl
//   5. validation on poses never seen in training: plain skinning vs CyNSD vs ground truth (mm)
//
// The ground truth may come from any source (offline simulation, scans, the built-in reference
// arm of arm_rig.hpp). Training runs on CyNNL's CPU reference or on its Vulkan path (cynsd::vk).

#pragma once

#include "cynsd/core/arm_rig.hpp"
#include "cynsd/core/asset.hpp"
#include "cynsd/core/pca.hpp"
#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/types.hpp"

#include "cynnl/core/config.hpp"

#include <functional>
#include <string>
#include <vector>

namespace cynsd::bake {

enum class BakeBackend : uint32_t { Auto = 0, Cpu = 1, Gpu = 2 };
enum class BakePreset : uint32_t { Tiny = 0, Balanced = 1 };

[[nodiscard]] const char* backendName(BakeBackend b) noexcept;
[[nodiscard]] const char* presetName(BakePreset p) noexcept;

// Ground truth of a set of poses: posed positions and normals, pose-major (P x V each).
struct GroundTruthSet {
    std::vector<Pose> poses;
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;

    [[nodiscard]] uint32_t poseCount() const noexcept { return static_cast<uint32_t>(poses.size()); }
};

struct BakeInput {
    const RestMesh* mesh = nullptr;
    const Skeleton* skeleton = nullptr;
    std::vector<uint32_t> activeBones;
    float metersPerUnit = 0.01f;
    const GroundTruthSet* train = nullptr;
    const GroundTruthSet* validation = nullptr; // optional (metrics stay 0 without it)
};

// Optional Vulkan device for GPU training (cynsd::vk). Opaque here to keep cynsd::bake's headers
// free of Vulkan; see cynsd/vk/vk_trainer.hpp (GpuTrainerContext).
struct GpuTrainerHandle {
    const void* context = nullptr;
};

struct BakeSettings {
    DeformerMode mode = DeformerMode::NeuralPca;
    SkinningMethod skinning = SkinningMethod::Linear;
    BakeBackend backend = BakeBackend::Auto;
    BakePreset preset = BakePreset::Tiny;
    uint32_t pcaModes = 32;
    PcaSettings pca{};             // modes is taken from pcaModes
    bool normalBasis = true;
    bool sparse = false;
    float sparseThresholdMm = 0.05f; // vertices moving less than this in every training pose get no slot

    // Training (0 = preset default)
    uint32_t trainSteps = 0;
    uint32_t batchSize = 0;
    float learningRate = 0.0f;
    uint64_t seed = 7;

    GpuTrainerHandle gpu{};        // GPU device (Gpu / Auto); Auto falls back to the CPU without one
    std::function<void(const std::string&)> log;
};

struct BakeReport {
    BakeBackend backendUsed = BakeBackend::Cpu;
    double datasetSeconds = 0.0;
    double pcaSeconds = 0.0;
    double trainSeconds = 0.0;
    double validationSeconds = 0.0;
    float finalLoss = 0.0f;
    double explainedVariance = 0.0;
    uint32_t activeVertices = 0;
    uint32_t networkParams = 0;
    std::string networkBackend; // "cpu-ref", "fp16", "coopmat", ...
};

struct BakeResult {
    NsdAsset asset;
    BakeReport report;
};

[[nodiscard]] Result<BakeResult> bakeDeformer(const BakeInput& input, const BakeSettings& settings);

// Ground truth of the built-in arm rig for a list of poses (reference deformer).
[[nodiscard]] Result<GroundTruthSet> makeArmGroundTruth(const ArmRig& rig, std::vector<Pose> poses);

// Validation of an asset against ground truth: plain skinning and CyNSD errors in millimetres.
struct ValidationMetrics {
    double lbsMeanMm = 0.0;
    double lbsMaxMm = 0.0;
    double nsdMeanMm = 0.0;
    double nsdMaxMm = 0.0;
};
[[nodiscard]] Result<ValidationMetrics> validateAsset(const NsdAsset& asset, const RestMesh& mesh,
                                                      const GroundTruthSet& truth);

// Network configuration of a preset (exposed for tests and the GPU trainer).
[[nodiscard]] cynnl::NetworkConfig networkConfigFor(DeformerMode mode, BakePreset preset, uint32_t inputDim,
                                                    uint32_t outputDim, float learningRate, uint64_t seed);

} // namespace cynsd::bake
