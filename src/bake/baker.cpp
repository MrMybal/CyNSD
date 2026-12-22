// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/bake/baker.hpp"

#include "cynsd/core/cpu_session.hpp"
#include "cynsd/core/math.hpp"
#include "cynsd/core/mesh_utils.hpp"
#include "cynsd/core/skinning.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"
#include "cynnl/core/thread_pool.hpp"

#if CYNSD_HAS_VULKAN
#include "cynsd/vk/vk_trainer.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <new>

namespace cynsd::bake {

namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void logf(const BakeSettings& s, const char* fmt, ...) {
    if (!s.log) {
        return;
    }
    char buf[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    s.log(buf);
}

struct PresetDefaults {
    uint32_t steps;
    uint32_t batch;
    float lr;
};

PresetDefaults presetDefaults(DeformerMode mode, BakePreset preset) {
    if (mode == DeformerMode::NeuralPca) {
        return preset == BakePreset::Tiny ? PresetDefaults{4000u, 128u, 4e-3f} : PresetDefaults{8000u, 256u, 3e-3f};
    }
    return preset == BakePreset::Tiny ? PresetDefaults{6000u, 1024u, 3e-3f} : PresetDefaults{12000u, 2048u, 2e-3f};
}

float maxAbs(std::span<const float> v) {
    float m = 0.0f;
    for (float x : v) {
        m = std::max(m, std::fabs(x));
    }
    return m;
}

} // namespace

const char* backendName(BakeBackend b) noexcept {
    switch (b) {
    case BakeBackend::Auto: return "auto";
    case BakeBackend::Cpu: return "cpu";
    case BakeBackend::Gpu: return "gpu";
    }
    return "unknown";
}

const char* presetName(BakePreset p) noexcept {
    return p == BakePreset::Tiny ? "tiny" : "balanced";
}

cynnl::NetworkConfig networkConfigFor(DeformerMode mode, BakePreset preset, uint32_t inputDim, uint32_t outputDim,
                                      float learningRate, uint64_t seed) {
    cynnl::NetworkConfig cfg;
    if (mode == DeformerMode::NeuralPca) {
        cfg.encoding = cynnl::EncodingConfig::makeIdentity(inputDim);
        cfg.mlp.hiddenWidth = preset == BakePreset::Tiny ? 32u : 64u;
        cfg.mlp.hiddenLayers = preset == BakePreset::Tiny ? 2u : 3u;
    } else {
        // Rest position through a frequency encoding, pose features passed through.
        std::vector<cynnl::EncodingSlice> slices(2);
        slices[0].inputOffset = 0u;
        slices[0].config = cynnl::EncodingConfig::makeFrequency(3u, 4u, true);
        slices[1].inputOffset = 3u;
        slices[1].config = cynnl::EncodingConfig::makeIdentity(inputDim - 3u);
        cfg.encoding = cynnl::EncodingConfig::makeComposite(inputDim, std::move(slices), true);
        cfg.mlp.hiddenWidth = preset == BakePreset::Tiny ? 64u : 128u;
        cfg.mlp.hiddenLayers = preset == BakePreset::Tiny ? 3u : 4u;
    }
    cfg.mlp.outputDim = outputDim;
    cfg.mlp.hiddenActivation = cynnl::Activation::SiLU;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.loss = cynnl::LossType::L2;
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = learningRate;
    cfg.optimizer.encodingLearningRate = learningRate;
    cfg.optimizer.weightDecay = 0.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.995f;
    cfg.seed = seed;
    return cfg;
}

Result<GroundTruthSet> makeArmGroundTruth(const ArmRig& rig, std::vector<Pose> poses) try {
    GroundTruthSet gt;
    const uint32_t v = rig.mesh.vertexCount();
    gt.positions.resize(size_t(poses.size()) * v);
    gt.normals.resize(size_t(poses.size()) * v);
    for (size_t p = 0; p < poses.size(); ++p) {
        if (auto st = referenceDeform(rig, poses[p], std::span<Vec3>(gt.positions).subspan(p * v, v),
                                      std::span<Vec3>(gt.normals).subspan(p * v, v));
            !st.ok()) {
            return st;
        }
    }
    gt.poses = std::move(poses);
    return gt;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "makeArmGroundTruth: out of memory");
}

Result<ValidationMetrics> validateAsset(const NsdAsset& asset, const RestMesh& mesh, const GroundTruthSet& truth) try {
    const uint32_t v = mesh.vertexCount();
    if (asset.vertexCount != v || truth.positions.size() != size_t(truth.poseCount()) * v) {
        return Status::error(StatusCode::InvalidArgument, "validateAsset: size mismatch");
    }
    auto session = CpuNsdSession::create(asset);
    if (!session.ok()) {
        return session.status();
    }
    const double toMm = double(asset.metersPerUnit) * 1000.0;
    std::vector<Mat3x4> skin(asset.skeleton.boneCount());
    std::vector<Vec3> lbs(v);
    std::vector<Vec3> nsd(v);
    ErrorStats lbsErr;
    ErrorStats nsdErr;
    for (uint32_t p = 0; p < truth.poseCount(); ++p) {
        const Pose& pose = truth.poses[p];
        if (auto st = asset.skeleton.computeSkinningMatrices(pose, skin); !st.ok()) {
            return st;
        }
        if (auto st = skinMesh(asset.skinning, mesh.view(), {}, {}, skin, DeformOutput{lbs, {}, {}}); !st.ok()) {
            return st;
        }
        if (auto st = session.value().evaluate(mesh.view(), pose.localRotations, skin, DeformOutput{nsd, {}, {}});
            !st.ok()) {
            return st;
        }
        const auto gt = std::span<const Vec3>(truth.positions).subspan(size_t(p) * v, v);
        lbsErr.add(positionError(lbs, gt));
        nsdErr.add(positionError(nsd, gt));
    }
    ValidationMetrics m;
    m.lbsMeanMm = lbsErr.mean() * toMm;
    m.lbsMaxMm = lbsErr.max * toMm;
    m.nsdMeanMm = nsdErr.mean() * toMm;
    m.nsdMaxMm = nsdErr.max * toMm;
    return m;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "validateAsset: out of memory");
}

Result<BakeResult> bakeDeformer(const BakeInput& in, const BakeSettings& settings) try {
    if (in.mesh == nullptr || in.skeleton == nullptr || in.train == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "bakeDeformer: mesh, skeleton and train set are required");
    }
    const RestMesh& mesh = *in.mesh;
    const Skeleton& skeleton = *in.skeleton;
    const GroundTruthSet& train = *in.train;
    const uint32_t v = mesh.vertexCount();
    const uint32_t poses = train.poseCount();
    const uint32_t fd = static_cast<uint32_t>(in.activeBones.size()) * kFeaturesPerBone;
    const bool pcaMode = settings.mode == DeformerMode::NeuralPca;

    if (v == 0u || poses < 4u || train.positions.size() != size_t(poses) * v ||
        train.normals.size() != size_t(poses) * v) {
        return Status::error(StatusCode::InvalidArgument, "bakeDeformer: train set must hold >= 4 poses x vertexCount");
    }
    if (v > kMaxVertices) {
        return Status::error(StatusCode::OutOfRange, "bakeDeformer: more than kMaxVertices vertices");
    }
    if (in.activeBones.empty() || in.activeBones.size() > kMaxActiveBones) {
        return Status::error(StatusCode::InvalidArgument, "bakeDeformer: 1..10 active bones required");
    }
    if (pcaMode && (settings.pcaModes == 0u || settings.pcaModes > kMaxPcaModes || settings.pcaModes >= poses)) {
        return Status::error(StatusCode::InvalidArgument, "bakeDeformer: pcaModes must be in [1, min(128, poses - 1)]");
    }

    BakeResult result;
    BakeReport& report = result.report;
    const auto tStart = Clock::now();

    // ------------------------------------------------------------------------------------------
    // 1. Rest-space deltas and pose features
    // ------------------------------------------------------------------------------------------
    auto t0 = Clock::now();
    std::vector<float> dpAll(size_t(poses) * v * 3u);
    std::vector<float> dnAll(size_t(poses) * v * 3u);
    std::vector<float> features(size_t(poses) * fd);
    std::vector<float> maxDelta(v, 0.0f);
    {
        std::vector<Mat3x4> skin(skeleton.boneCount());
        std::vector<Vec3> dp(v);
        std::vector<Vec3> dn(v);
        for (uint32_t p = 0; p < poses; ++p) {
            const Pose& pose = train.poses[p];
            if (auto st = skeleton.computeSkinningMatrices(pose, skin); !st.ok()) {
                return st;
            }
            const auto gtP = std::span<const Vec3>(train.positions).subspan(size_t(p) * v, v);
            const auto gtN = std::span<const Vec3>(train.normals).subspan(size_t(p) * v, v);
            if (auto st = restSpaceDeltas(settings.skinning, mesh.view(), skin, gtP, gtN, dp, dn); !st.ok()) {
                return st;
            }
            if (auto st = computePoseFeatures(skeleton, in.activeBones, pose.localRotations,
                                              std::span<float>(features).subspan(size_t(p) * fd, fd));
                !st.ok()) {
                return st;
            }
            float* rowP = &dpAll[size_t(p) * v * 3u];
            float* rowN = &dnAll[size_t(p) * v * 3u];
            for (uint32_t i = 0; i < v; ++i) {
                rowP[i * 3u + 0u] = dp[i].x;
                rowP[i * 3u + 1u] = dp[i].y;
                rowP[i * 3u + 2u] = dp[i].z;
                rowN[i * 3u + 0u] = dn[i].x;
                rowN[i * 3u + 1u] = dn[i].y;
                rowN[i * 3u + 2u] = dn[i].z;
                maxDelta[i] = std::max(maxDelta[i], length(dp[i]));
            }
        }
    }

    // ------------------------------------------------------------------------------------------
    // 2. Sparse mask
    // ------------------------------------------------------------------------------------------
    NsdAsset& asset = result.asset;
    asset.mode = settings.mode;
    asset.skinning = settings.skinning;
    asset.vertexCount = v;
    asset.restMeshCrc = positionsCrc(mesh.positions);
    asset.metersPerUnit = in.metersPerUnit;
    asset.hasNormalBasis = settings.normalBasis;
    asset.skeleton = skeleton;
    asset.activeBones = in.activeBones;

    std::vector<uint32_t> slotVertex;
    if (settings.sparse) {
        const float threshold = settings.sparseThresholdMm / (in.metersPerUnit * 1000.0f);
        asset.vertexSlots.assign(v, kInvalidSlot);
        for (uint32_t i = 0; i < v; ++i) {
            if (maxDelta[i] >= threshold) {
                asset.vertexSlots[i] = static_cast<uint32_t>(slotVertex.size());
                slotVertex.push_back(i);
            }
        }
        if (slotVertex.empty()) {
            return Status::error(StatusCode::InvalidArgument, "bakeDeformer: sparse threshold removed every vertex");
        }
    } else {
        slotVertex.resize(v);
        for (uint32_t i = 0; i < v; ++i) {
            slotVertex[i] = i;
        }
    }
    const uint32_t a = static_cast<uint32_t>(slotVertex.size());
    asset.activeVertexCount = a;
    report.activeVertices = a;
    if (settings.sparse) {
        // Compact the delta matrices to the active slots (P x 3A).
        std::vector<float> cp(size_t(poses) * a * 3u);
        std::vector<float> cn(size_t(poses) * a * 3u);
        for (uint32_t p = 0; p < poses; ++p) {
            for (uint32_t s = 0; s < a; ++s) {
                for (uint32_t c = 0; c < 3u; ++c) {
                    cp[(size_t(p) * a + s) * 3u + c] = dpAll[(size_t(p) * v + slotVertex[s]) * 3u + c];
                    cn[(size_t(p) * a + s) * 3u + c] = dnAll[(size_t(p) * v + slotVertex[s]) * 3u + c];
                }
            }
        }
        dpAll = std::move(cp);
        dnAll = std::move(cn);
    }
    report.datasetSeconds = secondsSince(t0);
    logf(settings, "[cynsd-bake] dataset: %u poses x %u vertices (%u active), %.2f s", poses, v, a,
         report.datasetSeconds);

    // ------------------------------------------------------------------------------------------
    // 3. Training pool
    // ------------------------------------------------------------------------------------------
    std::vector<float> poolIn;
    std::vector<float> poolTgt;
    uint32_t poolCount = 0;
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    t0 = Clock::now();
    if (pcaMode) {
        PcaSettings ps = settings.pca;
        ps.modes = settings.pcaModes;
        auto pcaRes = randomizedPca(dpAll, poses, a * 3u, ps);
        if (!pcaRes.ok()) {
            return pcaRes.status();
        }
        PcaResult& pca = pcaRes.value();
        report.explainedVariance = pca.explainedRatio();
        asset.metrics.explainedVariance = static_cast<float>(pca.explainedRatio());

        std::vector<float> nMean;
        std::vector<float> nBasis;
        if (settings.normalBasis) {
            if (auto st = fitFieldToScores(dnAll, poses, a * 3u, pca, nMean, nBasis); !st.ok()) {
                return st;
            }
        } else {
            nMean.assign(size_t(a) * 3u, 0.0f);
            nBasis.assign(size_t(pca.modeCount) * a * 3u, 0.0f);
        }
        report.pcaSeconds = secondsSince(t0);
        logf(settings, "[cynsd-bake] PCA: %u modes, explained variance %.5f, %.2f s", pca.modeCount,
             pca.explainedRatio(), report.pcaSeconds);

        const uint32_t k = pca.modeCount;
        double s2 = 0.0;
        for (uint32_t p = 0; p < poses; ++p) {
            s2 += double(pca.scores[size_t(p) * k]) * pca.scores[size_t(p) * k];
        }
        float sigma = static_cast<float>(std::sqrt(s2 / poses));
        if (!(sigma > 1e-12f)) {
            sigma = 1.0f;
        }

        asset.modeCount = k;
        asset.basisPacked.assign(size_t(k + 1u) * a * 3u, 0u);
        asset.modeScales.assign(size_t(k + 1u) * 2u, 0.0f);
        for (uint32_t r = 0; r <= k; ++r) {
            const std::span<const float> pos = r == 0u ? std::span<const float>(pca.mean)
                                                       : std::span<const float>(pca.components).subspan(size_t(r - 1u) * a * 3u, size_t(a) * 3u);
            const std::span<const float> nrm = r == 0u ? std::span<const float>(nMean)
                                                       : std::span<const float>(nBasis).subspan(size_t(r - 1u) * a * 3u, size_t(a) * 3u);
            const float pm = maxAbs(pos);
            const float nm = maxAbs(nrm);
            const float coeffScale = r == 0u ? 1.0f : sigma;
            asset.modeScales[size_t(r) * 2u] = pm * coeffScale;
            asset.modeScales[size_t(r) * 2u + 1u] = nm * coeffScale;
            const float ip = pm > 0.0f ? 1.0f / pm : 0.0f;
            const float in2 = nm > 0.0f ? 1.0f / nm : 0.0f;
            for (uint32_t s = 0; s < a; ++s) {
                const Vec3 dp{pos[s * 3u] * ip, pos[s * 3u + 1u] * ip, pos[s * 3u + 2u] * ip};
                const Vec3 dn{nrm[s * 3u] * in2, nrm[s * 3u + 1u] * in2, nrm[s * 3u + 2u] * in2};
                packBasisEntry(dp, dn, &asset.basisPacked[(size_t(r) * a + s) * 3u]);
            }
        }

        inDim = fd;
        outDim = k;
        poolCount = poses;
        poolIn = features;
        poolTgt.resize(size_t(poses) * k);
        for (size_t i = 0; i < poolTgt.size(); ++i) {
            poolTgt[i] = pca.scores[i] / sigma;
        }
    } else {
        // Mode 2: residual normalisation and a random pool of (pose, slot) samples.
        Vec3 bmin{1e30f, 1e30f, 1e30f};
        Vec3 bmax{-1e30f, -1e30f, -1e30f};
        for (uint32_t s = 0; s < a; ++s) {
            const Vec3 p = mesh.positions[slotVertex[s]];
            bmin = Vec3{std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
            bmax = Vec3{std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
        }
        const Vec3 ext = bmax - bmin;
        const float pad = 0.01f * std::max({ext.x, ext.y, ext.z, 1e-3f});
        bmin = bmin - Vec3{pad, pad, pad};
        const Vec3 full = ext + Vec3{2.0f * pad, 2.0f * pad, 2.0f * pad};
        asset.residualBoxMin = bmin;
        asset.residualBoxInvExtent = Vec3{1.0f / full.x, 1.0f / full.y, 1.0f / full.z};
        asset.residualPosScale = std::max(maxAbs(dpAll), 1e-6f);
        asset.residualNrmScale = std::max(maxAbs(dnAll), 1e-6f);

        inDim = fd + 3u;
        outDim = 6u;
        const uint64_t total = uint64_t(poses) * a;
        poolCount = static_cast<uint32_t>(std::min<uint64_t>(total, 1u << 20));
        poolIn.resize(size_t(poolCount) * inDim);
        poolTgt.resize(size_t(poolCount) * outDim);
        cynnl::Rng rng(settings.seed ^ 0xA5A5A5A5ull);
        for (uint32_t i = 0; i < poolCount; ++i) {
            const uint64_t idx = (poolCount == total) ? i : (rng.nextU64() % total);
            const uint32_t p = static_cast<uint32_t>(idx / a);
            const uint32_t s = static_cast<uint32_t>(idx % a);
            const Vec3 rp = mesh.positions[slotVertex[s]];
            float* x = &poolIn[size_t(i) * inDim];
            x[0] = (rp.x - bmin.x) * asset.residualBoxInvExtent.x;
            x[1] = (rp.y - bmin.y) * asset.residualBoxInvExtent.y;
            x[2] = (rp.z - bmin.z) * asset.residualBoxInvExtent.z;
            std::copy_n(&features[size_t(p) * fd], fd, x + 3);
            float* y = &poolTgt[size_t(i) * outDim];
            for (uint32_t c = 0; c < 3u; ++c) {
                y[c] = dpAll[(size_t(p) * a + s) * 3u + c] / asset.residualPosScale;
                y[3u + c] = dnAll[(size_t(p) * a + s) * 3u + c] / asset.residualNrmScale;
            }
        }
        report.pcaSeconds = secondsSince(t0);
    }
    dpAll.clear();
    dpAll.shrink_to_fit();
    dnAll.clear();
    dnAll.shrink_to_fit();

    // ------------------------------------------------------------------------------------------
    // 4. Network training
    // ------------------------------------------------------------------------------------------
    const PresetDefaults def = presetDefaults(settings.mode, settings.preset);
    const uint32_t steps = settings.trainSteps ? settings.trainSteps : def.steps;
    const uint32_t batch = settings.batchSize ? settings.batchSize : def.batch;
    const float lr = settings.learningRate > 0.0f ? settings.learningRate : def.lr;
    const cynnl::NetworkConfig cfg = networkConfigFor(settings.mode, settings.preset, inDim, outDim, lr, settings.seed);
    auto netRes = cynnl::CpuNetwork::create(cfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    cynnl::CpuNetwork& net = netRes.value();
    report.networkParams = net.mlpParamsPerNetwork();

    bool useGpu = false;
    if (settings.backend == BakeBackend::Gpu || settings.backend == BakeBackend::Auto) {
#if CYNSD_HAS_VULKAN
        useGpu = settings.gpu.context != nullptr;
#endif
        if (settings.backend == BakeBackend::Gpu && !useGpu) {
            return Status::error(StatusCode::Unsupported,
                                 "bakeDeformer: GPU backend requested without a Vulkan device (cynsd::vk)");
        }
    }

    t0 = Clock::now();
    logf(settings, "[cynsd-bake] training (%s, %s): %u steps, batch %u, lr %.4g, pool %u x (%u -> %u), %u params",
         useGpu ? "gpu" : "cpu", presetName(settings.preset), steps, batch, double(lr), poolCount, inDim, outDim,
         report.networkParams);
    if (useGpu) {
#if CYNSD_HAS_VULKAN
        const auto* gctx = static_cast<const cynsd::vk::GpuTrainerContext*>(settings.gpu.context);
        cynsd::vk::GpuTrainRequest req;
        req.inputs = poolIn;
        req.targets = poolTgt;
        req.poolCount = poolCount;
        req.steps = steps;
        req.batchSize = batch;
        req.seed = settings.seed;
        req.log = settings.log;
        auto trained = cynsd::vk::trainNetworkGpu(*gctx, net, req);
        if (!trained.ok()) {
            return trained.status();
        }
        report.finalLoss = trained.value().finalLoss;
        report.networkBackend = trained.value().backendName;
        report.backendUsed = BakeBackend::Gpu;
#endif
    } else {
        double lossAcc = 0.0;
        uint32_t lossN = 0;
        for (uint32_t step = 0; step < steps; ++step) {
            auto loss = net.trainStepGather(poolIn, poolTgt, poolCount, batch,
                                            settings.seed * 0x9E3779B97F4A7C15ull + step, false);
            if (!loss.ok()) {
                // Non-finite gradients are skipped by CyNNL; anything else is fatal.
                if (loss.status().code != StatusCode::OutOfRange) {
                    return loss.status();
                }
                continue;
            }
            lossAcc += loss.value();
            ++lossN;
            if ((step + 1u) % 1000u == 0u || step + 1u == steps) {
                report.finalLoss = static_cast<float>(lossAcc / std::max(1u, lossN));
                logf(settings, "[cynsd-bake]   step %5u  loss %.6f", step + 1u, double(report.finalLoss));
                lossAcc = 0.0;
                lossN = 0;
            }
        }
        report.networkBackend = "cpu-ref";
        report.backendUsed = BakeBackend::Cpu;
    }
    report.trainSeconds = secondsSince(t0);
    logf(settings, "[cynsd-bake] trained in %.2f s (%s)", report.trainSeconds, report.networkBackend.c_str());

    auto bytes = cynnl::serializeNetwork(net, cynnl::SaveFlags::Default);
    if (!bytes.ok()) {
        return bytes.status();
    }
    asset.networkBytes = std::move(bytes.value());

    // ------------------------------------------------------------------------------------------
    // 5. Validation
    // ------------------------------------------------------------------------------------------
    asset.metrics.trainPoses = poses;
    if (in.validation != nullptr && in.validation->poseCount() > 0u) {
        t0 = Clock::now();
        auto m = validateAsset(asset, mesh, *in.validation);
        if (!m.ok()) {
            return m.status();
        }
        asset.metrics.lbsMeanErrorMm = static_cast<float>(m.value().lbsMeanMm);
        asset.metrics.lbsMaxErrorMm = static_cast<float>(m.value().lbsMaxMm);
        asset.metrics.nsdMeanErrorMm = static_cast<float>(m.value().nsdMeanMm);
        asset.metrics.nsdMaxErrorMm = static_cast<float>(m.value().nsdMaxMm);
        asset.metrics.validationPoses = in.validation->poseCount();
        report.validationSeconds = secondsSince(t0);
        logf(settings,
             "[cynsd-bake] validation (%u poses): skinning %.3f mm mean / %.2f mm max -> CyNSD %.3f mm / %.2f mm, %.2f s",
             in.validation->poseCount(), m.value().lbsMeanMm, m.value().lbsMaxMm, m.value().nsdMeanMm,
             m.value().nsdMaxMm, report.validationSeconds);
    }
    asset.metrics.bakeSeconds = static_cast<float>(secondsSince(tStart));
    if (auto st = asset.validate(); !st.ok()) {
        return st;
    }
    return result;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "bakeDeformer: out of memory");
}

} // namespace cynsd::bake
