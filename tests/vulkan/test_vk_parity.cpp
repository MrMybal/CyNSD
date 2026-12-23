// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// CPU / GPU parity of the deformation (cynsd_deform.slang, cynsd_residual.slang) and of the full
// pipeline (CyNNL MLP batch on the GPU), single and multi-instance.

#include "../allocation_limit.hpp"
#include "vk_test_helpers.hpp"

#include "cynsd/core/skinning.hpp"

#include "cynnl/core/parity.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

using namespace cynsd_vk_test;

namespace {

struct CpuRef {
    std::vector<float> coeffs;
    std::vector<Vec3> p, n;
    std::vector<Vec4> t;
};

CpuRef cpuReference(CpuNsdSession& s, const ArmRig& r, const Pose& pose, std::span<const Mat3x4> skin) {
    const uint32_t v = r.mesh.vertexCount();
    CpuRef ref;
    ref.p.resize(v);
    ref.n.resize(v);
    ref.t.resize(v);
    std::vector<float> f(s.featureDim());
    REQUIRE(s.poseFeatures(pose.localRotations, f).ok());
    if (s.asset().mode == DeformerMode::NeuralPca) {
        ref.coeffs.resize(s.outputDim());
        REQUIRE(s.inferNetwork(f, 1u, ref.coeffs).ok());
        REQUIRE(s.deformFromOutputs(r.mesh.view(), ref.coeffs, skin, DeformOutput{ref.p, ref.n, ref.t}).ok());
    } else {
        REQUIRE(s.deform(r.mesh.view(), f, skin, DeformOutput{ref.p, ref.n, ref.t}).ok());
    }
    return ref;
}

// Deforms one pose on the GPU into an interleaved host-visible buffer.
Deformed gpuDeform(cynnl::vk::HeadlessHost& h, vk::VkNsdSession& gs, const Pose& pose, std::span<const Mat3x4> skin,
                   const std::vector<float>* coeffOverride) {
    const uint32_t v = gs.vertexCount();
    auto out = hostBuffer(h, uint64_t(v) * 40u);
    cynnl::vk::GpuBuffer coeffBuf;
    if (coeffOverride != nullptr) {
        coeffBuf = hostBuffer(h, coeffOverride->size() * sizeof(float));
        REQUIRE(coeffBuf.uploadHost(coeffOverride->data(), coeffOverride->size() * sizeof(float)).ok());
    }
    gs.beginFrame(0u);
    REQUIRE(gs.setInstancePose(0u, pose.localRotations, skin).ok());
    const vk::InstanceOutput o{out.slice()};
    Status rec = Status::success();
    REQUIRE(h.submitAndWait([&](VkCommandBuffer cmd) {
                  if (coeffOverride != nullptr) {
                      rec = gs.recordDeformPass(cmd, 1u, {&o, 1u}, interleavedLayout(), coeffBuf.slice());
                  } else {
                      rec = gs.recordDeform(cmd, 1u, {&o, 1u}, interleavedLayout());
                  }
                  gs.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
              }).ok());
    REQUIRE_MESSAGE(rec.ok(), rec.message);
    return unpackInterleaved(download<float>(out, size_t(v) * 10u), v);
}

const ArmRig& smallRig() {
    static ArmRig rig = [] {
        ArmRigSettings rs;
        rs.targetVertices = 3000u;
        auto r = buildArmRig(rs);
        REQUIRE(r.ok());
        return std::move(r.value());
    }();
    return rig;
}

// Each variant is baked once per test process.
const NsdAsset& bakeSmall(DeformerMode mode, SkinningMethod skinning, bool sparse) {
    static std::map<std::tuple<DeformerMode, SkinningMethod, bool>, NsdAsset> cache;
    const auto key = std::make_tuple(mode, skinning, sparse);
    if (const auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    const ArmRig& r = smallRig();
    auto train = bake::makeArmGroundTruth(r, generateArmPoses(r, 140u, 31u, true));
    REQUIRE(train.ok());
    bake::BakeInput in;
    in.mesh = &r.mesh;
    in.skeleton = &r.skeleton;
    in.activeBones = r.activeBones;
    in.metersPerUnit = r.metersPerUnit;
    in.train = &train.value();
    bake::BakeSettings s;
    s.backend = bake::BakeBackend::Cpu;
    s.mode = mode;
    s.skinning = skinning;
    s.sparse = sparse;
    s.sparseThresholdMm = 0.5f;
    s.pcaModes = 16u;
    s.trainSteps = 1000u;
    if (mode == DeformerMode::PerVertexResidual) {
        s.batchSize = 512u;
    }
    auto res = bake::bakeDeformer(in, s);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    return cache.emplace(key, std::move(res.value().asset)).first->second;
}

} // namespace

TEST_CASE("vk deform: GPU pass equals the CPU reference from the same coefficients") {
    CYNSD_REQUIRE_HOST();
    struct Variant {
        const char* name;
        SkinningMethod skinning;
        bool sparse;
    };
    for (const Variant var : {Variant{"LBS dense K=32", SkinningMethod::Linear, false},
                              Variant{"DQS sparse K=16", SkinningMethod::DualQuaternion, true}}) {
        CAPTURE(var.name);
        const bool big = !var.sparse;
        const NsdAsset asset = big ? bakedArm().result.asset : bakeSmall(DeformerMode::NeuralPca, var.skinning, true);
        const ArmRig& r = big ? bakedArm().rig : smallRig();
        auto cpu = CpuNsdSession::create(asset);
        REQUIRE(cpu.ok());
        auto gpu = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, r.mesh.view());
        REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);
        CHECK(asset.isSparse() == var.sparse);

        const Pose pose = armPose(r, strongPose(), someRootTransform());
        std::vector<Mat3x4> skin(r.skeleton.boneCount());
        REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
        const CpuRef ref = cpuReference(cpu.value(), r, pose, skin);
        const Deformed d = gpuDeform(*h, gpu.value(), pose, skin, &ref.coeffs);
        const MaxDiff e = compare(d, ref.p, ref.n, ref.t);
        std::printf("[vk parity] %s, %u vertices: max |dp| %.2e, |dn| %.2e, |dt| %.2e\n", var.name,
                    r.mesh.vertexCount(), double(e.pos), double(e.nrm), double(e.tan));
        CHECK(e.pos < 1e-3f);
        CHECK(e.nrm < 1e-3f);
        CHECK(e.tan < 1e-3f);
    }
}

TEST_CASE("vk deform: an influence without weight does not decide the signs of a DQS blend (B1)") {
    CYNSD_REQUIRE_HOST();
    const float deg = kPi / 180.0f;
    const Vec3 z{0.0f, 0.0f, 1.0f};
    auto sk = Skeleton::create({{"a", -1, Vec3{}, Quat{}}, {"b", -1, Vec3{}, Quat{}}, {"c", -1, Vec3{}, Quat{}}});
    REQUIRE(sk.ok());
    RestMesh mesh; // the same point, its influences in three orders
    mesh.positions.assign(3u, Vec3{10.0f, 0.0f, 0.0f});
    mesh.normals.assign(3u, z);
    mesh.tangents.assign(3u, Vec4{1.0f, 0.0f, 0.0f, 1.0f});
    mesh.skinIndices = {0u, 1u, 2u, 0u, /**/ 1u, 2u, 0u, 0u, /**/ 0u, 0u, 2u, 1u};
    mesh.skinWeights = {0.0f, 0.5f, 0.5f, 0.0f, /**/ 0.5f, 0.5f, 0.0f, 0.0f, /**/ 0.0f, 0.0f, 0.5f, 0.5f};
    const NsdAsset asset = plainAsset(sk.value(), mesh, SkinningMethod::DualQuaternion, {0u});
    auto gpu = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, mesh.view());
    REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);

    Pose pose;
    pose.localRotations = {quatFromAxisAngle(z, 175.0f * deg), quatFromAxisAngle(z, -4.0f * deg),
                           quatFromAxisAngle(z, -6.0f * deg)};
    std::vector<Mat3x4> skin(3);
    REQUIRE(sk.value().computeSkinningMatrices(pose, skin).ok());
    const Deformed d = gpuDeform(*h, gpu.value(), pose, skin, nullptr);
    const Vec3 expected{10.0f * std::cos(5.0f * deg), -10.0f * std::sin(5.0f * deg), 0.0f};
    for (const Vec3& p : d.positions) {
        CHECK(distance(p, expected) < 1e-4f);
    }
}

TEST_CASE("vk session: full GPU pipeline (CyNNL MLP batch + deform) vs CPU") {
    CYNSD_REQUIRE_HOST();
    const BakedArm& b = bakedArm();
    const ArmRig& r = b.rig;
    CpuSessionOptions o16;
    o16.precision = cynnl::CpuPrecisionMode::Fp16Emulated;
    auto cpu32 = CpuNsdSession::create(b.result.asset);
    auto cpu16 = CpuNsdSession::create(b.result.asset, o16);
    REQUIRE(cpu32.ok());
    REQUIRE(cpu16.ok());
    auto gpu = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), b.result.asset, r.mesh.view());
    REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);
    std::printf("[vk session] MLP batch backend: %s\n", cynnl::executionBackendName(gpu.value().inferBackend()));

    float worst32 = 0.0f;
    float worst16 = 0.0f;
    float worstCoeff = 0.0f;
    float worstN = 0.0f;
    std::vector<Mat3x4> skin(r.skeleton.boneCount());
    for (uint32_t p = 0; p < 6u; ++p) {
        const Pose& pose = b.validation.poses[p * 7u];
        REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
        const CpuRef r32 = cpuReference(cpu32.value(), r, pose, skin);
        const CpuRef r16 = cpuReference(cpu16.value(), r, pose, skin);
        const Deformed d = gpuDeform(*h, gpu.value(), pose, skin, nullptr);
        const MaxDiff e32 = compare(d, r32.p, r32.n, r32.t);
        worst32 = std::max(worst32, e32.pos);
        worstN = std::max(worstN, e32.nrm);
        worst16 = std::max(worst16, compare(d, r16.p, r16.n, r16.t).pos);
        auto& gs = gpu.value();
        cynnl::vk::GpuBuffer rb = hostBuffer(*h, gs.asset().modeCount * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        REQUIRE(h->submitAndWait([&](VkCommandBuffer cmd) {
                      const VkBufferCopy c{gs.coefficientBuffer().offset, 0u, gs.asset().modeCount * 4u};
                      h->ctx().table().vkCmdCopyBuffer(cmd, gs.coefficientBuffer().buffer, rb.handle(), 1u, &c);
                      h->ctx().barrierToHost(cmd);
                  }).ok());
        const auto gc = download<float>(rb, gs.asset().modeCount);
        for (uint32_t k = 0; k < gs.asset().modeCount; ++k) {
            worstCoeff = std::max(worstCoeff, cynnl::parityError(gc[k], r32.coeffs[k]));
        }
    }
    const double mm = double(r.metersPerUnit) * 1000.0;
    const float diag = bboxDiagonal(r.mesh.positions);
    std::printf("[vk session] MLP outputs: max parityError %.2e (CyNNL bound %.0e). Positions: max |GPU - CPU fp32| "
                "%.2e units = %.4f mm = %.1e x bbox diagonal (fp16-emulated CPU: %.2e), normals %.2e\n",
                double(worstCoeff), double(cynnl::parityTolerance(gpu.value().inferBackend())), double(worst32),
                double(worst32) * mm, double(worst32 / diag), double(worst16), double(worstN));
    // The deformation pass itself is exact (previous test); what remains is the FP16 MLP.
    CHECK(worstCoeff < 1e-2f);
    CHECK(worst32 / diag < 1e-3f);
    CHECK(worst32 * mm < 0.1);   // far below the 0.27 mm bake error
    CHECK(worstN < 5e-2f); // FP16 MLP coefficients on the normal basis (CyNNL parity bound)
}

TEST_CASE("vk session: 16 characters deformed in one batch into one engine vertex buffer") {
    CYNSD_REQUIRE_HOST();
    const BakedArm& b = bakedArm();
    const ArmRig& r = b.rig;
    const uint32_t n = 16u;
    const uint32_t v = r.mesh.vertexCount();
    auto cpu = CpuNsdSession::create(b.result.asset);
    REQUIRE(cpu.ok());
    vk::VkNsdSessionCreateInfo ci;
    ci.maxInstances = n;
    auto gpu = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), b.result.asset, r.mesh.view(), ci);
    REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);
    auto& gs = gpu.value();

    const uint64_t align = std::max<uint64_t>(h->ctx().limits().minStorageBufferOffsetAlignment, 16u);
    const uint64_t perChar = ((uint64_t(v) * 40u + align - 1u) / align) * align;
    auto out = hostBuffer(*h, perChar * n);
    std::vector<vk::InstanceOutput> outs(n);
    std::vector<std::vector<Mat3x4>> skins(n, std::vector<Mat3x4>(r.skeleton.boneCount()));
    gs.beginFrame(0u);
    for (uint32_t i = 0; i < n; ++i) {
        const Pose& pose = b.validation.poses[i];
        REQUIRE(r.skeleton.computeSkinningMatrices(pose, skins[i]).ok());
        REQUIRE(gs.setInstancePose(i, pose.localRotations, skins[i]).ok());
        outs[i].buffer = out.slice(perChar * i, uint64_t(v) * 40u);
    }
    Status rec = Status::success();
    REQUIRE(h->submitAndWait([&](VkCommandBuffer cmd) {
                  rec = gs.recordDeform(cmd, n, outs, interleavedLayout());
                  gs.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
              }).ok());
    REQUIRE_MESSAGE(rec.ok(), rec.message);

    float worst = 0.0f;
    float worstN = 0.0f;
    float spread = 0.0f; // the instances really differ
    std::vector<Vec3> first;
    for (uint32_t i = 0; i < n; ++i) {
        const Deformed d = unpackInterleaved(download<float>(out, size_t(v) * 10u, perChar * i), v);
        const CpuRef ref = cpuReference(cpu.value(), r, b.validation.poses[i], skins[i]);
        const MaxDiff e = compare(d, ref.p, ref.n, ref.t);
        worst = std::max(worst, e.pos);
        worstN = std::max(worstN, e.nrm);
        if (i == 0u) {
            first = d.positions;
        } else {
            for (uint32_t k = 0; k < v; ++k) {
                spread = std::max(spread, distance(first[k], d.positions[k]));
            }
        }
    }
    const double mm = double(r.metersPerUnit) * 1000.0;
    std::printf("[vk batch] %u characters x %u vertices, one MLP batch + one deform dispatch: max |GPU - CPU| %.2e "
                "units (%.4f mm), normals %.2e, instance spread %.1f units\n",
                n, v, double(worst), double(worst) * mm, double(worstN), double(spread));
    CHECK(spread > 1.0f);
    CHECK(worst / bboxDiagonal(r.mesh.positions) < 1e-3f);
    CHECK(worst * mm < 0.1);
    CHECK(worstN < 5e-2f); // FP16 MLP coefficients on the normal basis (CyNNL parity bound)
}

TEST_CASE("vk residual: Mode 2 per-vertex inline network (cynnlEvalInline) vs CPU") {
    CYNSD_REQUIRE_HOST();
    const NsdAsset asset = bakeSmall(DeformerMode::PerVertexResidual, SkinningMethod::Linear, false);
    const ArmRig& r = smallRig();
    CpuSessionOptions o16;
    o16.precision = cynnl::CpuPrecisionMode::Fp16Emulated;
    auto cpu32 = CpuNsdSession::create(asset);
    auto cpu16 = CpuNsdSession::create(asset, o16);
    REQUIRE(cpu32.ok());
    REQUIRE(cpu16.ok());
    auto gpu = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, r.mesh.view());
    REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);
    const Pose pose = armPose(r, strongPose());
    std::vector<Mat3x4> skin(r.skeleton.boneCount());
    REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
    const CpuRef r32 = cpuReference(cpu32.value(), r, pose, skin);
    const CpuRef r16 = cpuReference(cpu16.value(), r, pose, skin);
    const Deformed d = gpuDeform(*h, gpu.value(), pose, skin, nullptr);
    const MaxDiff e16 = compare(d, r16.p, r16.n, r16.t);
    const MaxDiff e32 = compare(d, r32.p, r32.n, r32.t);
    std::printf("[vk residual] %u vertices: |GPU - CPU fp16-emulated| %.2e (normals %.2e), |GPU - CPU fp32| %.2e\n",
                r.mesh.vertexCount(), double(e16.pos), double(e16.nrm), double(e32.pos));
    CHECK(e32.pos / bboxDiagonal(r.mesh.positions) < 1e-3f);
    CHECK(e32.pos * double(r.metersPerUnit) * 1000.0 < 0.2);
    CHECK(e32.nrm < 2e-2f);
}

TEST_CASE("vk session: positions of the previous frame, for motion vectors (A2)") {
    CYNSD_REQUIRE_HOST();
    struct Variant {
        const char* name;
        DeformerMode mode;
        SkinningMethod skinning;
        bool sparse;
    };
    const ArmRig& r = smallRig();
    const uint32_t v = r.mesh.vertexCount();
    const uint32_t bones = r.skeleton.boneCount();
    const uint32_t n = 3u;
    // Pose of character i in frame f: every joint and the root move.
    const auto poseOf = [&](uint32_t i, uint32_t f) {
        const std::vector<Pose> poses = generateArmPoses(r, 2u * n, 77u, false);
        Pose p = poses[i * 2u + f];
        p.root = someRootTransform();
        p.root.m[0][3] += 3.0f * float(f) + 50.0f * float(i);
        return p;
    };
    const auto maxGap = [](std::span<const Vec3> a, std::span<const Vec3> b) {
        float d = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            d = std::max(d, distance(a[i], b[i]));
        }
        return d;
    };

    for (const Variant var : {Variant{"LBS dense", DeformerMode::NeuralPca, SkinningMethod::Linear, false},
                              Variant{"DQS sparse", DeformerMode::NeuralPca, SkinningMethod::DualQuaternion, true},
                              Variant{"Mode 2", DeformerMode::PerVertexResidual, SkinningMethod::Linear, false}}) {
        CAPTURE(var.name);
        const NsdAsset asset = bakeSmall(var.mode, var.skinning, var.sparse);
        auto cpu = CpuNsdSession::create(asset);
        REQUIRE(cpu.ok());
        vk::VkNsdSessionCreateInfo ci;
        ci.maxInstances = n + 1u; // more than the instances recorded
        auto plain = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, r.mesh.view(), ci);
        REQUIRE_MESSAGE(plain.ok(), plain.status().message);
        ci.previousPositions = true;
        auto gpu = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, r.mesh.view(), ci);
        REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);
        auto& gs = gpu.value();

        const uint64_t slice = uint64_t(v) * 40u;
        std::vector<cynnl::vk::GpuBuffer> out;
        std::vector<vk::InstanceOutput> outs(n);
        for (uint32_t i = 0; i < n; ++i) {
            out.push_back(hostBuffer(*h, slice));
            outs[i].buffer = out[i].slice();
        }
        const auto record = [&](vk::VkNsdSession& s, std::span<const vk::InstanceOutput> to, const vk::VertexLayout& l) {
            Status rec = Status::success();
            REQUIRE(h->submitAndWait([&](VkCommandBuffer cmd) {
                          rec = s.recordDeform(cmd, n, to, l);
                          s.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                      }).ok());
            return rec;
        };
        const auto setPose = [&](vk::VkNsdSession& s, uint32_t i, uint32_t f, bool previous) {
            const Pose p = poseOf(i, f);
            std::vector<Mat3x4> skin(bones);
            REQUIRE(r.skeleton.computeSkinningMatrices(p, skin).ok());
            return previous ? s.setInstancePreviousPose(i, p.localRotations, skin)
                            : s.setInstancePose(i, p.localRotations, skin);
        };

        // Reference: both frames without previous positions.
        std::vector<Deformed> frame[2];
        for (uint32_t f = 0; f < 2u; ++f) {
            plain.value().beginFrame(0u);
            for (uint32_t i = 0; i < n; ++i) {
                REQUIRE(setPose(plain.value(), i, f, false).ok());
            }
            REQUIRE(record(plain.value(), outs, interleavedLayout()).ok());
            for (uint32_t i = 0; i < n; ++i) {
                frame[f].push_back(unpackInterleaved(download<float>(out[i], size_t(v) * 10u), v));
            }
        }

        // Second frame again, with the previous poses of characters 0 and 1 (before or after the
        // current one). float4 stream, two buffers: characters 1 and 2 share the second.
        const uint64_t previousSlice = uint64_t(v) * 16u;
        auto first = hostBuffer(*h, previousSlice);
        auto shared = hostBuffer(*h, 2u * previousSlice);
        const std::vector<float> sentinel(size_t(v) * 8u, 7.0f);
        REQUIRE(first.uploadHost(sentinel.data(), previousSlice).ok());
        REQUIRE(shared.uploadHost(sentinel.data(), 2u * previousSlice).ok());
        std::vector<vk::InstanceOutput> both = outs;
        both[0].previousPositions = first.slice();
        both[1].previousPositions = shared.slice(previousSlice, previousSlice);
        both[2].previousPositions = shared.slice(0u, previousSlice);
        vk::VertexLayout layout = interleavedLayout();
        layout.previousStride = 16u;
        gs.beginFrame(0u);
        REQUIRE(setPose(gs, 0u, 0u, true).ok());
        for (uint32_t i = 0; i < n; ++i) {
            REQUIRE(setPose(gs, i, 1u, false).ok());
        }
        REQUIRE(setPose(gs, 1u, 0u, true).ok());
        const Status rec = record(gs, both, layout);
        REQUIRE_MESSAGE(rec.ok(), rec.message);

        float current = 0.0f;
        float previous = 0.0f;
        float moved = 1e30f;
        float cpuGap = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            const Deformed d = unpackInterleaved(download<float>(out[i], size_t(v) * 10u), v);
            const MaxDiff e = compare(d, frame[1][i].positions, frame[1][i].normals, frame[1][i].tangents);
            current = std::max({current, e.pos, e.nrm, e.tan});
            const auto raw = i == 0u ? download<float>(first, size_t(v) * 4u)
                                     : download<float>(shared, size_t(v) * 4u, i == 1u ? previousSlice : 0u);
            std::vector<Vec3> p(v);
            bool wKept = true;
            for (uint32_t k = 0; k < v; ++k) {
                p[k] = Vec3{raw[k * 4u], raw[k * 4u + 1u], raw[k * 4u + 2u]};
                wKept = wKept && raw[k * 4u + 3u] == 7.0f;
            }
            CHECK(wKept);
            // Character 2 has no previous pose: it did not move.
            previous = std::max(previous, maxGap(p, frame[i == 2u ? 1u : 0u][i].positions));
            if (i != 2u) {
                moved = std::min(moved, maxGap(p, d.positions));
                const Pose before = poseOf(i, 0u); // the CPU: evaluate() with the previous pose
                std::vector<Mat3x4> skin(bones);
                REQUIRE(r.skeleton.computeSkinningMatrices(before, skin).ok());
                std::vector<Vec3> ref(v);
                REQUIRE(cpu.value().evaluate(r.mesh.view(), before.localRotations, skin, DeformOutput{ref, {}, {}}).ok());
                cpuGap = std::max(cpuGap, maxGap(p, ref));
            }
        }
        std::printf("[vk previous] %s: |previous - last frame| %.2e, |current - plain session| %.2e, |GPU - CPU| %.2e, "
                    "motion %.1f units\n",
                    var.name, double(previous), double(current), double(cpuGap), double(moved));
        CHECK(previous < 1e-4f);
        CHECK(current < 1e-4f);
        CHECK(cpuGap < 2e-2f); // 0.2 mm: the FP16 network, as in the parity tests
        CHECK(moved > 1.0f);

        // Interleaved with the other attributes, in the same buffer. The previous poses are forgotten at
        // beginFrame: no motion. A pass that does not ask for them still works.
        const uint32_t stride = 52u;
        auto mixed = hostBuffer(*h, uint64_t(v) * stride * n);
        std::vector<vk::InstanceOutput> interleaved(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t at = uint64_t(v) * stride * i;
            interleaved[i].buffer = mixed.slice(at, uint64_t(v) * stride);
            interleaved[i].previousPositions = mixed.slice(at + 40u, uint64_t(v) * stride - 40u);
        }
        vk::VertexLayout one = interleavedLayout();
        one.stride = stride;
        one.previousStride = stride;
        gs.beginFrame(0u);
        REQUIRE(record(gs, interleaved, one).ok());
        float still = 0.0f;
        float same = 0.0f;
        const auto raw = download<float>(mixed, size_t(v) * 13u * n);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < v; ++k) {
                const float* x = &raw[(size_t(i) * v + k) * 13u];
                const Vec3 now{x[0], x[1], x[2]};
                still = std::max(still, distance(now, Vec3{x[10], x[11], x[12]}));
                same = std::max(same, distance(now, frame[1][i].positions[k]));
            }
        }
        CHECK(still < 1e-4f);
        CHECK(same < 1e-4f);
        gs.beginFrame(0u);
        REQUIRE(record(gs, outs, interleavedLayout()).ok());
        CHECK(maxGap(unpackInterleaved(download<float>(out[1], size_t(v) * 10u), v).positions, frame[1][1].positions) <
              1e-4f);

        // Refused, with nothing recorded.
        CHECK(setPose(plain.value(), 0u, 0u, true).code == StatusCode::InvalidArgument);
        CHECK(record(plain.value(), both, layout).code == StatusCode::InvalidArgument);
        CHECK(record(gs, outs, layout).code == StatusCode::InvalidArgument); // no slice
        both[1].previousPositions = shared.slice(0u, previousSlice - 16u);
        CHECK(record(gs, both, layout).code == StatusCode::InvalidArgument); // too small
        layout.previousStride = 8u;
        CHECK(record(gs, both, layout).code == StatusCode::InvalidArgument);
    }
}

TEST_CASE("vk session: running out of memory is a Status, not an exception (B3)") {
    CYNSD_REQUIRE_HOST();
    auto sk = Skeleton::create({{"a", -1, Vec3{}, Quat{}}, {"b", 0, Vec3{10.0f, 0.0f, 0.0f}, Quat{}}});
    REQUIRE(sk.ok());
    RestMesh mesh;
    mesh.positions.assign(300u, Vec3{10.0f, 0.0f, 0.0f});
    mesh.normals.assign(300u, Vec3{0.0f, 0.0f, 1.0f});
    for (uint32_t v = 0; v < 300u; ++v) {
        mesh.skinIndices.insert(mesh.skinIndices.end(), {0u, 1u, 0u, 0u});
        mesh.skinWeights.insert(mesh.skinWeights.end(), {0.5f, 0.5f, 0.0f, 0.0f});
    }
    const NsdAsset asset = plainAsset(sk.value(), mesh, SkinningMethod::Linear, {1u});
    vk::VkNsdSessionCreateInfo info;
    info.maxInstances = 64u;
    info.previousPositions = true;
    checkOutOfMemory("VkNsdSession::create", [&] {
        return vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, mesh.view(), info).status();
    });
}

TEST_CASE("vk session: weights that are not finite or whose sum is not 1 are refused (B4)") {
    CYNSD_REQUIRE_HOST();
    auto sk = Skeleton::create({{"a", -1, Vec3{}, Quat{}}});
    REQUIRE(sk.ok());
    RestMesh mesh;
    mesh.positions.assign(3u, Vec3{10.0f, 0.0f, 0.0f});
    mesh.normals.assign(3u, Vec3{0.0f, 0.0f, 1.0f});
    mesh.skinIndices.assign(12u, 0u);
    mesh.skinWeights = {1, 0, 0, 0, 0.5f, 0.5f, 0, 0, 0.25f, 0.25f, 0.25f, 0.25f};
    const NsdAsset asset = plainAsset(sk.value(), mesh, SkinningMethod::Linear, {0u});
    const auto create = [&] {
        return vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, mesh.view()).status();
    };
    CHECK(create().ok());
    for (const float bad : {0.15f, std::nanf(""), std::numeric_limits<float>::infinity()}) {
        CAPTURE(bad);
        mesh.skinWeights[11] = bad;
        CHECK(create().code == StatusCode::InvalidArgument);
    }
}

TEST_CASE("vk session: 8 influences per vertex, in the four passes (A1)") {
    CYNSD_REQUIRE_HOST();
    // Positions, normals, tangents (40 bytes) and previous positions (12 bytes) of one instance.
    const auto deform = [&](const NsdAsset& asset, const RestMesh& mesh, const Skeleton& sk, const Pose& now,
                            const Pose& before, bool previous) {
        const uint32_t v = mesh.vertexCount();
        vk::VkNsdSessionCreateInfo ci;
        ci.maxInstances = 2u;
        ci.previousPositions = previous;
        auto s = vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), asset, mesh.view(), ci);
        REQUIRE_MESSAGE(s.ok(), s.status().message);
        auto out = hostBuffer(*h, uint64_t(v) * 52u);
        vk::InstanceOutput o{out.slice(0u, uint64_t(v) * 40u)};
        vk::VertexLayout layout = interleavedLayout();
        std::vector<Mat3x4> skin(sk.boneCount());
        s.value().beginFrame(0u);
        REQUIRE(sk.computeSkinningMatrices(now, skin).ok());
        REQUIRE(s.value().setInstancePose(0u, now.localRotations, skin).ok());
        if (previous) {
            REQUIRE(sk.computeSkinningMatrices(before, skin).ok());
            REQUIRE(s.value().setInstancePreviousPose(0u, before.localRotations, skin).ok());
            o.previousPositions = out.slice(uint64_t(v) * 40u, uint64_t(v) * 12u);
            layout.previousStride = 12u;
        }
        Status rec = Status::success();
        REQUIRE(h->submitAndWait([&](VkCommandBuffer cmd) {
                      rec = s.value().recordDeform(cmd, 1u, {&o, 1u}, layout);
                      s.value().recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                  }).ok());
        REQUIRE_MESSAGE(rec.ok(), rec.message);
        std::pair<Deformed, std::vector<Vec3>> r;
        r.first = unpackInterleaved(download<float>(out, size_t(v) * 10u), v);
        if (previous) {
            r.second = download<Vec3>(out, v, uint64_t(v) * 40u);
        }
        return r;
    };
    const auto maxGap = [](std::span<const Vec3> a, std::span<const Vec3> b) {
        float d = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            d = std::max(d, distance(a[i], b[i]));
        }
        return d;
    };

    // 8 different bones per vertex, skinning alone: the GPU equals the CPU.
    const EightBoneRig e = eightBoneRig(1000u);
    for (const SkinningMethod m : {SkinningMethod::Linear, SkinningMethod::DualQuaternion}) {
        const NsdAsset asset = plainAsset(e.skeleton, e.mesh, m, e.activeBones);
        std::vector<Vec3> p(1000u), n(1000u), before(1000u);
        std::vector<Vec4> t(1000u);
        std::vector<Mat3x4> skin(e.skeleton.boneCount());
        REQUIRE(e.skeleton.computeSkinningMatrices(e.poses[1], skin).ok());
        REQUIRE(skinMesh(m, e.mesh.view(), {}, {}, skin, DeformOutput{before, {}, {}}).ok());
        REQUIRE(e.skeleton.computeSkinningMatrices(e.poses[0], skin).ok());
        REQUIRE(skinMesh(m, e.mesh.view(), {}, {}, skin, DeformOutput{p, n, t}).ok());
        for (const bool previous : {false, true}) {
            CAPTURE(int(m));
            CAPTURE(previous);
            const auto d = deform(asset, e.mesh, e.skeleton, e.poses[0], e.poses[1], previous);
            const MaxDiff gap = compare(d.first, p, n, t);
            const float gapBefore = previous ? maxGap(d.second, before) : 0.0f;
            std::printf("[vk 8 influences] %s%s: |GPU - CPU| %.2e (normals %.2e, tangents %.2e, previous %.2e)\n",
                        m == SkinningMethod::Linear ? "LBS" : "DQS", previous ? " + previous" : "", double(gap.pos),
                        double(gap.nrm), double(gap.tan), double(gapBefore));
            CHECK(gap.pos < 1e-3f);
            CHECK(gap.nrm < 1e-3f);
            CHECK(gap.tan < 1e-3f);
            CHECK(gapBefore < 1e-3f);
        }
    }

    // Baked characters, both modes: 8 influences that make the same skinning as 4.
    const ArmRig& r = smallRig();
    const Pose now = armPose(r, strongPose(), someRootTransform());
    const Pose before = r.skeleton.restPose();
    for (const DeformerMode mode : {DeformerMode::NeuralPca, DeformerMode::PerVertexResidual}) {
        const bool pca = mode == DeformerMode::NeuralPca;
        const NsdAsset& asset = bakeSmall(mode, pca ? SkinningMethod::DualQuaternion : SkinningMethod::Linear, pca);
        for (const bool previous : {false, true}) {
            CAPTURE(int(mode));
            CAPTURE(previous);
            const auto four = deform(asset, r.mesh, r.skeleton, now, before, previous);
            const auto wide = deform(asset, withEightInfluences(r.mesh, false), r.skeleton, now, before, previous);
            const auto halves = deform(asset, withEightInfluences(r.mesh, true), r.skeleton, now, before, previous);
            for (const auto* d : {&wide, &halves}) {
                const MaxDiff gap = compare(d->first, four.first.positions, four.first.normals, four.first.tangents);
                CHECK(gap.pos < 2e-4f);
                CHECK(gap.nrm < 1e-4f);
                CHECK(gap.tan < 1e-4f);
                CHECK((d->second.size() == four.second.size() && maxGap(d->second, four.second) < 2e-4f));
            }
        }
    }

    // Neither 4 nor 8 influences.
    RestMesh six = r.mesh;
    six.skinIndices.assign(size_t(six.vertexCount()) * 6u, 0u);
    six.skinWeights.assign(size_t(six.vertexCount()) * 6u, 1.0f / 6.0f);
    const NsdAsset plain = plainAsset(r.skeleton, r.mesh, SkinningMethod::Linear, {1u});
    CHECK(vk::VkNsdSession::create(h->ctx(), h->queue(), h->commandPool(), plain, six.view()).status().code ==
          StatusCode::InvalidArgument);
}
