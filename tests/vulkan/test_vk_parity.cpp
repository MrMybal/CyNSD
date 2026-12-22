// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// CPU / GPU parity of the deformation (cynsd_deform.slang, cynsd_residual.slang) and of the full
// pipeline (CyNNL MLP batch on the GPU), single and multi-instance.

#include "vk_test_helpers.hpp"

#include "cynsd/core/skinning.hpp"

#include "cynnl/core/parity.hpp"

#include <cmath>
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

NsdAsset bakeSmall(DeformerMode mode, SkinningMethod skinning, bool sparse) {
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
    return std::move(res.value().asset);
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
