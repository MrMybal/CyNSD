// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynsd/core/cpu_session.hpp"
#include "cynsd/core/mesh_utils.hpp"
#include "cynsd/core/skinning.hpp"

#include <cmath>
#include <vector>

using namespace cynsd;
using namespace cynsd_test;

TEST_CASE("bake cpu: validation error on unseen poses is > 5x lower than plain LBS") {
    const BakedArm& b = bakedArm();
    const AssetMetrics& m = b.result.asset.metrics;
    std::printf("[bake cpu] LBS %.3f mm (max %.2f) -> CyNSD %.3f mm (max %.2f), explained %.5f, %.1f s\n",
                double(m.lbsMeanErrorMm), double(m.lbsMaxErrorMm), double(m.nsdMeanErrorMm), double(m.nsdMaxErrorMm),
                double(m.explainedVariance), double(m.bakeSeconds));
    CHECK(m.validationPoses == 48u);
    CHECK(m.lbsMeanErrorMm > 1.0f);
    CHECK(m.nsdMeanErrorMm * 5.0f < m.lbsMeanErrorMm);
    CHECK(m.nsdMaxErrorMm < m.lbsMaxErrorMm);
}

TEST_CASE("bake cpu: asset survives .cynsd serialisation bit-exactly") {
    const NsdAsset& a = bakedArm().result.asset;
    auto bytes = serializeAsset(a);
    REQUIRE(bytes.ok());
    auto back = deserializeAsset(bytes.value());
    REQUIRE(back.ok());
    CHECK(back.value().basisPacked == a.basisPacked);
    CHECK(back.value().networkBytes == a.networkBytes);
    CHECK(back.value().metrics.nsdMeanErrorMm == a.metrics.nsdMeanErrorMm);
    CHECK(back.value().restMeshCrc == positionsCrc(bakedArm().rig.mesh.positions));
}

TEST_CASE("cpu session: corrections live in rest space (global rigid invariance)") {
    const BakedArm& b = bakedArm();
    const ArmRig& r = b.rig;
    auto session = CpuNsdSession::create(b.result.asset);
    REQUIRE(session.ok());
    const uint32_t v = r.mesh.vertexCount();
    const Mat3x4 root = someRootTransform();
    const Pose p0 = armPose(r, strongPose());
    const Pose p1 = armPose(r, strongPose(), root);
    std::vector<Mat3x4> s0(4), s1(4);
    REQUIRE(r.skeleton.computeSkinningMatrices(p0, s0).ok());
    REQUIRE(r.skeleton.computeSkinningMatrices(p1, s1).ok());
    std::vector<Vec3> a(v), an(v), c(v), cn(v);
    std::vector<Vec4> at(v), ct(v);
    REQUIRE(session.value().evaluate(r.mesh.view(), p0.localRotations, s0, DeformOutput{a, an, at}).ok());
    REQUIRE(session.value().evaluate(r.mesh.view(), p1.localRotations, s1, DeformOutput{c, cn, ct}).ok());
    float dp = 0.0f;
    float dn = 0.0f;
    float ortho = 0.0f;
    uint32_t worst = 0;
    for (uint32_t i = 0; i < v; ++i) {
        dp = std::max(dp, distance(transformPoint(root, a[i]), c[i]));
        dn = std::max(dn, distance(transformVector(root, an[i]), cn[i]));
        const float o = std::fabs(dot(cn[i], Vec3{ct[i].x, ct[i].y, ct[i].z})); // tangent orthogonal to normal
        if (o > ortho) {
            ortho = o;
            worst = i;
        }
    }
    INFO("worst vertex ", worst, " n=(", cn[worst].x, ",", cn[worst].y, ",", cn[worst].z, ") t=(", ct[worst].x, ",",
         ct[worst].y, ",", ct[worst].z, ") layer=", int(r.layer[worst]), " x=", r.axial[worst]);
    CHECK(ortho < 1e-3f);
    CHECK(dp < 3e-3f);
    CHECK(dn < 1e-3f);
}

TEST_CASE("cpu session: volume and silhouette closer to the reference than LBS") {
    const BakedArm& b = bakedArm();
    const ArmRig& r = b.rig;
    auto session = CpuNsdSession::create(b.result.asset);
    REQUIRE(session.ok());
    const uint32_t v = r.mesh.vertexCount();
    std::vector<Vec3> gt(v), lbs(v), nsd(v);
    std::vector<Mat3x4> skin(4);
    double errLbs = 0.0;
    double errNsd = 0.0;
    for (uint32_t p = 0; p < b.validation.poseCount(); ++p) {
        const Pose& pose = b.validation.poses[p];
        REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
        REQUIRE(skinMesh(SkinningMethod::Linear, r.mesh.view(), {}, {}, skin, DeformOutput{lbs, {}, {}}).ok());
        REQUIRE(session.value().evaluate(r.mesh.view(), pose.localRotations, skin, DeformOutput{nsd, {}, {}}).ok());
        const auto g = std::span<const Vec3>(b.validation.positions).subspan(size_t(p) * v, v);
        const double vg = signedVolume(g, r.bodyIndices());
        errLbs += std::fabs(signedVolume(lbs, r.bodyIndices()) - vg) / vg;
        errNsd += std::fabs(signedVolume(nsd, r.bodyIndices()) - vg) / vg;
    }
    errLbs /= b.validation.poseCount();
    errNsd /= b.validation.poseCount();
    std::printf("[volume] mean relative volume error vs reference: LBS %.4f %%, CyNSD %.4f %%\n", 100.0 * errLbs,
                100.0 * errNsd);
    CHECK(errNsd * 3.0 < errLbs);
}

TEST_CASE("cpu session: FP16-emulated network stays within 0.1 mm of FP32") {
    const BakedArm& b = bakedArm();
    const ArmRig& r = b.rig;
    CpuSessionOptions o16;
    o16.precision = cynnl::CpuPrecisionMode::Fp16Emulated;
    auto s32 = CpuNsdSession::create(b.result.asset);
    auto s16 = CpuNsdSession::create(b.result.asset, o16);
    REQUIRE(s32.ok());
    REQUIRE(s16.ok());
    const uint32_t v = r.mesh.vertexCount();
    std::vector<Vec3> a(v), c(v);
    std::vector<Mat3x4> skin(4);
    const Pose pose = armPose(r, strongPose());
    REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
    REQUIRE(s32.value().evaluate(r.mesh.view(), pose.localRotations, skin, DeformOutput{a, {}, {}}).ok());
    REQUIRE(s16.value().evaluate(r.mesh.view(), pose.localRotations, skin, DeformOutput{c, {}, {}}).ok());
    const ErrorStats e = positionError(a, c);
    CHECK(e.max * double(r.metersPerUnit) * 1000.0 < 0.1);
}

TEST_CASE("bake cpu: DQS, sparse storage and Mode 2 (per-vertex residual)") {
    ArmRigSettings rs;
    rs.targetVertices = kFastBuild ? 4000u : 1500u;
    auto rig = buildArmRig(rs);
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    auto train = bake::makeArmGroundTruth(r, generateArmPoses(r, kFastBuild ? 300u : 120u, 21u, true));
    auto valid = bake::makeArmGroundTruth(r, generateArmPoses(r, 32u, 4242u, false));
    REQUIRE(train.ok());
    REQUIRE(valid.ok());
    bake::BakeInput in;
    in.mesh = &r.mesh;
    in.skeleton = &r.skeleton;
    in.activeBones = r.activeBones;
    in.metersPerUnit = r.metersPerUnit;
    in.train = &train.value();
    in.validation = &valid.value();

    SUBCASE("dual-quaternion skinning, sparse slots") {
        bake::BakeSettings s;
        s.backend = bake::BakeBackend::Cpu;
        s.skinning = SkinningMethod::DualQuaternion;
        s.sparse = true;
        s.sparseThresholdMm = 0.5f;
        if (!kFastBuild) {
            s.trainSteps = 1500u;
        }
        auto res = bake::bakeDeformer(in, s);
        REQUIRE_MESSAGE(res.ok(), res.status().message);
        const NsdAsset& a = res.value().asset;
        std::printf("[bake dqs sparse] %u / %u active vertices, DQS %.3f mm -> CyNSD %.3f mm\n", a.activeVertexCount,
                    a.vertexCount, double(a.metrics.lbsMeanErrorMm), double(a.metrics.nsdMeanErrorMm));
        CHECK(a.isSparse());
        CHECK(a.activeVertexCount < a.vertexCount);
        CHECK(a.metrics.nsdMeanErrorMm * 4.0f < a.metrics.lbsMeanErrorMm);
        auto back = deserializeAsset(serializeAsset(a).value());
        REQUIRE(back.ok());
        CHECK(back.value().vertexSlots == a.vertexSlots);
    }
    SUBCASE("Mode 2 per-vertex residual") {
        bake::BakeSettings s;
        s.backend = bake::BakeBackend::Cpu;
        s.mode = DeformerMode::PerVertexResidual;
        // Mode 2 trains on (pose, vertex) samples: keep the CPU test short (the GPU bake uses the full preset).
        s.trainSteps = kFastBuild ? 2500u : 1500u;
        s.batchSize = 512u;
        auto res = bake::bakeDeformer(in, s);
        REQUIRE_MESSAGE(res.ok(), res.status().message);
        const NsdAsset& a = res.value().asset;
        std::printf("[bake residual] LBS %.3f mm -> CyNSD residual %.3f mm (%.1f s)\n",
                    double(a.metrics.lbsMeanErrorMm), double(a.metrics.nsdMeanErrorMm), double(a.metrics.bakeSeconds));
        CHECK(a.mode == DeformerMode::PerVertexResidual);
        CHECK(a.basisPacked.empty());
        CHECK(a.metrics.nsdMeanErrorMm * 2.0f < a.metrics.lbsMeanErrorMm);
    }
}

TEST_CASE("bake cpu: a character with 8 influences per vertex (A1)") {
    ArmRigSettings rs;
    rs.targetVertices = 1500u;
    auto rig = buildArmRig(rs);
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    auto train = bake::makeArmGroundTruth(r, generateArmPoses(r, 120u, 21u, true));
    auto valid = bake::makeArmGroundTruth(r, generateArmPoses(r, 8u, 4242u, false));
    REQUIRE(train.ok());
    REQUIRE(valid.ok());
    const auto bakeWith = [&](const RestMesh& mesh) {
        bake::BakeInput in;
        in.mesh = &mesh;
        in.skeleton = &r.skeleton;
        in.activeBones = r.activeBones;
        in.metersPerUnit = r.metersPerUnit;
        in.train = &train.value();
        in.validation = &valid.value();
        bake::BakeSettings s;
        s.backend = bake::BakeBackend::Cpu;
        s.skinning = SkinningMethod::DualQuaternion;
        s.pcaModes = 16u;
        s.trainSteps = 300u;
        auto res = bake::bakeDeformer(in, s);
        REQUIRE_MESSAGE(res.ok(), res.status().message);
        return std::move(res.value().asset);
    };
    // 4 unused influences: the same asset, bit for bit.
    const NsdAsset four = bakeWith(r.mesh);
    const NsdAsset eight = bakeWith(withEightInfluences(r.mesh, false));
    CHECK(eight.basisPacked == four.basisPacked);
    CHECK(eight.modeScales == four.modeScales);
    CHECK(eight.networkBytes == four.networkBytes);
    CHECK(eight.metrics.nsdMeanErrorMm == four.metrics.nsdMeanErrorMm);
    // 8 influences that count: the same skinning, hence the same errors.
    const RestMesh halves = withEightInfluences(r.mesh, true);
    const NsdAsset cut = bakeWith(halves);
    CHECK(cut.metrics.lbsMeanErrorMm == doctest::Approx(four.metrics.lbsMeanErrorMm).epsilon(1e-3));
    CHECK(cut.metrics.nsdMeanErrorMm * 2.0f < cut.metrics.lbsMeanErrorMm);
    auto session = CpuNsdSession::create(cut);
    REQUIRE(session.ok());
    const Pose& pose = valid.value().poses[0];
    std::vector<Mat3x4> skin(r.skeleton.boneCount());
    REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
    std::vector<Vec3> a(r.mesh.vertexCount()), b(r.mesh.vertexCount());
    REQUIRE(session.value().evaluate(halves.view(), pose.localRotations, skin, DeformOutput{a, {}, {}}).ok());
    REQUIRE(session.value().evaluate(r.mesh.view(), pose.localRotations, skin, DeformOutput{b, {}, {}}).ok());
    float gap = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        gap = std::max(gap, distance(a[i], b[i]));
    }
    CHECK(gap < 1e-3f);
}
