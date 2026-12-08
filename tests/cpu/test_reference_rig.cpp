// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynsd/core/mesh_utils.hpp"
#include "cynsd/core/skinning.hpp"

#include <cmath>
#include <vector>

using namespace cynsd;
using namespace cynsd_test;

TEST_CASE("reference rig: generator sizes, closed body and rest-pose identity") {
    for (uint32_t target : {10000u, 50000u}) {
        auto rig = buildArmRig(ArmRigSettings{target, true, 0.3f, 1.0f, true});
        REQUIRE(rig.ok());
        const ArmRig& r = rig.value();
        const double ratio = double(r.mesh.vertexCount()) / target;
        CHECK(ratio > 0.85);
        CHECK(ratio < 1.15);
        const double vol = signedVolume(r.mesh.positions, r.bodyIndices());
        CHECK(vol > 1000.0); // cm^3, outward oriented
        if (target == 10000u) {
            std::vector<Vec3> p(r.mesh.vertexCount()), n(r.mesh.vertexCount());
            REQUIRE(referenceDeform(r, r.skeleton.restPose(), p, n).ok());
            float m = 0.0f;
            for (uint32_t i = 0; i < r.mesh.vertexCount(); ++i) {
                m = std::max(m, distance(p[i], r.mesh.positions[i]));
            }
            CHECK(m < 1e-4f);
        }
    }
}

TEST_CASE("reference rig: ground truth is invariant to global rigid motion") {
    auto rig = buildArmRig(ArmRigSettings{4000u, true, 0.3f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    const uint32_t v = r.mesh.vertexCount();
    const Mat3x4 root = someRootTransform();
    std::vector<Vec3> a(v), b(v);
    REQUIRE(referenceDeform(r, armPose(r, strongPose()), a, {}).ok());
    REQUIRE(referenceDeform(r, armPose(r, strongPose(), root), b, {}).ok());
    float m = 0.0f;
    for (uint32_t i = 0; i < v; ++i) {
        m = std::max(m, distance(transformPoint(root, a[i]), b[i]));
    }
    CHECK(m < 2e-3f);
}

TEST_CASE("reference rig: exact volume preservation vs LBS / DQS collapse") {
    // No biceps bulge: the reference deformer must keep the body volume.
    auto rig = buildArmRig(ArmRigSettings{20000u, true, 0.0f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    const uint32_t v = r.mesh.vertexCount();
    const double rest = signedVolume(r.mesh.positions, r.bodyIndices());
    std::vector<Vec3> gt(v), lbs(v), dqs(v);
    std::vector<Mat3x4> skin(4);
    cynnl::Rng rng(77u);
    double worstGt = 0.0;
    double meanLbs = 0.0;
    double meanDqs = 0.0;
    const int n = 12;
    for (int k = 0; k < n; ++k) {
        ArmPoseParams p = randomArmPoseParams(rng);
        if (k == 0) {
            p = strongPose();
        }
        const Pose pose = armPose(r, p);
        REQUIRE(referenceDeform(r, pose, gt, {}).ok());
        REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
        REQUIRE(skinMesh(SkinningMethod::Linear, r.mesh.view(), {}, {}, skin, DeformOutput{lbs, {}, {}}).ok());
        REQUIRE(skinMesh(SkinningMethod::DualQuaternion, r.mesh.view(), {}, {}, skin, DeformOutput{dqs, {}, {}}).ok());
        const double vg = signedVolume(gt, r.bodyIndices());
        const double vl = signedVolume(lbs, r.bodyIndices());
        const double vd = signedVolume(dqs, r.bodyIndices());
        worstGt = std::max(worstGt, std::fabs(vg - rest) / rest);
        meanLbs += std::fabs(vl - rest) / rest / n;
        meanDqs += std::fabs(vd - rest) / rest / n;
    }
    std::printf("[volume] reference worst %.4f %%, LBS mean %.4f %%, DQS mean %.4f %%\n", 100.0 * worstGt,
                100.0 * meanLbs, 100.0 * meanDqs);
    CHECK(worstGt < 0.002);          // < 0.2 % (mesh discretisation only)
    CHECK(meanLbs > 5.0 * worstGt);  // LBS loses volume at the joints
}

TEST_CASE("reference rig: candy-wrapper — twisted wrist collapses under LBS only") {
    auto rig = buildArmRig(ArmRigSettings{20000u, false, 0.0f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    const uint32_t v = r.mesh.vertexCount();
    ArmPoseParams p;
    p.wristTwist = 85.0f * kPi / 180.0f;
    const Pose pose = armPose(r, p);
    std::vector<Vec3> gt(v), lbs(v);
    std::vector<Mat3x4> skin(4);
    REQUIRE(referenceDeform(r, pose, gt, {}).ok());
    REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
    REQUIRE(skinMesh(SkinningMethod::Linear, r.mesh.view(), {}, {}, skin, DeformOutput{lbs, {}, {}}).ok());
    // Smallest distance to the arm axis around the wrist (x in [52, 60]) relative to rest.
    double worstLbs = 1.0;
    double worstGt = 1.0;
    for (uint32_t i = 0; i < v; ++i) {
        if (r.layer[i] != ArmLayer::BodyTube || r.axial[i] < 52.0f || r.axial[i] > 60.0f) {
            continue;
        }
        const double rest = std::hypot(r.mesh.positions[i].y, r.mesh.positions[i].z);
        worstLbs = std::min(worstLbs, std::hypot(lbs[i].y, lbs[i].z) / rest);
        worstGt = std::min(worstGt, std::hypot(gt[i].y, gt[i].z) / rest);
    }
    std::printf("[candy-wrapper] min radius ratio at the wrist: LBS %.3f, reference %.3f\n", worstLbs, worstGt);
    CHECK(worstLbs < 0.85);
    CHECK(worstGt > 0.97);
}
