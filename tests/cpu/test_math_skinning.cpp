// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/skinning.hpp"

#include <cmath>
#include <vector>

using namespace cynsd;
using namespace cynsd_test;

namespace {

float maxDist(std::span<const Vec3> a, std::span<const Vec3> b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, distance(a[i], b[i]));
    }
    return m;
}

} // namespace

TEST_CASE("math: quaternion, matrix and dual-quaternion consistency") {
    const Quat q = normalize(quatFromAxisAngle(Vec3{1.0f, 2.0f, -0.5f}, 0.9f));
    const Vec3 t{3.0f, -4.0f, 7.5f};
    const Mat3x4 m = mat3x4FromRT(q, t);
    const Vec3 p{0.25f, -1.5f, 2.0f};
    const Vec3 viaQ = rotate(q, p) + t;
    const Vec3 viaM = transformPoint(m, p);
    CHECK(distance(viaQ, viaM) < 1e-5f);

    const Mat3x4 inv = inverseAffine(m);
    CHECK(distance(transformPoint(inv, viaM), p) < 1e-5f);

    const DualQuat d = dualQuatFromMat3x4(m);
    CHECK(distance(dualQuatTranslation(d), t) < 1e-4f);
    const Quat back = rotationOf(m);
    CHECK(std::fabs(std::fabs(dot(back, q)) - 1.0f) < 1e-5f);

    float f[6];
    rotationTo6D(Quat{}, f);
    for (float x : f) {
        CHECK(x == doctest::Approx(0.0f));
    }
    rotationTo6D(q, f);
    float n = 0.0f;
    for (float x : f) {
        n += x * x;
    }
    CHECK(n > 0.01f);
}

TEST_CASE("skinning: rest pose is the identity for LBS and DQS") {
    auto rig = buildArmRig(ArmRigSettings{2000u, true, 0.3f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    std::vector<Mat3x4> skin(r.skeleton.boneCount());
    REQUIRE(r.skeleton.computeSkinningMatrices(r.skeleton.restPose(), skin).ok());
    std::vector<Vec3> p(r.mesh.vertexCount());
    std::vector<Vec3> n(r.mesh.vertexCount());
    for (SkinningMethod m : {SkinningMethod::Linear, SkinningMethod::DualQuaternion}) {
        REQUIRE(skinMesh(m, r.mesh.view(), {}, {}, skin, DeformOutput{p, n, {}}).ok());
        CHECK(maxDist(p, r.mesh.positions) < 1e-4f);
        CHECK(maxDist(n, r.mesh.normals) < 1e-4f);
    }
}

TEST_CASE("skinning: global rigid motion commutes with LBS and DQS") {
    auto rig = buildArmRig(ArmRigSettings{2000u, true, 0.3f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    const Mat3x4 root = someRootTransform();
    const Pose pose = armPose(r, strongPose());
    const Pose moved = armPose(r, strongPose(), root);
    std::vector<Mat3x4> s0(4), s1(4);
    REQUIRE(r.skeleton.computeSkinningMatrices(pose, s0).ok());
    REQUIRE(r.skeleton.computeSkinningMatrices(moved, s1).ok());
    const uint32_t v = r.mesh.vertexCount();
    std::vector<Vec3> a(v), b(v);
    for (SkinningMethod m : {SkinningMethod::Linear, SkinningMethod::DualQuaternion}) {
        REQUIRE(skinMesh(m, r.mesh.view(), {}, {}, s0, DeformOutput{a, {}, {}}).ok());
        REQUIRE(skinMesh(m, r.mesh.view(), {}, {}, s1, DeformOutput{b, {}, {}}).ok());
        for (auto& x : a) {
            x = transformPoint(root, x);
        }
        CHECK(maxDist(a, b) < 2e-3f);
    }
}

TEST_CASE("skinning: rest-space deltas invert skinning exactly") {
    auto rig = buildArmRig(ArmRigSettings{2000u, true, 0.3f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    const uint32_t v = r.mesh.vertexCount();
    const Pose pose = armPose(r, strongPose(), someRootTransform());
    std::vector<Vec3> gtP(v), gtN(v);
    REQUIRE(referenceDeform(r, pose, gtP, gtN).ok());
    std::vector<Mat3x4> skin(4);
    REQUIRE(r.skeleton.computeSkinningMatrices(pose, skin).ok());
    for (SkinningMethod m : {SkinningMethod::Linear, SkinningMethod::DualQuaternion}) {
        std::vector<Vec3> dp(v), dn(v), p(v), n(v);
        REQUIRE(restSpaceDeltas(m, r.mesh.view(), skin, gtP, gtN, dp, dn).ok());
        REQUIRE(skinMesh(m, r.mesh.view(), dp, dn, skin, DeformOutput{p, n, {}}).ok());
        CHECK(maxDist(p, gtP) < 5e-3f); // cm, float32 round trip through 100+ cm translations
        CHECK(maxDist(n, gtN) < 1e-3f);
    }
}

TEST_CASE("skinning: an influence without weight does not decide the signs of a DQS blend (B1)") {
    const float deg = kPi / 180.0f;
    const Vec3 z{0.0f, 0.0f, 1.0f};
    const Mat3x4 skin[3] = {mat3x4FromRT(quatFromAxisAngle(z, 175.0f * deg), Vec3{}),
                            mat3x4FromRT(quatFromAxisAngle(z, -4.0f * deg), Vec3{}),
                            mat3x4FromRT(quatFromAxisAngle(z, -6.0f * deg), Vec3{})};
    DualQuat dqs[3];
    computeDualQuats(skin, dqs);
    const Vec3 p{10.0f, 0.0f, 0.0f};
    const Vec3 expected{10.0f * std::cos(5.0f * deg), -10.0f * std::sin(5.0f * deg), 0.0f};

    // The order of the influences and the bones of the unused ones do not matter.
    struct Case {
        uint32_t idx[4];
        float w[4];
    };
    for (const Case& c : {Case{{0u, 1u, 2u, 0u}, {0.0f, 0.5f, 0.5f, 0.0f}}, Case{{1u, 2u, 0u, 0u}, {0.5f, 0.5f, 0.0f, 0.0f}},
                          Case{{0u, 0u, 2u, 1u}, {0.0f, 0.0f, 0.5f, 0.5f}}}) {
        const Mat3x4 m = vertexTransform(SkinningMethod::DualQuaternion, c.idx, c.w, skin, dqs);
        CHECK(distance(transformPoint(m, p), expected) < 1e-4f);
    }

    // A bone that barely counts does not decide either: 1 % of bone 0 moves the point by a little,
    // wherever it is listed.
    const uint32_t first[4] = {0u, 1u, 2u, 0u};
    const float firstW[4] = {0.01f, 0.495f, 0.495f, 0.0f};
    const uint32_t last[4] = {1u, 2u, 0u, 0u};
    const float lastW[4] = {0.495f, 0.495f, 0.01f, 0.0f};
    const Vec3 a = transformPoint(vertexTransform(SkinningMethod::DualQuaternion, first, firstW, skin, dqs), p);
    const Vec3 b = transformPoint(vertexTransform(SkinningMethod::DualQuaternion, last, lastW, skin, dqs), p);
    CHECK(distance(a, b) < 1e-4f);
    CHECK(distance(a, expected) < 0.5f);
}

TEST_CASE("skeleton: pose features are zero at rest and ignore the root") {
    auto rig = buildArmRig(ArmRigSettings{2000u, true, 0.3f, 1.0f, true});
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    std::vector<float> f0(18), f1(18), f2(18);
    REQUIRE(computePoseFeatures(r.skeleton, r.activeBones, r.skeleton.restPose().localRotations, f0).ok());
    for (float x : f0) {
        CHECK(std::fabs(x) < 1e-6f);
    }
    REQUIRE(computePoseFeatures(r.skeleton, r.activeBones, armPose(r, strongPose()).localRotations, f1).ok());
    REQUIRE(computePoseFeatures(r.skeleton, r.activeBones,
                                armPose(r, strongPose(), someRootTransform()).localRotations, f2).ok());
    for (size_t i = 0; i < f1.size(); ++i) {
        CHECK(f1[i] == doctest::Approx(f2[i]));
    }
}
