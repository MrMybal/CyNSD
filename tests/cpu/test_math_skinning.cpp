// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/skinning.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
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

TEST_CASE("skeleton: a rest pose that is not finite is refused (B4)") {
    const float nan = std::nanf("");
    const float inf = std::numeric_limits<float>::infinity();
    const auto create = [](Vec3 t, Quat q) {
        return Skeleton::create({{"root", -1, Vec3{}, Quat{}}, {"child", 0, t, q}}).status();
    };
    CHECK(create(Vec3{1.0f, 2.0f, 3.0f}, Quat{}).ok());
    for (const float bad : {nan, inf, -inf}) {
        CAPTURE(bad);
        for (const Quat q : {Quat{bad, 0, 0, 1}, Quat{0, bad, 0, 1}, Quat{0, 0, bad, 1}, Quat{0, 0, 0, bad}}) {
            CHECK(create(Vec3{}, q).code == StatusCode::InvalidArgument);
        }
        for (const Vec3 t : {Vec3{bad, 0, 0}, Vec3{0, bad, 0}, Vec3{0, 0, bad}}) {
            CHECK(create(t, Quat{}).code == StatusCode::InvalidArgument);
        }
    }
    CHECK(create(Vec3{}, Quat{0, 0, 0, 0.9f}).code == StatusCode::InvalidArgument); // as before
}

TEST_CASE("skinning: weights that are not finite or whose sum is not 1 are refused (B4)") {
    const float nan = std::nanf("");
    const float inf = std::numeric_limits<float>::infinity();
    const float third = 1.0f / 3.0f;
    RestMesh mesh;
    mesh.positions.assign(5u, Vec3{100.0f, 0.0f, 0.0f});
    mesh.normals.assign(5u, Vec3{0.0f, 0.0f, 1.0f});
    mesh.skinIndices.assign(20u, 0u);
    for (uint32_t v = 0; v < 5u; ++v) {
        mesh.skinWeights.insert(mesh.skinWeights.end(), {third, third, third, 0.0f});
    }
    const std::vector<Mat3x4> skin(1u); // identity: the mesh must stay where it is
    std::vector<Vec3> out(5u);
    DeformOutput o;
    o.positions = out;
    const auto skinned = [&](SkinningMethod m) { return skinMesh(m, mesh.view(), {}, {}, skin, o); };

    using W = std::array<float, 4>;
    for (const SkinningMethod m : {SkinningMethod::Linear, SkinningMethod::DualQuaternion}) {
        CHECK(skinned(m).ok());
        for (const W& bad : {W{0.5f, 0.4f, 0, 0}, W{0.6f, 0.6f, 0, 0}, W{0, 0, 0, 0}, W{nan, 1, 0, 0}, W{0, 0, 0, nan},
                             W{inf, 0, 0, 0}, W{inf, -inf, 1, 0}}) {
            CAPTURE(bad[0]);
            CAPTURE(bad[1]);
            const RestMesh good = mesh;
            std::copy(bad.begin(), bad.end(), &mesh.skinWeights[4u * 3u]);
            const Status st = skinned(m);
            CHECK(st.code == StatusCode::InvalidArgument); // it was: 0.9 -> the vertex 10 units nearer to the origin
            CHECK(st.message.find("vertex 3") != std::string::npos);
            std::vector<Vec3> dp(5u);
            CHECK(restSpaceDeltas(m, mesh.view(), skin, mesh.positions, {}, dp, {}).code == StatusCode::InvalidArgument);
            mesh = good;
        }
    }
}

TEST_CASE("skinning: normalizeSkinWeights repairs the weights of a host, or changes nothing (B4)") {
    // 8-bit weights, and weights cut from 8 to 4 influences.
    std::vector<float> w = {127.0f / 255.0f, 127.0f / 255.0f, 0.0f, 0.0f, 0.3f, 0.3f, 0.2f, 0.1f, 1.0f, 0.0f, 0.0f, 0.0f};
    CHECK(!checkSkinWeights(w).ok());
    REQUIRE(normalizeSkinWeights(w).ok());
    CHECK(checkSkinWeights(w).ok());
    CHECK(w[0] == 0.5f);
    CHECK(w[4] == doctest::Approx(1.0 / 3.0));
    CHECK(w[7] == doctest::Approx(1.0 / 9.0));
    CHECK(w[8] == 1.0f);
    for (const float bad : {std::nanf(""), std::numeric_limits<float>::infinity(), -0.3f}) {
        CAPTURE(bad);
        std::vector<float> v = {0.5f, 0.4f, 0.0f, 0.0f, 0.3f, bad, 0.0f, 0.0f};
        const std::vector<float> before = v;
        CHECK(normalizeSkinWeights(v).code == StatusCode::InvalidArgument);
        CHECK(std::equal(v.begin(), v.begin() + 5, before.begin()));
    }
    CHECK(!checkSkinWeights(std::span<const float>(w).first(5)).ok());
    CHECK(checkSkinWeights({}).ok());
}
