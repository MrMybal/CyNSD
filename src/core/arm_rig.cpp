// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/arm_rig.hpp"

#include "cynsd/core/math.hpp"
#include "cynsd/core/mesh_utils.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <new>

namespace cynsd {

namespace {

constexpr float kXStart = -24.0f;
constexpr float kXEnd = 74.0f;
constexpr std::array<float, 3> kJointX = {0.0f, 30.0f, 56.0f};
constexpr std::array<float, 3> kJointH = {7.0f, 6.0f, 5.0f};
constexpr float kSleeveStart = 4.0f;
constexpr float kSleeveEnd = 50.0f;
constexpr float kSleeveGap = 0.9f;
constexpr float kDeg = kPi / 180.0f;

struct RadiusKnot {
    float x;
    float r;
};
constexpr std::array<RadiusKnot, 17> kRadius = {{{-24.0f, 12.5f}, {-16.0f, 14.0f}, {-8.0f, 13.0f}, {-2.0f, 9.0f},
                                                 {3.0f, 6.6f},    {10.0f, 5.7f},   {18.0f, 5.3f},  {25.0f, 4.5f},
                                                 {30.0f, 4.2f},   {35.0f, 4.7f},   {43.0f, 4.2f},  {51.0f, 3.2f},
                                                 {56.0f, 2.8f},   {61.0f, 3.0f},   {67.0f, 3.2f},  {72.0f, 2.6f},
                                                 {74.0f, 2.2f}}};

// Catmull-Rom (non-uniform knots, finite-difference tangents) through the radius knots.
float radiusProfile(float x) {
    const size_t n = kRadius.size();
    if (x <= kRadius[0].x) {
        return kRadius[0].r;
    }
    if (x >= kRadius[n - 1].x) {
        return kRadius[n - 1].r;
    }
    size_t i = 0;
    while (i + 1 < n && kRadius[i + 1].x < x) {
        ++i;
    }
    const RadiusKnot a = kRadius[i];
    const RadiusKnot b = kRadius[i + 1];
    auto slope = [&](size_t k) {
        if (k == 0) {
            return (kRadius[1].r - kRadius[0].r) / (kRadius[1].x - kRadius[0].x);
        }
        if (k == n - 1) {
            return (kRadius[n - 1].r - kRadius[n - 2].r) / (kRadius[n - 1].x - kRadius[n - 2].x);
        }
        return (kRadius[k + 1].r - kRadius[k - 1].r) / (kRadius[k + 1].x - kRadius[k - 1].x);
    };
    const float h = b.x - a.x;
    const float t = (x - a.x) / h;
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
    const float h10 = t3 - 2.0f * t2 + t;
    const float h01 = -2.0f * t3 + 3.0f * t2;
    const float h11 = t3 - t2;
    return h00 * a.r + h10 * h * slope(i) + h01 * b.r + h11 * h * slope(i + 1);
}

float jointFraction(uint32_t j, float x) {
    return smoothstep01((x - (kJointX[j] - kJointH[j])) / (2.0f * kJointH[j]));
}

void skinWeightsAt(float x, float w[4]) {
    const float t0 = jointFraction(0, x);
    const float t1 = jointFraction(1, x);
    const float t2 = jointFraction(2, x);
    w[0] = 1.0f - t0;
    w[1] = t0 * (1.0f - t1);
    w[2] = t1 * (1.0f - t2);
    w[3] = t2;
}

float window(float x, float a, float b) {
    if (x <= a || x >= b) {
        return 0.0f;
    }
    const float s = std::sin(kPi * (x - a) / (b - a));
    return s * s;
}

Quat quatPow(Quat q, float a) { return slerp(Quat{}, q, a); }

// Per-pose quantities of the reference deformer.
struct PoseFrames {
    std::array<Mat3x4, 4> skin{};
    std::array<Quat, 4> rot{};
    std::array<Vec3, 4> dir{};
    Quat swing1{};
    Quat twist1{};
    Quat twist3{};
    float flex = 0.0f;     // elbow flexion, normalised [0, 1]
    Vec3 elbowInside{};    // inner side of the elbow bend
    float abduction = 0.0f; // shoulder bend, normalised [0, 1]
    Vec3 shoulderInside{};
    float twist = 0.0f;    // wrist twist, normalised [-1, 1]
};

Status computeFrames(const ArmRig& rig, const Pose& pose, PoseFrames& f) {
    std::array<Mat3x4, 4> globals{};
    if (auto st = rig.skeleton.computeGlobals(pose, globals); !st.ok()) {
        return st;
    }
    const auto invBind = rig.skeleton.inverseBindMatrices();
    for (int b = 0; b < 4; ++b) {
        f.skin[size_t(b)] = globals[size_t(b)] * invBind[size_t(b)];
        f.rot[size_t(b)] = rotationOf(globals[size_t(b)]);
        f.dir[size_t(b)] = normalize(transformVector(globals[size_t(b)], Vec3{1.0f, 0.0f, 0.0f}));
    }
    const auto& bones = rig.skeleton.bones();
    const Vec3 ex{1.0f, 0.0f, 0.0f};
    const Quat q1 = conjugate(bones[1].restRotation) * normalize(pose.localRotations[1]);
    const Quat q3 = conjugate(bones[3].restRotation) * normalize(pose.localRotations[3]);
    f.twist1 = twistAround(q1, ex);
    f.swing1 = normalize(q1 * conjugate(f.twist1));
    f.twist3 = twistAround(q3, ex);

    const float flexAngle = std::acos(std::clamp(dot(f.dir[1], f.dir[2]), -1.0f, 1.0f));
    f.flex = std::clamp(flexAngle / (135.0f * kDeg), 0.0f, 1.0f);
    f.elbowInside = normalizeOr(f.dir[2] - f.dir[1], rotate(f.rot[1], Vec3{0.0f, 1.0f, 0.0f}));
    const float shAngle = std::acos(std::clamp(dot(f.dir[0], f.dir[1]), -1.0f, 1.0f));
    f.abduction = std::clamp(shAngle / (80.0f * kDeg), 0.0f, 1.0f);
    f.shoulderInside = normalizeOr(f.dir[1] - f.dir[0], rotate(f.rot[0], Vec3{0.0f, 1.0f, 0.0f}));
    f.twist = std::clamp(twistAngle(f.twist3, ex) / (85.0f * kDeg), -1.0f, 1.0f);
    return Status::success();
}

// Cross-section frame of bone b's rigid stretch at x (twist distributions).
Quat segmentFrame(const PoseFrames& f, uint32_t b, float x) {
    switch (b) {
    case 0:
        return f.rot[0];
    case 1:
        return normalize(f.rot[0] * f.swing1 * quatPow(f.twist1, smoothstep01(x / 16.0f)));
    case 2:
        return normalize(f.rot[2] * quatPow(f.twist3, smoothstep01((x - 33.0f) / (kJointX[2] - 33.0f))));
    default:
        return f.rot[3];
    }
}

struct Section {
    Vec3 center;
    Quat frame;
    float lambda;
};

Section sectionAt(const PoseFrames& f, float x) {
    for (uint32_t j = 0; j < 3; ++j) {
        const float h = kJointH[j];
        if (std::fabs(x - kJointX[j]) <= h) {
            const float u = (x - (kJointX[j] - h)) / (2.0f * h);
            const Vec3 p0 = transformPoint(f.skin[j], Vec3{kJointX[j] - h, 0.0f, 0.0f});
            const Vec3 p1 = transformPoint(f.skin[j], Vec3{kJointX[j], 0.0f, 0.0f});
            const Vec3 p2 = transformPoint(f.skin[j + 1], Vec3{kJointX[j] + h, 0.0f, 0.0f});
            const float a = (1.0f - u) * (1.0f - u);
            const float b = 2.0f * u * (1.0f - u);
            const float c = u * u;
            Section s;
            s.center = p0 * a + p1 * b + p2 * c;
            const Vec3 d = f.dir[j] * (1.0f - u) + f.dir[j + 1] * u;
            s.lambda = std::max(length(d), 1e-4f);
            const Vec3 tangent = d * (1.0f / s.lambda);
            const Quat q = slerp(segmentFrame(f, j, x), segmentFrame(f, j + 1, x), u);
            s.frame = normalize(quatFromTo(rotate(q, Vec3{1.0f, 0.0f, 0.0f}), tangent) * q);
            return s;
        }
    }
    uint32_t b = 0;
    for (uint32_t j = 0; j < 3; ++j) {
        if (x > kJointX[j]) {
            b = j + 1;
        }
    }
    Section s;
    s.center = transformPoint(f.skin[b], Vec3{x, 0.0f, 0.0f});
    s.frame = segmentFrame(f, b, x);
    s.lambda = 1.0f;
    return s;
}

} // namespace

Result<ArmRig> buildArmRig(const ArmRigSettings& settings) try {
    if (settings.targetVertices < 500u || settings.targetVertices > 4'000'000u) {
        return Status::error(StatusCode::InvalidArgument, "buildArmRig: targetVertices must be in [500, 4M]");
    }
    ArmRig rig;
    rig.settings = settings;

    std::vector<Bone> bones(4);
    bones[0] = Bone{"spine", -1, Vec3{-12.0f, 0.0f, 0.0f}, Quat{}};
    bones[1] = Bone{"upperarm", 0, Vec3{12.0f, 0.0f, 0.0f}, Quat{}};
    bones[2] = Bone{"forearm", 1, Vec3{kJointX[1] - kJointX[0], 0.0f, 0.0f}, Quat{}};
    bones[3] = Bone{"hand", 2, Vec3{kJointX[2] - kJointX[1], 0.0f, 0.0f}, Quat{}};
    auto sk = Skeleton::create(std::move(bones));
    if (!sk.ok()) {
        return sk.status();
    }
    rig.skeleton = std::move(sk.value());
    rig.activeBones = {1u, 2u, 3u};

    const float density = settings.sleeve ? 4.7f : 3.2f;
    const uint32_t nTheta = std::max(12u, static_cast<uint32_t>(std::lround(std::sqrt(settings.targetVertices / density))));
    const uint32_t nx = std::max(16u, static_cast<uint32_t>(std::lround(3.2f * float(nTheta))));
    const uint32_t ns = settings.sleeve
                            ? std::max(8u, static_cast<uint32_t>(std::lround(float(nx) * (kSleeveEnd - kSleeveStart) /
                                                                             (kXEnd - kXStart))))
                            : 0u;

    RestMesh& m = rig.mesh;
    auto addVertex = [&](float x, float theta, float r, ArmLayer layer) {
        const float rr = r + (layer == ArmLayer::Sleeve ? kSleeveGap : 0.0f);
        m.positions.push_back(Vec3{x, rr * std::cos(theta), rr * std::sin(theta)});
        rig.axial.push_back(x);
        rig.angle.push_back(theta);
        rig.radius.push_back(r);
        rig.layer.push_back(layer);
        float w[4];
        skinWeightsAt(x, w);
        for (uint32_t k = 0; k < 4; ++k) {
            m.skinIndices.push_back(k);
            m.skinWeights.push_back(w[k]);
        }
    };

    // Body tube rings + caps.
    for (uint32_t i = 0; i < nx; ++i) {
        const float x = kXStart + (kXEnd - kXStart) * float(i) / float(nx - 1u);
        const float r = radiusProfile(x);
        for (uint32_t j = 0; j < nTheta; ++j) {
            addVertex(x, 2.0f * kPi * float(j) / float(nTheta), r, ArmLayer::BodyTube);
        }
    }
    const uint32_t capStart = static_cast<uint32_t>(m.positions.size());
    addVertex(kXStart, 0.0f, 0.0f, ArmLayer::BodyCap);
    const uint32_t capEnd = static_cast<uint32_t>(m.positions.size());
    addVertex(kXEnd, 0.0f, 0.0f, ArmLayer::BodyCap);
    rig.bodyVertexCount = static_cast<uint32_t>(m.positions.size());

    auto ring = [&](uint32_t base, uint32_t i, uint32_t j) { return base + i * nTheta + (j % nTheta); };
    for (uint32_t i = 0; i + 1 < nx; ++i) {
        for (uint32_t j = 0; j < nTheta; ++j) {
            const uint32_t a = ring(0, i, j);
            const uint32_t b = ring(0, i, j + 1);
            const uint32_t c = ring(0, i + 1, j);
            const uint32_t d = ring(0, i + 1, j + 1);
            m.indices.insert(m.indices.end(), {a, b, c, b, d, c});
        }
    }
    for (uint32_t j = 0; j < nTheta; ++j) {
        m.indices.insert(m.indices.end(), {capStart, ring(0, 0, j + 1), ring(0, 0, j)});
        m.indices.insert(m.indices.end(), {capEnd, ring(0, nx - 1u, j), ring(0, nx - 1u, j + 1)});
    }
    rig.bodyIndexCount = static_cast<uint32_t>(m.indices.size());

    // Sleeve tube (open).
    if (settings.sleeve) {
        const uint32_t base = static_cast<uint32_t>(m.positions.size());
        for (uint32_t i = 0; i < ns; ++i) {
            const float x = kSleeveStart + (kSleeveEnd - kSleeveStart) * float(i) / float(ns - 1u);
            const float r = radiusProfile(x);
            for (uint32_t j = 0; j < nTheta; ++j) {
                addVertex(x, 2.0f * kPi * float(j) / float(nTheta), r, ArmLayer::Sleeve);
            }
        }
        for (uint32_t i = 0; i + 1 < ns; ++i) {
            for (uint32_t j = 0; j < nTheta; ++j) {
                const uint32_t a = ring(base, i, j);
                const uint32_t b = ring(base, i, j + 1);
                const uint32_t c = ring(base, i + 1, j);
                const uint32_t d = ring(base, i + 1, j + 1);
                m.indices.insert(m.indices.end(), {a, b, c, b, d, c});
            }
        }
    }

    m.normals.resize(m.positions.size());
    computeVertexNormals(m.positions, m.indices, m.normals);
    m.tangents.resize(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); ++i) {
        const Vec3 n = m.normals[i];
        // Tangent follows the arm axis; on the end caps (normal ~ +-x) fall back to +y.
        const Vec3 ref = std::fabs(n.x) < 0.9f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
        const Vec3 t = normalize(ref - n * dot(n, ref));
        m.tangents[i] = Vec4{t.x, t.y, t.z, 1.0f};
    }
    return rig;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "buildArmRig: out of memory");
}

Pose armPose(const ArmRig& rig, const ArmPoseParams& p, const Mat3x4& root) {
    const Vec3 ex{1.0f, 0.0f, 0.0f};
    const Vec3 ey{0.0f, 1.0f, 0.0f};
    const Vec3 ez{0.0f, 0.0f, 1.0f};
    Pose pose = rig.skeleton.restPose();
    pose.root = root;
    const auto& bones = rig.skeleton.bones();
    const Quat q1 = quatFromAxisAngle(ez, p.shoulderSwingZ) * quatFromAxisAngle(ey, p.shoulderSwingY) *
                    quatFromAxisAngle(ex, p.shoulderTwist);
    const Quat q2 = quatFromAxisAngle(ez, p.elbowFlex);
    const Quat q3 = quatFromAxisAngle(ez, p.wristFlex) * quatFromAxisAngle(ey, p.wristDeviation) *
                    quatFromAxisAngle(ex, p.wristTwist);
    pose.localRotations[1] = normalize(bones[1].restRotation * q1);
    pose.localRotations[2] = normalize(bones[2].restRotation * q2);
    pose.localRotations[3] = normalize(bones[3].restRotation * q3);
    return pose;
}

ArmPoseParams randomArmPoseParams(cynnl::Rng& rng) {
    ArmPoseParams p;
    p.shoulderSwingZ = rng.nextUniform(-50.0f, 70.0f) * kDeg;
    p.shoulderSwingY = rng.nextUniform(-40.0f, 60.0f) * kDeg;
    p.shoulderTwist = rng.nextUniform(-50.0f, 50.0f) * kDeg;
    p.elbowFlex = rng.nextUniform(0.0f, 135.0f) * kDeg;
    p.wristFlex = rng.nextUniform(-45.0f, 45.0f) * kDeg;
    p.wristDeviation = rng.nextUniform(-20.0f, 20.0f) * kDeg;
    p.wristTwist = rng.nextUniform(-85.0f, 85.0f) * kDeg;
    return p;
}

std::vector<Pose> generateArmPoses(const ArmRig& rig, uint32_t count, uint64_t seed, bool includeRest) {
    std::vector<Pose> poses;
    poses.reserve(count);
    cynnl::Rng rng(seed);
    for (uint32_t i = 0; i < count; ++i) {
        if (i == 0 && includeRest) {
            poses.push_back(rig.skeleton.restPose());
            continue;
        }
        poses.push_back(armPose(rig, randomArmPoseParams(rng)));
    }
    return poses;
}

Status referenceDeform(const ArmRig& rig, const Pose& pose, std::span<Vec3> positions, std::span<Vec3> normals) {
    const uint32_t v = rig.mesh.vertexCount();
    if (positions.size() != v || (!normals.empty() && normals.size() != v)) {
        return Status::error(StatusCode::InvalidArgument, "referenceDeform: output size mismatch");
    }
    PoseFrames f;
    if (auto st = computeFrames(rig, pose, f); !st.ok()) {
        return st;
    }
    const ArmRigSettings& cfg = rig.settings;
    cynnl::parallelFor(v, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            const float x = rig.axial[i];
            const float theta = rig.angle[i];
            const ArmLayer layer = rig.layer[i];
            const Section s = sectionAt(f, x);
            if (layer == ArmLayer::BodyCap) {
                positions[i] = s.center;
                continue;
            }
            const Vec3 rad = rotate(s.frame, Vec3{0.0f, std::cos(theta), std::sin(theta)});
            const float scaleR = cfg.volumePreservation ? 1.0f / std::sqrt(s.lambda) : 1.0f;
            float r = rig.radius[i] * scaleR;
            const float inner = 0.5f * (1.0f + dot(rad, f.elbowInside));
            r *= 1.0f + cfg.bicepsBulge * f.flex * window(x, 6.0f, 24.0f) * inner * inner;
            if (layer == ArmLayer::Sleeve) {
                const float amp = cfg.wrinkleAmplitude;
                float d = 0.55f * amp * f.flex * window(x, 22.0f, 40.0f) * inner *
                          std::sin(2.0f * kPi * (x - 22.0f) / 3.2f + 0.6f * std::sin(2.0f * theta));
                const float tp = std::max(f.twist, 0.0f);
                const float tn = std::max(-f.twist, 0.0f);
                const float k = 2.0f * kPi * x / 6.5f;
                d += 0.4f * amp * window(x, 34.0f, 50.0f) *
                     (tp * tp * std::sin(k + 3.0f * theta) + tn * tn * std::sin(k - 3.0f * theta));
                const float sh = 0.5f * (1.0f + dot(rad, f.shoulderInside));
                d += 0.5f * amp * f.abduction * window(x, 3.0f, 14.0f) * sh * sh *
                     std::sin(2.0f * kPi * (x - 3.0f) / 2.6f);
                r += kSleeveGap + d;
            }
            positions[i] = s.center + rad * r;
        }
    }, 256u);
    if (!normals.empty()) {
        computeVertexNormals(positions, rig.mesh.indices, normals);
    }
    return Status::success();
}

} // namespace cynsd
