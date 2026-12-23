// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsd/bake/baker.hpp"
#include "cynsd/core/arm_rig.hpp"
#include "cynsd/core/math.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cynsd_test {

using namespace cynsd;

#ifdef NDEBUG
inline constexpr bool kFastBuild = true;
#else
inline constexpr bool kFastBuild = false; // Debug: smaller problems, same assertions
#endif

inline Mat3x4 someRootTransform() {
    const Quat q = normalize(quatFromAxisAngle(Vec3{0.3f, -0.8f, 0.5f}, 1.1f));
    return mat3x4FromRT(q, Vec3{37.0f, -12.5f, 80.0f});
}

inline ArmPoseParams strongPose() {
    ArmPoseParams p;
    p.shoulderSwingZ = 55.0f * kPi / 180.0f;
    p.shoulderSwingY = 35.0f * kPi / 180.0f;
    p.shoulderTwist = 40.0f * kPi / 180.0f;
    p.elbowFlex = 125.0f * kPi / 180.0f;
    p.wristFlex = 30.0f * kPi / 180.0f;
    p.wristDeviation = -15.0f * kPi / 180.0f;
    p.wristTwist = 80.0f * kPi / 180.0f;
    return p;
}

struct BakedArm {
    ArmRig rig;
    bake::GroundTruthSet validation;
    bake::BakeResult result;
};

// Mode 1 asset of the reference arm, baked once per test process on the CPU.
inline const BakedArm& bakedArm(SkinningMethod skinning = SkinningMethod::Linear) {
    static std::unique_ptr<BakedArm> cache[2];
    auto& slot = cache[skinning == SkinningMethod::Linear ? 0 : 1];
    if (slot) {
        return *slot;
    }
    auto b = std::make_unique<BakedArm>();
    ArmRigSettings rs;
    rs.targetVertices = kFastBuild ? 8000u : 3000u;
    auto rig = buildArmRig(rs);
    REQUIRE(rig.ok());
    b->rig = std::move(rig.value());
    const uint32_t trainPoses = kFastBuild ? 400u : 160u;
    auto train = bake::makeArmGroundTruth(b->rig, generateArmPoses(b->rig, trainPoses, 11u, true));
    auto valid = bake::makeArmGroundTruth(b->rig, generateArmPoses(b->rig, 48u, 99173u, false));
    REQUIRE(train.ok());
    REQUIRE(valid.ok());
    b->validation = std::move(valid.value());

    bake::BakeInput in;
    in.mesh = &b->rig.mesh;
    in.skeleton = &b->rig.skeleton;
    in.activeBones = b->rig.activeBones;
    in.metersPerUnit = b->rig.metersPerUnit;
    in.train = &train.value();
    in.validation = &b->validation;
    bake::BakeSettings s;
    s.backend = bake::BakeBackend::Cpu;
    s.skinning = skinning;
    s.pcaModes = 32u;
    s.preset = bake::BakePreset::Tiny;
    if (!kFastBuild) {
        s.trainSteps = 1500u;
    }
    s.log = [](const std::string& m) { std::printf("%s\n", m.c_str()); };
    auto res = bake::bakeDeformer(in, s);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    b->result = std::move(res.value());
    slot = std::move(b);
    return *slot;
}

// Asset without any correction (zero basis) for a mesh and a skeleton made by hand: the deformation is
// the skinning alone, whatever the network answers.
inline NsdAsset plainAsset(const Skeleton& skeleton, const RestMesh& mesh, SkinningMethod skinning,
                           std::vector<uint32_t> activeBones) {
    NsdAsset a;
    a.mode = DeformerMode::NeuralPca;
    a.skinning = skinning;
    a.vertexCount = mesh.vertexCount();
    a.activeVertexCount = a.vertexCount;
    a.restMeshCrc = positionsCrc(mesh.positions);
    a.skeleton = skeleton;
    a.activeBones = std::move(activeBones);
    a.modeCount = 16u;
    a.basisPacked.assign(size_t(a.modeCount + 1u) * a.activeVertexCount * 3u, 0u);
    a.modeScales.assign(size_t(a.modeCount + 1u) * 2u, 0.0f);
    auto net = cynnl::CpuNetwork::create(
        bake::networkConfigFor(a.mode, bake::BakePreset::Tiny, a.inputDim(), a.outputDim(), 1e-3f, 3u));
    REQUIRE(net.ok());
    auto bytes = cynnl::serializeNetwork(net.value());
    REQUIRE(bytes.ok());
    a.networkBytes = std::move(bytes.value());
    REQUIRE(a.validate().ok());
    return a;
}

// The mesh with 8 influences per vertex, for the same deformation: the 4 influences and 4 unused ones,
// or each influence cut in two halves (a second half that is not read loses half the weight).
inline RestMesh withEightInfluences(const RestMesh& mesh, bool halves) {
    RestMesh m = mesh;
    m.skinIndices.clear();
    m.skinWeights.clear();
    for (size_t v = 0; v < mesh.positions.size(); ++v) {
        for (size_t k = 0; k < 8u; ++k) {
            const float w = mesh.skinWeights[v * 4u + k % 4u];
            m.skinIndices.push_back(k < 4u || halves ? mesh.skinIndices[v * 4u + k % 4u] : 0u);
            m.skinWeights.push_back(halves ? 0.5f * w : k < 4u ? w : 0.0f);
        }
    }
    return m;
}

// Points that follow 8 different bones each, all with a weight. The influence of largest weight is in
// every slot in turn.
struct EightBoneRig {
    Skeleton skeleton;
    RestMesh mesh;
    std::vector<uint32_t> activeBones;
    std::vector<Pose> poses;
};

inline EightBoneRig eightBoneRig(uint32_t vertices) {
    EightBoneRig r;
    std::mt19937 rng(8u);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * (float(rng() >> 8) / 16777216.0f); };
    const auto rotation = [&](float maxAngle) {
        const Vec3 axis{uniform(-1.0f, 1.0f), uniform(-1.0f, 1.0f), uniform(0.1f, 1.0f)};
        return normalize(quatFromAxisAngle(axis, uniform(-maxAngle, maxAngle)));
    };
    std::vector<Bone> bones = {{"root", -1, Vec3{}, Quat{}}};
    for (uint32_t b = 1; b < 11u; ++b) {
        bones.push_back({"b" + std::to_string(b), 0,
                         Vec3{uniform(-20.0f, 20.0f), uniform(-20.0f, 20.0f), uniform(-20.0f, 20.0f)}, rotation(1.0f)});
        r.activeBones.push_back(b);
    }
    const uint32_t boneCount = static_cast<uint32_t>(bones.size());
    auto sk = Skeleton::create(std::move(bones));
    REQUIRE(sk.ok());
    r.skeleton = std::move(sk.value());
    for (uint32_t v = 0; v < vertices; ++v) {
        r.mesh.positions.push_back(Vec3{uniform(-30.0f, 30.0f), uniform(-30.0f, 30.0f), uniform(-30.0f, 30.0f)});
        const Vec3 n = rotate(rotation(3.0f), Vec3{0.0f, 0.0f, 1.0f});
        const Vec3 t = normalize(cross(n, std::fabs(n.x) < 0.9f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f}));
        r.mesh.normals.push_back(n);
        r.mesh.tangents.push_back(Vec4{t.x, t.y, t.z, v % 2u == 0u ? 1.0f : -1.0f});
        float w[8];
        float sum = 0.0f;
        for (uint32_t k = 0; k < 8u; ++k) {
            w[k] = k == v % 8u ? 1.2f : uniform(0.1f, 0.6f);
            sum += w[k];
        }
        for (uint32_t k = 0; k < 8u; ++k) {
            r.mesh.skinIndices.push_back((v / 8u + k * 3u) % boneCount); // 11 bones: 8 different ones
            r.mesh.skinWeights.push_back(w[k] / sum);
        }
    }
    for (uint32_t p = 0; p < 2u; ++p) {
        Pose pose = r.skeleton.restPose();
        for (Quat& q : pose.localRotations) {
            q = rotation(1.7f);
        }
        pose.root = someRootTransform();
        r.poses.push_back(std::move(pose));
    }
    return r;
}

} // namespace cynsd_test
