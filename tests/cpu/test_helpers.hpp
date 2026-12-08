// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsd/bake/baker.hpp"
#include "cynsd/core/arm_rig.hpp"
#include "cynsd/core/math.hpp"

#include <doctest/doctest.h>

#include <cstdio>
#include <memory>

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

} // namespace cynsd_test
