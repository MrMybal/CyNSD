// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Built-in articulated torso + arm + sleeve test character (centimetres, arm along +X) and its
// non-linear reference deformer ("ground truth"), so that CyNSD can be baked, tested and measured
// against plain LBS / DQS with no external data.
//
// Skeleton: 0 spine (root) -> 1 upperarm (shoulder at x = 0) -> 2 forearm (elbow at x = 30)
//           -> 3 hand (wrist at x = 56). Active bones of the deformer: 1, 2, 3 (18 pose features).
// Mesh: a closed body tube x in [-24, 74] (torso, shoulder, biceps, elbow, forearm, wrist, hand,
//       end caps) followed by an open sleeve tube over the arm, x in [4, 50].
//
// Reference deformer, per vertex at rest coordinates (x, theta, r):
//   * Joints: the centerline follows the bones rigidly and is replaced, in each joint region
//     [xj - hj, xj + hj], by the quadratic Bezier (P0 on the parent bone, joint, P2 on the child);
//     the cross-section frame slerps between the two bone frames and is aligned on the tangent.
//   * Exact volume preservation: cross sections are scaled radially by 1 / sqrt(lambda), lambda the
//     axial stretch of the centerline, so dV = pi r^2 s^2 lambda dx = pi r^2 dx (bending terms
//     integrate to zero around a section, Pappus). No candy-wrapper, no elbow collapse.
//   * Twist distribution: the shoulder twist spreads over the proximal upper arm, the wrist twist
//     (pronation) over the whole forearm.
//   * Biceps bulge: radius gain on the inner side of the elbow bend, proportional to the flexion.
//   * Sleeve folds along the surface normal, driven by the three joints: elbow compression folds,
//     helical forearm twist wrinkles (sign-dependent) and armpit folds from shoulder abduction.

#pragma once

#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/types.hpp"

#include "cynnl/core/types.hpp"

#include <vector>

namespace cynsd {

struct ArmRigSettings {
    uint32_t targetVertices = 20000; // body + sleeve (approximate)
    bool sleeve = true;
    float bicepsBulge = 0.30f;       // relative radius gain at full flexion (inner side)
    float wrinkleAmplitude = 1.0f;   // scales the three sleeve fold families
    bool volumePreservation = true;  // radial 1/sqrt(lambda) compensation at the joints
};

enum class ArmLayer : uint8_t { BodyTube = 0, BodyCap = 1, Sleeve = 2 };

struct ArmRig {
    ArmRigSettings settings;
    Skeleton skeleton;
    RestMesh mesh;
    std::vector<uint32_t> activeBones; // {1, 2, 3}
    float metersPerUnit = 0.01f;       // centimetres

    uint32_t bodyVertexCount = 0;      // vertices [0, bodyVertexCount) form the closed body
    uint32_t bodyIndexCount = 0;       // indices [0, bodyIndexCount) are the body triangles

    // Rest parameters of every vertex (reference deformer).
    std::vector<float> axial;
    std::vector<float> angle;
    std::vector<float> radius;
    std::vector<ArmLayer> layer;

    [[nodiscard]] std::span<const uint32_t> bodyIndices() const noexcept {
        return std::span<const uint32_t>(mesh.indices).first(bodyIndexCount);
    }
};

[[nodiscard]] Result<ArmRig> buildArmRig(const ArmRigSettings& settings = {});

// Joint angles of the test character (radians).
struct ArmPoseParams {
    float shoulderSwingZ = 0.0f; // swing in the XY plane
    float shoulderSwingY = 0.0f; // swing in the XZ plane
    float shoulderTwist = 0.0f;  // about the upper arm axis
    float elbowFlex = 0.0f;      // about Z, >= 0
    float wristFlex = 0.0f;      // about Z
    float wristDeviation = 0.0f; // about Y
    float wristTwist = 0.0f;     // pronation / supination about the forearm axis
};

[[nodiscard]] Pose armPose(const ArmRig& rig, const ArmPoseParams& params, const Mat3x4& root = Mat3x4{});
[[nodiscard]] ArmPoseParams randomArmPoseParams(cynnl::Rng& rng);
// `count` random poses (the first one is the rest pose when includeRest).
[[nodiscard]] std::vector<Pose> generateArmPoses(const ArmRig& rig, uint32_t count, uint64_t seed, bool includeRest);

// Ground-truth posed positions and (area-weighted) normals of the rig for a pose.
[[nodiscard]] Status referenceDeform(const ArmRig& rig, const Pose& pose, std::span<Vec3> positions,
                                     std::span<Vec3> normals);

} // namespace cynsd
