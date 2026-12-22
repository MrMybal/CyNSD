// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Minimal skeleton (hierarchy + rest pose) used to compute skinning matrices and the pose features
// of the deformer network. An engine that already has skinning matrices and local rotations does
// not need it at run time: CpuNsdSession / VkNsdSession take both directly.

#pragma once

#include "cynsd/core/types.hpp"

#include <string>
#include <vector>

namespace cynsd {

struct Bone {
    std::string name;
    int32_t parent = -1;     // index of the parent bone (< own index), -1 for a root
    Vec3 restTranslation{};  // local rest translation (relative to the parent joint)
    Quat restRotation{};     // local rest rotation
};

// A pose: local rotations of every bone (translations stay at rest) and the transform applied above
// the roots (world placement of the character).
struct Pose {
    Mat3x4 root{};
    std::vector<Quat> localRotations;
};

class Skeleton {
public:
    Skeleton() = default;

    // Bones must be ordered parents first (parent < index), with finite translations and unit rotations.
    // Computes the rest globals and inverse binds.
    [[nodiscard]] static Result<Skeleton> create(std::vector<Bone> bones);

    [[nodiscard]] uint32_t boneCount() const noexcept { return static_cast<uint32_t>(bones_.size()); }
    [[nodiscard]] const std::vector<Bone>& bones() const noexcept { return bones_; }
    [[nodiscard]] std::span<const Mat3x4> restGlobals() const noexcept { return restGlobal_; }
    [[nodiscard]] std::span<const Mat3x4> inverseBindMatrices() const noexcept { return inverseBind_; }

    [[nodiscard]] Pose restPose() const;

    // Global joint transforms of a pose (root * chain of local (restTranslation, localRotation)).
    [[nodiscard]] Status computeGlobals(const Pose& pose, std::span<Mat3x4> globals) const;
    // Skinning matrices (global * inverseBind): identity for every bone in the rest pose with root = I.
    [[nodiscard]] Status computeSkinningMatrices(const Pose& pose, std::span<Mat3x4> skin) const;

private:
    std::vector<Bone> bones_;
    std::vector<Mat3x4> restGlobal_;
    std::vector<Mat3x4> inverseBind_;
};

// Network input of a pose: for every active bone, the 6D feature of its local rotation relative to
// its rest rotation (conj(restRotation) * localRotation). The rest pose maps to zeros and the root
// placement never enters: the corrective deltas live in rest space, invariant to global rigid motion.
// `features` holds activeBones.size() * 6 floats.
[[nodiscard]] Status computePoseFeatures(const Skeleton& skeleton,
                                         std::span<const uint32_t> activeBones,
                                         std::span<const Quat> localRotations,
                                         std::span<float> features);

} // namespace cynsd
