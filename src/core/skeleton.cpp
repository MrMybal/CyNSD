// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/skeleton.hpp"

#include "cynsd/core/math.hpp"

#include <cmath>
#include <string>

namespace cynsd {

Result<Skeleton> Skeleton::create(std::vector<Bone> bones) {
    if (bones.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Skeleton::create: no bones");
    }
    for (size_t i = 0; i < bones.size(); ++i) {
        const int32_t p = bones[i].parent;
        if (p >= static_cast<int32_t>(i) || p < -1) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Skeleton::create: bone " + std::to_string(i) + " must have parent < index");
        }
        const Vec3 t = bones[i].restTranslation;
        if (!std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(t.z)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Skeleton::create: rest translation of bone " + std::to_string(i) + " is not finite");
        }
        const Quat q = bones[i].restRotation;
        if (!(std::fabs(dot(q, q) - 1.0f) <= 1e-3f)) { // written so that NaN is refused
            return Status::error(StatusCode::InvalidArgument,
                                 "Skeleton::create: rest rotation of bone " + std::to_string(i) + " is not unit");
        }
    }
    Skeleton s;
    s.bones_ = std::move(bones);
    s.restGlobal_.resize(s.bones_.size());
    s.inverseBind_.resize(s.bones_.size());
    Pose rest = s.restPose();
    if (auto st = s.computeGlobals(rest, s.restGlobal_); !st.ok()) {
        return st;
    }
    for (size_t i = 0; i < s.bones_.size(); ++i) {
        s.inverseBind_[i] = inverseAffine(s.restGlobal_[i]);
    }
    return s;
}

Pose Skeleton::restPose() const {
    Pose p;
    p.localRotations.resize(bones_.size());
    for (size_t i = 0; i < bones_.size(); ++i) {
        p.localRotations[i] = bones_[i].restRotation;
    }
    return p;
}

Status Skeleton::computeGlobals(const Pose& pose, std::span<Mat3x4> globals) const {
    if (pose.localRotations.size() != bones_.size() || globals.size() < bones_.size()) {
        return Status::error(StatusCode::InvalidArgument, "Skeleton::computeGlobals: size mismatch");
    }
    for (size_t i = 0; i < bones_.size(); ++i) {
        const Mat3x4 local = mat3x4FromRT(normalize(pose.localRotations[i]), bones_[i].restTranslation);
        const int32_t p = bones_[i].parent;
        globals[i] = (p < 0 ? pose.root : globals[static_cast<size_t>(p)]) * local;
    }
    return Status::success();
}

Status Skeleton::computeSkinningMatrices(const Pose& pose, std::span<Mat3x4> skin) const {
    if (skin.size() < bones_.size()) {
        return Status::error(StatusCode::InvalidArgument, "Skeleton::computeSkinningMatrices: output too small");
    }
    if (auto st = computeGlobals(pose, skin); !st.ok()) {
        return st;
    }
    for (size_t i = 0; i < bones_.size(); ++i) {
        skin[i] = skin[i] * inverseBind_[i];
    }
    return Status::success();
}

Status computePoseFeatures(const Skeleton& skeleton,
                           std::span<const uint32_t> activeBones,
                           std::span<const Quat> localRotations,
                           std::span<float> features) {
    if (localRotations.size() < skeleton.boneCount()) {
        return Status::error(StatusCode::InvalidArgument, "computePoseFeatures: localRotations too small");
    }
    if (features.size() < activeBones.size() * kFeaturesPerBone) {
        return Status::error(StatusCode::InvalidArgument, "computePoseFeatures: features too small");
    }
    for (size_t a = 0; a < activeBones.size(); ++a) {
        const uint32_t b = activeBones[a];
        if (b >= skeleton.boneCount()) {
            return Status::error(StatusCode::OutOfRange, "computePoseFeatures: active bone out of range");
        }
        const Quat rel = conjugate(skeleton.bones()[b].restRotation) * normalize(localRotations[b]);
        rotationTo6D(rel, features.data() + a * kFeaturesPerBone);
    }
    return Status::success();
}

} // namespace cynsd
