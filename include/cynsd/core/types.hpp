// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Engine-neutral value types of CyNSD. CyNSD has no unit and no frame of its own: positions are in
// the unit of the host's rest mesh (NsdAsset::metersPerUnit only converts the error metrics to mm),
// bones are given as local rotations (unit quaternions) and as skinning matrices
// (global * inverse bind, 3x4 row-major affine transforms).

#pragma once

#include "cynnl/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace cynsd {

using cynnl::Status;
using cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};
static_assert(sizeof(Vec3) == 12, "Vec3 must be 3 packed floats (scalar float3)");

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Vec4) == 16, "Vec4 must be 4 packed floats");

// Unit quaternion (x, y, z = vector part, w = scalar part).
struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
};
static_assert(sizeof(Quat) == 16, "Quat must be 4 packed floats");

// Affine transform, row-major 3x4: p' = M[r][0..2] . p + M[r][3]. Same memory layout as a GLSL /
// Slang row_major float3x4 and as the usual engine "skinning matrix palette".
struct Mat3x4 {
    float m[3][4] = {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}};
};
static_assert(sizeof(Mat3x4) == 48, "Mat3x4 must be 12 packed floats");

// Unit dual quaternion of a rigid transform: real = rotation, dual = 0.5 * (0, t) * real.
struct DualQuat {
    Quat real{};
    Quat dual{0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(DualQuat) == 32, "DualQuat must be 8 packed floats");

enum class SkinningMethod : uint32_t {
    Linear = 0,         // LBS: blended affine matrices
    DualQuaternion = 1  // DQS: blended unit dual quaternions (hemisphere-aligned)
};

enum class DeformerMode : uint32_t {
    NeuralPca = 0,         // Mode 1: one MLP per character (pose -> K PCA weights) + PCA corrective base
    PerVertexResidual = 1  // Mode 2: one MLP evaluation per vertex (rest position + pose -> residual)
};

inline constexpr uint32_t kMaxInfluences = 8u;     // skin influences per vertex: 4 or 8 (isInfluenceCount)
inline constexpr uint32_t kMaxActiveBones = 10u;   // 6D features per active bone, MLP input <= 64
inline constexpr uint32_t kMaxPcaModes = 128u;     // MLP output <= 128 (CyNNL kMaxMlpOutputDim)
// Most vertices of an asset. A Mode 2 file does not grow with its vertex count: this is what keeps a
// small file from asking a session for more than about 450 MiB. A Mode 1 file of this many vertices
// would reach the 4 GiB limit with 20 modes.
inline constexpr uint32_t kMaxVertices = 1u << 24;
inline constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

// Influences a mesh may have per vertex. Weights 5 to 8 double the skin data and the bones read: a mesh
// without any vertex of more than 4 influences is better given with 4.
[[nodiscard]] constexpr bool isInfluenceCount(uint32_t influences) noexcept {
    return influences == 4u || influences == kMaxInfluences;
}

// Rest-pose mesh as an engine provides it (non-owning views). Skin data: 4 or 8 influences per vertex,
// the same number for the whole mesh, told by the size of the streams. Bone indices into the skeleton,
// weights summing to 1 (unused influences: weight 0 and any bone of the skeleton; checked, see
// checkSkinWeights and normalizeSkinWeights in skinning.hpp).
struct MeshView {
    std::span<const Vec3> restPositions;
    std::span<const Vec3> restNormals;
    std::span<const Vec4> restTangents;   // optional (xyz tangent, w handedness)
    std::span<const uint32_t> skinIndices; // 4 or 8 per vertex
    std::span<const float> skinWeights;    // as many

    [[nodiscard]] uint32_t vertexCount() const noexcept { return static_cast<uint32_t>(restPositions.size()); }
    // 4 or 8, from the sizes of the skin streams. 0: they hold something else (such a mesh is refused).
    [[nodiscard]] uint32_t influencesPerVertex() const noexcept {
        for (const uint32_t n : {4u, kMaxInfluences}) {
            if (skinIndices.size() == restPositions.size() * n && skinWeights.size() == skinIndices.size()) {
                return n;
            }
        }
        return 0u;
    }
};

// Owning rest mesh (generator, tests, tools).
struct RestMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec4> tangents;
    std::vector<uint32_t> skinIndices; // 4 or 8 per vertex
    std::vector<float> skinWeights;    // as many
    std::vector<uint32_t> indices;     // triangle list

    [[nodiscard]] uint32_t vertexCount() const noexcept { return static_cast<uint32_t>(positions.size()); }
    [[nodiscard]] MeshView view() const noexcept {
        return MeshView{positions, normals, tangents, skinIndices, skinWeights};
    }
};

// Output streams of a deformation (non-owning). Empty spans are skipped.
struct DeformOutput {
    std::span<Vec3> positions;
    std::span<Vec3> normals;
    std::span<Vec4> tangents;
};

} // namespace cynsd
