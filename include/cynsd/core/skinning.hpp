// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// CPU reference of Linear Blend Skinning and Dual-Quaternion Skinning, with rest-space corrective
// deltas applied BEFORE skinning (the same rule as shaders/kernels/cynsd_deform.slang):
//
//   p'  = T_i (p_rest + dp)                     T_i: blended affine (LBS) or rigid (DQS) transform
//   n'  = normalize(L_i (n_rest + dn))          L_i: linear part of T_i
//   t'  = gramSchmidt(normalize(L_i t_rest), n')  handedness w kept
//
// and its inverse (restSpaceTargets): the rest-space position / normal that a given posed target
// needs, used by the baker to turn ground-truth posed meshes into rest-space training deltas.

#pragma once

#include "cynsd/core/math.hpp"
#include "cynsd/core/types.hpp"

namespace cynsd {

// Dual quaternions of a palette of rigid skinning matrices (hemisphere-normalised rotations).
void computeDualQuats(std::span<const Mat3x4> skin, std::span<DualQuat> out) noexcept;

// Transform of one vertex: LBS = sum w_b M_b, DQS = rigid matrix of the normalised blended dual
// quaternion (each dual quaternion aligned to the hemisphere of the influence of largest weight).
// `indices` and `weights` hold `influences` values: 4 or 8.
[[nodiscard]] Mat3x4 vertexTransform(SkinningMethod method,
                                     const uint32_t* indices,
                                     const float* weights,
                                     std::span<const Mat3x4> skin,
                                     std::span<const DualQuat> dualQuats,
                                     uint32_t influences = 4u) noexcept;

// Skin weights (4 or 8 per vertex) must be finite and sum to 1 within kSkinWeightTolerance:
// with linear skinning a sum of 0.9 pulls the vertex towards the origin. skinMesh, restSpaceDeltas (hence
// the baker) and VkNsdSession::create refuse other weights (InvalidArgument, with the first wrong vertex).
inline constexpr float kSkinWeightTolerance = 1e-3f;
[[nodiscard]] Status checkSkinWeights(std::span<const float> weights, uint32_t influencesPerVertex);

// Divides the weights of every vertex by their sum, for a host whose weights are quantised or were cut
// down to fewer influences. A vertex whose weights are not finite or have no positive sum is an error,
// and nothing is changed then.
[[nodiscard]] Status normalizeSkinWeights(std::span<float> weights, uint32_t influencesPerVertex);

// Applies the rule above to every vertex. dp / dn: optional rest-space deltas (empty = none).
// dualQuats may be empty (computed from `skin` when DQS is used). Runs on CyNNL's executor.
[[nodiscard]] Status skinMesh(SkinningMethod method,
                              const MeshView& mesh,
                              std::span<const Vec3> deltaPositions,
                              std::span<const Vec3> deltaNormals,
                              std::span<const Mat3x4> skin,
                              const DeformOutput& out);

// Inverse skinning: the rest-space deltas dp, dn such that skinning (p_rest + dp, n_rest + dn)
// reproduces posedPositions / posedNormals exactly (normals: up to the final normalisation).
// posedNormals / deltaNormals may be empty.
[[nodiscard]] Status restSpaceDeltas(SkinningMethod method,
                                     const MeshView& mesh,
                                     std::span<const Mat3x4> skin,
                                     std::span<const Vec3> posedPositions,
                                     std::span<const Vec3> posedNormals,
                                     std::span<Vec3> deltaPositions,
                                     std::span<Vec3> deltaNormals);

} // namespace cynsd
