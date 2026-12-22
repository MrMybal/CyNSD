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
[[nodiscard]] Mat3x4 vertexTransform(SkinningMethod method,
                                     const uint32_t* indices4,
                                     const float* weights4,
                                     std::span<const Mat3x4> skin,
                                     std::span<const DualQuat> dualQuats) noexcept;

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
