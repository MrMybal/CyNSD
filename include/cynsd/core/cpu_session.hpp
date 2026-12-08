// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// CPU runtime of a deformer asset (reference of the GPU path and headless fallback).
//
//   features  = computePoseFeatures(local rotations of the active bones)        (6 per bone)
//   outputs   = network(features)                                               (Mode 1: K per character)
//   dp, dn    = mean + sum_k outputs_k * basis_k  (FP16 basis decoded once)     (Mode 1)
//             | per-vertex network(rest position, features)                    (Mode 2)
//   p', n', t' = skin(p_rest + dp, n_rest + dn, t_rest)   (LBS or DQS, see skinning.hpp)
//
// Thread-safety: one session per thread (the inference workspace is reused, zero allocation per
// frame); the asset is copied at creation.

#pragma once

#include "cynsd/core/asset.hpp"
#include "cynsd/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <memory>

namespace cynsd {

struct CpuSessionOptions {
    bool useEmaWeights = true;
    cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32;
    uint32_t maxCharacters = 16; // Mode 1 batch size of inferNetwork
};

class CpuNsdSession {
public:
    CpuNsdSession();
    ~CpuNsdSession();
    CpuNsdSession(CpuNsdSession&&) noexcept;
    CpuNsdSession& operator=(CpuNsdSession&&) noexcept;
    CpuNsdSession(const CpuNsdSession&) = delete;
    CpuNsdSession& operator=(const CpuNsdSession&) = delete;

    [[nodiscard]] static Result<CpuNsdSession> create(const NsdAsset& asset, const CpuSessionOptions& options = {});

    [[nodiscard]] const NsdAsset& asset() const noexcept;
    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept;
    [[nodiscard]] uint32_t vertexCount() const noexcept;
    [[nodiscard]] uint32_t featureDim() const noexcept; // 6 x active bones
    [[nodiscard]] uint32_t outputDim() const noexcept;  // Mode 1: K, Mode 2: 6

    // Pose features of one character (featureDim floats).
    [[nodiscard]] Status poseFeatures(std::span<const Quat> localRotations, std::span<float> features) const;

    // Mode 1: raw network outputs of `characters` characters (features: characters x featureDim,
    // outputs: characters x K). The outputs are the PCA coefficients (row k + 1 of the basis).
    [[nodiscard]] Status inferNetwork(std::span<const float> features, uint32_t characters, std::span<float> outputs);

    // Mode 1: rest-space corrective deltas of every vertex from network outputs (K floats); zero for
    // vertices without a slot. dn may be empty.
    [[nodiscard]] Status correctiveDeltas(std::span<const float> outputs, std::span<Vec3> deltaPositions,
                                          std::span<Vec3> deltaNormals);
    // Mode 2: rest-space deltas of every vertex from the rest mesh and the pose features.
    [[nodiscard]] Status residualDeltas(const MeshView& mesh, std::span<const float> features,
                                        std::span<Vec3> deltaPositions, std::span<Vec3> deltaNormals);

    // Deformation of one character from its pose features (runs the network).
    [[nodiscard]] Status deform(const MeshView& mesh, std::span<const float> features, std::span<const Mat3x4> skin,
                                const DeformOutput& out);
    // Mode 1 only: deformation from given network outputs (CPU/GPU parity of the deform pass).
    [[nodiscard]] Status deformFromOutputs(const MeshView& mesh, std::span<const float> outputs,
                                           std::span<const Mat3x4> skin, const DeformOutput& out);
    // Convenience: features from local rotations, then deform().
    [[nodiscard]] Status evaluate(const MeshView& mesh, std::span<const Quat> localRotations,
                                  std::span<const Mat3x4> skin, const DeformOutput& out);

    // Decoded FP16 basis: (K + 1) rows x activeVertexCount x 6 floats (dp.xyz, dn.xyz), scales applied.
    [[nodiscard]] std::span<const float> decodedBasis() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynsd
