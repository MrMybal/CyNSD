// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// In-memory deformer asset and its .cynsd binary format (spec: docs/FORMAT.md).
//
//   * Little-endian. 64-byte header, section table (sectionCount x 32 bytes), 64-byte aligned
//     payloads. CRC32 (IEEE 802.3, cynnl::crc32) per section, over the whole payload and over the
//     header; formatVersion is checked for strict equality.
//   * Sections: META (fixed 256-byte block), BONE (skeleton), ACTB (active bones), VMAP (sparse
//     vertex -> slot map, optional), BASE (packed FP16 basis), MSCL (per-mode scales), NNET (the
//     CyNNL network as a .cynnl image). Unknown or duplicate tags are rejected. No Vulkan anywhere.
//
// Packed basis (Mode 1, NeuralPca): rows r = 0..K (row 0 is the mean, coefficient 1; row k >= 1 is
// PCA mode k-1, coefficient = network output k-1), each row holds `activeVertexCount` entries of
// 3 uint32 = half3 position delta + half3 normal delta:
//     word0 = half(dp.x) | half(dp.y) << 16, word1 = half(dp.z) | half(dn.x) << 16,
//     word2 = half(dn.y) | half(dn.z) << 16
// Decoded rest-space correction of slot s:
//     dp = sum_r c_r * posScale_r * row_r[s].pos,   dn = sum_r c_r * nrmScale_r * row_r[s].nrm
// with modeScales = {posScale_0, nrmScale_0, posScale_1, nrmScale_1, ...} (2 * (K + 1) floats).
//
// Mode 2 (PerVertexResidual): BASE / MSCL are empty; the network maps
//     [ (p_rest - residualBoxMin) * residualBoxInvExtent (3) , pose features (6 x activeBones) ]
//   -> [ dp / residualPosScale (3), dn / residualNrmScale (3) ]
// for every vertex whose slot is valid (VMAP; all vertices when VMAP is absent).

#pragma once

#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/types.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace cynsd {

inline constexpr uint32_t kCynsdFormatVersion = 1u;
inline constexpr uint64_t kCynsdSectionAlignment = 64ull;
inline constexpr uint64_t kCynsdMaxFileSize = 4ull << 30;

// Quality metrics written by the baker (validation poses never seen in training).
struct AssetMetrics {
    float lbsMeanErrorMm = 0.0f;   // plain skinning vs ground truth, mean per-vertex distance
    float lbsMaxErrorMm = 0.0f;
    float nsdMeanErrorMm = 0.0f;   // CyNSD vs ground truth
    float nsdMaxErrorMm = 0.0f;
    float explainedVariance = 0.0f; // PCA explained variance ratio on the training deltas
    uint32_t trainPoses = 0;
    uint32_t validationPoses = 0;
    float bakeSeconds = 0.0f;
};

struct NsdAsset {
    DeformerMode mode = DeformerMode::NeuralPca;
    SkinningMethod skinning = SkinningMethod::Linear; // skinning the deltas were baked for
    uint32_t vertexCount = 0;
    uint32_t restMeshCrc = 0;      // crc32 of the rest positions (float bytes), 0 = unchecked
    float metersPerUnit = 0.01f;   // mesh unit -> metres (centimetres by default), metrics only
    bool hasNormalBasis = true;    // BASE carries normal deltas (else they are zero)

    Skeleton skeleton;
    std::vector<uint32_t> activeBones; // bones whose rotations drive the network

    // Sparse storage: vertexSlots[v] = slot of vertex v or kInvalidSlot (no correction). Empty: dense.
    std::vector<uint32_t> vertexSlots;
    uint32_t activeVertexCount = 0;

    // Mode 1
    uint32_t modeCount = 0;               // K
    std::vector<uint32_t> basisPacked;    // (K + 1) x activeVertexCount x 3 words
    std::vector<float> modeScales;        // 2 x (K + 1)

    // Mode 2
    Vec3 residualBoxMin{};
    Vec3 residualBoxInvExtent{1.0f, 1.0f, 1.0f};
    float residualPosScale = 1.0f;
    float residualNrmScale = 1.0f;

    std::vector<uint8_t> networkBytes; // .cynnl image (cynnl::serializeNetwork)
    AssetMetrics metrics;

    [[nodiscard]] uint32_t inputDim() const noexcept {
        const uint32_t pose = static_cast<uint32_t>(activeBones.size()) * 6u;
        return mode == DeformerMode::PerVertexResidual ? pose + 3u : pose;
    }
    [[nodiscard]] uint32_t outputDim() const noexcept {
        return mode == DeformerMode::PerVertexResidual ? 6u : modeCount;
    }
    [[nodiscard]] bool isSparse() const noexcept { return !vertexSlots.empty(); }
    [[nodiscard]] uint32_t slotOf(uint32_t vertex) const noexcept {
        return vertexSlots.empty() ? vertex : vertexSlots[vertex];
    }
    [[nodiscard]] uint64_t basisBytes() const noexcept { return basisPacked.size() * sizeof(uint32_t); }

    // Structural checks (sizes, ranges, finite values, mode-specific requirements).
    [[nodiscard]] Status validate() const;
};

// Packing helpers of the BASE layout.
void packBasisEntry(Vec3 dp, Vec3 dn, uint32_t out[3]) noexcept;
void unpackBasisEntry(const uint32_t in[3], Vec3& dp, Vec3& dn) noexcept;

// crc32 over the float bytes of a list of positions (NsdAsset::restMeshCrc).
[[nodiscard]] uint32_t positionsCrc(std::span<const Vec3> positions) noexcept;

// Out of memory is a Status (OutOfRange), here and in every function that returns a Status or a Result.
[[nodiscard]] Result<std::vector<uint8_t>> serializeAsset(const NsdAsset& asset);
[[nodiscard]] Result<NsdAsset> deserializeAsset(std::span<const uint8_t> bytes);
// Atomic save (cynnl::writeFileAtomically): on failure (IoError) the previous file is still there and no
// temporary file is left. Several threads or programs may save to one path.
[[nodiscard]] Status saveAsset(const NsdAsset& asset, const std::filesystem::path& path);
[[nodiscard]] Result<NsdAsset> loadAsset(const std::filesystem::path& path);

} // namespace cynsd
