// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// cynsd::vk::VkNsdSession: real-time GPU deformation of up to `maxInstances` characters that share
// one baked .cynsd asset (crowd of the same rig), recorded into the host's command buffer.
//
//   Mode 1 (NeuralPca):  recordInfer      -> one CyNNL MLP batch (one sample per instance -> K weights)
//                        recordDeformPass -> cynsd_deform.slang: FP16 PCA reconstruction + LBS / DQS
//                                            + normal / tangent, written into the engine vertex buffer
//   Mode 2 (PerVertexResidual): recordDeformPass alone -> cynsd_residual.slang (cynnlEvalInline per
//                        vertex and instance, then the same skinning / writer)
//
// Per frame:
//   session.beginFrame(slot);                       // the GPU work of this slot has completed
//   session.setInstancePose(i, localRotations, skinningMatrices);   // for every instance i
//   session.recordDeform(cmd, instanceCount, outputs, layout);      // = recordInfer + recordDeformPass
//   session.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
//                               VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT); // or the BLAS build stage
//
// Synchronisation. recordInfer follows VkNetwork's contract (entry barrier from every prior write).
// recordDeformPass starts with a barrier from prior compute / transfer work and host writes; the
// host keeps its own write-after-read ordering on its vertex buffer (e.g. the previous frame's
// vertex fetch) and its own barrier after the pass (recordOutputBarrier). Per-frame data
// (instance poses, offsets) lives in `max(1, maxFramesInFlight)` host-visible slots: call
// beginFrame(slot) only once the work last recorded with that slot has completed, and record at most
// one recordDeform / recordDeformPass per slot. Not thread-safe.
//
// Output. One BufferSlice per instance (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), vertex v of the
// instance at slice.offset + v * layout.stride. FP32 attributes: position float3, normal float3,
// tangent float4 (xyz + handedness of the rest tangent). Instances whose slices share a VkBuffer
// are written by one dispatch. Positions are in the unit of the rest mesh; nothing is normalised.
//
// Skin influences. The rest mesh has 4 or 8 per vertex (MeshView::influencesPerVertex). The session sets
// specialization constant 0 of its programs to that number: one SPIR-V serves both.
//
// Previous positions (motion vectors, temporal anti-aliasing). With
// VkNsdSessionCreateInfo::previousPositions, a pass whose layout has a previousStride also writes, in
// InstanceOutput::previousPositions, the position of every vertex in the previous pose of its instance.
// The host gives that pose with setInstancePreviousPose(), every frame, for every instance that moved:
// it knows which character an instance was in the previous frame, the session does not. Without it the
// previous pose is the current one (no motion: first frame of a character, teleport).
// The palette of the previous pose is the one of the previous frame, root included, so the difference of
// the two positions is the whole motion when the palettes hold the world placement. The basis is read
// once for both poses (Mode 1); Mode 2 evaluates its network twice per vertex.

#pragma once

#include "cynsd/core/asset.hpp"
#include "cynsd/core/types.hpp"
#include "cynsd/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace cynsd::vk {

inline constexpr uint32_t kNoAttribute = 0xFFFFFFFFu;

// Engine vertex layout of the deformed output (byte offsets, multiples of 4).
struct VertexLayout {
    uint32_t stride = 12u;
    uint32_t positionOffset = 0u;             // float3, kNoAttribute = not written
    uint32_t normalOffset = kNoAttribute;     // float3
    uint32_t tangentOffset = kNoAttribute;    // float4 (needs rest tangents)
    // Bytes between two vertices in InstanceOutput::previousPositions (12: packed float3, 16: float4
    // whose w is left alone). 0 = previous positions not written.
    uint32_t previousStride = 0u;
};

struct InstanceOutput {
    cynnl::vk::BufferSlice buffer;
    // float3 position of vertex v in the previous pose at offset + v * VertexLayout::previousStride. May
    // be in the VkBuffer of `buffer`, interleaved or not, as long as no byte is written twice.
    cynnl::vk::BufferSlice previousPositions{};
};

// GPU bone record (80 bytes, mirrors CynsdBone in shaders/public/cynsd.slang).
struct GpuBone {
    float row0[4];
    float row1[4];
    float row2[4];
    Quat real;
    Quat dual;
};
static_assert(sizeof(GpuBone) == 80, "GpuBone must match CynsdBone (80 bytes)");

// Mirrors CynsdDeformPush / CynsdResidualPush (shaders/public/cynsd.slang).
struct DeformPush {
    uint32_t vertexCount, activeCount, modeCount, boneCount;
    uint32_t instanceBase, instanceCount, skinning, flags;
    uint32_t stride, positionOffset, normalOffset, tangentOffset;
    uint32_t coeffStride, previousStride, previousBone, previousOffsetBase;
};
static_assert(sizeof(DeformPush) == 64, "DeformPush must match CynsdDeformPush");

struct ResidualPush {
    uint32_t vertexCount, activeCount, featureDim, boneCount;
    uint32_t instanceBase, instanceCount, skinning, flags;
    uint32_t stride, positionOffset, normalOffset, tangentOffset;
    uint32_t networkId, featureStride;
    float boxMin[3];
    float boxInvExtent[3];
    float posScale, nrmScale;
    uint32_t previousStride, previousBone, previousOffsetBase, reserved0;
};
static_assert(sizeof(ResidualPush) == 104, "ResidualPush must match CynsdResidualPush");

struct VkNsdSessionCreateInfo {
    uint32_t maxInstances = 16u;
    uint32_t maxFramesInFlight = 0u;  // 0: a single slot (the host waits before the next frame)
    bool useEmaWeights = true;
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    const IShaderBinarySource* shaderSource = nullptr; // nullptr: the SPIR-V embedded in cynsd_vk
    bool checkRestMeshCrc = true;     // reject a rest mesh whose positions differ from the baked one
    // Keep a previous pose per instance, for VertexLayout::previousStride. Doubles the per-frame
    // instance data and the MLP batch (one more sample per instance).
    bool previousPositions = false;
};

// Device memory of a session (bytes).
struct VkNsdMemoryStats {
    uint64_t restMesh = 0;   // positions, normals, tangents, skin indices / weights, slot map
    uint64_t basis = 0;      // FP16 PCA basis + scales (Mode 1)
    uint64_t network = 0;    // VkNetwork buffers (inference only)
    uint64_t perFrame = 0;   // host-visible instance data of every slot + coefficients
    [[nodiscard]] uint64_t total() const noexcept { return restMesh + basis + network + perFrame; }
};

class VkNsdSession {
public:
    VkNsdSession();
    ~VkNsdSession();
    VkNsdSession(VkNsdSession&&) noexcept;
    VkNsdSession& operator=(VkNsdSession&&) noexcept;
    VkNsdSession(const VkNsdSession&) = delete;
    VkNsdSession& operator=(const VkNsdSession&) = delete;

    // Uploads the rest mesh, the basis and the network (synchronous: one submission on `queue`).
    [[nodiscard]] static Result<VkNsdSession> create(const cynnl::vk::VkContext& ctx, VkQueue queue,
                                                     VkCommandPool commandPool, const NsdAsset& asset,
                                                     const MeshView& restMesh,
                                                     const VkNsdSessionCreateInfo& info = {});

    void beginFrame(uint32_t frameSlot) noexcept;

    // Pose of one instance: local rotations of every skeleton bone (6D features of the active bones)
    // and the skinning palette (one matrix per skeleton bone, global * inverse bind).
    Status setInstancePose(uint32_t instance, std::span<const Quat> localRotations,
                           std::span<const Mat3x4> skinningMatrices);
    // Same with precomputed network features (featureDim() floats).
    Status setInstanceFeatures(uint32_t instance, std::span<const float> features,
                               std::span<const Mat3x4> skinningMatrices);
    // Pose of the same character in the previous frame (VkNsdSessionCreateInfo::previousPositions), before
    // or after setInstancePose. Forgotten at the next beginFrame: give it again every frame.
    Status setInstancePreviousPose(uint32_t instance, std::span<const Quat> localRotations,
                                   std::span<const Mat3x4> skinningMatrices);
    Status setInstancePreviousFeatures(uint32_t instance, std::span<const float> features,
                                       std::span<const Mat3x4> skinningMatrices);

    // Mode 1: MLP batch of instances [0, instanceCount) -> coefficientBuffer(). No-op in Mode 2.
    Status recordInfer(VkCommandBuffer cmd, uint32_t instanceCount);
    // Deformation of instances [0, instanceCount). Mode 1 reads coefficientBuffer(), or
    // `coefficientsOverride` when it is valid (tests, external MLP), with the layout of coefficientBuffer().
    Status recordDeformPass(VkCommandBuffer cmd, uint32_t instanceCount, std::span<const InstanceOutput> outputs,
                            const VertexLayout& layout, cynnl::vk::BufferSlice coefficientsOverride = {});
    // recordInfer + barrier + recordDeformPass.
    Status recordDeform(VkCommandBuffer cmd, uint32_t instanceCount, std::span<const InstanceOutput> outputs,
                        const VertexLayout& layout);
    // Compute-shader writes of the deform pass -> the host's consumer (vertex input, AS build...).
    void recordOutputBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const;

    [[nodiscard]] const NsdAsset& asset() const noexcept;
    [[nodiscard]] uint32_t vertexCount() const noexcept;
    [[nodiscard]] uint32_t featureDim() const noexcept;
    [[nodiscard]] uint32_t maxInstances() const noexcept;
    // Mode 1: [maxInstances][K] FP32. With previousPositions: [maxInstances][2][K], current then previous.
    [[nodiscard]] cynnl::vk::BufferSlice coefficientBuffer() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend inferBackend() const noexcept;
    [[nodiscard]] VkNsdMemoryStats memoryStats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynsd::vk
