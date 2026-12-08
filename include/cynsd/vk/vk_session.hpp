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
};

struct InstanceOutput {
    cynnl::vk::BufferSlice buffer;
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
    uint32_t coeffStride, reserved0, reserved1, reserved2;
};
static_assert(sizeof(DeformPush) == 64, "DeformPush must match CynsdDeformPush");

struct ResidualPush {
    uint32_t vertexCount, activeCount, featureDim, boneCount;
    uint32_t instanceBase, instanceCount, skinning, flags;
    uint32_t stride, positionOffset, normalOffset, tangentOffset;
    uint32_t networkId, reserved0;
    float boxMin[3];
    float boxInvExtent[3];
    float posScale, nrmScale;
    uint32_t reserved1, reserved2, reserved3, reserved4;
};
static_assert(sizeof(ResidualPush) == 104, "ResidualPush must match CynsdResidualPush");

struct VkNsdSessionCreateInfo {
    uint32_t maxInstances = 16u;
    uint32_t maxFramesInFlight = 0u;  // 0: a single slot (the host waits before the next frame)
    bool useEmaWeights = true;
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    const IShaderBinarySource* shaderSource = nullptr; // nullptr: the SPIR-V embedded in cynsd_vk
    bool checkRestMeshCrc = true;     // reject a rest mesh whose positions differ from the baked one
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

    // Mode 1: MLP batch of instances [0, instanceCount) -> coefficientBuffer(). No-op in Mode 2.
    Status recordInfer(VkCommandBuffer cmd, uint32_t instanceCount);
    // Deformation of instances [0, instanceCount). Mode 1 reads coefficientBuffer(), or
    // `coefficientsOverride` ([instance][K] FP32) when it is valid (tests, external MLP).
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
    [[nodiscard]] cynnl::vk::BufferSlice coefficientBuffer() const noexcept; // Mode 1: [maxInstances][K] FP32
    [[nodiscard]] cynnl::ExecutionBackend inferBackend() const noexcept;
    [[nodiscard]] VkNsdMemoryStats memoryStats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynsd::vk
