// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/vk/vk_session.hpp"

#include "cynsd/core/math.hpp"
#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/skinning.hpp"

#include "cynnl/core/serializer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace cynsd::vk {

namespace {

using cynnl::vk::BufferSlice;
using cynnl::vk::GpuBuffer;

// Must match shaders/public/cynsd.slang.
constexpr uint32_t kFlagSparse = 1u;
constexpr uint32_t kFlagNormalBasis = 2u;
constexpr uint32_t kFlagTangents = 4u;
constexpr uint32_t kInstanceTile = 4u;
constexpr uint32_t kDeformGroup = 128u;
constexpr uint32_t kResidualGroup = 64u;
constexpr uint32_t kDeformBuffers = 12u;   // + 1 in cynsd_deform_previous
constexpr uint32_t kResidualBuffers = 19u; // + 1 in cynsd_residual_previous

uint32_t divUp(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

std::span<const uint32_t> resolveProgram(const IShaderBinarySource* src, std::string_view name) {
    if (src != nullptr) {
        const auto external = src->spirv(name);
        if (!external.empty()) {
            return external;
        }
    }
    return embeddedSpirv(name);
}

Result<cynnl::vk::ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx, const IShaderBinarySource* src,
                                            std::string_view name, uint32_t storageBuffers, uint32_t pushBytes,
                                            uint32_t influences) {
    const auto spv = resolveProgram(src, name);
    if (spv.empty()) {
        return Status::error(StatusCode::Unsupported,
                             std::string("CyNSD: SPIR-V program not available: ") + std::string(name));
    }
    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spv;
    kd.entryPoint = "main";
    kd.storageBufferCount = storageBuffers;
    kd.pushConstantBytes = pushBytes;
    kd.allowPushDescriptors = true;
    kd.specializationConstants = std::span<const uint32_t>(&influences, 1u); // kInfluences of the kernels
    return cynnl::vk::ComputeKernel::create(ctx, kd);
}

// Device-local buffers filled from host memory in one submission.
class Uploader {
public:
    explicit Uploader(const cynnl::vk::VkContext& ctx) : ctx_(ctx) {}

    Result<GpuBuffer> add(const void* data, uint64_t bytes, uint64_t& counter) {
        const uint64_t size = std::max<uint64_t>((bytes + 15u) & ~uint64_t(15u), 16u);
        // TRANSFER_SRC: a host can read back coefficientBuffer()
        auto dev = GpuBuffer::create(ctx_, size,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!dev.ok()) {
            return dev.status();
        }
        counter += size;
        if (bytes > 0u && data != nullptr) {
            auto stage = GpuBuffer::create(ctx_, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (!stage.ok()) {
                return stage.status();
            }
            if (auto st = stage.value().uploadHost(data, bytes); !st.ok()) {
                return st;
            }
            copies_.push_back(Copy{stage.value().handle(), dev.value().handle(), bytes});
            staging_.push_back(std::move(stage.value()));
        }
        return dev;
    }

    Status submit(VkQueue queue, VkCommandPool pool) {
        if (copies_.empty()) {
            return Status::success();
        }
        auto st = cynnl::vk::submitOneShot(ctx_, queue, pool, [&](VkCommandBuffer cmd) {
            for (const Copy& c : copies_) {
                const VkBufferCopy region{0u, 0u, c.bytes};
                ctx_.table().vkCmdCopyBuffer(cmd, c.src, c.dst, 1u, &region);
            }
            ctx_.barrierTransferToCompute(cmd);
        });
        copies_.clear();
        staging_.clear();
        return st;
    }

private:
    struct Copy {
        VkBuffer src;
        VkBuffer dst;
        uint64_t bytes;
    };
    cynnl::vk::VkContext ctx_;
    std::vector<Copy> copies_;
    std::vector<GpuBuffer> staging_;
};

struct FrameSlot {
    // poses = 1, or 2 with previousPositions (current, then previous)
    GpuBuffer features;   // [maxInstances][poses][featureDim] FP32 (network input)
    GpuBuffer bones;      // [maxInstances][poses][boneCount] GpuBone
    GpuBuffer offsets;    // [poses][maxInstances] uint32 byte offsets into the bound output slices
};

} // namespace

struct VkNsdSession::Impl {
    cynnl::vk::VkContext ctx;
    VkNsdSessionCreateInfo info;
    NsdAsset asset;
    uint32_t vertexCount = 0;
    uint32_t boneCount = 0;
    uint32_t featureDim = 0;
    uint32_t poses = 1; // poses kept per instance: current (+ previous)
    bool hasTangents = false;
    uint32_t flags = 0;

    GpuBuffer restPos, restNrm, restTan, skinIdx, skinW, slotMap, basis, modeScales;
    GpuBuffer coeffs;
    GpuBuffer dummy;
    std::vector<FrameSlot> slots;
    uint32_t currentSlot = 0;

    // Host copies of the current slot's data, uploaded by the next record call.
    std::vector<float> hostFeatures;
    std::vector<GpuBone> hostBones;
    std::vector<uint32_t> hostOffsets;
    std::vector<uint8_t> hasPrevious; // the host gave the previous pose of the instance in this frame
    bool dirty = true;

    cynnl::vk::VkNetwork network;
    cynnl::vk::InlineEvalDescBuffer evalDesc; // Mode 2
    cynnl::vk::InlineInferBindings inlineBindings;
    cynnl::vk::ComputeKernel kernel;
    cynnl::vk::ComputeKernel previousKernel; // also writes the previous positions
    cynnl::vk::DescriptorArena arena;
    VkNsdMemoryStats mem;

    Status flushHost() {
        if (!dirty) {
            return Status::success();
        }
        FrameSlot& s = slots[currentSlot];
        if (poses == 2u) {
            for (uint32_t i = 0; i < info.maxInstances; ++i) { // no previous pose given: no motion
                if (hasPrevious[i] == 0u) {
                    float* f = &hostFeatures[size_t(i) * 2u * featureDim];
                    std::copy_n(f, featureDim, f + featureDim);
                    GpuBone* b = &hostBones[size_t(i) * 2u * boneCount];
                    std::copy_n(b, boneCount, b + boneCount);
                }
            }
        }
        if (!hostFeatures.empty()) {
            if (auto st = s.features.uploadHost(hostFeatures.data(), hostFeatures.size() * sizeof(float)); !st.ok()) {
                return st;
            }
        }
        if (auto st = s.bones.uploadHost(hostBones.data(), hostBones.size() * sizeof(GpuBone)); !st.ok()) {
            return st;
        }
        dirty = false;
        return Status::success();
    }

    // `pose`: 0 = current, 1 = previous (previousPositions).
    Status setPose(const char* what, uint32_t instance, uint32_t pose, std::span<const Quat> localRotations,
                   std::span<const Mat3x4> skin) {
        float features[kMaxActiveBones * kFeaturesPerBone];
        const std::span<float> f(features, featureDim);
        if (auto st = computePoseFeatures(asset.skeleton, asset.activeBones, localRotations, f); !st.ok()) {
            return st;
        }
        return setFeatures(what, instance, pose, f, skin);
    }

    Status setFeatures(const char* what, uint32_t instance, uint32_t pose, std::span<const float> features,
                       std::span<const Mat3x4> skin) {
        if (instance >= info.maxInstances) {
            return Status::error(StatusCode::OutOfRange, std::string(what) + ": instance >= maxInstances");
        }
        if (pose >= poses) {
            return Status::error(StatusCode::InvalidArgument,
                                 std::string(what) + ": needs VkNsdSessionCreateInfo::previousPositions");
        }
        if (features.size() < featureDim) {
            return Status::error(StatusCode::InvalidArgument, std::string(what) + ": expected featureDim() floats");
        }
        if (auto st = writeBones(instance, pose, skin); !st.ok()) {
            return st;
        }
        std::copy_n(features.data(), featureDim, &hostFeatures[(size_t(instance) * poses + pose) * featureDim]);
        if (pose == 1u) {
            hasPrevious[instance] = 1u;
        }
        return Status::success();
    }

    Status writeBones(uint32_t instance, uint32_t pose, std::span<const Mat3x4> skin) {
        if (skin.size() < boneCount) {
            return Status::error(StatusCode::InvalidArgument, "VkNsdSession: skinning palette smaller than the skeleton");
        }
        GpuBone* dst = &hostBones[(size_t(instance) * poses + pose) * boneCount];
        for (uint32_t b = 0; b < boneCount; ++b) {
            const Mat3x4& m = skin[b];
            std::memcpy(dst[b].row0, m.m[0], sizeof(float) * 4u);
            std::memcpy(dst[b].row1, m.m[1], sizeof(float) * 4u);
            std::memcpy(dst[b].row2, m.m[2], sizeof(float) * 4u);
            const DualQuat d = dualQuatFromMat3x4(m);
            dst[b].real = d.real;
            dst[b].dual = d.dual;
        }
        dirty = true;
        return Status::success();
    }
};

VkNsdSession::VkNsdSession() = default;
VkNsdSession::~VkNsdSession() = default;
VkNsdSession::VkNsdSession(VkNsdSession&&) noexcept = default;
VkNsdSession& VkNsdSession::operator=(VkNsdSession&&) noexcept = default;

Result<VkNsdSession> VkNsdSession::create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool commandPool,
                                          const NsdAsset& asset, const MeshView& mesh,
                                          const VkNsdSessionCreateInfo& info) try {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNsdSession: invalid VkContext");
    }
    if (auto st = asset.validate(); !st.ok()) {
        return st;
    }
    const uint32_t v = mesh.vertexCount();
    if (v != asset.vertexCount || mesh.restNormals.size() != v ||
        (!mesh.restTangents.empty() && mesh.restTangents.size() != v)) {
        return Status::error(StatusCode::InvalidArgument, "VkNsdSession: rest mesh does not match the asset");
    }
    const uint32_t influences = mesh.influencesPerVertex();
    if (influences == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "VkNsdSession: skinIndices and skinWeights must both hold 4 or 8 values per vertex");
    }
    if (info.checkRestMeshCrc && asset.restMeshCrc != 0u && positionsCrc(mesh.restPositions) != asset.restMeshCrc) {
        return Status::error(StatusCode::InvalidArgument,
                             "VkNsdSession: rest mesh positions differ from the mesh the asset was baked on");
    }
    if (info.maxInstances == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNsdSession: maxInstances must be > 0");
    }
    const uint32_t boneCount = asset.skeleton.boneCount();
    for (uint32_t idx : mesh.skinIndices) {
        if (idx >= boneCount) {
            return Status::error(StatusCode::OutOfRange, "VkNsdSession: skin index out of the skeleton");
        }
    }
    if (auto st = checkSkinWeights(mesh.skinWeights, influences); !st.ok()) {
        return st;
    }

    auto impl = std::make_unique<Impl>();
    Impl& m = *impl;
    m.ctx = ctx;
    m.info = info;
    m.asset = asset;
    m.vertexCount = v;
    m.boneCount = boneCount;
    m.featureDim = static_cast<uint32_t>(asset.activeBones.size()) * kFeaturesPerBone;
    m.poses = info.previousPositions ? 2u : 1u;
    m.hasTangents = !mesh.restTangents.empty();
    m.flags = (asset.isSparse() ? kFlagSparse : 0u) | (asset.hasNormalBasis ? kFlagNormalBasis : 0u) |
              (m.hasTangents ? kFlagTangents : 0u);
    const bool residual = asset.mode == DeformerMode::PerVertexResidual;

    // ---- Network -----------------------------------------------------------------------------
    auto cpuNet = cynnl::deserializeNetwork(asset.networkBytes);
    if (!cpuNet.ok()) {
        return cpuNet.status();
    }
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = cpuNet.value().config();
    nci.maxBatchSize = residual ? 64u : info.maxInstances * m.poses;
    nci.maxInferBatchSize = nci.maxBatchSize;
    nci.maxTrainBatchSize = nci.maxBatchSize;
    nci.enableTraining = false;
    nci.inferBackend = residual ? cynnl::ExecutionBackend::GpuFp16 : info.inferBackend;
    nci.trainBackend = cynnl::ExecutionBackend::Auto;
    nci.maxFramesInFlight = info.maxFramesInFlight;
    if (residual) {
        const auto compat = cynnl::vk::queryInlineCompatibility(nci.config, ctx.capabilities());
        if (!compat.fp16.supported) {
            return Status::error(StatusCode::Unsupported,
                                 "VkNsdSession: inline FP16 evaluation unsupported: " + compat.fp16.reason);
        }
    }
    auto net = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!net.ok()) {
        return net.status();
    }
    m.network = std::move(net.value());
    if (auto st = m.network.uploadFromCpu(queue, commandPool, cpuNet.value()); !st.ok()) {
        return st;
    }
    m.mem.network = m.network.allocatedDeviceMemoryBytes();

    // ---- Rest mesh, basis -------------------------------------------------------------------
    Uploader up(ctx);
    auto put = [&](GpuBuffer& dst, const void* data, uint64_t bytes, uint64_t& counter) -> Status {
        auto b = up.add(data, bytes, counter);
        if (!b.ok()) {
            return b.status();
        }
        dst = std::move(b.value());
        return Status::success();
    };
    Status st = put(m.restPos, mesh.restPositions.data(), uint64_t(v) * sizeof(Vec3), m.mem.restMesh);
    if (st.ok()) st = put(m.restNrm, mesh.restNormals.data(), uint64_t(v) * sizeof(Vec3), m.mem.restMesh);
    if (st.ok() && m.hasTangents) st = put(m.restTan, mesh.restTangents.data(), uint64_t(v) * sizeof(Vec4), m.mem.restMesh);
    if (st.ok()) st = put(m.skinIdx, mesh.skinIndices.data(), mesh.skinIndices.size_bytes(), m.mem.restMesh);
    if (st.ok()) st = put(m.skinW, mesh.skinWeights.data(), mesh.skinWeights.size_bytes(), m.mem.restMesh);
    if (st.ok() && asset.isSparse()) {
        st = put(m.slotMap, asset.vertexSlots.data(), uint64_t(v) * 4u, m.mem.restMesh);
    }
    if (st.ok() && !residual) {
        st = put(m.basis, asset.basisPacked.data(), asset.basisBytes(), m.mem.basis);
        if (st.ok()) st = put(m.modeScales, asset.modeScales.data(), asset.modeScales.size() * sizeof(float), m.mem.basis);
        if (st.ok()) {
            st = put(m.coeffs, nullptr, uint64_t(info.maxInstances) * m.poses * asset.modeCount * sizeof(float),
                     m.mem.perFrame);
        }
    }
    uint64_t dummyBytes = 0;
    if (st.ok()) st = put(m.dummy, nullptr, 256u, dummyBytes);
    if (st.ok()) st = up.submit(queue, commandPool);
    if (!st.ok()) {
        return st;
    }

    // ---- Per-frame slots -----------------------------------------------------------------------
    const uint32_t slotCount = std::max(1u, info.maxFramesInFlight);
    m.slots.resize(slotCount);
    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (FrameSlot& s : m.slots) {
        const uint64_t rows = uint64_t(info.maxInstances) * m.poses;
        const uint64_t fBytes = std::max<uint64_t>(rows * m.featureDim * sizeof(float), 16u);
        const uint64_t bBytes = rows * boneCount * sizeof(GpuBone);
        const uint64_t oBytes = std::max<uint64_t>(rows * 4u, 16u);
        auto f = GpuBuffer::create(ctx, fBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        auto b = GpuBuffer::create(ctx, bBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        auto o = GpuBuffer::create(ctx, oBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        if (!f.ok()) return f.status();
        if (!b.ok()) return b.status();
        if (!o.ok()) return o.status();
        s.features = std::move(f.value());
        s.bones = std::move(b.value());
        s.offsets = std::move(o.value());
        m.mem.perFrame += fBytes + bBytes + oBytes;
    }
    m.hostFeatures.assign(size_t(info.maxInstances) * m.poses * m.featureDim, 0.0f);
    m.hostBones.assign(size_t(info.maxInstances) * m.poses * boneCount, GpuBone{});
    m.hostOffsets.assign(size_t(info.maxInstances) * m.poses, 0u);
    m.hasPrevious.assign(info.maxInstances, 0u);
    // Rest pose for every instance until the host sets one.
    std::vector<Mat3x4> identity(boneCount);
    for (uint32_t i = 0; i < info.maxInstances; ++i) {
        (void)m.writeBones(i, 0u, identity);
    }

    // ---- Kernel ----------------------------------------------------------------------------------
    if (residual) {
        auto desc = cynnl::vk::InlineEvalDescBuffer::create(ctx, m.network, info.useEmaWeights);
        if (!desc.ok()) {
            return desc.status();
        }
        m.evalDesc = std::move(desc.value());
        m.inlineBindings = cynnl::vk::inlineInferBindings(m.network, info.useEmaWeights);
    }
    auto kernel = makeKernel(ctx, info.shaderSource, residual ? "cynsd_residual" : "cynsd_deform",
                             residual ? kResidualBuffers : kDeformBuffers,
                             residual ? uint32_t(sizeof(ResidualPush)) : uint32_t(sizeof(DeformPush)), influences);
    if (!kernel.ok()) {
        return kernel.status();
    }
    m.kernel = std::move(kernel.value());
    if (info.previousPositions) {
        auto previous = makeKernel(ctx, info.shaderSource, residual ? "cynsd_residual_previous" : "cynsd_deform_previous",
                                   (residual ? kResidualBuffers : kDeformBuffers) + 1u,
                                   residual ? uint32_t(sizeof(ResidualPush)) : uint32_t(sizeof(DeformPush)), influences);
        if (!previous.ok()) {
            return previous.status();
        }
        m.previousKernel = std::move(previous.value());
    }
    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = slotCount;
    ad.maxBuffersPerSet = kResidualBuffers + 1u;
    auto arena = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arena.ok()) {
        return arena.status();
    }
    m.arena = std::move(arena.value());

    VkNsdSession s;
    s.impl_ = std::move(impl);
    return s;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "VkNsdSession: out of memory");
}

void VkNsdSession::beginFrame(uint32_t frameSlot) noexcept {
    Impl& m = *impl_;
    m.currentSlot = frameSlot % static_cast<uint32_t>(m.slots.size());
    if (m.info.maxFramesInFlight > 0u) {
        m.network.beginFrame(frameSlot);
        m.arena.beginFrame(m.currentSlot);
    }
    std::fill(m.hasPrevious.begin(), m.hasPrevious.end(), uint8_t{0u});
    m.dirty = true;
}

Status VkNsdSession::setInstancePose(uint32_t instance, std::span<const Quat> localRotations,
                                     std::span<const Mat3x4> skinningMatrices) {
    return impl_->setPose("setInstancePose", instance, 0u, localRotations, skinningMatrices);
}

Status VkNsdSession::setInstanceFeatures(uint32_t instance, std::span<const float> features,
                                         std::span<const Mat3x4> skinningMatrices) {
    return impl_->setFeatures("setInstanceFeatures", instance, 0u, features, skinningMatrices);
}

Status VkNsdSession::setInstancePreviousPose(uint32_t instance, std::span<const Quat> localRotations,
                                             std::span<const Mat3x4> skinningMatrices) {
    return impl_->setPose("setInstancePreviousPose", instance, 1u, localRotations, skinningMatrices);
}

Status VkNsdSession::setInstancePreviousFeatures(uint32_t instance, std::span<const float> features,
                                                 std::span<const Mat3x4> skinningMatrices) {
    return impl_->setFeatures("setInstancePreviousFeatures", instance, 1u, features, skinningMatrices);
}

Status VkNsdSession::recordInfer(VkCommandBuffer cmd, uint32_t instanceCount) {
    Impl& m = *impl_;
    if (m.asset.mode != DeformerMode::NeuralPca) {
        return Status::success();
    }
    if (instanceCount == 0u || instanceCount > m.info.maxInstances) {
        return Status::error(StatusCode::InvalidArgument, "recordInfer: instanceCount out of [1, maxInstances]");
    }
    if (auto st = m.flushHost(); !st.ok()) {
        return st;
    }
    const FrameSlot& s = m.slots[m.currentSlot];
    const uint32_t samples = instanceCount * m.poses;
    return m.network.recordInfer(cmd, s.features.slice(0, uint64_t(samples) * m.featureDim * sizeof(float)),
                                 m.coeffs.slice(0, uint64_t(samples) * m.asset.modeCount * sizeof(float)), samples,
                                 m.info.useEmaWeights, 0u);
}

Status VkNsdSession::recordDeformPass(VkCommandBuffer cmd, uint32_t instanceCount,
                                      std::span<const InstanceOutput> outputs, const VertexLayout& layout,
                                      BufferSlice coefficientsOverride) {
    Impl& m = *impl_;
    if (instanceCount == 0u || instanceCount > m.info.maxInstances || outputs.size() < instanceCount) {
        return Status::error(StatusCode::InvalidArgument, "recordDeformPass: instanceCount / outputs mismatch");
    }
    const auto attrEnd = [&](uint32_t off, uint32_t bytes) { return off == kNoAttribute ? 0u : off + bytes; };
    const uint32_t vertexBytes = std::max({attrEnd(layout.positionOffset, 12u), attrEnd(layout.normalOffset, 12u),
                                           attrEnd(layout.tangentOffset, 16u)});
    if (vertexBytes == 0u || (layout.stride % 4u) != 0u || vertexBytes > layout.stride ||
        (layout.positionOffset != kNoAttribute && layout.positionOffset % 4u) ||
        (layout.normalOffset != kNoAttribute && layout.normalOffset % 4u) ||
        (layout.tangentOffset != kNoAttribute && layout.tangentOffset % 4u)) {
        return Status::error(StatusCode::InvalidArgument, "recordDeformPass: invalid vertex layout");
    }
    if (layout.tangentOffset != kNoAttribute && !m.hasTangents) {
        return Status::error(StatusCode::InvalidArgument, "recordDeformPass: tangents requested without rest tangents");
    }
    const bool previous = layout.previousStride != 0u;
    if (previous && m.poses != 2u) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordDeformPass: previousStride needs VkNsdSessionCreateInfo::previousPositions");
    }
    if (previous && (layout.previousStride < 12u || layout.previousStride % 4u != 0u)) {
        return Status::error(StatusCode::InvalidArgument, "recordDeformPass: invalid previousStride");
    }
    const bool residual = m.asset.mode == DeformerMode::PerVertexResidual;
    BufferSlice coeffs = coefficientsOverride.valid() ? coefficientsOverride : m.coeffs.slice();
    if (!residual && coeffs.size < uint64_t(instanceCount) * m.poses * m.asset.modeCount * sizeof(float)) {
        return Status::error(StatusCode::InvalidArgument, "recordDeformPass: coefficient buffer too small");
    }
    const uint64_t needed = uint64_t(m.vertexCount - 1u) * layout.stride + vertexBytes;
    const uint64_t neededPrevious = uint64_t(m.vertexCount - 1u) * layout.previousStride + 12u;
    const uint64_t align = std::max<uint64_t>(m.ctx.limits().minStorageBufferOffsetAlignment, 4u);
    for (uint32_t i = 0; i < instanceCount; ++i) {
        const BufferSlice& b = outputs[i].buffer;
        if (!b.valid() || b.size < needed || (b.offset % 4u) != 0u) {
            return Status::error(StatusCode::InvalidArgument, "recordDeformPass: output slice too small or misaligned");
        }
        const BufferSlice& p = outputs[i].previousPositions;
        if (previous && (!p.valid() || p.size < neededPrevious || (p.offset % 4u) != 0u)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "recordDeformPass: slice of the previous positions missing, too small or misaligned");
        }
    }

    // Runs of consecutive instances writing into the same VkBuffers: one dispatch each.
    struct Run {
        uint32_t first, count;
        BufferSlice bind, bindPrevious;
    };
    // Range of the VkBuffer that holds the slices of instances [i, j), and their offsets in it.
    const auto bindRange = [&](uint32_t i, uint32_t j, BufferSlice InstanceOutput::*slice, uint32_t* offsets,
                               BufferSlice& bind) -> Status {
        uint64_t lo = ~uint64_t(0);
        uint64_t hi = 0;
        for (uint32_t k = i; k < j; ++k) {
            const BufferSlice& b = outputs[k].*slice;
            lo = std::min<uint64_t>(lo, b.offset);
            hi = std::max<uint64_t>(hi, b.offset + b.size);
        }
        const uint64_t base = lo - (lo % align);
        if (hi - base > m.ctx.limits().maxStorageBufferRange) {
            return Status::error(StatusCode::OutOfRange,
                                 "recordDeformPass: instances of one buffer span more than maxStorageBufferRange");
        }
        for (uint32_t k = i; k < j; ++k) {
            offsets[k] = static_cast<uint32_t>((outputs[k].*slice).offset - base);
        }
        bind = BufferSlice{(outputs[i].*slice).buffer, base, hi - base, 0};
        return Status::success();
    };
    const uint32_t previousOffsetBase = m.info.maxInstances;
    std::vector<Run> runs;
    for (uint32_t i = 0; i < instanceCount;) {
        uint32_t j = i + 1u;
        while (j < instanceCount && outputs[j].buffer.buffer == outputs[i].buffer.buffer &&
               (!previous || outputs[j].previousPositions.buffer == outputs[i].previousPositions.buffer)) {
            ++j;
        }
        Run run{i, j - i, {}, {}};
        if (auto st = bindRange(i, j, &InstanceOutput::buffer, m.hostOffsets.data(), run.bind); !st.ok()) {
            return st;
        }
        if (previous) {
            if (auto st = bindRange(i, j, &InstanceOutput::previousPositions, m.hostOffsets.data() + previousOffsetBase,
                                    run.bindPrevious);
                !st.ok()) {
                return st;
            }
        }
        runs.push_back(run);
        i = j;
    }
    if (auto st = m.flushHost(); !st.ok()) {
        return st;
    }
    const FrameSlot& s = m.slots[m.currentSlot];
    if (auto st = s.offsets.uploadHost(m.hostOffsets.data(), uint64_t(instanceCount) * 4u); !st.ok()) {
        return st;
    }
    if (previous) {
        if (auto st = s.offsets.uploadHost(m.hostOffsets.data() + previousOffsetBase, uint64_t(instanceCount) * 4u,
                                           uint64_t(previousOffsetBase) * 4u);
            !st.ok()) {
            return st;
        }
    }
    // Inputs written by earlier compute / transfer work (recordInfer, uploads) are visible.
    m.ctx.barrierAllComputeTransfer(cmd);

    const BufferSlice dummy = m.dummy.slice();
    const auto orDummy = [&](const GpuBuffer& b) { return b.valid() ? b.slice() : dummy; };
    const auto sliceOrDummy = [&](const BufferSlice& b) { return b.valid() ? b : dummy; };
    cynnl::vk::ComputeKernel& kernel = previous ? m.previousKernel : m.kernel;
    for (const Run& r : runs) {
        if (!residual) {
            DeformPush pc{};
            pc.vertexCount = m.vertexCount;
            pc.activeCount = m.asset.activeVertexCount;
            pc.modeCount = m.asset.modeCount;
            pc.boneCount = m.boneCount * m.poses;
            pc.instanceBase = r.first;
            pc.instanceCount = r.count;
            pc.skinning = static_cast<uint32_t>(m.asset.skinning);
            pc.flags = m.flags;
            pc.stride = layout.stride;
            pc.positionOffset = layout.positionOffset;
            pc.normalOffset = layout.normalOffset;
            pc.tangentOffset = layout.tangentOffset;
            pc.coeffStride = m.asset.modeCount * m.poses;
            pc.previousStride = layout.previousStride;
            pc.previousBone = m.boneCount;
            pc.previousOffsetBase = previousOffsetBase;
            const BufferSlice bufs[kDeformBuffers + 1u] = {
                m.restPos.slice(), m.restNrm.slice(), orDummy(m.restTan), m.skinIdx.slice(), m.skinW.slice(),
                orDummy(m.slotMap), m.basis.slice(), m.modeScales.slice(), coeffs, s.bones.slice(),
                s.offsets.slice(), r.bind, r.bindPrevious};
            if (auto st = kernel.bind(cmd, std::span(bufs).first(kDeformBuffers + (previous ? 1u : 0u)), &pc, sizeof(pc),
                                      &m.arena);
                !st.ok()) {
                return st;
            }
            kernel.dispatch(cmd, divUp(m.vertexCount, kDeformGroup), 1u, divUp(r.count, kInstanceTile));
        } else {
            ResidualPush pc{};
            pc.vertexCount = m.vertexCount;
            pc.activeCount = m.asset.activeVertexCount;
            pc.featureDim = m.featureDim;
            pc.boneCount = m.boneCount * m.poses;
            pc.instanceBase = r.first;
            pc.instanceCount = r.count;
            pc.skinning = static_cast<uint32_t>(m.asset.skinning);
            pc.flags = m.flags;
            pc.stride = layout.stride;
            pc.positionOffset = layout.positionOffset;
            pc.normalOffset = layout.normalOffset;
            pc.tangentOffset = layout.tangentOffset;
            pc.networkId = 0u;
            pc.boxMin[0] = m.asset.residualBoxMin.x;
            pc.boxMin[1] = m.asset.residualBoxMin.y;
            pc.boxMin[2] = m.asset.residualBoxMin.z;
            pc.boxInvExtent[0] = m.asset.residualBoxInvExtent.x;
            pc.boxInvExtent[1] = m.asset.residualBoxInvExtent.y;
            pc.boxInvExtent[2] = m.asset.residualBoxInvExtent.z;
            pc.posScale = m.asset.residualPosScale;
            pc.nrmScale = m.asset.residualNrmScale;
            pc.featureStride = m.featureDim * m.poses;
            pc.previousStride = layout.previousStride;
            pc.previousBone = m.boneCount;
            pc.previousOffsetBase = previousOffsetBase;
            using IB = cynnl::vk::InlineBinding;
            const auto& nb = m.inlineBindings;
            const BufferSlice bufs[kResidualBuffers + 1u] = {
                m.restPos.slice(), m.restNrm.slice(), orDummy(m.restTan), m.skinIdx.slice(), m.skinW.slice(),
                orDummy(m.slotMap), s.features.slice(), s.bones.slice(), s.offsets.slice(), r.bind,
                m.evalDesc.slice(), sliceOrDummy(nb[IB::EncodingSlices]), sliceOrDummy(nb[IB::GridLevels]),
                sliceOrDummy(nb[IB::EncodingParamsFp16]), sliceOrDummy(nb[IB::MlpLayers]),
                sliceOrDummy(nb[IB::MlpFp16]), sliceOrDummy(nb[IB::CoopLayers]), sliceOrDummy(nb[IB::CoopWeights]),
                sliceOrDummy(nb[IB::CoopBiases]), r.bindPrevious};
            if (auto st = kernel.bind(cmd, std::span(bufs).first(kResidualBuffers + (previous ? 1u : 0u)), &pc,
                                      sizeof(pc), &m.arena);
                !st.ok()) {
                return st;
            }
            kernel.dispatch(cmd, divUp(m.vertexCount, kResidualGroup), 1u, r.count);
        }
    }
    return Status::success();
}

Status VkNsdSession::recordDeform(VkCommandBuffer cmd, uint32_t instanceCount, std::span<const InstanceOutput> outputs,
                                  const VertexLayout& layout) {
    if (auto st = recordInfer(cmd, instanceCount); !st.ok()) {
        return st;
    }
    return recordDeformPass(cmd, instanceCount, outputs, layout);
}

void VkNsdSession::recordOutputBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 dstStage,
                                       VkAccessFlags2 dstAccess) const {
    impl_->ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, dstStage,
                             dstAccess);
}

const NsdAsset& VkNsdSession::asset() const noexcept { return impl_->asset; }
uint32_t VkNsdSession::vertexCount() const noexcept { return impl_->vertexCount; }
uint32_t VkNsdSession::featureDim() const noexcept { return impl_->featureDim; }
uint32_t VkNsdSession::maxInstances() const noexcept { return impl_->info.maxInstances; }
BufferSlice VkNsdSession::coefficientBuffer() const noexcept {
    return impl_->coeffs.valid() ? impl_->coeffs.slice() : BufferSlice{};
}
cynnl::ExecutionBackend VkNsdSession::inferBackend() const noexcept { return impl_->network.activeInferBackend(); }
VkNsdMemoryStats VkNsdSession::memoryStats() const noexcept { return impl_->mem; }

} // namespace cynsd::vk
