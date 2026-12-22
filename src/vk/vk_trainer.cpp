// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/vk/vk_trainer.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/gather_kernel.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <new>
#include <vector>

namespace cynsd::vk {

namespace {

using cynnl::vk::GpuBuffer;

Result<GpuBuffer> uploadDevice(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, const void* data,
                               uint64_t bytes) {
    const uint64_t size = std::max<uint64_t>((bytes + 15u) & ~uint64_t(15u), 16u);
    auto stage = GpuBuffer::create(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) {
        return stage.status();
    }
    if (auto st = stage.value().uploadHost(data, bytes); !st.ok()) {
        return st;
    }
    auto dev = GpuBuffer::create(ctx, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dev.ok()) {
        return dev.status();
    }
    if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            const VkBufferCopy c{0u, 0u, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, stage.value().handle(), dev.value().handle(), 1u, &c);
            ctx.barrierTransferToCompute(cmd);
        });
        !st.ok()) {
        return st;
    }
    return dev;
}

Result<GpuBuffer> deviceBuffer(const cynnl::vk::VkContext& ctx, uint64_t bytes) {
    return GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

} // namespace

Result<GpuTrainResult> trainNetworkGpu(const GpuTrainerContext& context, cynnl::CpuNetwork& network,
                                       const GpuTrainRequest& req) try {
    const cynnl::vk::VkContext& ctx = context.ctx;
    if (!ctx.valid() || context.queue == VK_NULL_HANDLE || context.commandPool == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "trainNetworkGpu: invalid device context");
    }
    const uint32_t inDim = network.inputDim();
    const uint32_t outDim = network.outputDim();
    if (req.poolCount == 0u || req.batchSize == 0u || req.inputs.size() < size_t(req.poolCount) * inDim ||
        req.targets.size() < size_t(req.poolCount) * outDim) {
        return Status::error(StatusCode::InvalidArgument, "trainNetworkGpu: empty or inconsistent sample pool");
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto log = [&](const char* fmt, auto... args) {
        if (req.log) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), fmt, args...);
            req.log(buf);
        }
    };

    // Pool rows that fit one storage-buffer binding (evenly strided subsample otherwise).
    const uint64_t range = ctx.limits().maxStorageBufferRange;
    const uint64_t maxRows = std::min<uint64_t>(range / (uint64_t(inDim) * 4u), range / (uint64_t(outDim) * 4u));
    const uint32_t rows = static_cast<uint32_t>(std::min<uint64_t>(req.poolCount, maxRows));
    std::span<const float> poolIn = req.inputs.first(size_t(req.poolCount) * inDim);
    std::span<const float> poolTgt = req.targets.first(size_t(req.poolCount) * outDim);
    std::vector<float> subIn, subTgt;
    if (rows < req.poolCount) {
        subIn.resize(size_t(rows) * inDim);
        subTgt.resize(size_t(rows) * outDim);
        for (uint32_t i = 0; i < rows; ++i) {
            const uint64_t src = uint64_t(i) * req.poolCount / rows;
            std::copy_n(&poolIn[size_t(src) * inDim], inDim, &subIn[size_t(i) * inDim]);
            std::copy_n(&poolTgt[size_t(src) * outDim], outDim, &subTgt[size_t(i) * outDim]);
        }
        poolIn = subIn;
        poolTgt = subTgt;
        log("[cynsd-bake]   GPU pool subsampled to %u of %u rows (maxStorageBufferRange)", rows, req.poolCount);
    }

    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = network.config();
    nci.maxBatchSize = req.batchSize;
    nci.maxTrainBatchSize = req.batchSize;
    nci.maxInferBatchSize = req.batchSize;
    nci.enableTraining = true;
    nci.maxFramesInFlight = 0u;
    auto netRes = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!netRes.ok()) {
        return netRes.status();
    }
    cynnl::vk::VkNetwork& net = netRes.value();
    if (auto st = net.uploadFromCpu(context.queue, context.commandPool, network); !st.ok()) {
        return st;
    }
    auto gatherRes = cynnl::vk::GatherKernel::create(ctx);
    if (!gatherRes.ok()) {
        return gatherRes.status();
    }
    cynnl::vk::GatherKernel& gather = gatherRes.value();

    auto inBuf = uploadDevice(ctx, context.queue, context.commandPool, poolIn.data(), poolIn.size_bytes());
    if (!inBuf.ok()) return inBuf.status();
    auto tgtBuf = uploadDevice(ctx, context.queue, context.commandPool, poolTgt.data(), poolTgt.size_bytes());
    if (!tgtBuf.ok()) return tgtBuf.status();
    auto batchIn = deviceBuffer(ctx, uint64_t(req.batchSize) * inDim * 4u);
    if (!batchIn.ok()) return batchIn.status();
    auto batchTgt = deviceBuffer(ctx, uint64_t(req.batchSize) * outDim * 4u);
    if (!batchTgt.ok()) return batchTgt.status();
    auto countBuf = deviceBuffer(ctx, 16u);
    if (!countBuf.ok()) return countBuf.status();

    const auto inSlice = inBuf.value().slice(0, uint64_t(rows) * inDim * 4u);
    const auto tgtSlice = tgtBuf.value().slice(0, uint64_t(rows) * outDim * 4u);
    const auto bInSlice = batchIn.value().slice(0, uint64_t(req.batchSize) * inDim * 4u);
    const auto bTgtSlice = batchTgt.value().slice(0, uint64_t(req.batchSize) * outDim * 4u);
    const auto countSlice = countBuf.value().slice(0, 4u);

    const uint32_t perSubmit = std::max(1u, req.stepsPerSubmit);
    float lastLoss = 0.0f;
    for (uint32_t step = 0; step < req.steps;) {
        const uint32_t end = std::min(req.steps, step + perSubmit);
        Status recErr = Status::success();
        auto st = cynnl::vk::submitOneShot(ctx, context.queue, context.commandPool, [&](VkCommandBuffer cmd) {
            for (uint32_t s = step; s < end && recErr.ok(); ++s) {
                cynnl::vk::GatherRecordInfo gi{};
                gi.poolInputs = inSlice;
                gi.poolTargets = tgtSlice;
                gi.poolCount = rows;
                gi.batchSize = req.batchSize;
                gi.seed = req.seed * 0x9E3779B97F4A7C15ull + s; // same seeds as the CPU trainer
                gi.sequentialIfFits = false;
                gi.inputDim = inDim;
                gi.targetDim = outDim;
                gi.outInputs = bInSlice;
                gi.outTargets = bTgtSlice;
                gi.outCount = countSlice;
                recErr = gather.record(cmd, gi);
                if (recErr.ok()) {
                    recErr = net.recordTrainStepIndirect(cmd, bInSlice, bTgtSlice, countSlice, req.batchSize, 0u);
                }
            }
        });
        if (!st.ok()) return st;
        if (!recErr.ok()) return recErr;
        const uint32_t begin = step;
        step = end;
        if (step == req.steps || (step / 1000u) != (begin / 1000u)) { // crossed a multiple of 1000
            auto state = net.readTrainState(context.queue, context.commandPool, 0u);
            if (!state.ok()) {
                return state.status();
            }
            lastLoss = state.value().loss;
            log("[cynsd-bake]   step %5u  loss %.6f (gpu, last batch)", step, double(lastLoss));
        }
    }
    if (auto st = net.downloadToCpu(context.queue, context.commandPool, network); !st.ok()) {
        return st;
    }
    GpuTrainResult r;
    r.finalLoss = lastLoss;
    r.backendName = ctx.capabilities().deviceName + " (" + cynnl::executionBackendName(net.activeTrainBackend()) + ")";
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r.poolRowsUsed = rows;
    return r;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "trainNetworkGpu: out of memory");
}

} // namespace cynsd::vk
