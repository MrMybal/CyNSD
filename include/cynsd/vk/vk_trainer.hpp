// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// GPU training of a baker network (cynsd::bake::bakeDeformer with BakeBackend::Gpu / Auto).
// The sample pool is uploaded once to VRAM; every step is a CyNNL GatherKernel batch (the sampling
// rule of CpuNetwork::trainStepGather) followed by VkNetwork::recordTrainStepIndirect, many steps per
// submission. The trained weights are downloaded back into the CpuNetwork.

#pragma once

#include "cynsd/core/types.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/vk/context.hpp"

#include <functional>
#include <span>
#include <string>

namespace cynsd::vk {

// Non-owning device handles (an engine's or cynnl::vk::HeadlessHost's).
struct GpuTrainerContext {
    cynnl::vk::VkContext ctx;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
};

struct GpuTrainRequest {
    std::span<const float> inputs;   // [poolCount][inputDim]
    std::span<const float> targets;  // [poolCount][outputDim]
    uint32_t poolCount = 0;
    uint32_t steps = 0;
    uint32_t batchSize = 0;
    uint64_t seed = 0;
    uint32_t stepsPerSubmit = 250;
    std::function<void(const std::string&)> log;
};

struct GpuTrainResult {
    float finalLoss = 0.0f;      // loss of the last step
    std::string backendName;     // "<device> (<CyNNL train backend>)"
    double seconds = 0.0;
    uint32_t poolRowsUsed = 0;   // pool rows uploaded (subsampled when above maxStorageBufferRange)
};

[[nodiscard]] Result<GpuTrainResult> trainNetworkGpu(const GpuTrainerContext& context, cynnl::CpuNetwork& network,
                                                     const GpuTrainRequest& request);

} // namespace cynsd::vk
