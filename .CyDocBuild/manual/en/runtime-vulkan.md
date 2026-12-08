---
id: runtime-vulkan
title: Vulkan engine integration
description: Record batched inference and deformation in the engine command buffer.
section: CyNSD manual
order: 40
parent: overview
revision: 1
---


## Ownership and creation {#creation}

Include `cynsd/vk/vk_session.hpp` and link `cynsd::vk`. Supply the engine's `cynnl::vk::VkContext`, queue and command pool, a baked asset and the original rest mesh. Creation uploads the mesh, basis and network synchronously with one queue submission. Keep the host context/device alive for the session's lifetime.

~~~cpp
auto created = cynsd::vk::VkNsdSession::create(
    ctx, queue, commandPool, asset, restMesh.view(),
    {.maxInstances = 16, .maxFramesInFlight = 2});
if (!created.ok()) return created.status();
auto session = std::move(created.value());
~~~

This setup fragment assumes a function returning `Status` and engine-owned inputs. All instances in a session share the baked character asset. `checkRestMeshCrc` defaults to true; EMA weights and automatic inference backend selection are enabled by default.

## Record a frame {#frame}

Wait for the previous GPU work using `slot` to finish, then update that slot. Record at most one deformation pass per slot before reuse. The host owns command-buffer begin/end, queue submission and frame fences.

~~~cpp
session.beginFrame(slot);
for (uint32_t i = 0; i < characterCount; ++i) {
    auto st = session.setInstancePose(i, localRotations[i], skinningPalette[i]);
    if (!st.ok()) return st;
}
auto st = session.recordDeform(cmd, characterCount, instanceOutputs, layout);
if (!st.ok()) return st;
session.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
                            VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT);
~~~

`instanceOutputs` is a sequence of `cynsd::vk::InstanceOutput`, each containing a CyNNL `BufferSlice`. CyNSD records the MLP batch, its barrier and the deform pass; it does not submit per-frame work. The host must also order writes after any previous reads of the output buffer. For BLAS refit, use the consumer's acceleration-structure build stage/access and retain the engine's required buffer usages and synchronization.

## Vertex layout {#layout}

Each output buffer needs `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` and enough space for its slice. Vertex `v` is written at `slice.offset + v * layout.stride`. Offsets and stride are in bytes and must satisfy the API's alignment/layout checks.

~~~cpp
cynsd::vk::VertexLayout layout;
layout.stride = 40;
layout.positionOffset = 0;
layout.normalOffset = 12;
layout.tangentOffset = 24;
~~~

This interleaved layout writes FP32 position `float3`, normal `float3` and tangent `float4`. Tangents require rest tangents. Use `kNoAttribute` to skip an attribute. The default layout writes positions with a 12-byte stride. Instances sharing a `VkBuffer` are grouped into one dispatch. `VertexLayout` has one stride for the selected attributes; use a compatible output layout rather than assuming independent strides for separate planes.

## Separate passes and shaders {#advanced}

- `setInstanceFeatures` accepts precomputed pose features instead of rotations.
- `recordInfer` writes the Mode 1 coefficient buffer. It is a no-op in residual mode.
- `recordDeformPass` consumes those coefficients or a valid `coefficientsOverride` buffer laid out as `[instance][K]` FP32.
- `coefficientBuffer()`, `inferBackend()` and `memoryStats()` expose coefficients, selected backend and device-memory costs.
- With `CYNSD_EMBED_SPIRV=OFF`, provide an `IShaderBinarySource` through `shaderSource`; `SpirvLibrary` can supply external binaries.
- Engines applying corrections in their own pass can `import cynsd;` from `shaders/public/cynsd.slang`. The module provides basis decoding, LBS/DQS and frame updates; it does not replace the engine's inference and buffer setup.

The session is not thread-safe. With `maxFramesInFlight = 0` it has one slot; the host waits before reusing it. See [runtime troubleshooting](doc:troubleshooting#frames) for flicker or validation errors.
