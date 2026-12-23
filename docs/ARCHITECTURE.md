# CyNSD architecture

CyNSD (Cy Neural Skinning Deformer) adds the muscle, volume and wrinkle detail that linear blend or
dual-quaternion skinning cannot produce, with a small neural network per character type evaluated in
real time on the GPU. It is a clean-room MIT implementation of the "neural PCA corrective" family of
deformers (the idea behind learned corrective shapes and ML deformers), written in C++20, Slang and
Vulkan 1.3/1.4 on top of CyNNL 0.4.2 or later only.

## Targets

| Target | Alias | Depends on | Content |
|---|---|---|---|
| `cynsd_core` | `cynsd::core` | `cynnl::core` | math, skeleton, skinning (LBS / DQS), randomized PCA, `.cynsd` asset I/O, CPU session, built-in arm character + reference deformer |
| `cynsd_bake` | `cynsd::bake` | `cynsd::core` (+ `cynsd::vk` when built) | dataset -> PCA -> network training (CPU or GPU) -> validation |
| `cynsd-bake` | | `cynsd::bake` | offline baker CLI |
| `cynsd_vk` | `cynsd::vk` | `cynsd::core`, `cynnl::vk` | `VkNsdSession` (runtime), `trainNetworkGpu`, SPIR-V programs, public Slang module |
| `cynsd-tests-cpu` | | `cynsd::bake`, doctest | headless tests (no Vulkan anywhere) |
| `cynsd-tests-vulkan` | | `cynsd::vk`, `cynnl::vk_headless` | CPU / GPU parity, GPU bake, multi-character batch |
| `cynsd-bench` | | `cynsd::vk`, `cynnl::vk_headless` | latency, VRAM, accuracy, OBJ export |

`-DCYNSD_ENABLE_VULKAN=OFF` builds the first three targets and the CPU tests without any Vulkan
header, loader or Slang compiler (the CI's headless job).

## Data flow

```
 offline (cynsd::bake)                                    runtime (cynsd::vk, per frame)
 ---------------------                                    -----------------------------
 rest mesh + skeleton + posed ground truth                 local rotations, skinning palette
   | inverse skinning (LBS or DQS)                          | 6D features of the active bones (CPU, ~60 floats)
   v                                                        v
 rest-space deltas dp, dn per pose                        CyNNL MLP batch (one sample per character)
   | randomized SVD (Halko, power iterations)               | K coefficients per character
   v                                                        v
 K modes (+ mean), FP16, per-row scales  -- .cynsd -->    cynsd_deform.slang
   | least-squares normal basis on the scores              |  dp, dn = sum_r c_r * basis_r   (FP16 -> FP32)
   v                                                        |  LBS / DQS, normal, tangent
 MLP: pose features -> scores / sigma (CyNNL)               v
   | validation on unseen poses (mm)                      engine vertex buffer (raster, BLAS refit)
```

### Why rest space

Corrections are learned and applied *before* skinning, in the rest pose: the network only sees local
joint rotations, and a global rigid motion of the character changes neither its input nor the
correction (tested by `cpu session: corrections live in rest space`). The same asset serves any number
of characters of one rig.

### Mode 1: NeuralPca

* One MLP per character evaluation, input `6 x activeBones` (18 for the arm), output K in
  {16, 32, 64, 128}. Presets: `tiny` (2 x 32 hidden, 4000 steps), `balanced` (3 x 64, 8000 steps).
* The PCA basis is the only per-vertex data: `(K + 1) x 12` bytes per vertex (half3 position + half3
  normal delta per mode). For 50 000 vertices and K = 64 that is 37 MiB, versus 229 MiB for the 400 raw
  FP32 training poses it reproduces within ~0.25 mm.
* `cynsd_deform.slang` processes one vertex per thread and up to four characters per thread
  (`CYNSD_INSTANCE_TILE`): each basis entry is read once for the four characters, the scaled
  coefficients of the workgroup's characters live in shared memory.

### Mode 2: PerVertexResidual

* One network evaluation per vertex (`cynnlEvalInline`, FP16 path) on the rest position (normalised
  to the mesh bounding box) and the pose features; output = dp, dn. No basis in memory, but K-times
  more arithmetic: for small meshes, very local effects, or as a reference.

### Skinning and frame

A vertex has 4 or 8 influences, the same number for the whole mesh, told by the size of its streams
(`MeshView::influencesPerVertex`). LBS blends their 3x4 matrices; DQS blends unit dual quaternions
aligned to the hemisphere of the influence of largest weight (the C++ and Slang code are line-for-line
identical, see `include/cynsd/core/math.hpp`, `src/core/skinning.cpp`, `shaders/public/cynsd.slang`). Normals are corrected in rest space then
transformed by the blended 3x3; tangents are re-orthogonalised against the new normal (with a
fallback for degenerate rest tangents), handedness preserved. The weights of a vertex must sum to
1 within 0.001, otherwise the mesh is refused; `normalizeSkinWeights` prepares 8-bit or truncated weights.

## Runtime API (`cynsd::vk::VkNsdSession`)

```cpp
auto session = cynsd::vk::VkNsdSession::create(ctx, queue, commandPool, asset, restMeshView,
                                               {.maxInstances = 16, .maxFramesInFlight = 2});
// every frame, after the work recorded with `slot` has completed:
session->beginFrame(slot);
for (uint32_t i = 0; i < count; ++i)
    session->setInstancePose(i, localRotations[i], skinningPalette[i]);
session->recordDeform(cmd, count, outputs /* one BufferSlice per character */, layout);
session->recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
                             VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT);
```

* Zero ownership of the device: `cynnl::vk::VkContext` (an `ExternalVkContext` of the engine), the
  host's queue and command buffers. Nothing is submitted per frame by CyNSD.
* Output: FP32 position / normal / tangent at arbitrary byte offsets of the engine's own vertex
  buffer (`VertexLayout`); characters that share a `VkBuffer` are written by one dispatch.
* Per-frame instance data lives in `max(1, maxFramesInFlight)` host-visible slots (VkNetwork and
  descriptor arenas follow the same slots). Push descriptors are used when the device has them.
* `recordInfer` and `recordDeformPass` can be recorded separately (e.g. MLP early in the frame,
  deform pass next to the engine's skinning), and the coefficients can come from elsewhere
  (`coefficientsOverride`).
* Motion vectors: with `previousPositions` in the create info and a `previousStride` in the layout, the
  pass also writes the position of every vertex in the previous pose of its instance, which the host
  gives with `setInstancePreviousPose` (programs `cynsd_deform_previous`, `cynsd_residual_previous`).
  The host gives it, instead of the session keeping it, because only the host knows which character an
  instance index was in the previous frame. No previous pose = no motion. Mode 1 reads the basis once
  for both poses; Mode 2 evaluates its network twice per vertex.
* 4 or 8 influences use the same SPIR-V: specialization constant 0 (`kInfluences`, 4 by default) is set by
  the session, and a mesh with 8 has two rows of indices and of weights per vertex. The 4-influence pipeline
  does the same arithmetic as without the option; 8 influences cost 32 bytes more per vertex and about
  0.02 ms more for 16 characters of 50 000 vertices (RTX 3090, `cynsd-bench --influences`).
* `shaderSource` accepts external SPIR-V (`SpirvLibrary`) when the build uses `CYNSD_EMBED_SPIRV=OFF`.

### Engine-side inline use

`shaders/public/cynsd.slang` (installed under `share/cynsd/slang`) exposes the FP16 basis decoder,
LBS / DQS blending and the frame update, so an engine can apply the correction in its own skinning
pass or vertex shader with the same arithmetic.

## GPU training

`cynsd::vk::trainNetworkGpu` uploads the sample pool once, then records, per step, CyNNL's
`GatherKernel` (the exact sampling rule of `CpuNetwork::trainStepGather`, same seeds as the CPU
trainer) and `VkNetwork::recordTrainStepIndirect`, 250 steps per submission; weights are downloaded
into the `CpuNetwork` that the asset serialises. A 50 000-vertex, K = 32 character trains in about one
second on an RTX 3090.

## Reference character and ground truth

`buildArmRig` generates a closed torso + arm tube and a separate sleeve (10k-100k vertices) with
4-bone skinning weights. `referenceDeform` is a non-linear solver that plain skinning cannot
reproduce: smooth Bezier centerline through each joint, radial `1/sqrt(lambda)` scaling that keeps
every cross-section volume exact (Pappus), twist distributed along the forearm (no candy wrapper), a
biceps bulge driven by elbow flexion and three families of directional sleeve folds (elbow crease,
helical twist wrinkles, armpit folds). It is invariant to global rigid motion and returns exactly the
rest mesh in the rest pose (tested).

## Conventions

* No unit and no frame of its own: positions are in the unit of the rest mesh
  (`metersPerUnit` only converts the error metrics to millimetres).
* Quaternions (x, y, z, w), Hamilton product; matrices row-major 3x4, `p' = M p`.
* `Status` / `Result<T>` of CyNNL everywhere; no exceptions across the API (out of memory while saving,
  loading, baking or creating a session = `StatusCode::OutOfRange`, as in CyNNL).
* CyNNL 0.4 conventions are kept: `ExternalVkContext`, `IParallelExecutor` (the CPU paths use
  `cynnl::parallelFor`), `setHostAllocator`, `StagingRange`, `SpirvLibrary`, `cynnlEvalInline`, Slang
  flags `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`.
