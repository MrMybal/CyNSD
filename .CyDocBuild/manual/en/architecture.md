---
id: architecture
title: Architecture and conventions
description: Understand targets, corrective reconstruction and the reference character.
section: CyNSD manual
order: 60
parent: overview
revision: 3
---


## Libraries {#targets}

| Target | Public alias | Content |
| --- | --- | --- |
| `cynsd_core` | `cynsd::core` | Math, skeleton, LBS/DQS, PCA, asset I/O, CPU session, reference rig |
| `cynsd_bake` | `cynsd::bake` | Training data → PCA → CPU/GPU training → validation |
| `cynsd_vk` | `cynsd::vk` | Vulkan runtime, GPU trainer and shader binaries |
| `cynsd-bake` | — | Built-in-character baker CLI |
| `cynsd-bench` | — | GPU latency, memory, accuracy and OBJ export |

The core depends only on `cynnl::core`. Vulkan targets are optional and add `cynnl::vk`; the GPU test/benchmark host uses `cynnl::vk_headless`. Test targets use doctest. See [CMake integration](doc:integration).

## Why rest space {#rest-space}

The baker inverse-skins ground-truth posed positions/normals into rest-space corrections. The network input uses only the active bones' local rotations, so a global rigid transform changes neither the features nor the correction. Runtime reconstructs the corrections before skinning. One asset can serve many instances sharing a rig and rest mesh.

## NeuralPca {#pca}

1. Randomized SVD with power iterations compresses training position deltas into K modes and a mean.
2. A normal basis is fitted by least squares on the position scores.
3. An MLP learns `6 × activeBones` pose features → K coefficients (16/32/64/128).
4. Quantized position/normal modes use per-row scales and FP16 storage.
5. The compute pass reconstructs deltas, applies LBS/DQS and updates the normal/tangent frame.

The basis occupies `(K + 1) × 12` bytes per active vertex, plus scales. For 50000 vertices and K=64 this is about 37 MiB. `cynsd_deform.slang` processes one vertex per thread and up to four instances per thread: each basis entry is reused for the four characters; workgroup coefficients are in shared memory. The MLP batch has one sample per character.

## PerVertexResidual {#residual}

The per-vertex network takes the rest position normalized to the mesh bounding box plus pose features, and outputs position/normal deltas. `cynnlEvalInline` evaluates its FP16 path inside `cynsd_residual.slang`. No PCA basis is stored, but network arithmetic is repeated per vertex. Its memory/accuracy tradeoff must be measured for the actual character.

## Skinning and tangent frame {#skinning}

A mesh has 4 or 8 influences per vertex. LBS blends the row-major 3×4 matrices of its bones. DQS blends unit dual quaternions, aligning signs to the hemisphere of the influence of largest weight. Both CPU and public Slang code use the same arithmetic. Normals are corrected in rest space then transformed by the blended 3×3. Tangents are re-orthogonalized against the result, with a fallback for degenerate rest tangents; handedness is retained.

~~~text
p' = M (p_rest + dp)
n' = normalize(M_3x3 (n_rest + dn))
t' = Gram-Schmidt(normalize(M_3x3 t_rest), n')
~~~

## GPU training {#training}

`cynsd::vk::trainNetworkGpu` uploads the sample pool once. Each step records CyNNL's `GatherKernel` and `VkNetwork::recordTrainStepIndirect`, with 250 steps per submission. Sampling follows `CpuNetwork::trainStepGather` with the same seeds. The weights return to the `CpuNetwork` serialized into the asset. PCA and validation remain CPU work.

## Built-in reference {#reference}

`buildArmRig` generates a closed torso/arm tube plus a separate sleeve, with four bone influences per vertex. `referenceDeform` uses a smooth Bézier centerline through the joints; radial `1/sqrt(lambda)` scaling preserves cross-section volume. It distributes forearm twist, adds elbow-driven biceps bulge and three families of sleeve folds: elbow crease, helical twist wrinkles and armpit folds. It returns the rest mesh at rest and is invariant to global rigid motion.

## Host conventions {#conventions}

CyNSD owns neither the engine's unit nor its coordinate frame. `metersPerUnit` converts error metrics only. Quaternions use Hamilton multiplication and `(x,y,z,w)` order. Matrices are row-major 3×4; skinning matrices are global times inverse bind. Errors use CyNNL's `Status`/`Result<T>`. Host integration retains CyNNL's `ExternalVkContext`, `IParallelExecutor`, host allocator, staging ranges and `SpirvLibrary` conventions. Public Slang uses `spirv_1_6`, scalar layout and preserved entry-point names.
