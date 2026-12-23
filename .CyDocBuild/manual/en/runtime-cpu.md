---
id: runtime-cpu
title: CPU runtime
description: Load an asset and evaluate corrections with caller-owned output streams.
section: CyNSD manual
order: 30
parent: overview
revision: 3
---


## Create and evaluate {#evaluate}

Include `cynsd/core/cpu_session.hpp` and link `cynsd::core`. Load an asset and create one session per thread. Creation copies the asset and prepares an inference workspace; sessions are movable and not copyable.

The following function body assumes `mesh` is a `RestMesh` and `localRotations`/`skinningPalette` contain one rotation/matrix per skeleton bone:

~~~cpp
auto asset = cynsd::loadAsset(assetPath);
if (!asset.ok()) return asset.status();
auto session = cynsd::CpuNsdSession::create(asset.value());
if (!session.ok()) return session.status();
std::vector<cynsd::Vec3> positions(mesh.vertexCount());
std::vector<cynsd::Vec3> normals(mesh.vertexCount());
return session.value().evaluate(mesh.view(), localRotations, skinningPalette,
                                cynsd::DeformOutput{positions, normals, {}});
~~~

`DeformOutput` holds non-owning output spans. Empty attributes are skipped; nonempty streams must fit the vertex count. Supply rest tangents and an output tangent stream when tangents are needed. Reuse allocations between frames.

## Pose and geometry contract {#contract}

- Use unit quaternions `(x, y, z, w)` relative to each bone's parent, in skeleton order.
- Skinning matrices are `global(bone) * inverse(bind(bone))`, row-major affine 3×4.
- `MeshView` exposes rest positions/normals, optional tangents and 4 or 8 bone indices/weights per vertex: the size of the streams tells which. Give the same weights for the bake and at runtime. Weights are finite and sum to one within 0.001; unused influences have zero weight. Other weights are refused with `InvalidArgument` and the vertex number. `normalizeSkinWeights` in `cynsd/core/skinning.hpp` prepares 8-bit weights or weights cut down to fewer influences.
- Preserve the baked rest mesh, vertex order, skeleton and skinning method. The CPU path uses the data supplied by the caller; validate it before evaluation.
- Positions remain in mesh units. `metersPerUnit` affects metrics, not geometry conversion.

## Public operations {#api}

| Method | Use |
| --- | --- |
| `poseFeatures(rotations, features)` | Write six values per active bone |
| `inferNetwork(features, characters, outputs)` | Batch PCA inference; outputs are `characters × K` |
| `correctiveDeltas(outputs, dp, dn)` | Reconstruct Mode 1 rest-space deltas |
| `residualDeltas(mesh, features, dp, dn)` | Evaluate Mode 2 deltas |
| `deform(mesh, features, skin, out)` | Run inference and deformation |
| `deformFromOutputs(mesh, outputs, skin, out)` | Mode 1 deformation from supplied coefficients |
| `evaluate(mesh, rotations, skin, out)` | Build features and deform one character |
| `decodedBasis()` | Read the decoded FP16 basis with scales applied |

`CpuSessionOptions` defaults to EMA weights, FP32 inference and a maximum batch of 16 characters for `inferNetwork`. FP16-emulated inference can be selected through `precision`. Inspect every `Status` or `Result<T>`; read `status().message` on failure. No exceptions cross the public API: running out of memory while loading, saving, baking or creating a session is the status `OutOfRange`.

## Choosing CPU or GPU {#choice}

The CPU path supports tools and headless servers and provides a reference for [GPU integration](doc:runtime-vulkan). A CPU session decodes the basis to floats, so its memory use differs from the packed FP16 GPU basis. Use separate sessions for concurrent threads; a session reuses mutable inference workspace.
