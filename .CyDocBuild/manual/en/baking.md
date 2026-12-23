---
id: baking
title: Bake a character
description: Choose training settings and supply your own posed ground truth.
section: CyNSD manual
order: 20
parent: overview
revision: 2
---


## Built-in character {#demo}

The CLI bakes a generated torso, arm and sleeve. Its non-linear reference solver adds joint volume preservation, distributed twist, biceps bulge and directional folds. It works without external assets. The CLI currently uses this built-in rig; arbitrary characters enter through the C++ API.

~~~powershell
.\build\vk-release\cynsd-bake.exe --out build/arm.cynsd --backend auto --pca-modes 64 --preset tiny --vertices 50000 --dump-obj build/meshes
~~~

The OBJ export contains `rest.obj`, `gt_pose.obj`, `lbs_only.obj` and `cynsd_deformed.obj` for one validation pose. With DQS the historically named `lbs_only.obj` contains the selected plain skinning result. Open these files in your usual 3D tool to compare them.

## Settings {#settings}

| Argument | Values / default |
| --- | --- |
| `--out` | Asset path; `arm.cynsd` |
| `--backend` | `auto`, `gpu`, `cpu`; auto uses an available Vulkan device or CPU |
| `--mode` | `pca` or `residual`; pca |
| `--pca-modes` | 16, 32, 64, 128; 32 |
| `--preset` | `tiny` (2 × 32 hidden, 4000 steps) or `balanced` (3 × 64, 8000 steps) |
| `--skinning` | `lbs` or `dqs`; lbs |
| `--vertices` | Target demo vertex count; 20000 |
| `--poses` / `--validation-poses` | Training / held-out counts; 400 / 64 |
| `--steps`, `--batch`, `--lr` | Override preset training settings |
| `--sparse` / `--sparse-threshold-mm` | Omit corrections below threshold across training poses; 0.05 mm |
| `--no-normals` | Disable the normal-delta basis |
| `--no-sleeve` | Generate body only |
| `--seed` | Random seed; 7 |
| `--dump-obj` | Export directory |
| `--quiet` | Disable progress output |

Run `cynsd-bake --help` for the installed executable's options. An explicit `gpu` backend fails when no GPU path is available; `auto` can fall back to CPU.

## Your own data {#custom-data}

Include `cynsd/bake/baker.hpp` and link `cynsd::bake`. Prepare a `RestMesh`, a `Skeleton` and separate training/validation `GroundTruthSet` values. Each set contains poses plus posed positions and normals in pose-major order (P × V). Keep vertex topology, vertex order and skeleton ordering consistent across every sample.

~~~cpp
cynsd::bake::BakeInput input;
input.mesh = &restMesh;
input.skeleton = &skeleton;
input.activeBones = activeBones;
input.metersPerUnit = 0.01f;
input.train = &trainingTruth;
input.validation = &validationTruth;

cynsd::bake::BakeSettings settings;
settings.backend = cynsd::bake::BakeBackend::Cpu;
settings.pcaModes = 64;
auto baked = cynsd::bake::bakeDeformer(input, settings);
if (!baked.ok()) return baked.status();
return cynsd::saveAsset(baked.value().asset, outputPath);
~~~

This function-body example assumes the engine already owns the named mesh, skeleton, bone indices and sample sets. CPU baking needs no Vulkan context. GPU baking additionally supplies a `GpuTrainerContext` through `BakeSettings::gpu`; its public definition is in `cynsd/vk/vk_trainer.hpp`.

## Accuracy and storage {#accuracy}

The baker inverse-skins ground truth into rest-space deltas. PCA compresses position deltas and fits normal modes; CyNNL learns the mapping from pose features to coefficients. The basis uses FP16 with row scales. Residual mode learns position/normal deltas per vertex without PCA.

Use held-out poses covering the motion envelope. `validateAsset` returns mean/maximum plain-skinning and CyNSD errors in millimetres. Without validation input the stored metrics remain zero; that is not a measured zero error. Increase pose coverage, modes or training length when the [validation result is poor](doc:troubleshooting#accuracy). Re-bake for a changed rest mesh, skeleton, skin weights or skinning method.
