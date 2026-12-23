---
id: overview
title: CyNSD
description: Learn corrective skinning offline and evaluate it in an engine.
section: CyNSD manual
order: 0

revision: 3
---


## What CyNSD does {#purpose}

CyNSD (Cy Neural Skinning Deformer) is a C++20 library for engine and animation-tool developers. It learns muscle, volume and wrinkle corrections from posed ground-truth meshes, then applies those corrections before linear blend skinning (LBS) or dual-quaternion skinning (DQS). The core has no Vulkan dependency; the optional GPU runtime uses Slang and Vulkan 1.3/1.4 through CyNNL 0.4.2.

CyNSD 0.1.0 is available as source. Bake a reusable `.cynsd` asset once per character type, then evaluate multiple instances of the same rig. It is not a DCC plug-in or a standalone character editor.

## Choose a path {#start}

1. [Build the library and bake the demonstration character](doc:quickstart).
2. [Prepare your own training data](doc:baking#custom-data).
3. Integrate the [CPU runtime](doc:runtime-cpu) or the [Vulkan runtime](doc:runtime-vulkan).
4. Read the [architecture](doc:architecture), [asset format](doc:format) and [performance measurements](doc:benchmarks).

## Two deformation modes {#modes}

| Mode | Network evaluation | Per-vertex corrective data |
| --- | --- | --- |
| `NeuralPca` | One small MLP per character; joint rotations produce K PCA weights | FP16 basis, K = 16, 32, 64 or 128 |
| `PerVertexResidual` | One MLP evaluation per vertex, using rest position and pose | No PCA basis |

The PCA path shares the network batch and basis reads across instances. The residual path trades basis memory for more network arithmetic. Both support 4 or 8 bone influences per vertex, optional sparse correction storage and up to ten active bones driving the network.

## Workflow {#workflow}

~~~diagram
{"type":"flow","title":"From reference poses to real-time deformation","description":"Offline learning produces a reusable asset. Runtime applies it to the current pose.","nodes":[{"id":"truth","label":"Rest mesh + posed references","x":0,"y":0},{"id":"bake","label":"PCA + network training","x":240,"y":0},{"id":"asset","label":".cynsd asset","x":480,"y":0},{"id":"runtime","label":"CPU or Vulkan runtime","x":720,"y":0}],"edges":[{"from":"truth","to":"bake"},{"from":"bake","to":"asset"},{"from":"asset","to":"runtime"}]}
~~~

Positions stay in the rest mesh's unit and coordinate frame. `metersPerUnit` converts error metrics to millimetres. Corrections use local joint rotations and remain unchanged under a global rigid transform.

## License and dependencies {#license}

CyNSD uses the MIT license. CyNNL 0.4.2 is its required library. Vulkan, volk, Vulkan headers and Slang belong to the optional GPU build; doctest is for tests. This manual uses the CyDoc 0.2.0 reader under its own MIT license, retained in the distributed documentation. See the repository's [license and dependency index](https://github.com/MrMybal/CyNSD#license).
