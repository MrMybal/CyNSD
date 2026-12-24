# CyNSD 0.1.0

Source distribution of the Cy Neural Skinning Deformer. The library version is independent from the CyDoc **0.2.0** reader used for the manual.

## Included

- C++20 core with skeleton math, LBS/DQS, randomized PCA, CPU inference and CRC32-protected asset format version 1.
- Offline CPU/GPU baker, held-out error metrics, sparse corrections and the built-in torso/arm/sleeve reference character.
- Optional Vulkan 1.3/1.4 runtime and Slang module, FP16 PCA basis reconstruction, per-vertex residual mode and batched instances.
- Baker/benchmark command-line tools, CPU/Vulkan tests, CMake integration and English/French offline documentation.

## Availability and limitations

- Build from source; this repository does not supply a standalone graphical application or DCC plug-in.
- The CLI bakes the built-in character. Supply custom character datasets through the C++ baking API.
- The network supports up to 10 active bones, and a mesh has 4 or 8 skinning influences per vertex. PCA mode counts are 16, 32, 64 or 128.
- Assets must match the rest mesh, skeleton conventions and skinning method used for baking. Version 1 rejects unknown sections and other file-format versions.
- A session is not thread-safe. Vulkan frame slots and output-buffer synchronization remain the engine's responsibility.
- Accuracy and speed depend on the character, training data, selected backend and hardware. Published RTX 3090 measurements describe the synthetic reference rig.
- GPU builds require a compatible Vulkan driver/loader and Slang compilation. Validation additionally requires the validation layers.
- CMake presets need 3.25+; direct configuration supports 3.23+. Package installation needs an installed CyNNL dependency; the current install rules cover libraries, headers and the Slang module, not the CLI or manual.

## Unreleased

Corrections of the audit of 2026-12-22, not yet released under a new version number.

- **B1, a bone without weight no longer turns a vertex inside out (DQS).** The signs of the dual quaternions were aligned with the first influence, even when its weight was 0. With an unused bone turned by 175° listed first, a vertex landed on the other side of the character. The influence of largest weight now decides, on the CPU, in the shaders and in the Slang module. Vertices whose first influence is the heaviest keep their exact result, so nothing changes for a mesh whose weights are sorted. A DQS asset baked on a mesh with unsorted weights is worth baking again: its corrections may have learned the wrong blend.
- **B2, a failed save no longer deletes the previous file.** `saveAsset` deleted the target when the rename failed, then tried again; when a program held the temporary file, the previous `.cynsd` was lost. The target is now only ever replaced in one step, and no temporary file is left. Several threads or programs may save to one path, and names outside the system code page no longer throw an exception. `writeObj` is saved the same way. **CyNNL 0.4.2 or later is required** (0.4.0 before): the save is the one it shares.
- **A2, positions of the previous frame, for motion vectors.** New option of the Vulkan session, off by default: with `VkNsdSessionCreateInfo::previousPositions`, `VertexLayout::previousStride` and `InstanceOutput::previousPositions`, the pass also writes the position of every vertex in the previous pose, given with `setInstancePreviousPose` (or `setInstancePreviousFeatures`). It fills an interleaved vertex buffer or a separate `float3` / `float4` buffer. The basis is read once for both poses: about 0.035 ms more for 16 characters of 50 000 vertices on an RTX 3090 (`cynsd-bench --previous`). With the option on, `coefficientBuffer()` holds two rows per instance, current then previous. On the CPU, evaluate the previous pose with positions only. Two SPIR-V programs are new (`cynsd_deform_previous`, `cynsd_residual_previous`) and reserved words of the push constants are now used: an engine that ships its own SPIR-V must update it **together with** the C++ code. `VertexLayout` and `InstanceOutput` gain a field at the end; results without the option are unchanged.
- **A1, 8 skinning influences per vertex.** A mesh may now have 8 influences per vertex instead of 4, as CyDNA makes them: give 8 indices and 8 weights per vertex in `MeshView`, the size of the streams tells the number (`MeshView::influencesPerVertex`). It works everywhere: bake, CPU session, both GPU modes, positions of the previous frame. A mesh with 4 influences needs no change and keeps its results and its speed; other numbers are refused (`InvalidArgument`). 8 influences take 32 bytes more per vertex on the GPU and 0.01 to 0.02 ms more for 1 or 16 characters of 50 000 vertices on an RTX 3090 (`cynsd-bench --influences`). **The file format does not change** and no asset needs a new bake: a `.cynsd` file holds no weight. The corrections depend on the weights, though: use the same ones for the bake and at runtime. For hosts: `kMaxInfluences` is now 8, no longer the size of a row; `checkSkinWeights` and `normalizeSkinWeights` take the number of influences; `vertexTransform` takes it as a last argument (4 by default). Shaders: the four programs keep their names, the session sets their specialization constant 0; an engine that ships its own SPIR-V must update it **together with** the C++ code, since older programs would read a mesh with 8 influences wrongly. The Slang module gains `cynsdLoadSkin`, `cynsdSkinTransform`, `cynsdTransformAndStore` and blends of N influences; the 4-influence functions remain. **The limit of 10 active bones stays**: it comes from the 64 network inputs that CyNNL accepts.
- **B3, a small file no longer asks for gigabytes.** The size of a Mode 2 file does not depend on its vertex count: a file of a few dozen KiB could announce 4 billion vertices, and `CpuNsdSession::create` then threw `std::bad_alloc`. An asset now holds at most `kMaxVertices` vertices (16 777 216), checked by `NsdAsset::validate`, by the loader and at the start of a bake: **a larger asset is refused** (`OutOfRange`). `activeVertexCount` larger than `vertexCount` is refused before any allocation. Running out of memory while saving, loading, baking or creating a session now returns the status `OutOfRange` instead of an exception. The file format does not change.
- **B4, values that are not finite and wrong skin weights are refused.** `Skeleton::create` accepted a NaN rest rotation and did not look at rest translations; skin weights were never checked, and a sum of 0.9 pulled a vertex 10 % closer to the origin without a message. Now `Skeleton::create` refuses them, `NsdAsset::validate` refuses a PCA basis with a NaN or an infinity, and `skinMesh`, `restSpaceDeltas`, `bakeDeformer`, the CPU session and `VkNsdSession::create` refuse weights that are not finite or whose sum is not 1 within 0.001 (`InvalidArgument`, with the vertex). **A host whose weights are 8-bit or were cut down to fewer influences must call the new `normalizeSkinWeights` first**; `checkSkinWeights` is public too. The results of a valid mesh do not change; the check costs about 0.04 ms per CPU call for 50 000 vertices, and nothing per frame on the GPU.
- `coefficientBuffer()` can be read back by a copy: its buffer had no `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`, which the validation layer refuses.

## Issues and references

No separate bug-by-bug release list is maintained here. Consult the [issue tracker](https://github.com/MrMybal/CyNSD/issues) for reports and use the [troubleshooting guide](Documentation/Documentation.html#/en/troubleshooting) for integration problems.

[README](README.md) · [Français](VERSION.fr.md) · [Manual](Documentation/Documentation.html#/en/overview)
