---
id: troubleshooting
title: Troubleshooting
description: Diagnose build, device, asset and deformation problems.
section: CyNSD manual
order: 90
parent: overview
revision: 3
---


## CyNNL or doctest not found {#dependencies}

**Symptom:** CMake reports a missing CyNNL source tree or doctest header.

Set `CYNNL_DIR` to a checkout at version 0.4.2 or later, or choose `CYNSD_USE_INSTALLED_CYNNL=ON` for an installed package. The default source layout is two sibling folders, `CyNSD` and `CyNNL`. For tests, provide `CYNSD_DOCTEST_DIR` or an installed doctest package if the CyNNL checkout has no vendored header. Reconfigure and confirm the intended dependency appears in CMake's status output.

## Preset or compiler failure {#build}

**Symptom:** CMake rejects preset version 6, or Ninja cannot find a compiler.

Use CMake 3.25+ for the supplied presets. CMake 3.23+ can use direct `-S`/`-B` configuration without those presets. On Windows use an x64 MSVC developer environment and install Ninja. Choose a fresh build directory after changing generators or compiler families.

## Vulkan device or validation layers unavailable {#device}

**Symptom:** Device creation fails, or the CPU-only CLI rejects `--backend gpu`.

Confirm the library was built with `CYNSD_ENABLE_VULKAN=ON` and that the host provides a compatible Vulkan loader/driver. An explicit GPU backend needs a usable device; use `auto` or `cpu` for CPU fallback. When `CYNNL_VK_VALIDATION=1` is set, install `VK_LAYER_KHRONOS_validation`. If validation is not requested, leave the variable unset. A passing CPU build alone does not establish GPU availability.

## Asset rejected {#asset}

**Symptom:** Loading returns `InvalidFormat`/`ChecksumMismatch`, or session creation rejects the rest mesh.

Read the returned status message. Keep the complete `.cynsd` file, do not edit bytes, and re-bake if it is truncated or incompatible. Format version 1 readers reject unknown sections and other format versions. For a rest-mesh CRC mismatch, use the exact positions and vertex order from the bake or regenerate the asset for the changed mesh. Disabling a check does not repair incompatible data. An asset holds at most 16,777,216 vertices, and values that are not finite are refused.

**Symptom:** The status says that skin weights of a vertex do not have the sum 1.

The weights are 8-bit, were cut down to fewer influences or are damaged. Call `cynsd::normalizeSkinWeights` on the copy given to CyNSD, for the bake and at runtime. Before this check, a sum of 0.9 pulled the vertex 10% closer to the origin without a message.

## Validation error is too high {#accuracy}

**Symptom:** CyNSD does not improve sufficiently on plain skinning.

Compare held-out references with the same mesh units and skinning convention. Check local quaternion order, parent ordering and the skinning palette. Add representative training poses, increase PCA modes or use the balanced preset/longer training. Check both mean and maximum errors; a low mean can hide localized artifacts. Zero stored metrics without validation input mean no measurement. Residual mode is not automatically more accurate than PCA.

## Flicker, corrupt vertices or synchronization errors {#frames}

**Symptom:** Output changes between frames or validation reports a data hazard.

Wait for the previous use of a frame slot before `beginFrame(slot)`; record at most one deformation pass per slot. Check output slice sizes, four-byte offsets, stride, bone counts, vertex order and storage-buffer usage. Preserve host write-after-read ordering and record a barrier for the actual consumer after compute writes. Use the same asset and coefficients to compare CPU/GPU output before investigating network precision differences.

## Report an issue {#issues}

Use the [CyNSD issue tracker](https://github.com/MrMybal/CyNSD/issues). Include the CyNSD/CyNNL versions, operating system, compiler, GPU/driver where relevant, returned status and a small reproducible example with non-private demonstration data.
