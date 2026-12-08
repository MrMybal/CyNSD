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
- The network supports up to 10 active bones and four skinning influences per vertex. PCA mode counts are 16, 32, 64 or 128.
- Assets must match the rest mesh, skeleton conventions and skinning method used for baking. Version 1 rejects unknown sections and other file-format versions.
- A session is not thread-safe. Vulkan frame slots and output-buffer synchronization remain the engine's responsibility.
- Accuracy and speed depend on the character, training data, selected backend and hardware. Published RTX 3090 measurements describe the synthetic reference rig.
- GPU builds require a compatible Vulkan driver/loader and Slang compilation. Validation additionally requires the validation layers.
- CMake presets need 3.25+; direct configuration supports 3.23+. Package installation needs an installed CyNNL dependency; the current install rules cover libraries, headers and the Slang module, not the CLI or manual.

## Issues and references

No separate bug-by-bug release list is maintained here. Consult the [issue tracker](https://github.com/MrMybal/CyNSD/issues) for reports and use the [troubleshooting guide](Documentation/Documentation.html#/en/troubleshooting) for integration problems.

[README](README.md) · [Français](VERSION.fr.md) · [Manual](Documentation/Documentation.html#/en/overview)
