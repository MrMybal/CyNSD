<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNSD">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNSD</strong><br>
      <sub>Cy Neural Skinning Deformer</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>SOURCE DISTRIBUTION</strong></p>
      <p><sub>C++20 · CPU / Vulkan</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSD — Cy Neural Skinning Deformer</h1>

Real-time muscle, volume and wrinkle corrections for engine and animation-tool developers. Learn from non-linear reference meshes offline, then evaluate on the CPU or with C++20, Slang and Vulkan 1.3/1.4 through CyNNL 0.4.0.

> **Source distribution · 0.1.0**
>
> Build the library and command-line tools from source. Read the [version notes and limitations](VERSION.md) and [issue tracker](https://github.com/MrMybal/CyNSD/issues) before integrating a character.

## What CyNSD provides

A small network predicts corrections from local joint rotations. CyNSD applies them in rest space before LBS or DQS, then updates positions, normals and tangents. Bake one asset per character type and share it across instances of the same rig. The host engine keeps ownership of its device, command buffers and vertex buffers.

- **NeuralPca:** one MLP per character predicts 16/32/64/128 PCA weights; one compute pass reconstructs an FP16 corrective basis and skins the result. A batch of 16 characters shares inference and basis reads.
- **PerVertexResidual:** evaluate a network per vertex inside the deform shader with `cynnlEvalInline`; no PCA basis is stored.
- **Portable assets:** versioned, CRC32-protected `.cynsd` files contain the skeleton, active bones, optional sparse map, basis, network and validation metrics. The core library needs no Vulkan.
- **Offline baker:** randomized SVD in C++20, CPU/GPU training and held-out validation. The CLI includes a torso + arm + sleeve rig with muscle bulge, joint volume preservation and directional folds. Custom characters use `bakeDeformer`.

### Reference performance

Existing `cynsd-bench` measurements on an RTX 3090, built-in character, tiny GPU bake and 32 unseen validation poses:

| Vertices | K | Characters | Total GPU (ms) | Per character (ms) | Mean / max error (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50k | 64 | 1 | 0.103 | 0.103 | 0.24 / 4.0 |
| 50k | 64 | 16 | 0.296 | 0.019 | 0.24 / 4.0 |
| 100k | 64 | 16 | 0.550 | 0.034 | 0.36 / 6.3 |

Plain LBS mean error was about 7.8 mm. These figures describe the demonstration rig and hardware. See the [complete measurements and methodology](Documentation/Documentation.html#/en/benchmarks).

---

## Installation

CyNSD is a source library with a baker and benchmark CLI. The core runs without Vulkan; the GPU runtime requires a compatible Vulkan loader/driver. No standalone graphical application is provided.

Clone the sources, build a preset below, then open `Documentation/Documentation.html` directly in a browser. Keep the entire `Documentation/` folder together. The English/French reader uses **CyDoc 0.2.0** and needs no server, Node.js or network at reading time. GitHub displays HTML files as source; open the cloned file locally to use the reader.

## Source, build and required libraries

### Requirements

- C++20 compiler: MSVC 2022, Clang 17+ or GCC 13+; Ninja.
- **CMake 3.25+ for the supplied presets** (schema 6); 3.23+ for direct configuration.
- [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) in `../CyNNL`, another path selected with `CYNNL_DIR`, or an installed package selected with `CYNSD_USE_INSTALLED_CYNNL=ON`.
- For Vulkan: development headers and a Vulkan 1.3 loader/driver; CyNNL finds or downloads `slangc`.
- For tests: doctest, reused from CyNNL's `third_party` or supplied as a package/`CYNSD_DOCTEST_DIR`.

### Get the source

~~~sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSD.git
cd CyNSD
~~~

### Build and run

Use an x64 MSVC developer environment on Windows.

~~~sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
~~~

For Vulkan, use `vk-release` in all three commands. Debug presets are `cpu-debug` and `vk-debug`. Options include `CYNSD_ENABLE_VULKAN`, `CYNSD_EMBED_SPIRV`, `CYNSD_BUILD_BAKE_CLI`, `CYNSD_BUILD_TESTS`, `CYNSD_BUILD_BENCHMARKS`, `CYNSD_WARNINGS_AS_ERRORS` and `CYNSD_INSTALL`. See the [build guide](Documentation/Documentation.html#/en/quickstart) and [CMake integration](Documentation/Documentation.html#/en/integration).

Bake the demonstration character on Windows:

~~~powershell
.\build\vk-release\cynsd-bake.exe --out build/arm.cynsd --backend auto --pca-modes 64 --preset tiny --vertices 50000 --dump-obj build/meshes
~~~

Use `./build/vk-release/cynsd-bake` on Linux. For a CPU build select `cpu-release` and `--backend cpu`. The [bake guide](Documentation/Documentation.html#/en/baking) documents settings and custom ground-truth datasets. Link `cynsd::core` for CPU evaluation, `cynsd::bake` for training or `cynsd::vk` for engine GPU integration.

<details>
<summary>Vulkan frame recording</summary>

Include `cynsd/vk/vk_session.hpp`. After session creation and completion of the previous work using this frame slot:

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

The host supplies one `InstanceOutput` per character and retains submission, fence and buffer-lifetime responsibilities. See the [complete ownership and synchronization contract](Documentation/Documentation.html#/en/runtime-vulkan). The public `shaders/public/cynsd.slang` module supports integration into an engine's own shader pass.

</details>

---

## License

CyNSD uses the [MIT license](LICENSE). This is a clean-room implementation; no code, data or shader from another ML deformer product is included.

### Third-party libraries


| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Required core; optional Vulkan inference/training |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Vulkan function loader through CyNNL; GPU builds |
| [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT, per-file terms](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | GPU compilation; preserve individual file notices |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 with LLVM exception and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Optional GPU shader compiler, found/downloaded by CyNNL |
| [doctest 2.4.11](https://github.com/doctest/doctest) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests only |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/CyDoc.LICENSE.txt) | Distributed offline documentation reader |
| [marked](https://github.com/markedjs/marked) / [PrismJS](https://github.com/PrismJS/prism) / [esbuild](https://github.com/evanw/esbuild) | [MIT](https://github.com/markedjs/marked/blob/v17.0.1/LICENSE.md) / [MIT](https://github.com/PrismJS/prism/blob/v1.30.0/LICENSE) / [MIT](https://github.com/evanw/esbuild/blob/v0.25.12/LICENSE.md) | CyDoc generation tools; no Node.js required for reading |
| [TypeScript](https://github.com/microsoft/TypeScript) | [Apache-2.0](https://github.com/microsoft/TypeScript/blob/v5.9.3/LICENSE.txt) | Building CyDoc from source only |


Retain full third-party notices when redistributing their components. The table indexes components and their scope; the optional Vulkan driver/SDK distribution retains its own terms. See the [notice index](THIRD_PARTY_NOTICES.md).

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [French manual](Documentation/Documentation.html#/fr/overview)
- [Architecture](docs/ARCHITECTURE.md) · [Asset format](docs/FORMAT.md)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNSD) · [Issue tracker](https://github.com/MrMybal/CyNSD/issues)
