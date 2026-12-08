# CyNSD — Cy Neural Skinning Deformer

Real-time muscle, volume and wrinkle deformation on top of linear blend or dual-quaternion skinning,
learned offline from any non-linear reference (simulation, sculpted shapes, a rig evaluator) and
evaluated on the GPU in a fraction of a millisecond. Engine-agnostic, C++20 + Slang + Vulkan 1.3/1.4,
MIT, one dependency: [CyNNL 0.4](../CyNNL).

* **Mode 1 — NeuralPca**: one small MLP per character (6D joint rotations -> K PCA weights,
  K ∈ {16, 32, 64, 128}) and one compute pass that rebuilds the rest-space corrections from an FP16
  basis, skins them (LBS or DQS), updates normals and tangents and writes straight into the engine's
  vertex buffer (raster and BLAS refit ready). 16 characters share one MLP batch and one dispatch.
* **Mode 2 — PerVertexResidual**: the network is evaluated per vertex inside the deform shader
  (`cynnlEvalInline`), no basis in memory.
* **`.cynsd`**: versioned, CRC32-protected asset (active bones, FP16 basis, optional sparse vertex map,
  the `.cynnl` network, validation metrics in mm). No Vulkan in the core library.
* **Baker**: randomized SVD in pure C++20, CyNNL training on the CPU or the GPU, validation on unseen
  poses, CLI `cynsd-bake`. A built-in torso + arm + sleeve character (10k-100k vertices) with a
  non-linear reference solver (biceps bulge, exact volume preservation at the joints, directional
  sleeve folds) makes everything testable without external data.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/FORMAT.md](docs/FORMAT.md).

## Results (RTX 3090, `cynsd-bench`)

Built-in torso + arm + sleeve character, GPU bake (`tiny` preset, 400 training poses, 200 at 100k),
errors on 32 unseen poses against the non-linear reference. GPU timestamps (median of 200 iterations,
best of 5 rounds); the output is a device-local interleaved vertex buffer (position + normal + tangent).
`MLP` is one CyNNL batch for all characters (CoopVec), `deform` is `cynsd_deform.slang`.

| vertices | K | chars | MLP (ms) | deform (ms) | total (ms) | per char (ms) | CPU 1 char (ms) | mean / max error mm (LBS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10k | 32 | 1 | 0.025 | 0.012 | 0.037 | 0.037 | 0.34 | 0.21 / 4.6 (7.80 / 87.3) |
| 10k | 32 | 16 | 0.045 | 0.039 | 0.085 | 0.005 | - | 0.21 / 4.6 (7.80 / 87.3) |
| 10k | 64 | 1 | 0.048 | 0.030 | 0.078 | 0.078 | 0.30 | 0.21 / 3.6 (7.80 / 87.3) |
| 10k | 64 | 16 | 0.049 | 0.055 | 0.104 | 0.007 | - | 0.21 / 3.6 (7.80 / 87.3) |
| 50k | 32 | 1 | 0.044 | 0.037 | 0.081 | 0.081 | 0.96 | 0.23 / 5.1 (7.78 / 87.3) |
| 50k | 32 | 16 | 0.045 | 0.173 | 0.218 | 0.014 | - | 0.23 / 5.1 (7.78 / 87.3) |
| 50k | 64 | 1 | 0.046 | 0.057 | 0.103 | 0.103 | 1.79 | 0.24 / 4.0 (7.78 / 87.3) |
| 50k | 64 | 16 | 0.047 | 0.249 | 0.296 | 0.019 | - | 0.24 / 4.0 (7.78 / 87.3) |
| 100k | 32 | 1 | 0.045 | 0.066 | 0.111 | 0.111 | 2.17 | 0.35 / 6.5 (7.78 / 87.3) |
| 100k | 32 | 16 | 0.046 | 0.328 | 0.374 | 0.023 | - | 0.35 / 6.5 (7.78 / 87.3) |
| 100k | 64 | 1 | 0.046 | 0.107 | 0.154 | 0.154 | 3.94 | 0.36 / 6.3 (7.78 / 87.3) |
| 100k | 64 | 16 | 0.048 | 0.502 | 0.550 | 0.034 | - | 0.36 / 6.3 (7.78 / 87.3) |

* The deform pass of a 50k-vertex character with K = 64 takes 0.057 ms; the MLP cost (~0.045 ms) is
  almost independent of the number of characters, so 16 characters cost 0.02 ms each.
* Accuracy: 21x to 38x lower mean error than plain LBS (7.8 mm -> 0.21-0.36 mm, max 87 mm -> 4-6 mm).
* VRAM per character type: FP16 basis 18.9 MiB (50k, K = 32) / 37.2 MiB (50k, K = 64) / 74.5 MiB
  (100k, K = 64), network 31-42 KiB, i.e. 8-16 % of the 400 raw FP32 training poses it reproduces.
* Mode 2 (per-vertex network, no basis): 0.32 ms (10k) / 0.94 ms (50k) per character, mean error
  1.9 mm: 10x more arithmetic for a 4x less accurate result on this character, a reference path.
* Bake time on the GPU: about 1 s of training for 50k vertices (+ PCA and validation on the CPU).

`cynsd-bench --dump-meshes DIR` exports one strong pose (126° elbow flexion, 74° wrist twist) of the
50k character: `lbs_only.obj` 12.4 mm mean error against `gt_pose.obj`, `cynsd_deformed.obj` (read
back from the GPU) 0.28 mm.

## Building

Requirements: CMake ≥ 3.23, Ninja, a C++20 compiler (MSVC 2022, Clang 17+, GCC 13+), CyNNL 0.4.0 next
to this repository (`../CyNNL`, or `-DCYNNL_DIR=...`, or an installed package with
`-DCYNSD_USE_INSTALLED_CYNNL=ON`). The Vulkan build also needs a Vulkan 1.3 loader; `slangc` is found
or downloaded by CyNNL.

```powershell
cmake --preset cpu-release              # headless: zero Vulkan, zero Slang (CI)
cmake --build --preset cpu-release
ctest --preset cpu-release
```

```powershell
cmake --preset vk-release               # + cynsd::vk, Slang programs, Vulkan tests, benchmark
cmake --build --preset vk-release
ctest --preset vk-release
```

Options: `CYNSD_ENABLE_VULKAN` (ON), `CYNSD_EMBED_SPIRV` (ON), `CYNSD_BUILD_BAKE_CLI`,
`CYNSD_BUILD_TESTS`, `CYNSD_BUILD_BENCHMARKS`, `CYNSD_WARNINGS_AS_ERRORS`, `CYNSD_INSTALL`.

## Baking

```powershell
.\build\vk-release\cynsd-bake.exe --out arm.cynsd --backend auto --pca-modes 64 --preset tiny --vertices 50000 --dump-obj meshes
```

`--backend auto|gpu|cpu`, `--pca-modes 16|32|64|128`, `--preset tiny|balanced`,
`--mode pca|residual`, `--skinning lbs|dqs`, `--sparse`, `--poses N`, `--validation-poses N`, ...
(`--help`). For your own characters call `cynsd::bake::bakeDeformer` with the rest mesh, skeleton and
posed ground truth (`GroundTruthSet`).

## Runtime

```cpp
#include "cynsd/vk/vk_session.hpp"

auto asset   = cynsd::loadAsset("arm.cynsd");
auto session = cynsd::vk::VkNsdSession::create(ctx /* cynnl::vk::VkContext of the engine */, queue,
                                               commandPool, asset.value(), restMesh, {.maxInstances = 16});

// per frame (slot = frame index modulo maxFramesInFlight, once its previous work completed)
session.value().beginFrame(slot);
for (uint32_t i = 0; i < characters; ++i)
    session.value().setInstancePose(i, localRotations[i], skinningPalette[i]);
session.value().recordDeform(cmd, characters, vertexBufferSlices, layout);   // MLP batch + deform pass
session.value().recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
                                    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT);
```

`VertexLayout` places FP32 position / normal / tangent at any byte offset of an interleaved or planar
engine layout. Engines that prefer to deform in their own shaders `import cynsd;`
(`shaders/public/cynsd.slang`): FP16 basis decoding, LBS / DQS and frame update with the exact C++
arithmetic. The CPU path (`cynsd::CpuNsdSession`) gives the same results for tools and servers.

## Tests

* `cynsd-tests-cpu` (no Vulkan): CRC32 / format corruption, FP16 packing, Jacobi + randomized PCA
  (> 99 % explained variance), reference solver (volume, candy wrapper, rigid invariance), global
  rigid invariance of the corrections, volume preservation vs LBS, CPU bake with validation error
  more than 5x below LBS, DQS + sparse storage, Mode 2, FP16-emulated inference.
* `cynsd-tests-vulkan`: deform pass vs CPU from the same coefficients (< 1e-3, measured 3e-5), full
  GPU pipeline vs CPU (< 1e-3 of the character size, < 0.1 mm), 16 characters in one batch, Mode 2
  inline network, GPU bake of 20k and 50k vertices with mean error < 1 mm.
* `ctest` also runs a `cynsd-bake` smoke test. CI: Linux + Windows CPU headless (Release / Debug) and
  Linux Vulkan on Lavapipe with the validation layers.

## Benchmark

```powershell
.\build\vk-release\bench\cynsd-bench.exe --report bench.md --dump-meshes meshes
```

Bakes every configuration on the GPU, then measures GPU timestamps for 10k / 50k / 100k vertices x
K = 32 / 64 x 1 / 16 characters, the VRAM footprint (FP16 basis + `.cynnl` vs the raw training
poses), Mode 2, and with `--dump-meshes` writes `rest.obj`, `gt_pose.obj`, `lbs_only.obj`,
`cynsd_deformed.obj` and a `README.md` with their errors.

## License

MIT, see [LICENSE](LICENSE). Clean-room implementation: no code, data or shader from other ML
deformer products.
