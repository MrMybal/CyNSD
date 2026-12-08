---
id: quickstart
title: Build and first bake
description: Build the CPU or Vulkan targets and generate your first asset.
section: CyNSD manual
order: 10
parent: overview
revision: 1
---


## Requirements {#requirements}

Use a C++20 compiler, Ninja and **CMake 3.25 or later for the supplied presets** (preset schema 6). Direct CMake configuration needs 3.23 or later. MSVC 2022, Clang 17+ or GCC 13+ are suitable toolchains. On Windows run compilation from an x64 MSVC developer environment.

Place CyNNL 0.4.0 next to CyNSD or set `-DCYNNL_DIR=...` to its checkout. An installed CyNNL package can be selected with `-DCYNSD_USE_INSTALLED_CYNNL=ON`. Tests need doctest, normally taken from CyNNL's `third_party/doctest`; an installed package or `CYNSD_DOCTEST_DIR` is also accepted.

~~~sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSD.git
cd CyNSD
~~~

Use a CyNNL checkout whose project version is at least 0.4.0. The dependency is not downloaded by CyNSD's CMake configuration.

## CPU build {#cpu}

~~~sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
~~~

This produces `cynsd::core`, `cynsd::bake`, `cynsd-bake` and CPU tests without Vulkan headers, loader or Slang. Use `cpu-debug` for Debug.

Without presets:

~~~sh
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNSD_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
~~~

## Bake a first asset {#first-bake}

On Windows:

~~~powershell
.\build\cpu-release\cynsd-bake.exe --out build/arm.cynsd --backend cpu --vertices 3000 --poses 120 --validation-poses 16 --steps 800
~~~

On Linux use `./build/cpu-release/cynsd-bake` with the same arguments. This quick example reduces the dataset and training length. The command prints the asset size, training backend, and mean/maximum errors against unseen reference poses. It writes `build/arm.cynsd`; accuracy depends on the selected data and settings.

## Vulkan build {#vulkan}

Install a Vulkan 1.3-capable loader/driver and development headers. CyNNL supplies the Slang integration and finds or downloads `slangc`. The GPU path is optional.

~~~sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
~~~

The build adds `cynsd::vk`, Vulkan tests and `bench/cynsd-bench`. Use `vk-debug` for Debug. Set `CYNNL_VK_VALIDATION=1` to enable the validation layers when available. Choose [Vulkan integration](doc:runtime-vulkan) for the frame and buffer ownership contract.

## CMake options {#options}

| Option | Default / purpose |
| --- | --- |
| `CYNSD_ENABLE_VULKAN` | ON; optional GPU runtime |
| `CYNSD_EMBED_SPIRV` | ON; embed compiled programs |
| `CYNSD_BUILD_BAKE_CLI` | ON in a top-level build |
| `CYNSD_BUILD_TESTS` | ON in a top-level build |
| `CYNSD_BUILD_BENCHMARKS` | ON in a top-level build; requires Vulkan |
| `CYNSD_WARNINGS_AS_ERRORS` | OFF; use strict compiler warnings |
| `CYNSD_INSTALL` | OFF; CMake package export; needs installed CyNNL |

See [troubleshooting](doc:troubleshooting) if configuration or device creation fails.
