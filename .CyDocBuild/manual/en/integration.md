---
id: integration
title: CMake and distribution
description: Embed CyNSD or consume an installed CMake package.
section: CyNSD manual
order: 50
parent: overview
revision: 2
---


## Embed a source checkout {#source}

CyNSD provides static libraries with public aliases `cynsd::core`, `cynsd::bake` and optionally `cynsd::vk`. The core links `cynnl::core`; the GPU runtime also links `cynnl::vk`.

~~~cmake
set(CYNSD_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/CyNNL" CACHE PATH "" FORCE)
add_subdirectory(third_party/CyNSD)
target_link_libraries(my_tool PRIVATE cynsd::core)
~~~

Place the two checkouts at those project-owned paths. Set Vulkan ON and link `cynsd::vk` for an engine GPU integration, or link `cynsd::bake` for offline training. Top-level CLI/tests/benchmarks default to OFF when CyNSD is a subdirectory. Coordinate dependency creation with the host build rather than adding the same CyNNL targets twice.

## Installed package {#installed}

Use an installed CyNNL package, 0.4.2 or later, and enable both `CYNSD_USE_INSTALLED_CYNNL` and `CYNSD_INSTALL`:

~~~sh
cmake -S . -B build/install -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNSD_ENABLE_VULKAN=OFF -DCYNSD_USE_INSTALLED_CYNNL=ON -DCYNSD_INSTALL=ON -DCYNSD_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=out/cynsd
cmake --build build/install
cmake --install build/install
~~~

Set `CMAKE_PREFIX_PATH` as needed so CMake finds installed CyNNL and CyNSD. A consumer uses:

~~~cmake
find_package(CyNSD 0.1 CONFIG REQUIRED)
target_link_libraries(my_tool PRIVATE cynsd::core)
~~~

The install rules export libraries, public C++ headers, the generated version header and the public Slang module under `share/cynsd/slang`. They do not currently install the bake CLI or manual. Package those separately when distributing tools and include the complete `Documentation/` tree if providing this manual.

## Runtime assets {#assets}

Ship each `.cynsd` asset with its matching rest mesh and skeleton conventions. The asset includes network weights and correction data, not the engine's vertex buffers or Vulkan objects. With embedded SPIR-V disabled, distribute the matching compiled programs and supply their binary source. Retain the CyNSD and required third-party notices when redistributing libraries or documentation.
