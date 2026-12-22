cmake_minimum_required(VERSION 3.23)

project(CyNSD
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Skinning Deformer - Real-time neural PCA corrective skinning (muscles, volume, wrinkles) built on CyNNL 0.4.2 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNSD_ENABLE_VULKAN      "Build the Vulkan 1.3/1.4 + Slang runtime (cynsd_vk)"            ON)
option(CYNSD_EMBED_SPIRV        "Embed the compiled SPIR-V programs into cynsd_vk"                ON)
option(CYNSD_BUILD_BAKE_CLI     "Build the cynsd-bake command line baker"                         ${PROJECT_IS_TOP_LEVEL})
option(CYNSD_BUILD_TESTS        "Build cynsd-tests-cpu (and cynsd-tests-vulkan with Vulkan)"      ${PROJECT_IS_TOP_LEVEL})
option(CYNSD_BUILD_BENCHMARKS   "Build cynsd-bench (requires Vulkan)"                             ${PROJECT_IS_TOP_LEVEL})
option(CYNSD_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (/WX, -Werror)"                OFF)
option(CYNSD_INSTALL            "Generate install rules and the CyNSD CMake package (requires CYNSD_USE_INSTALLED_CYNNL=ON)" OFF)

set(CYNSD_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing the CyNSD public Slang module (import cynsd;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# Included by path so CyNNL's own CMAKE_MODULE_PATH lookups are never shadowed.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")

# ---------------------------------------------------------------------------
# Warning flags helper (PRIVATE: nothing leaks to consumers)
# ---------------------------------------------------------------------------
function(cynsd_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNSD_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNSD_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated version header
# ---------------------------------------------------------------------------
set(CYNSD_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynsd/version.hpp.in "${CYNSD_GENERATED_INCLUDE_DIR}/cynsd/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# cynsd_core (ALIAS cynsd::core): 100 % C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cynsd_core STATIC
    src/core/skeleton.cpp
    src/core/skinning.cpp
    src/core/pca.cpp
    src/core/asset.cpp
    src/core/arm_rig.cpp
    src/core/mesh_utils.cpp
    src/core/cpu_session.cpp
)
add_library(cynsd::core ALIAS cynsd_core)

target_include_directories(cynsd_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSD_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsd_core PUBLIC cxx_std_20)
target_link_libraries(cynsd_core PUBLIC cynnl::core)
set_target_properties(cynsd_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynsd_configure_target(cynsd_core)

# ---------------------------------------------------------------------------
# cynsd_vk (ALIAS cynsd::vk): Vulkan 1.3/1.4 + Slang (optional)
# ---------------------------------------------------------------------------
if(CYNSD_ENABLE_VULKAN)
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# cynsd_bake (ALIAS cynsd::bake) + CLI cynsd-bake
# ---------------------------------------------------------------------------
add_library(cynsd_bake STATIC
    src/bake/baker.cpp
)
add_library(cynsd::bake ALIAS cynsd_bake)

target_include_directories(cynsd_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSD_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsd_bake PUBLIC cxx_std_20)
target_link_libraries(cynsd_bake PUBLIC cynsd::core)
if(CYNSD_ENABLE_VULKAN AND TARGET cynsd::vk)
    target_link_libraries(cynsd_bake PUBLIC cynsd::vk)
    target_compile_definitions(cynsd_bake PUBLIC CYNSD_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynsd_bake PUBLIC cynnl::vk_headless)
        target_compile_definitions(cynsd_bake PUBLIC CYNSD_HAS_VK_HEADLESS=1)
    else()
        target_compile_definitions(cynsd_bake PUBLIC CYNSD_HAS_VK_HEADLESS=0)
    endif()
else()
    target_compile_definitions(cynsd_bake PUBLIC CYNSD_HAS_VULKAN=0 CYNSD_HAS_VK_HEADLESS=0)
endif()
set_target_properties(cynsd_bake PROPERTIES EXPORT_NAME bake DEBUG_POSTFIX d)
cynsd_configure_target(cynsd_bake)

if(CYNSD_BUILD_BAKE_CLI)
    add_executable(cynsd-bake src/bake/main_cli.cpp)
    target_link_libraries(cynsd-bake PRIVATE cynsd::bake)
    cynsd_configure_target(cynsd-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYNSD_BUILD_TESTS)
    enable_testing()

    add_executable(cynsd-tests-cpu
        tests/allocation_limit.cpp
        tests/cpu/main.cpp
        tests/cpu/test_math_skinning.cpp
        tests/cpu/test_format_crc.cpp
        tests/cpu/test_pca.cpp
        tests/cpu/test_reference_rig.cpp
        tests/cpu/test_bake_cpu.cpp
    )
    target_link_libraries(cynsd-tests-cpu PRIVATE cynsd::bake doctest::doctest)
    cynsd_configure_target(cynsd-tests-cpu)
    add_test(NAME cynsd-tests-cpu COMMAND cynsd-tests-cpu)
    if(CYNSD_BUILD_BAKE_CLI)
        # End-to-end CLI smoke test (CPU training, small character).
        add_test(NAME cynsd-bake-smoke
            COMMAND cynsd-bake --backend cpu --vertices 3000 --poses 120 --validation-poses 16 --steps 800
                    --quiet --out "${CMAKE_CURRENT_BINARY_DIR}/smoke.cynsd"
                    --dump-obj "${CMAKE_CURRENT_BINARY_DIR}/smoke_obj")
    endif()

    if(CYNSD_ENABLE_VULKAN AND TARGET cynsd::vk AND TARGET cynnl::vk_headless)
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNSD_BUILD_BENCHMARKS AND CYNSD_ENABLE_VULKAN AND TARGET cynsd::vk AND TARGET cynnl::vk_headless)
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / Export
# ---------------------------------------------------------------------------
if(CYNSD_INSTALL)
    include(CMakePackageConfigHelpers)

    set(CYNSD_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNSD" CACHE STRING
        "Install directory of the CyNSD CMake package")
    set(CYNSD_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynsd/slang" CACHE STRING
        "Install directory of the public Slang module")

    set(_cynsd_install_targets cynsd_core cynsd_bake)
    if(TARGET cynsd_vk)
        list(APPEND _cynsd_install_targets cynsd_vk)
    endif()

    install(TARGETS ${_cynsd_install_targets}
        EXPORT CyNSDTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(DIRECTORY include/cynsd
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    install(FILES "${CYNSD_GENERATED_INCLUDE_DIR}/cynsd/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynsd"
    )
    install(DIRECTORY "${CYNSD_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNSD_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang"
    )
    install(EXPORT CyNSDTargets
        NAMESPACE cynsd::
        FILE CyNSDTargets.cmake
        DESTINATION "${CYNSD_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(cmake/CyNSDConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNSDConfig.cmake"
        INSTALL_DESTINATION "${CYNSD_INSTALL_CMAKEDIR}"
        PATH_VARS CYNSD_INSTALL_SLANGDIR
    )
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNSDConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNSDConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNSDConfigVersion.cmake"
        DESTINATION "${CYNSD_INSTALL_CMAKEDIR}"
    )
endif()
