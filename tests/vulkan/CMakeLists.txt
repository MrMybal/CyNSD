# Copyright (c) 2026 CyNSD Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsd-tests-vulkan
    ../allocation_limit.cpp
    main.cpp
    test_vk_parity.cpp
    test_vk_bake.cpp
)
target_include_directories(cynsd-tests-vulkan PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpu")
target_link_libraries(cynsd-tests-vulkan
    PRIVATE
        cynsd::bake
        cynsd::vk
        cynnl::vk_headless
        doctest::doctest
)
cynsd_configure_target(cynsd-tests-vulkan)
add_test(NAME cynsd-tests-vulkan COMMAND cynsd-tests-vulkan)
