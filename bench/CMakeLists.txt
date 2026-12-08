# Copyright (c) 2026 CyNSD Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsd-bench main.cpp)
target_link_libraries(cynsd-bench
    PRIVATE
        cynsd::bake
        cynsd::vk
        cynnl::vk_headless
)
cynsd_configure_target(cynsd-bench)
