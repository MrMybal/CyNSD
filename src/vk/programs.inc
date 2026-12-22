// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Declarative list of the CyNSD Vulkan compute programs compiled by Slang. Every shader is compiled
// with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
//
// CYNSD_PROGRAM(name, source, entry, profile, capabilities, defines)

CYNSD_PROGRAM(cynsd_deform, "cynsd_deform.slang", "main", "spirv_1_6", "", "")
CYNSD_PROGRAM(cynsd_residual, "cynsd_residual.slang", "main", "spirv_1_6", "", "")
// The same passes, which also write the position of the previous pose (motion vectors).
CYNSD_PROGRAM(cynsd_deform_previous, "cynsd_deform.slang", "main", "spirv_1_6", "", "CYNSD_PREVIOUS_POSITION=1")
CYNSD_PROGRAM(cynsd_residual_previous, "cynsd_residual.slang", "main", "spirv_1_6", "", "CYNSD_PREVIOUS_POSITION=1")
