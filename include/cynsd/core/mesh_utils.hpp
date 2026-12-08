// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsd/core/types.hpp"

#include <filesystem>
#include <string_view>

namespace cynsd {

// Area-weighted vertex normals of a triangle list (vertices outside the triangles keep `fallback`).
void computeVertexNormals(std::span<const Vec3> positions, std::span<const uint32_t> indices,
                          std::span<Vec3> normals, Vec3 fallback = Vec3{0.0f, 0.0f, 1.0f});

// Signed volume enclosed by a closed, outward-oriented triangle list (divergence theorem).
[[nodiscard]] double signedVolume(std::span<const Vec3> positions, std::span<const uint32_t> indices) noexcept;

struct ErrorStats {
    double sum = 0.0;  // sum of per-vertex distances
    double max = 0.0;
    uint64_t count = 0;

    void add(const ErrorStats& o) noexcept {
        sum += o.sum;
        max = o.max > max ? o.max : max;
        count += o.count;
    }
    [[nodiscard]] double mean() const noexcept { return count ? sum / double(count) : 0.0; }
};

// Per-vertex Euclidean distance statistics between two position sets (same unit).
[[nodiscard]] ErrorStats positionError(std::span<const Vec3> a, std::span<const Vec3> b);

// Wavefront OBJ (positions, normals, triangles; 1-based indices).
[[nodiscard]] Status writeObj(const std::filesystem::path& path, std::span<const Vec3> positions,
                              std::span<const Vec3> normals, std::span<const uint32_t> indices,
                              std::string_view comment = {});

} // namespace cynsd
