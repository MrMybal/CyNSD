// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/mesh_utils.hpp"

#include "cynsd/core/math.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace cynsd {

void computeVertexNormals(std::span<const Vec3> positions, std::span<const uint32_t> indices, std::span<Vec3> normals,
                          Vec3 fallback) {
    const size_t v = std::min(positions.size(), normals.size());
    std::vector<Vec3> acc(v, Vec3{});
    for (size_t t = 0; t + 2 < indices.size(); t += 3) {
        const uint32_t a = indices[t];
        const uint32_t b = indices[t + 1];
        const uint32_t c = indices[t + 2];
        if (a >= v || b >= v || c >= v) {
            continue;
        }
        const Vec3 n = cross(positions[b] - positions[a], positions[c] - positions[a]); // 2 * area * normal
        acc[a] += n;
        acc[b] += n;
        acc[c] += n;
    }
    for (size_t i = 0; i < v; ++i) {
        normals[i] = normalizeOr(acc[i], fallback);
    }
}

double signedVolume(std::span<const Vec3> positions, std::span<const uint32_t> indices) noexcept {
    double vol = 0.0;
    for (size_t t = 0; t + 2 < indices.size(); t += 3) {
        const Vec3 a = positions[indices[t]];
        const Vec3 b = positions[indices[t + 1]];
        const Vec3 c = positions[indices[t + 2]];
        const double ax = a.x, ay = a.y, az = a.z;
        const double bx = b.x, by = b.y, bz = b.z;
        const double cx = c.x, cy = c.y, cz = c.z;
        vol += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
    }
    return vol / 6.0;
}

ErrorStats positionError(std::span<const Vec3> a, std::span<const Vec3> b) {
    const uint32_t n = static_cast<uint32_t>(std::min(a.size(), b.size()));
    return cynnl::parallelReduce(
        n, ErrorStats{},
        [&](uint32_t s, uint32_t e) {
            ErrorStats st;
            for (uint32_t i = s; i < e; ++i) {
                const double d = distance(a[i], b[i]);
                st.sum += d;
                st.max = d > st.max ? d : st.max;
            }
            st.count = e - s;
            return st;
        },
        [](ErrorStats x, const ErrorStats& y) {
            x.add(y);
            return x;
        },
        4096u);
}

Status writeObj(const std::filesystem::path& path, std::span<const Vec3> positions, std::span<const Vec3> normals,
                std::span<const uint32_t> indices, std::string_view comment) {
    std::ofstream f(path, std::ios::trunc);
    if (!f) {
        return Status::error(StatusCode::IoError, "writeObj: cannot open " + path.string());
    }
    f << "# CyNSD export\n";
    if (!comment.empty()) {
        f << "# " << comment << "\n";
    }
    char line[128];
    for (const Vec3& p : positions) {
        std::snprintf(line, sizeof(line), "v %.6f %.6f %.6f\n", p.x, p.y, p.z);
        f << line;
    }
    const bool hasNormals = normals.size() == positions.size();
    if (hasNormals) {
        for (const Vec3& n : normals) {
            std::snprintf(line, sizeof(line), "vn %.5f %.5f %.5f\n", n.x, n.y, n.z);
            f << line;
        }
    }
    for (size_t t = 0; t + 2 < indices.size(); t += 3) {
        const uint32_t a = indices[t] + 1u;
        const uint32_t b = indices[t + 1] + 1u;
        const uint32_t c = indices[t + 2] + 1u;
        if (hasNormals) {
            std::snprintf(line, sizeof(line), "f %u//%u %u//%u %u//%u\n", a, a, b, b, c, c);
        } else {
            std::snprintf(line, sizeof(line), "f %u %u %u\n", a, b, c);
        }
        f << line;
    }
    f.close();
    if (!f) {
        return Status::error(StatusCode::IoError, "writeObj: write failed for " + path.string());
    }
    return Status::success();
}

} // namespace cynsd
