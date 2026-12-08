// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "test_helpers.hpp"

#include "cynsd/core/cpu_session.hpp"
#include "cynsd/vk/vk_session.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace cynsd_vk_test {

using namespace cynsd;
using namespace cynsd_test;

// CYNSD_TEST_SMALL=1 (software rasterizer CI): smaller problems, same assertions.
inline bool smallTests() {
    const char* e = std::getenv("CYNSD_TEST_SMALL");
    return e != nullptr && e[0] == '1';
}

inline std::unique_ptr<cynnl::vk::HeadlessHost>& hostStorage() {
    static std::unique_ptr<cynnl::vk::HeadlessHost> host;
    return host;
}

// Shared headless device (nullptr when the machine has no Vulkan 1.3 device).
inline cynnl::vk::HeadlessHost* host() {
    static bool tried = false;
    if (!tried) {
        tried = true;
        auto h = cynnl::vk::HeadlessHost::create();
        if (h.ok()) {
            hostStorage() = std::move(h.value());
            std::printf("[vk] device: %s\n", hostStorage()->ctx().capabilities().deviceName.c_str());
        } else {
            std::printf("[vk] no Vulkan device: %s\n", h.status().message.c_str());
        }
    }
    return hostStorage().get();
}

#define CYNSD_REQUIRE_HOST()                                                                                    \
    cynnl::vk::HeadlessHost* h = cynsd_vk_test::host();                                                         \
    REQUIRE_MESSAGE(h != nullptr, "a Vulkan 1.3 device is required (cynsd-tests-vulkan)")

inline cynnl::vk::GpuBuffer hostBuffer(const cynnl::vk::HeadlessHost& h, uint64_t bytes,
                                       VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
    auto b = cynnl::vk::GpuBuffer::create(h.ctx(), bytes, usage,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(b.ok());
    return std::move(b.value());
}

template <typename T>
std::vector<T> download(const cynnl::vk::GpuBuffer& b, size_t count, uint64_t byteOffset = 0) {
    std::vector<T> out(count);
    REQUIRE(b.downloadHost(out.data(), count * sizeof(T), byteOffset).ok());
    return out;
}

// Interleaved engine-style layout: position (12) + normal (12) + tangent (16) = 40 bytes.
inline vk::VertexLayout interleavedLayout() {
    vk::VertexLayout l;
    l.stride = 40u;
    l.positionOffset = 0u;
    l.normalOffset = 12u;
    l.tangentOffset = 24u;
    return l;
}

struct Deformed {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec4> tangents;
};

inline Deformed unpackInterleaved(const std::vector<float>& raw, uint32_t v) {
    Deformed d;
    d.positions.resize(v);
    d.normals.resize(v);
    d.tangents.resize(v);
    for (uint32_t i = 0; i < v; ++i) {
        const float* x = &raw[size_t(i) * 10u];
        d.positions[i] = Vec3{x[0], x[1], x[2]};
        d.normals[i] = Vec3{x[3], x[4], x[5]};
        d.tangents[i] = Vec4{x[6], x[7], x[8], x[9]};
    }
    return d;
}

inline float bboxDiagonal(std::span<const Vec3> p) {
    Vec3 lo{1e30f, 1e30f, 1e30f};
    Vec3 hi{-1e30f, -1e30f, -1e30f};
    for (const Vec3& x : p) {
        lo = Vec3{std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
        hi = Vec3{std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
    }
    return distance(lo, hi);
}

struct MaxDiff {
    float pos = 0.0f;
    float nrm = 0.0f;
    float tan = 0.0f;
};

inline MaxDiff compare(const Deformed& gpu, const std::vector<Vec3>& p, const std::vector<Vec3>& n,
                       const std::vector<Vec4>& t) {
    MaxDiff d;
    for (size_t i = 0; i < p.size(); ++i) {
        d.pos = std::max(d.pos, distance(gpu.positions[i], p[i]));
        d.nrm = std::max(d.nrm, distance(gpu.normals[i], n[i]));
        const Vec4 a = gpu.tangents[i];
        const Vec4 b = t[i];
        d.tan = std::max(d.tan, distance(Vec3{a.x, a.y, a.z}, Vec3{b.x, b.y, b.z}) + std::fabs(a.w - b.w));
    }
    return d;
}

} // namespace cynsd_vk_test
