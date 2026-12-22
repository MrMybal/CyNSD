// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Replaces the global operator new of a test program, to run out of memory on demand without using any.
// Include it in ONE source file per program (it defines the replacement functions).

#pragma once

#include "cynnl/core/types.hpp"

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <new>
#include <string>

namespace cynsd_test {

inline thread_local std::size_t gAllocationLimit = ~std::size_t(0);

// While it lives, an allocation of more than `bytes` made by this thread throws std::bad_alloc.
class AllocationLimit {
public:
    explicit AllocationLimit(std::size_t bytes) noexcept : previous_(gAllocationLimit) { gAllocationLimit = bytes; }
    ~AllocationLimit() { gAllocationLimit = previous_; }
    AllocationLimit(const AllocationLimit&) = delete;
    AllocationLimit& operator=(const AllocationLimit&) = delete;

private:
    std::size_t previous_;
};

// The status of a call that must not throw; an exception becomes a status that no test expects.
template <typename F>
cynnl::Status statusOf(F&& call) {
    try {
        return call();
    } catch (const std::exception& e) {
        return cynnl::Status::error(cynnl::StatusCode::DeviceError, std::string("exception: ") + e.what());
    }
}

// Stops `call` at every size of allocation it makes, up to the one where it succeeds: each failure must
// be a Status. `growth` = 1 / step between two sizes.
template <typename F>
void checkOutOfMemory(const std::string& what, F&& call, std::size_t growth = 4u) {
    CAPTURE(what);
    std::uint32_t failed = 0;
    for (std::size_t bytes = 256u; bytes <= (std::size_t(256) << 20); bytes += bytes / growth) {
        CAPTURE(bytes);
        cynnl::Status st;
        {
            const AllocationLimit limit(bytes);
            st = statusOf(call);
        }
        if (st.ok()) {
            break;
        }
        CHECK_MESSAGE(st.code == cynnl::StatusCode::OutOfRange, st.message);
        ++failed;
    }
    CHECK(failed > 0u);
    CHECK(statusOf(call).ok());
}

} // namespace cynsd_test

void* operator new(std::size_t bytes) {
    if (bytes <= cynsd_test::gAllocationLimit) {
        if (void* p = std::malloc(bytes != 0u ? bytes : 1u)) {
            return p;
        }
    }
    throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
