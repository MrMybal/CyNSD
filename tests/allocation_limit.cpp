// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// In a file of its own: inlined next to its callers, GCC takes free() for a mismatched deallocation.

#include "allocation_limit.hpp"

#include <cstdlib>
#include <new>

namespace cynsd_test {

thread_local std::size_t gAllocationLimit = ~std::size_t(0);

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
