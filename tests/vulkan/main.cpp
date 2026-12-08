// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "vk_test_helpers.hpp"

#include "cynnl/core/executor.hpp"

int main(int argc, char** argv) {
    doctest::Context ctx;
    ctx.applyCommandLine(argc, argv);
    const int rc = ctx.run();
    if (auto& h = cynsd_vk_test::hostStorage(); h) {
        const uint32_t errors = h->validationErrorCount();
        if (h->validationEnabled()) {
            std::printf("[vk] validation errors: %u%s%s\n", errors, errors ? ", last: " : "",
                        errors ? h->lastValidationError().c_str() : "");
        }
        h.reset();
        if (errors > 0u) {
            cynnl::shutdownThreadPool();
            return rc != 0 ? rc : 3;
        }
    }
    cynnl::shutdownThreadPool();
    return rc;
}
