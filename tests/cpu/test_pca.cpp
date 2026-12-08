// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynsd/core/pca.hpp"
#include "cynsd/core/skinning.hpp"

#include <cmath>
#include <vector>

using namespace cynsd;
using namespace cynsd_test;

TEST_CASE("pca: Jacobi eigen-decomposition") {
    // A = V diag(5, 2, 0.5) V^T with a random orthonormal V.
    const uint32_t n = 3u;
    const Quat q = normalize(quatFromAxisAngle(Vec3{0.2f, 1.0f, -0.4f}, 0.7f));
    const Mat3Cols c = quatToColumns(q);
    const Vec3 cols[3] = {c.c0, c.c1, c.c2};
    const double lam[3] = {5.0, 2.0, 0.5};
    std::vector<double> a(9, 0.0);
    for (uint32_t i = 0; i < 3; ++i) {
        const float vi[3] = {cols[i].x, cols[i].y, cols[i].z};
        for (uint32_t r = 0; r < 3; ++r) {
            for (uint32_t s = 0; s < 3; ++s) {
                a[r * 3 + s] += lam[i] * vi[r] * vi[s];
            }
        }
    }
    std::vector<double> ev, evec;
    symmetricEigen(a, n, ev, evec);
    CHECK(ev[0] == doctest::Approx(5.0).epsilon(1e-6));
    CHECK(ev[1] == doctest::Approx(2.0).epsilon(1e-6));
    CHECK(ev[2] == doctest::Approx(0.5).epsilon(1e-6));
    const double d = evec[0] * cols[0].x + evec[3] * cols[0].y + evec[6] * cols[0].z;
    CHECK(std::fabs(d) == doctest::Approx(1.0).epsilon(1e-5));
}

TEST_CASE("pca: randomized SVD recovers a low-rank matrix (> 99% explained variance)") {
    const uint32_t samples = 220u;
    const uint32_t dim = 3000u;
    const uint32_t rank = 8u;
    cynnl::Rng rng(3u);
    std::vector<float> basis(size_t(rank) * dim);
    for (auto& x : basis) {
        x = rng.nextUniform(-1.0f, 1.0f);
    }
    std::vector<float> data(size_t(samples) * dim);
    std::vector<float> offset(dim);
    for (auto& x : offset) {
        x = rng.nextUniform(-3.0f, 3.0f);
    }
    for (uint32_t p = 0; p < samples; ++p) {
        float w[rank];
        for (uint32_t r = 0; r < rank; ++r) {
            w[r] = rng.nextUniform(-1.0f, 1.0f) * float(rank - r);
        }
        for (uint32_t d = 0; d < dim; ++d) {
            float s = offset[d] + 1e-3f * rng.nextUniform(-1.0f, 1.0f);
            for (uint32_t r = 0; r < rank; ++r) {
                s += w[r] * basis[size_t(r) * dim + d];
            }
            data[size_t(p) * dim + d] = s;
        }
    }
    PcaSettings ps;
    ps.modes = rank;
    auto res = randomizedPca(data, samples, dim, ps);
    REQUIRE(res.ok());
    const PcaResult& pca = res.value();
    CHECK(pca.explainedRatio() > 0.99999);
    for (uint32_t i = 0; i < rank; ++i) {
        for (uint32_t j = 0; j < rank; ++j) {
            double d = 0.0;
            for (uint32_t k = 0; k < dim; ++k) {
                d += double(pca.components[size_t(i) * dim + k]) * pca.components[size_t(j) * dim + k];
            }
            CHECK(d == doctest::Approx(i == j ? 1.0 : 0.0).epsilon(1e-4));
        }
    }
    for (uint32_t i = 0; i + 1 < rank; ++i) {
        CHECK(pca.singularValues[i] >= pca.singularValues[i + 1]);
    }
    // Reconstruction of sample 17.
    double err = 0.0;
    double ref = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        double r = pca.mean[d];
        for (uint32_t k = 0; k < rank; ++k) {
            r += double(pca.scores[size_t(17) * rank + k]) * pca.components[size_t(k) * dim + d];
        }
        const double x = data[size_t(17) * dim + d];
        err += (r - x) * (r - x);
        ref += (x - pca.mean[d]) * (x - pca.mean[d]);
    }
    CHECK(std::sqrt(err / ref) < 1e-3);

    // A secondary field that is an exact linear function of the scores is recovered by the fit.
    std::vector<float> field(size_t(samples) * 5u);
    for (uint32_t p = 0; p < samples; ++p) {
        for (uint32_t c = 0; c < 5u; ++c) {
            field[size_t(p) * 5u + c] = 2.0f + float(c) * pca.scores[size_t(p) * rank + c % rank];
        }
    }
    std::vector<float> fm, fb;
    REQUIRE(fitFieldToScores(field, samples, 5u, pca, fm, fb).ok());
    CHECK(fb[size_t(3) * 5u + 3u] == doctest::Approx(3.0f).epsilon(1e-3));
    CHECK(std::fabs(fb[size_t(1) * 5u + 3u]) < 1e-3f);
}

TEST_CASE("pca: corrective deltas of the reference arm are well captured by K modes") {
    ArmRigSettings rs;
    rs.targetVertices = kFastBuild ? 6000u : 2500u;
    auto rig = buildArmRig(rs);
    REQUIRE(rig.ok());
    const ArmRig& r = rig.value();
    const uint32_t v = r.mesh.vertexCount();
    const uint32_t poses = kFastBuild ? 300u : 120u;
    const auto all = generateArmPoses(r, poses, 5u, true);
    std::vector<float> data(size_t(poses) * v * 3u);
    std::vector<Vec3> gtP(v), dp(v);
    std::vector<Mat3x4> skin(4);
    for (uint32_t p = 0; p < poses; ++p) {
        REQUIRE(referenceDeform(r, all[p], gtP, {}).ok());
        REQUIRE(r.skeleton.computeSkinningMatrices(all[p], skin).ok());
        REQUIRE(restSpaceDeltas(SkinningMethod::Linear, r.mesh.view(), skin, gtP, {}, dp, {}).ok());
        for (uint32_t i = 0; i < v; ++i) {
            data[(size_t(p) * v + i) * 3u + 0u] = dp[i].x;
            data[(size_t(p) * v + i) * 3u + 1u] = dp[i].y;
            data[(size_t(p) * v + i) * 3u + 2u] = dp[i].z;
        }
    }
    PcaSettings ps;
    ps.modes = 64u;
    auto res = randomizedPca(data, poses, v * 3u, ps);
    REQUIRE(res.ok());
    std::printf("[pca] reference arm: explained variance with 64 modes = %.5f\n", res.value().explainedRatio());
    CHECK(res.value().explainedRatio() > 0.99);
}
