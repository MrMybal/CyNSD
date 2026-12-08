// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// PCA of a (samples x dim) data matrix by randomized SVD (Halko, Martinsson & Tropp 2011) with
// power iterations, in plain C++20 (no Eigen, no LAPACK):
//
//   A = X - 1 mean^T                     (never formed: centering is applied inside the products)
//   Y = A Omega          Omega ~ N(0,1)^(dim x l),  l = modes + oversampling
//   repeat q times:  Q = orth(Y), Z = orth(A^T Q), Y = A Z
//   Q = orth(Y), Z = A^T Q  (= B^T),  Z^T Z = U S^2 U^T (cyclic Jacobi),  V = Z U S^-1
//
// The products run on CyNNL's parallel executor (IParallelExecutor / thread pool).

#pragma once

#include "cynsd/core/types.hpp"

#include <vector>

namespace cynsd {

struct PcaSettings {
    uint32_t modes = 32;
    uint32_t oversampling = 10;
    uint32_t powerIterations = 3;
    uint64_t seed = 0x5EEDu;
    bool center = true;
};

struct PcaResult {
    uint32_t sampleCount = 0;
    uint32_t dim = 0;
    uint32_t modeCount = 0;
    std::vector<float> mean;           // dim (zeros when center == false)
    std::vector<float> components;     // modeCount x dim, orthonormal rows, decreasing variance
    std::vector<float> singularValues; // modeCount
    std::vector<float> scores;         // sampleCount x modeCount: (x - mean) . component_k
    double totalVariance = 0.0;        // sum of squares of the centered data
    double explainedVariance = 0.0;    // sum of squares of the scores

    [[nodiscard]] double explainedRatio() const noexcept {
        return totalVariance > 0.0 ? explainedVariance / totalVariance : 1.0;
    }
};

[[nodiscard]] Result<PcaResult> randomizedPca(std::span<const float> data,
                                              uint32_t samples,
                                              uint32_t dim,
                                              const PcaSettings& settings);

// Eigen-decomposition of a symmetric n x n matrix (row-major, double) by cyclic Jacobi rotations.
// eigenvalues sorted in decreasing order; eigenvectors stored as columns (row-major n x n).
void symmetricEigen(std::vector<double> a,
                    uint32_t n,
                    std::vector<double>& eigenvalues,
                    std::vector<double>& eigenvectors);

// Least-squares fit of a secondary field onto PCA scores: returns F (modes x fieldDim) minimising
// || Fc - scores F ||, with Fc the field centered by `fieldMean` (computed and returned). Used for
// the normal-delta basis that follows the position PCA coefficients.
[[nodiscard]] Status fitFieldToScores(std::span<const float> field,
                                      uint32_t samples,
                                      uint32_t fieldDim,
                                      const PcaResult& pca,
                                      std::vector<float>& fieldMean,
                                      std::vector<float>& fieldBasis);

} // namespace cynsd
