// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/pca.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>

namespace cynsd {

namespace {

// Y (samples x l) = (X - 1 mean^T) * Omega, Omega row-major (dim x l).
void mulCenteredRight(std::span<const float> x, std::span<const float> mean, uint32_t samples, uint32_t dim,
                      std::span<const float> omega, uint32_t l, std::vector<double>& y) {
    y.assign(size_t(samples) * l, 0.0);
    cynnl::parallelFor(samples, [&](uint32_t b, uint32_t e, uint32_t) {
        std::vector<double> acc(l);
        for (uint32_t p = b; p < e; ++p) {
            std::fill(acc.begin(), acc.end(), 0.0);
            const float* row = x.data() + size_t(p) * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                const double v = double(row[d]) - double(mean[d]);
                if (v == 0.0) {
                    continue;
                }
                const float* o = omega.data() + size_t(d) * l;
                for (uint32_t c = 0; c < l; ++c) {
                    acc[c] += v * double(o[c]);
                }
            }
            std::copy(acc.begin(), acc.end(), y.begin() + ptrdiff_t(size_t(p) * l));
        }
    }, 1u);
}

// Z (dim x l) = (X - 1 mean^T)^T * Q, Q row-major (samples x l).
void mulCenteredTransposed(std::span<const float> x, std::span<const float> mean, uint32_t samples, uint32_t dim,
                           std::span<const double> q, uint32_t l, std::vector<float>& z) {
    z.assign(size_t(dim) * l, 0.0f);
    constexpr uint32_t kChunk = 64u;
    const uint32_t chunks = (dim + kChunk - 1u) / kChunk;
    cynnl::parallelFor(chunks, [&](uint32_t cb, uint32_t ce, uint32_t) {
        std::vector<double> acc(size_t(kChunk) * l);
        for (uint32_t ch = cb; ch < ce; ++ch) {
            const uint32_t d0 = ch * kChunk;
            const uint32_t d1 = std::min(dim, d0 + kChunk);
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint32_t p = 0; p < samples; ++p) {
                const float* row = x.data() + size_t(p) * dim;
                const double* qr = q.data() + size_t(p) * l;
                for (uint32_t d = d0; d < d1; ++d) {
                    const double v = double(row[d]) - double(mean[d]);
                    if (v == 0.0) {
                        continue;
                    }
                    double* a = acc.data() + size_t(d - d0) * l;
                    for (uint32_t c = 0; c < l; ++c) {
                        a[c] += v * qr[c];
                    }
                }
            }
            for (uint32_t d = d0; d < d1; ++d) {
                for (uint32_t c = 0; c < l; ++c) {
                    z[size_t(d) * l + c] = float(acc[size_t(d - d0) * l + c]);
                }
            }
        }
    }, 1u);
}

// Modified Gram-Schmidt (twice) on the l columns of a row-major (rows x l) matrix of doubles.
// Columns that become numerically zero are set to zero.
void orthonormalizeColumns(std::vector<double>& m, uint32_t rows, uint32_t l) {
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t c = 0; c < l; ++c) {
            for (uint32_t k = 0; k < c; ++k) {
                double d = 0.0;
                for (uint32_t r = 0; r < rows; ++r) {
                    d += m[size_t(r) * l + c] * m[size_t(r) * l + k];
                }
                for (uint32_t r = 0; r < rows; ++r) {
                    m[size_t(r) * l + c] -= d * m[size_t(r) * l + k];
                }
            }
            double n2 = 0.0;
            for (uint32_t r = 0; r < rows; ++r) {
                n2 += m[size_t(r) * l + c] * m[size_t(r) * l + c];
            }
            const double inv = n2 > 1e-24 ? 1.0 / std::sqrt(n2) : 0.0;
            for (uint32_t r = 0; r < rows; ++r) {
                m[size_t(r) * l + c] *= inv;
            }
        }
    }
}

// Same on a (rows x l) float matrix with large row count: column dots in parallel (double sums).
void orthonormalizeColumnsLarge(std::vector<float>& m, uint32_t rows, uint32_t l) {
    for (uint32_t c = 0; c < l; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            // dots of column c against all previous columns at once
            std::vector<double> dots(c, 0.0);
            if (c > 0) {
                dots = cynnl::parallelReduce(
                    rows, std::vector<double>(c, 0.0),
                    [&](uint32_t b, uint32_t e) {
                        std::vector<double> part(c, 0.0);
                        for (uint32_t r = b; r < e; ++r) {
                            const float* row = m.data() + size_t(r) * l;
                            const double v = row[c];
                            for (uint32_t k = 0; k < c; ++k) {
                                part[k] += v * double(row[k]);
                            }
                        }
                        return part;
                    },
                    [](std::vector<double> a, const std::vector<double>& b) {
                        for (size_t i = 0; i < a.size(); ++i) {
                            a[i] += b[i];
                        }
                        return a;
                    },
                    4096u);
                cynnl::parallelFor(rows, [&](uint32_t b, uint32_t e, uint32_t) {
                    for (uint32_t r = b; r < e; ++r) {
                        float* row = m.data() + size_t(r) * l;
                        double v = row[c];
                        for (uint32_t k = 0; k < c; ++k) {
                            v -= dots[k] * double(row[k]);
                        }
                        row[c] = float(v);
                    }
                }, 4096u);
            }
        }
        const double n2 = cynnl::parallelReduce(
            rows, 0.0,
            [&](uint32_t b, uint32_t e) {
                double s = 0.0;
                for (uint32_t r = b; r < e; ++r) {
                    const double v = m[size_t(r) * l + c];
                    s += v * v;
                }
                return s;
            },
            [](double a, double b) { return a + b; }, 4096u);
        const float inv = n2 > 1e-24 ? float(1.0 / std::sqrt(n2)) : 0.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            m[size_t(r) * l + c] *= inv;
        }
    }
}

std::vector<double> toDouble(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

} // namespace

void symmetricEigen(std::vector<double> a, uint32_t n, std::vector<double>& eigenvalues,
                    std::vector<double>& eigenvectors) {
    std::vector<double> v(size_t(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        v[size_t(i) * n + i] = 1.0;
    }
    auto at = [&](uint32_t r, uint32_t c) -> double& { return a[size_t(r) * n + c]; };
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            diag += at(i, i) * at(i, i);
            for (uint32_t j = i + 1; j < n; ++j) {
                off += at(i, j) * at(i, j);
            }
        }
        if (off <= 1e-30 * std::max(diag, 1e-300)) {
            break;
        }
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = at(p, q);
                if (std::fabs(apq) < 1e-300) {
                    continue;
                }
                const double theta = (at(q, q) - at(p, p)) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    const double akp = at(k, p);
                    const double akq = at(k, q);
                    at(k, p) = c * akp - s * akq;
                    at(k, q) = s * akp + c * akq;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double apk = at(p, k);
                    const double aqk = at(q, k);
                    at(p, k) = c * apk - s * aqk;
                    at(q, k) = s * apk + c * aqk;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double vkp = v[size_t(k) * n + p];
                    const double vkq = v[size_t(k) * n + q];
                    v[size_t(k) * n + p] = c * vkp - s * vkq;
                    v[size_t(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) { return at(i, i) > at(j, j); });
    eigenvalues.resize(n);
    eigenvectors.assign(size_t(n) * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        eigenvalues[c] = at(order[c], order[c]);
        for (uint32_t r = 0; r < n; ++r) {
            eigenvectors[size_t(r) * n + c] = v[size_t(r) * n + order[c]];
        }
    }
}

Result<PcaResult> randomizedPca(std::span<const float> data, uint32_t samples, uint32_t dim,
                                const PcaSettings& settings) try {
    if (samples < 2u || dim == 0u || data.size() != size_t(samples) * dim) {
        return Status::error(StatusCode::InvalidArgument, "randomizedPca: data must be samples x dim (samples >= 2)");
    }
    if (settings.modes == 0u || settings.modes > std::min(samples, dim)) {
        return Status::error(StatusCode::InvalidArgument, "randomizedPca: modes must be in [1, min(samples, dim)]");
    }
    const uint32_t l = std::min({settings.modes + settings.oversampling, samples, dim});
    const uint32_t k = settings.modes;

    PcaResult r;
    r.sampleCount = samples;
    r.dim = dim;
    r.modeCount = k;
    r.mean.assign(dim, 0.0f);
    if (settings.center) {
        cynnl::parallelFor(dim, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t d = b; d < e; ++d) {
                double s = 0.0;
                for (uint32_t p = 0; p < samples; ++p) {
                    s += data[size_t(p) * dim + d];
                }
                r.mean[d] = float(s / samples);
            }
        }, 1024u);
    }

    r.totalVariance = cynnl::parallelReduce(
        samples, 0.0,
        [&](uint32_t b, uint32_t e) {
            double s = 0.0;
            for (uint32_t p = b; p < e; ++p) {
                for (uint32_t d = 0; d < dim; ++d) {
                    const double v = double(data[size_t(p) * dim + d]) - r.mean[d];
                    s += v * v;
                }
            }
            return s;
        },
        [](double a, double b) { return a + b; }, 1u);

    // Gaussian test matrix (Box-Muller on SplitMix64).
    std::vector<float> omega(size_t(dim) * l);
    cynnl::Rng rng(settings.seed);
    for (size_t i = 0; i < omega.size(); i += 2) {
        const float u1 = std::max(rng.nextUniform01(), 1e-7f);
        const float u2 = rng.nextUniform01();
        const float rad = std::sqrt(-2.0f * std::log(u1));
        omega[i] = rad * std::cos(2.0f * 3.14159265f * u2);
        if (i + 1 < omega.size()) {
            omega[i + 1] = rad * std::sin(2.0f * 3.14159265f * u2);
        }
    }

    std::vector<double> y;
    std::vector<float> z;
    mulCenteredRight(data, r.mean, samples, dim, omega, l, y);
    for (uint32_t it = 0; it < settings.powerIterations; ++it) {
        orthonormalizeColumns(y, samples, l);
        mulCenteredTransposed(data, r.mean, samples, dim, y, l, z);
        orthonormalizeColumnsLarge(z, dim, l);
        mulCenteredRight(data, r.mean, samples, dim, z, l, y);
    }
    orthonormalizeColumns(y, samples, l);
    mulCenteredTransposed(data, r.mean, samples, dim, y, l, z); // Z = B^T (dim x l)

    // C = Z^T Z (l x l)
    std::vector<double> c = cynnl::parallelReduce(
        dim, std::vector<double>(size_t(l) * l, 0.0),
        [&](uint32_t b, uint32_t e) {
            std::vector<double> part(size_t(l) * l, 0.0);
            for (uint32_t d = b; d < e; ++d) {
                const float* row = z.data() + size_t(d) * l;
                for (uint32_t i = 0; i < l; ++i) {
                    const double vi = row[i];
                    for (uint32_t j = i; j < l; ++j) {
                        part[size_t(i) * l + j] += vi * double(row[j]);
                    }
                }
            }
            return part;
        },
        [](std::vector<double> a, const std::vector<double>& b) {
            for (size_t i = 0; i < a.size(); ++i) {
                a[i] += b[i];
            }
            return a;
        },
        4096u);
    for (uint32_t i = 0; i < l; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            c[size_t(i) * l + j] = c[size_t(j) * l + i];
        }
    }
    std::vector<double> evals;
    std::vector<double> evecs;
    symmetricEigen(c, l, evals, evecs);

    // V_k = Z U_k / s_k
    r.singularValues.resize(k);
    r.components.assign(size_t(k) * dim, 0.0f);
    for (uint32_t m = 0; m < k; ++m) {
        r.singularValues[m] = float(std::sqrt(std::max(evals[m], 0.0)));
    }
    cynnl::parallelFor(dim, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t d = b; d < e; ++d) {
            const float* row = z.data() + size_t(d) * l;
            for (uint32_t m = 0; m < k; ++m) {
                const double s = r.singularValues[m];
                if (!(s > 0.0)) {
                    continue;
                }
                double acc = 0.0;
                for (uint32_t i = 0; i < l; ++i) {
                    acc += double(row[i]) * evecs[size_t(i) * l + m];
                }
                r.components[size_t(m) * dim + d] = float(acc / s);
            }
        }
    }, 1024u);

    // Re-orthonormalise the components (rows) for numerical cleanliness: treat as dim x k columns.
    {
        std::vector<float> cols(size_t(dim) * k);
        for (uint32_t m = 0; m < k; ++m) {
            for (uint32_t d = 0; d < dim; ++d) {
                cols[size_t(d) * k + m] = r.components[size_t(m) * dim + d];
            }
        }
        orthonormalizeColumnsLarge(cols, dim, k);
        // Scores = A V^T (samples x k)
        std::vector<double> scores;
        mulCenteredRight(data, r.mean, samples, dim, cols, k, scores);
        for (uint32_t m = 0; m < k; ++m) {
            for (uint32_t d = 0; d < dim; ++d) {
                r.components[size_t(m) * dim + d] = cols[size_t(d) * k + m];
            }
        }
        r.scores.resize(scores.size());
        r.explainedVariance = 0.0;
        for (size_t i = 0; i < scores.size(); ++i) {
            r.scores[i] = float(scores[i]);
            r.explainedVariance += scores[i] * scores[i];
        }
    }
    return r;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "randomizedPca: out of memory");
}

Status fitFieldToScores(std::span<const float> field, uint32_t samples, uint32_t fieldDim, const PcaResult& pca,
                        std::vector<float>& fieldMean, std::vector<float>& fieldBasis) try {
    const uint32_t k = pca.modeCount;
    if (field.size() != size_t(samples) * fieldDim || pca.sampleCount != samples || k == 0u) {
        return Status::error(StatusCode::InvalidArgument, "fitFieldToScores: size mismatch");
    }
    fieldMean.assign(fieldDim, 0.0f);
    cynnl::parallelFor(fieldDim, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t d = b; d < e; ++d) {
            double s = 0.0;
            for (uint32_t p = 0; p < samples; ++p) {
                s += field[size_t(p) * fieldDim + d];
            }
            fieldMean[d] = float(s / samples);
        }
    }, 1024u);

    // G = W^T W (k x k), then Cholesky.
    std::vector<double> w = toDouble(pca.scores);
    std::vector<double> g(size_t(k) * k, 0.0);
    for (uint32_t p = 0; p < samples; ++p) {
        for (uint32_t i = 0; i < k; ++i) {
            for (uint32_t j = 0; j < k; ++j) {
                g[size_t(i) * k + j] += w[size_t(p) * k + i] * w[size_t(p) * k + j];
            }
        }
    }
    // Tikhonov guard for degenerate modes.
    double trace = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        trace += g[size_t(i) * k + i];
    }
    for (uint32_t i = 0; i < k; ++i) {
        g[size_t(i) * k + i] += 1e-9 * trace / k + 1e-30;
    }
    std::vector<double> lch(size_t(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double s = g[size_t(i) * k + j];
            for (uint32_t m = 0; m < j; ++m) {
                s -= lch[size_t(i) * k + m] * lch[size_t(j) * k + m];
            }
            if (i == j) {
                if (!(s > 0.0)) {
                    return Status::error(StatusCode::InvalidArgument, "fitFieldToScores: singular score matrix");
                }
                lch[size_t(i) * k + i] = std::sqrt(s);
            } else {
                lch[size_t(i) * k + j] = s / lch[size_t(j) * k + j];
            }
        }
    }

    // H^T = Fc^T W (fieldDim x k)
    std::vector<float> h;
    mulCenteredTransposed(field, fieldMean, samples, fieldDim, w, k, h);

    fieldBasis.assign(size_t(k) * fieldDim, 0.0f);
    cynnl::parallelFor(fieldDim, [&](uint32_t b, uint32_t e, uint32_t) {
        std::vector<double> x(k);
        for (uint32_t d = b; d < e; ++d) {
            // Solve L L^T x = h_d
            for (uint32_t i = 0; i < k; ++i) {
                double s = h[size_t(d) * k + i];
                for (uint32_t m = 0; m < i; ++m) {
                    s -= lch[size_t(i) * k + m] * x[m];
                }
                x[i] = s / lch[size_t(i) * k + i];
            }
            for (int32_t i = int32_t(k) - 1; i >= 0; --i) {
                double s = x[size_t(i)];
                for (uint32_t m = uint32_t(i) + 1; m < k; ++m) {
                    s -= lch[size_t(m) * k + uint32_t(i)] * x[m];
                }
                x[size_t(i)] = s / lch[size_t(i) * k + uint32_t(i)];
            }
            for (uint32_t i = 0; i < k; ++i) {
                fieldBasis[size_t(i) * fieldDim + d] = float(x[i]);
            }
        }
    }, 1024u);
    return Status::success();
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "fitFieldToScores: out of memory");
}

} // namespace cynsd
