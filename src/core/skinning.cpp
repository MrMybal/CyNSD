// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/skinning.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace cynsd {

namespace {

Status badWeights(size_t vertex, float sum, const char* rule) {
    return Status::error(StatusCode::InvalidArgument, "cynsd: skin weights of vertex " + std::to_string(vertex) +
                                                          " have the sum " + std::to_string(sum) + ", " + rule);
}

float weightSum(const float* w, uint32_t influences) noexcept {
    float sum = w[0];
    for (uint32_t k = 1; k < influences; ++k) {
        sum += w[k];
    }
    return sum;
}

Status checkInfluenceCount(size_t weights, uint32_t influences) {
    if (!isInfluenceCount(influences) || weights % influences != 0u) {
        return Status::error(StatusCode::InvalidArgument, "cynsd: skin weights must hold 4 or 8 values per vertex");
    }
    return Status::success();
}

} // namespace

Status checkSkinWeights(std::span<const float> weights, uint32_t influences) {
    if (auto st = checkInfluenceCount(weights.size(), influences); !st.ok()) {
        return st;
    }
    for (size_t i = 0; i < weights.size(); i += influences) {
        const float sum = weightSum(&weights[i], influences);
        if (!(std::fabs(sum - 1.0f) <= kSkinWeightTolerance)) { // NaN and infinities are refused too
            return badWeights(i / influences, sum, "not 1 (see normalizeSkinWeights)");
        }
    }
    return Status::success();
}

Status normalizeSkinWeights(std::span<float> weights, uint32_t influences) {
    if (auto st = checkInfluenceCount(weights.size(), influences); !st.ok()) {
        return st;
    }
    for (size_t i = 0; i < weights.size(); i += influences) {
        const float sum = weightSum(&weights[i], influences);
        if (!(sum > 1e-6f) || !std::isfinite(sum)) {
            return badWeights(i / influences, sum, "which cannot be normalised");
        }
    }
    for (size_t i = 0; i < weights.size(); i += influences) {
        const float sum = weightSum(&weights[i], influences);
        for (size_t k = 0; k < influences; ++k) {
            weights[i + k] /= sum;
        }
    }
    return Status::success();
}

void computeDualQuats(std::span<const Mat3x4> skin, std::span<DualQuat> out) noexcept {
    const size_t n = std::min(skin.size(), out.size());
    for (size_t i = 0; i < n; ++i) {
        out[i] = dualQuatFromMat3x4(skin[i]);
    }
}

namespace {

// N influences: 4 or 8, known to the compiler, which unrolls the loops.
template <uint32_t N>
Mat3x4 blendBones(SkinningMethod method, const uint32_t* idx, const float* w, std::span<const Mat3x4> skin,
                  std::span<const DualQuat> dqs) noexcept {
    if (method == SkinningMethod::Linear) {
        Mat3x4 r{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                r.m[i][j] = 0.0f;
            }
        }
        for (uint32_t k = 0; k < N; ++k) {
            const float wk = w[k];
            if (wk == 0.0f) {
                continue;
            }
            const Mat3x4& m = skin[idx[k]];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 4; ++j) {
                    r.m[i][j] += wk * m.m[i][j];
                }
            }
        }
        return r;
    }

    // DQS: blend with hemisphere alignment to the influence of largest weight (the first one of
    // equals). An influence that does not count must not decide the signs of the others.
    Quat real{0.0f, 0.0f, 0.0f, 0.0f};
    Quat dual{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t heaviest = 0;
    for (uint32_t k = 1; k < N; ++k) {
        if (w[k] > w[heaviest]) {
            heaviest = k;
        }
    }
    const Quat pivot = dqs[idx[heaviest]].real;
    for (uint32_t k = 0; k < N; ++k) {
        float wk = w[k];
        if (wk == 0.0f) {
            continue;
        }
        const DualQuat& d = dqs[idx[k]];
        if (dot(d.real, pivot) < 0.0f) {
            wk = -wk;
        }
        real = add(real, scale(d.real, wk));
        dual = add(dual, scale(d.dual, wk));
    }
    const float len = std::sqrt(dot(real, real));
    if (!(len > 1e-20f)) {
        return Mat3x4{};
    }
    const float inv = 1.0f / len;
    real = scale(real, inv);
    dual = scale(dual, inv);
    const Quat t = scale(dual * conjugate(real), 2.0f);
    return mat3x4FromRT(real, Vec3{t.x, t.y, t.z});
}

} // namespace

Mat3x4 vertexTransform(SkinningMethod method,
                       const uint32_t* idx,
                       const float* w,
                       std::span<const Mat3x4> skin,
                       std::span<const DualQuat> dqs,
                       uint32_t influences) noexcept {
    return influences == kMaxInfluences ? blendBones<kMaxInfluences>(method, idx, w, skin, dqs)
                                        : blendBones<4u>(method, idx, w, skin, dqs);
}

namespace {

Status checkMesh(const MeshView& mesh, std::span<const Mat3x4> skin) {
    const size_t v = mesh.restPositions.size();
    if (mesh.restNormals.size() != v) {
        return Status::error(StatusCode::InvalidArgument, "cynsd: mesh streams have inconsistent sizes");
    }
    if (mesh.influencesPerVertex() == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "cynsd: skinIndices and skinWeights must both hold 4 or 8 values per vertex");
    }
    if (!mesh.restTangents.empty() && mesh.restTangents.size() != v) {
        return Status::error(StatusCode::InvalidArgument, "cynsd: restTangents size mismatch");
    }
    for (uint32_t idx : mesh.skinIndices) {
        if (idx >= skin.size()) {
            return Status::error(StatusCode::OutOfRange, "cynsd: skin index out of range of the matrix palette");
        }
    }
    return checkSkinWeights(mesh.skinWeights, mesh.influencesPerVertex());
}

} // namespace

Status skinMesh(SkinningMethod method,
                const MeshView& mesh,
                std::span<const Vec3> dp,
                std::span<const Vec3> dn,
                std::span<const Mat3x4> skin,
                const DeformOutput& out) {
    if (auto st = checkMesh(mesh, skin); !st.ok()) {
        return st;
    }
    const uint32_t v = mesh.vertexCount();
    const uint32_t influences = mesh.influencesPerVertex();
    if ((!dp.empty() && dp.size() != v) || (!dn.empty() && dn.size() != v) ||
        (!out.positions.empty() && out.positions.size() < v) || (!out.normals.empty() && out.normals.size() < v) ||
        (!out.tangents.empty() && (out.tangents.size() < v || mesh.restTangents.empty()))) {
        return Status::error(StatusCode::InvalidArgument, "skinMesh: delta / output size mismatch");
    }
    std::vector<DualQuat> dqs;
    if (method == SkinningMethod::DualQuaternion) {
        dqs.resize(skin.size());
        computeDualQuats(skin, dqs);
    }
    cynnl::parallelFor(v, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            const Mat3x4 m = vertexTransform(method, &mesh.skinIndices[size_t(i) * influences],
                                             &mesh.skinWeights[size_t(i) * influences], skin, dqs, influences);
            if (!out.positions.empty()) {
                const Vec3 p = mesh.restPositions[i] + (dp.empty() ? Vec3{} : dp[i]);
                out.positions[i] = transformPoint(m, p);
            }
            Vec3 n{};
            if (!out.normals.empty() || !out.tangents.empty()) {
                n = normalize(transformVector(m, mesh.restNormals[i] + (dn.empty() ? Vec3{} : dn[i])));
            }
            if (!out.normals.empty()) {
                out.normals[i] = n;
            }
            if (!out.tangents.empty()) {
                const Vec4 rt = mesh.restTangents[i];
                Vec3 t = normalize(transformVector(m, Vec3{rt.x, rt.y, rt.z}));
                const Vec3 r = t - n * dot(n, t);
                if (dot(r, r) > 1e-8f) {
                    t = normalize(r);
                } else { // degenerate input tangent (parallel to n): any unit vector orthogonal to n
                    const Vec3 a = std::fabs(n.x) < 0.9f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
                    t = normalize(a - n * dot(n, a));
                }
                out.tangents[i] = Vec4{t.x, t.y, t.z, rt.w};
            }
        }
    }, 256u);
    return Status::success();
}

Status restSpaceDeltas(SkinningMethod method,
                       const MeshView& mesh,
                       std::span<const Mat3x4> skin,
                       std::span<const Vec3> posedPositions,
                       std::span<const Vec3> posedNormals,
                       std::span<Vec3> deltaPositions,
                       std::span<Vec3> deltaNormals) {
    if (auto st = checkMesh(mesh, skin); !st.ok()) {
        return st;
    }
    const uint32_t v = mesh.vertexCount();
    const uint32_t influences = mesh.influencesPerVertex();
    const bool withNormals = !posedNormals.empty() && !deltaNormals.empty();
    if (posedPositions.size() != v || deltaPositions.size() != v ||
        (withNormals && (posedNormals.size() != v || deltaNormals.size() != v))) {
        return Status::error(StatusCode::InvalidArgument, "restSpaceDeltas: size mismatch");
    }
    std::vector<DualQuat> dqs;
    if (method == SkinningMethod::DualQuaternion) {
        dqs.resize(skin.size());
        computeDualQuats(skin, dqs);
    }
    cynnl::parallelFor(v, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            const Mat3x4 m = vertexTransform(method, &mesh.skinIndices[size_t(i) * influences],
                                             &mesh.skinWeights[size_t(i) * influences], skin, dqs, influences);
            const Mat3x4 inv = inverseAffine(m);
            deltaPositions[i] = transformPoint(inv, posedPositions[i]) - mesh.restPositions[i];
            if (withNormals) {
                const Vec3 nr = normalizeOr(transformVector(inv, posedNormals[i]), mesh.restNormals[i]);
                deltaNormals[i] = nr - mesh.restNormals[i];
            }
        }
    }, 256u);
    return Status::success();
}

} // namespace cynsd
