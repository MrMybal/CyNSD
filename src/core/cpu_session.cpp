// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/cpu_session.hpp"

#include "cynsd/core/math.hpp"
#include "cynsd/core/skeleton.hpp"
#include "cynsd/core/skinning.hpp"

#include "cynnl/core/serializer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <new>

namespace cynsd {

namespace {
constexpr uint32_t kResidualChunk = 4096u;
} // namespace

struct CpuNsdSession::Impl {
    NsdAsset asset;
    CpuSessionOptions options;
    cynnl::CpuNetwork network;
    cynnl::CpuInferWorkspace workspace;
    std::vector<float> basis;          // (K+1) x A x 6, scales applied
    std::vector<uint32_t> slotVertex;  // slot -> vertex
    std::vector<Vec3> dp;
    std::vector<Vec3> dn;
    std::vector<float> outputs;        // scratch (Mode 1: K, Mode 2: chunk x 6)
    std::vector<float> inputs;         // scratch (Mode 2: chunk x inputDim)
};

CpuNsdSession::CpuNsdSession() = default;
CpuNsdSession::~CpuNsdSession() = default;
CpuNsdSession::CpuNsdSession(CpuNsdSession&&) noexcept = default;
CpuNsdSession& CpuNsdSession::operator=(CpuNsdSession&&) noexcept = default;

Result<CpuNsdSession> CpuNsdSession::create(const NsdAsset& asset, const CpuSessionOptions& options) try {
    if (auto st = asset.validate(); !st.ok()) {
        return st;
    }
    auto net = cynnl::deserializeNetwork(asset.networkBytes);
    if (!net.ok()) {
        return net.status();
    }
    if (net.value().inputDim() != asset.inputDim() || net.value().outputDim() != asset.outputDim()) {
        return Status::error(StatusCode::InvalidFormat, "CpuNsdSession: network dimensions disagree with the asset");
    }
    auto impl = std::make_unique<Impl>();
    impl->asset = asset;
    impl->options = options;
    impl->network = std::move(net.value());

    const bool residual = asset.mode == DeformerMode::PerVertexResidual;
    const uint32_t maxBatch = residual ? kResidualChunk : std::max(1u, options.maxCharacters);
    auto ws = cynnl::CpuInferWorkspace::create(impl->network, maxBatch);
    if (!ws.ok()) {
        return ws.status();
    }
    impl->workspace = std::move(ws.value());

    const uint32_t a = asset.activeVertexCount;
    impl->slotVertex.resize(a);
    for (uint32_t v = 0; v < asset.vertexCount; ++v) {
        const uint32_t s = asset.slotOf(v);
        if (s != kInvalidSlot) {
            impl->slotVertex[s] = v;
        }
    }
    impl->dp.resize(asset.vertexCount);
    impl->dn.resize(asset.vertexCount);

    if (!residual) {
        const uint32_t rows = asset.modeCount + 1u;
        impl->basis.resize(size_t(rows) * a * 6u);
        cynnl::parallelFor(rows, [&](uint32_t rb, uint32_t re, uint32_t) {
            for (uint32_t r = rb; r < re; ++r) {
                const float ps = asset.modeScales[size_t(r) * 2u];
                const float ns = asset.modeScales[size_t(r) * 2u + 1u];
                for (uint32_t s = 0; s < a; ++s) {
                    Vec3 p;
                    Vec3 n;
                    unpackBasisEntry(&asset.basisPacked[(size_t(r) * a + s) * 3u], p, n);
                    float* dst = &impl->basis[(size_t(r) * a + s) * 6u];
                    dst[0] = p.x * ps;
                    dst[1] = p.y * ps;
                    dst[2] = p.z * ps;
                    dst[3] = n.x * ns;
                    dst[4] = n.y * ns;
                    dst[5] = n.z * ns;
                }
            }
        }, 1u);
        impl->outputs.resize(size_t(asset.modeCount));
    } else {
        impl->inputs.resize(size_t(kResidualChunk) * asset.inputDim());
        impl->outputs.resize(size_t(kResidualChunk) * 6u);
    }

    CpuNsdSession s;
    s.impl_ = std::move(impl);
    return s;
} catch (const std::bad_alloc&) {
    return Status::error(StatusCode::OutOfRange, "CpuNsdSession: out of memory");
}

const NsdAsset& CpuNsdSession::asset() const noexcept { return impl_->asset; }
const cynnl::CpuNetwork& CpuNsdSession::network() const noexcept { return impl_->network; }
uint32_t CpuNsdSession::vertexCount() const noexcept { return impl_->asset.vertexCount; }
uint32_t CpuNsdSession::featureDim() const noexcept {
    return static_cast<uint32_t>(impl_->asset.activeBones.size()) * kFeaturesPerBone;
}
uint32_t CpuNsdSession::outputDim() const noexcept { return impl_->asset.outputDim(); }
std::span<const float> CpuNsdSession::decodedBasis() const noexcept { return impl_->basis; }

Status CpuNsdSession::poseFeatures(std::span<const Quat> localRotations, std::span<float> features) const {
    return computePoseFeatures(impl_->asset.skeleton, impl_->asset.activeBones, localRotations, features);
}

Status CpuNsdSession::inferNetwork(std::span<const float> features, uint32_t characters, std::span<float> outputs) {
    Impl& m = *impl_;
    if (m.asset.mode != DeformerMode::NeuralPca) {
        return Status::error(StatusCode::InvalidArgument, "inferNetwork: Mode 1 (NeuralPca) only");
    }
    const uint32_t fd = featureDim();
    if (features.size() < size_t(characters) * fd || outputs.size() < size_t(characters) * m.asset.modeCount) {
        return Status::error(StatusCode::InvalidArgument, "inferNetwork: span too small");
    }
    return m.network.infer(features.first(size_t(characters) * fd), outputs.first(size_t(characters) * m.asset.modeCount),
                           characters, m.workspace, m.options.useEmaWeights, 0u, m.options.precision);
}

Status CpuNsdSession::correctiveDeltas(std::span<const float> in, std::span<Vec3> dp, std::span<Vec3> dn) {
    Impl& m = *impl_;
    const NsdAsset& a = m.asset;
    const uint32_t v = a.vertexCount;
    if (dp.size() < v || (!dn.empty() && dn.size() < v)) {
        return Status::error(StatusCode::InvalidArgument, "correctiveDeltas: output too small");
    }
    std::fill(dp.begin(), dp.begin() + v, Vec3{});
    if (!dn.empty()) {
        std::fill(dn.begin(), dn.begin() + v, Vec3{});
    }
    const uint32_t slots = a.activeVertexCount;

    if (a.mode == DeformerMode::NeuralPca) {
        const uint32_t k = a.modeCount;
        if (in.size() < k) {
            return Status::error(StatusCode::InvalidArgument, "correctiveDeltas: expected K network outputs");
        }
        const uint32_t rows = k + 1u;
        cynnl::parallelFor(slots, [&](uint32_t b, uint32_t e, uint32_t) {
            constexpr uint32_t kTile = 256u;
            float acc[kTile * 6u];
            for (uint32_t t0 = b; t0 < e; t0 += kTile) {
                const uint32_t t1 = std::min(e, t0 + kTile);
                std::fill(acc, acc + size_t(t1 - t0) * 6u, 0.0f);
                for (uint32_t r = 0; r < rows; ++r) {
                    const float c = (r == 0u) ? 1.0f : in[r - 1u];
                    const float* row = &m.basis[(size_t(r) * slots + t0) * 6u];
                    const size_t n = size_t(t1 - t0) * 6u;
                    for (size_t q = 0; q < n; ++q) {
                        acc[q] += c * row[q];
                    }
                }
                for (uint32_t s = t0; s < t1; ++s) {
                    const float* x = &acc[size_t(s - t0) * 6u];
                    const uint32_t vert = m.slotVertex[s];
                    dp[vert] = Vec3{x[0], x[1], x[2]};
                    if (!dn.empty()) {
                        dn[vert] = Vec3{x[3], x[4], x[5]};
                    }
                }
            }
        }, 1024u);
        return Status::success();
    }

    return Status::error(StatusCode::InvalidArgument,
                         "correctiveDeltas: Mode 2 needs the rest mesh, use residualDeltas() / deform()");
}

Status CpuNsdSession::residualDeltas(const MeshView& mesh, std::span<const float> features, std::span<Vec3> dp,
                                     std::span<Vec3> dn) {
    Impl& m = *impl_;
    const NsdAsset& a = m.asset;
    if (a.mode != DeformerMode::PerVertexResidual) {
        return Status::error(StatusCode::InvalidArgument, "residualDeltas: Mode 2 (PerVertexResidual) only");
    }
    const uint32_t fd = featureDim();
    if (mesh.vertexCount() != a.vertexCount || features.size() < fd || dp.size() < a.vertexCount ||
        dn.size() < a.vertexCount) {
        return Status::error(StatusCode::InvalidArgument, "residualDeltas: size mismatch");
    }
    std::fill(dp.begin(), dp.begin() + a.vertexCount, Vec3{});
    std::fill(dn.begin(), dn.begin() + a.vertexCount, Vec3{});
    const uint32_t inDim = a.inputDim();
    const uint32_t slots = a.activeVertexCount;
    for (uint32_t s0 = 0; s0 < slots; s0 += kResidualChunk) {
        const uint32_t n = std::min(kResidualChunk, slots - s0);
        for (uint32_t i = 0; i < n; ++i) {
            const Vec3 p = mesh.restPositions[m.slotVertex[s0 + i]];
            float* x = &m.inputs[size_t(i) * inDim];
            x[0] = (p.x - a.residualBoxMin.x) * a.residualBoxInvExtent.x;
            x[1] = (p.y - a.residualBoxMin.y) * a.residualBoxInvExtent.y;
            x[2] = (p.z - a.residualBoxMin.z) * a.residualBoxInvExtent.z;
            std::copy(features.begin(), features.begin() + fd, x + 3);
        }
        if (auto st = m.network.infer(std::span<const float>(m.inputs).first(size_t(n) * inDim),
                                      std::span<float>(m.outputs).first(size_t(n) * 6u), n, m.workspace,
                                      m.options.useEmaWeights, 0u, m.options.precision);
            !st.ok()) {
            return st;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const float* o = &m.outputs[size_t(i) * 6u];
            const uint32_t vert = m.slotVertex[s0 + i];
            dp[vert] = Vec3{o[0], o[1], o[2]} * a.residualPosScale;
            dn[vert] = Vec3{o[3], o[4], o[5]} * a.residualNrmScale;
        }
    }
    return Status::success();
}

Status CpuNsdSession::deform(const MeshView& mesh, std::span<const float> features, std::span<const Mat3x4> skin,
                             const DeformOutput& out) {
    Impl& m = *impl_;
    if (mesh.vertexCount() != m.asset.vertexCount) {
        return Status::error(StatusCode::InvalidArgument, "deform: mesh vertex count differs from the asset");
    }
    const uint32_t fd = featureDim();
    if (features.size() < fd) {
        return Status::error(StatusCode::InvalidArgument, "deform: features too small");
    }
    if (m.asset.mode == DeformerMode::NeuralPca) {
        if (auto st = inferNetwork(features.first(fd), 1u, m.outputs); !st.ok()) {
            return st;
        }
        return deformFromOutputs(mesh, m.outputs, skin, out);
    }
    if (auto st = residualDeltas(mesh, features, m.dp, m.dn); !st.ok()) {
        return st;
    }
    return skinMesh(m.asset.skinning, mesh, m.dp, m.dn, skin, out);
}

Status CpuNsdSession::deformFromOutputs(const MeshView& mesh, std::span<const float> outputs,
                                        std::span<const Mat3x4> skin, const DeformOutput& out) {
    Impl& m = *impl_;
    if (m.asset.mode != DeformerMode::NeuralPca) {
        return Status::error(StatusCode::InvalidArgument, "deformFromOutputs: Mode 1 (NeuralPca) only");
    }
    if (mesh.vertexCount() != m.asset.vertexCount) {
        return Status::error(StatusCode::InvalidArgument, "deformFromOutputs: mesh vertex count differs from the asset");
    }
    if (auto st = correctiveDeltas(outputs, m.dp, m.dn); !st.ok()) {
        return st;
    }
    return skinMesh(m.asset.skinning, mesh, m.dp, m.dn, skin, out);
}

Status CpuNsdSession::evaluate(const MeshView& mesh, std::span<const Quat> localRotations,
                               std::span<const Mat3x4> skin, const DeformOutput& out) {
    float features[kMaxActiveBones * kFeaturesPerBone];
    const uint32_t fd = featureDim();
    if (auto st = poseFeatures(localRotations, std::span<float>(features, fd)); !st.ok()) {
        return st;
    }
    return deform(mesh, std::span<const float>(features, fd), skin, out);
}

} // namespace cynsd
