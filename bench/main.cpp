// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// cynsd-bench: GPU latency (timestamps), VRAM footprint and accuracy of CyNSD on the built-in arm
// character, 10k / 50k / 100k vertices x 32 / 64 PCA modes x 1 / 16 characters, plus Mode 2.
//
//   cynsd-bench [--quick] [--iterations N] [--report FILE.md] [--dump-meshes DIR] [--no-residual]
//               [--previous] [--influences] [--vertices N]
//
// Every configuration is baked on the GPU first (real assets, real accuracy). Latencies are GPU
// timestamps of the recorded passes (median over the iterations), outputs go to a device-local
// interleaved vertex buffer (position + normal + tangent, 40 bytes / vertex) as an engine would bind.
// --previous: also measures the passes that write the positions of the previous pose (motion vectors, 12 bytes /
// vertex more). --influences: also measures 8 skin influences per vertex against 4, all with a weight.
// --vertices: one character size instead of the list.

#include "cynsd/bake/baker.hpp"
#include "cynsd/core/arm_rig.hpp"
#include "cynsd/core/cpu_session.hpp"
#include "cynsd/core/mesh_utils.hpp"
#include "cynsd/core/skinning.hpp"
#include "cynsd/version.hpp"
#include "cynsd/vk/vk_session.hpp"
#include "cynsd/vk/vk_trainer.hpp"

#include "cynnl/core/executor.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace cynsd;

namespace {

constexpr uint32_t kStride = 40u;

struct Options {
    bool quick = false;
    bool residual = true;
    bool previous = false;
    bool influences = false;
    uint32_t vertices = 0; ///< 0 = the list of sizes
    uint32_t iterations = 200u;
    std::string report;
    std::string dumpDir;
};

double nowSeconds() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

std::string mib(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.2f MiB", double(bytes) / (1024.0 * 1024.0));
    return b;
}

[[noreturn]] void die(const std::string& what) {
    std::fprintf(stderr, "cynsd-bench: %s\n", what.c_str());
    std::exit(1);
}

void run(cynnl::vk::HeadlessHost& h, const Options& opt);

#define CHECK_OK(expr)                                                                                          \
    do {                                                                                                        \
        auto _st = (expr);                                                                                      \
        if (!_st.ok()) die(std::string(#expr) + ": " + _st.message);                                           \
    } while (0)

// GPU timestamps around the passes of `iterations` deformations recorded in one command buffer.
struct Timing {
    double mlpMs = 0.0;
    double deformMs = 0.0;
    double totalMs = 0.0;
    double fastestMs = 0.0; ///< fastest iteration, MLP + deform
};

class Bench {
public:
    explicit Bench(cynnl::vk::HeadlessHost& h) : h_(h) {
        VkQueryPoolCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kMaxQueries;
        if (h_.ctx().table().vkCreateQueryPool(h_.device(), &qi, nullptr, &pool_) != VK_SUCCESS) {
            die("vkCreateQueryPool failed");
        }
        period_ = double(h_.ctx().capabilities().timestampPeriodNs) * 1e-6; // ms per tick
    }
    ~Bench() { h_.ctx().table().vkDestroyQueryPool(h_.device(), pool_, nullptr); }
    Bench(const Bench&) = delete;
    Bench& operator=(const Bench&) = delete;

    Timing measure(vk::VkNsdSession& s, uint32_t instances, std::span<const vk::InstanceOutput> outs,
                   const vk::VertexLayout& layout, uint32_t iterations) {
        const auto& t = h_.ctx().table();
        iterations = std::min(iterations, kMaxQueries / 3u);
        // One submission records iterations [first, first + iters); queries are reset per submission.
        const auto recordChunk = [&](uint32_t first, uint32_t iters, bool stamp) {
            Status rec = Status::success();
            CHECK_OK(h_.submitAndWait([&](VkCommandBuffer cmd) {
                if (stamp) {
                    t.vkCmdResetQueryPool(cmd, pool_, first * 3u, iters * 3u);
                }
                for (uint32_t j = 0; j < iters && rec.ok(); ++j) {
                    const uint32_t q = (first + j) * 3u;
                    if (stamp) t.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, q);
                    rec = s.recordInfer(cmd, instances);
                    if (stamp) t.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, q + 1u);
                    if (rec.ok()) rec = s.recordDeformPass(cmd, instances, outs, layout);
                    if (stamp) t.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, q + 2u);
                }
            }));
            CHECK_OK(rec);
        };
        // Submissions are kept short (~0.1 s of GPU work) so that slow configurations (Mode 2,
        // many characters) never hit the OS GPU watchdog (TDR, 2 s on Windows).
        const double e0 = nowSeconds();
        recordChunk(0u, 2u, false);
        const double perIter = std::max(1e-6, (nowSeconds() - e0) * 0.5);
        const uint32_t chunk = std::clamp(static_cast<uint32_t>(0.1 / perIter), 1u, 64u);
        const auto record = [&](uint32_t iters, bool stamp) {
            for (uint32_t first = 0; first < iters; first += chunk) {
                recordChunk(first, std::min(chunk, iters - first), stamp);
            }
        };
        // Warm-up: pipelines, caches and GPU clocks (at least 0.3 s of back-to-back work).
        const double w0 = nowSeconds();
        while (nowSeconds() - w0 < 0.3) {
            record(chunk, false);
        }
        // Several rounds; the minimum of the per-round medians filters other GPU clients.
        Timing best{1e30, 1e30, 1e30, 1e30};
        for (uint32_t round = 0; round < kRounds; ++round) {
            record(iterations, true);
            std::vector<uint64_t> ts(size_t(iterations) * 3u);
            if (t.vkGetQueryPoolResults(h_.device(), pool_, 0u, iterations * 3u, ts.size() * 8u, ts.data(), 8u,
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
                die("vkGetQueryPoolResults failed");
            }
            std::vector<double> mlp, def, tot;
            for (uint32_t i = 0; i < iterations; ++i) {
                const uint64_t a = ts[i * 3u], b = ts[i * 3u + 1u], c = ts[i * 3u + 2u];
                mlp.push_back(double(b - a) * period_);
                def.push_back(double(c - b) * period_);
                tot.push_back(double(c - a) * period_);
            }
            best.mlpMs = std::min(best.mlpMs, median(mlp));
            best.deformMs = std::min(best.deformMs, median(def));
            best.totalMs = std::min(best.totalMs, median(tot));
            best.fastestMs = std::min(best.fastestMs, *std::min_element(tot.begin(), tot.end()));
        }
        return best;
    }

private:
    static constexpr uint32_t kMaxQueries = 3u * 512u;
    static constexpr uint32_t kRounds = 5u;
    cynnl::vk::HeadlessHost& h_;
    VkQueryPool pool_ = VK_NULL_HANDLE;
    double period_ = 1e-6;
};

struct Character {
    ArmRig rig;
    bake::GroundTruthSet validation;
    uint32_t trainPoses = 0;
};

Character makeCharacter(uint32_t vertices, uint32_t trainPoses) {
    Character c;
    ArmRigSettings rs;
    rs.targetVertices = vertices;
    auto rig = buildArmRig(rs);
    if (!rig.ok()) die(rig.status().message);
    c.rig = std::move(rig.value());
    auto valid = bake::makeArmGroundTruth(c.rig, generateArmPoses(c.rig, 32u, 777001u, false));
    if (!valid.ok()) die(valid.status().message);
    c.validation = std::move(valid.value());
    c.trainPoses = trainPoses;
    return c;
}

bake::BakeResult bakeOn(const vk::GpuTrainerContext& gctx, const Character& c, const bake::GroundTruthSet& train,
                        DeformerMode mode, uint32_t modes, uint32_t steps) {
    bake::BakeInput in;
    in.mesh = &c.rig.mesh;
    in.skeleton = &c.rig.skeleton;
    in.activeBones = c.rig.activeBones;
    in.metersPerUnit = c.rig.metersPerUnit;
    in.train = &train;
    in.validation = &c.validation;
    bake::BakeSettings s;
    s.backend = bake::BakeBackend::Gpu;
    s.gpu.context = &gctx;
    s.mode = mode;
    s.pcaModes = modes;
    s.trainSteps = steps;
    auto r = bake::bakeDeformer(in, s);
    if (!r.ok()) die("bake: " + r.status().message);
    return std::move(r.value());
}

struct Outputs {
    cynnl::vk::GpuBuffer buffer;
    cynnl::vk::GpuBuffer previous;
    std::vector<vk::InstanceOutput> outs;
    uint64_t perInstance = 0;
};

Outputs makeOutputs(const cynnl::vk::HeadlessHost& h, uint32_t vertices, uint32_t instances, bool previous = false) {
    Outputs o;
    const uint64_t align = std::max<uint64_t>(h.ctx().limits().minStorageBufferOffsetAlignment, 256u);
    const auto make = [&](uint64_t bytes) {
        auto b = cynnl::vk::GpuBuffer::create(h.ctx(), bytes,
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!b.ok()) die(b.status().message);
        return std::move(b.value());
    };
    o.perInstance = ((uint64_t(vertices) * kStride + align - 1u) / align) * align;
    o.buffer = make(o.perInstance * instances);
    const uint64_t previousBytes = uint64_t(vertices) * 12u;
    if (previous) {
        o.previous = make(previousBytes * instances);
    }
    for (uint32_t i = 0; i < instances; ++i) {
        o.outs.push_back(vk::InstanceOutput{o.buffer.slice(o.perInstance * i, uint64_t(vertices) * kStride)});
        if (previous) {
            o.outs.back().previousPositions = o.previous.slice(previousBytes * i, previousBytes);
        }
    }
    return o;
}

vk::VertexLayout engineLayout(bool previous = false) {
    vk::VertexLayout l;
    l.stride = kStride;
    l.positionOffset = 0u;
    l.normalOffset = 12u;
    l.tangentOffset = 24u;
    l.previousStride = previous ? 12u : 0u;
    return l;
}

void setPoses(vk::VkNsdSession& s, const Character& c, uint32_t instances) {
    std::vector<Mat3x4> skin(c.rig.skeleton.boneCount());
    s.beginFrame(0u);
    for (uint32_t i = 0; i < instances; ++i) {
        const Pose& p = c.validation.poses[i % c.validation.poseCount()];
        CHECK_OK(c.rig.skeleton.computeSkinningMatrices(p, skin));
        CHECK_OK(s.setInstancePose(i, p.localRotations, skin));
    }
}

Timing measureSession(const cynnl::vk::HeadlessHost& h, Bench& bench, const NsdAsset& asset, const Character& c,
                      const RestMesh& mesh, uint32_t instances, bool previous, uint32_t iterations, vk::VkNsdMemoryStats* stats = nullptr) {
    vk::VkNsdSessionCreateInfo ci;
    ci.maxInstances = instances;
    ci.previousPositions = previous;
    auto s = vk::VkNsdSession::create(h.ctx(), h.queue(), h.commandPool(), asset, mesh.view(), ci);
    if (!s.ok()) die(s.status().message);
    Outputs o = makeOutputs(h, mesh.vertexCount(), instances, previous);
    setPoses(s.value(), c, instances);
    if (stats != nullptr) {
        *stats = s.value().memoryStats();
    }
    return bench.measure(s.value(), instances, o.outs, engineLayout(previous), iterations);
}

// The rest mesh with `influences` (4 or 8) bones per vertex that all have the same weight: the cost of the
// skinning, whatever the character. (Its shape is not the one the asset was baked for.)
RestMesh evenInfluences(const ArmRig& rig, uint32_t influences) {
    RestMesh m = rig.mesh;
    m.skinIndices.resize(m.positions.size() * influences);
    m.skinWeights.assign(m.positions.size() * influences, 1.0f / float(influences));
    for (size_t i = 0; i < m.skinIndices.size(); ++i) {
        m.skinIndices[i] = static_cast<uint32_t>(i % rig.skeleton.boneCount());
    }
    return m;
}

struct Variant {
    const RestMesh& mesh;
    bool previous;
};

// The difference is small next to the noise of a shared GPU: both variants are measured in turn and
// their fastest iterations are compared.
void addComparisonRow(std::ostringstream& out, const char* what, const cynnl::vk::HeadlessHost& h, Bench& bench,
                      const NsdAsset& asset, const Character& c, uint32_t instances, const Variant& a, const Variant& b,
                      uint32_t iterations) {
    double msA = 1e30, msB = 1e30;
    for (uint32_t turn = 0; turn < 3u; ++turn) {
        msA = std::min(msA, measureSession(h, bench, asset, c, a.mesh, instances, a.previous, iterations).fastestMs);
        msB = std::min(msB, measureSession(h, bench, asset, c, b.mesh, instances, b.previous, iterations).fastestMs);
    }
    const std::string mode = asset.mode == DeformerMode::NeuralPca ? "PCA, K = " + std::to_string(asset.modeCount)
                                                                   : std::string("per-vertex residual");
    char line[256];
    std::snprintf(line, sizeof(line), "| %u | %s | %u | %.4f | %.4f | %+.4f |\n", c.rig.mesh.vertexCount(),
                  mode.c_str(), instances, msA, msB, msB - msA);
    out << line;
    std::printf("[%s] %s", what, line);
}

struct Comparisons {
    std::ostringstream previous;
    std::ostringstream influences;
};

void addComparisons(Comparisons& out, const cynnl::vk::HeadlessHost& h, Bench& bench, const NsdAsset& asset,
                    const Character& c, uint32_t instances, const Options& opt) {
    if (opt.previous) {
        addComparisonRow(out.previous, "previous", h, bench, asset, c, instances, {c.rig.mesh, false},
                         {c.rig.mesh, true}, opt.iterations);
    }
    if (opt.influences) {
        const RestMesh four = evenInfluences(c.rig, 4u);
        const RestMesh eight = evenInfluences(c.rig, 8u);
        addComparisonRow(out.influences, "influences", h, bench, asset, c, instances, {four, false}, {eight, false},
                         opt.iterations);
    }
}

double cpuDeformMs(const NsdAsset& asset, const Character& c) {
    auto s = CpuNsdSession::create(asset);
    if (!s.ok()) die(s.status().message);
    const uint32_t v = c.rig.mesh.vertexCount();
    std::vector<Vec3> p(v), n(v);
    std::vector<Vec4> t(v);
    std::vector<Mat3x4> skin(c.rig.skeleton.boneCount());
    std::vector<double> ms;
    for (uint32_t i = 0; i < 12u; ++i) {
        const Pose& pose = c.validation.poses[i];
        CHECK_OK(c.rig.skeleton.computeSkinningMatrices(pose, skin));
        const double t0 = nowSeconds();
        CHECK_OK(s.value().evaluate(c.rig.mesh.view(), pose.localRotations, skin, DeformOutput{p, n, t}));
        if (i >= 2u) ms.push_back((nowSeconds() - t0) * 1000.0);
    }
    return median(ms);
}

// GPU deformation of one pose read back to the host (for the OBJ export).
void gpuDeformToHost(cynnl::vk::HeadlessHost& h, vk::VkNsdSession& s, const Character& c, const Pose& pose,
                     std::vector<Vec3>& p, std::vector<Vec3>& n) {
    const uint32_t v = c.rig.mesh.vertexCount();
    Outputs o = makeOutputs(h, v, 1u);
    auto rb = cynnl::vk::GpuBuffer::create(h.ctx(), uint64_t(v) * kStride, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rb.ok()) die(rb.status().message);
    std::vector<Mat3x4> skin(c.rig.skeleton.boneCount());
    CHECK_OK(c.rig.skeleton.computeSkinningMatrices(pose, skin));
    s.beginFrame(0u);
    CHECK_OK(s.setInstancePose(0u, pose.localRotations, skin));
    Status rec = Status::success();
    CHECK_OK(h.submitAndWait([&](VkCommandBuffer cmd) {
        rec = s.recordDeform(cmd, 1u, o.outs, engineLayout());
        s.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        const VkBufferCopy cp{0u, 0u, uint64_t(v) * kStride};
        h.ctx().table().vkCmdCopyBuffer(cmd, o.buffer.handle(), rb.value().handle(), 1u, &cp);
        h.ctx().barrierToHost(cmd);
    }));
    CHECK_OK(rec);
    std::vector<float> raw(size_t(v) * 10u);
    CHECK_OK(rb.value().downloadHost(raw.data(), raw.size() * sizeof(float)));
    p.resize(v);
    n.resize(v);
    for (uint32_t i = 0; i < v; ++i) {
        p[i] = Vec3{raw[i * 10u], raw[i * 10u + 1u], raw[i * 10u + 2u]};
        n[i] = Vec3{raw[i * 10u + 3u], raw[i * 10u + 4u], raw[i * 10u + 5u]};
    }
}

void dumpMeshes(cynnl::vk::HeadlessHost& h, const Options& opt, const Character& c, const NsdAsset& asset,
                std::ostringstream& md) {
    namespace fs = std::filesystem;
    const fs::path dir(opt.dumpDir);
    fs::create_directories(dir);
    const ArmRig& r = c.rig;
    const uint32_t v = r.mesh.vertexCount();
    ArmPoseParams pp;
    pp.shoulderSwingZ = 0.6f;
    pp.shoulderSwingY = 0.35f;
    pp.shoulderTwist = 0.5f;
    pp.elbowFlex = 2.2f;
    pp.wristFlex = 0.4f;
    pp.wristTwist = 1.3f;
    const Pose pose = armPose(r, pp);
    std::vector<Vec3> gtP(v), gtN(v), lbsP(v), lbsN(v), nsdP, nsdN;
    CHECK_OK(referenceDeform(r, pose, gtP, gtN));
    std::vector<Mat3x4> skin(r.skeleton.boneCount());
    CHECK_OK(r.skeleton.computeSkinningMatrices(pose, skin));
    CHECK_OK(skinMesh(asset.skinning, r.mesh.view(), {}, {}, skin, DeformOutput{lbsP, lbsN, {}}));
    vk::VkNsdSessionCreateInfo ci;
    ci.maxInstances = 1u;
    auto s = vk::VkNsdSession::create(h.ctx(), h.queue(), h.commandPool(), asset, r.mesh.view(), ci);
    if (!s.ok()) die(s.status().message);
    gpuDeformToHost(h, s.value(), c, pose, nsdP, nsdN);
    CHECK_OK(writeObj(dir / "rest.obj", r.mesh.positions, r.mesh.normals, r.mesh.indices, "CyNSD rest pose"));
    CHECK_OK(writeObj(dir / "gt_pose.obj", gtP, gtN, r.mesh.indices, "reference (non-linear solver)"));
    CHECK_OK(writeObj(dir / "lbs_only.obj", lbsP, lbsN, r.mesh.indices, "plain linear blend skinning"));
    CHECK_OK(writeObj(dir / "cynsd_deformed.obj", nsdP, nsdN, r.mesh.indices, "CyNSD (GPU, read back)"));
    const double mm = double(r.metersPerUnit) * 1000.0;
    const ErrorStats el = positionError(lbsP, gtP);
    const ErrorStats en = positionError(nsdP, gtP);
    std::ostringstream readme;
    readme << "# CyNSD mesh dump\n\n"
           << "Built-in torso + arm + sleeve character, " << v << " vertices, centimetres, arm along +X.\n"
           << "Pose: shoulder swing (0.60, 0.35) rad, shoulder twist 0.50 rad, elbow flexion 2.20 rad (126 deg),\n"
           << "wrist flexion 0.40 rad, wrist twist 1.30 rad (74 deg). Asset: K = " << asset.modeCount
           << " PCA modes, " << (asset.skinning == SkinningMethod::Linear ? "LBS" : "DQS") << ".\n\n"
           << "| File | Content | Error vs gt_pose.obj (mean / max) |\n|---|---|---|\n"
           << "| `rest.obj` | rest pose | - |\n"
           << "| `gt_pose.obj` | reference deformer (biceps bulge, volume-preserving joints, sleeve folds) | 0 |\n";
    char line[256];
    std::snprintf(line, sizeof(line), "| `lbs_only.obj` | plain linear blend skinning | %.3f mm / %.2f mm |\n",
                  el.mean() * mm, el.max * mm);
    readme << line;
    std::snprintf(line, sizeof(line),
                  "| `cynsd_deformed.obj` | CyNSD on the GPU (MLP batch + cynsd_deform.slang), read back | "
                  "%.3f mm / %.2f mm |\n",
                  en.mean() * mm, en.max * mm);
    readme << line
           << "\nOpen the three posed meshes together (e.g. in Blender) to compare the elbow crease, the biceps\n"
              "and the sleeve folds; LBS collapses the elbow and twisted wrist, CyNSD follows the reference.\n";
    std::ofstream(dir / "README.md") << readme.str();
    std::printf("[cynsd-bench] meshes written to %s (LBS %.3f mm, CyNSD %.3f mm mean error)\n", opt.dumpDir.c_str(),
                el.mean() * mm, en.mean() * mm);
    md << "\nMeshes of one strong pose exported to `" << opt.dumpDir << "` (" << v << " vertices): LBS "
       << el.mean() * mm << " mm mean error, CyNSD " << en.mean() * mm << " mm.\n";
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--quick") opt.quick = true;
        else if (a == "--no-residual") opt.residual = false;
        else if (a == "--previous") opt.previous = true;
        else if (a == "--influences") opt.influences = true;
        else if (a == "--vertices") opt.vertices = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--iterations") opt.iterations = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--report") opt.report = next();
        else if (a == "--dump-meshes") opt.dumpDir = next();
        else if (a == "--help" || a == "-h") {
            std::printf("cynsd-bench [--quick] [--iterations N] [--report FILE.md] [--dump-meshes DIR] [--no-residual] "
                        "[--previous] [--influences] [--vertices N]\n");
            return 0;
        } else die("unknown argument " + a);
    }
    if (opt.quick) {
        opt.iterations = std::min(opt.iterations, 50u);
    }

    auto hostRes = cynnl::vk::HeadlessHost::create();
    if (!hostRes.ok()) die("no Vulkan device: " + hostRes.status().message);
    run(*hostRes.value(), opt);
    hostRes.value().reset();
    cynnl::shutdownThreadPool();
    return 0;
}

namespace {

void run(cynnl::vk::HeadlessHost& h, const Options& opt) {
    const std::string device = h.ctx().capabilities().deviceName;
    std::printf("cynsd-bench %s on %s\n", kVersionString, device.c_str());
    const vk::GpuTrainerContext gctx{h.ctx(), h.queue(), h.commandPool()};
    Bench bench(h);

    std::ostringstream md;
    md << "## CyNSD benchmark - " << device << "\n\n"
       << "GPU timestamps, median of " << opt.iterations << " iterations; output = device-local interleaved vertex "
       << "buffer (position + normal + tangent, 40 B / vertex). `MLP` = one CyNNL batch for all characters, "
       << "`deform` = `cynsd_deform.slang` (FP16 PCA reconstruction + LBS + normal / tangent). Accuracy = mean / max "
       << "error on 32 unseen poses vs the reference deformer (plain LBS in brackets).\n\n"
       << "| vertices | K | chars | MLP (ms) | deform (ms) | total (ms) | per char (ms) | CPU 1 char (ms) | "
          "accuracy mm (LBS) |\n|---:|---:|---:|---:|---:|---:|---:|---:|---|\n";
    std::ostringstream mem;
    mem << "\n### VRAM footprint (per character type)\n\n"
        << "| vertices | K | FP16 basis | network (.cynnl / VRAM) | rest mesh | raw training poses (FP32) | "
           "basis + net vs raw |\n|---:|---:|---:|---:|---:|---:|---:|\n";
    std::ostringstream res;
    res << "\n### Mode 2 (per-vertex residual, cynnlEvalInline)\n\n"
        << "| vertices | chars | deform (ms) | accuracy mm (LBS) |\n|---:|---:|---:|---|\n";

    Comparisons cmp;
    cmp.previous << "\n### Positions of the previous frame (motion vectors)\n\n"
                 << "| vertices | mode | chars | plain total (ms) | with previous (ms) | difference (ms) |\n"
                    "|---:|---|---:|---:|---:|---:|\n";
    cmp.influences << "\n### Skin influences per vertex (all with a weight)\n\n"
                   << "| vertices | mode | chars | 4 influences (ms) | 8 influences (ms) | difference (ms) |\n"
                      "|---:|---|---:|---:|---:|---:|\n";

    const std::vector<uint32_t> sizes = opt.vertices != 0u ? std::vector<uint32_t>{opt.vertices}
                                        : opt.quick        ? std::vector<uint32_t>{10000u, 50000u}
                                                           : std::vector<uint32_t>{10000u, 50000u, 100000u};
    const NsdAsset* dumpAsset = nullptr;
    std::unique_ptr<Character> dumpChar;
    NsdAsset dumpAssetCopy;
    for (uint32_t target : sizes) {
        const uint32_t trainPoses = target > 60000u ? 200u : 400u;
        auto ch = std::make_unique<Character>(makeCharacter(target, trainPoses));
        const Character& c = *ch;
        const uint32_t v = c.rig.mesh.vertexCount();
        auto train = bake::makeArmGroundTruth(c.rig, generateArmPoses(c.rig, trainPoses, 4242u, true));
        if (!train.ok()) die(train.status().message);
        for (uint32_t k : {32u, 64u}) {
            const double t0 = nowSeconds();
            bake::BakeResult b = bakeOn(gctx, c, train.value(), DeformerMode::NeuralPca, k, 0u);
            const NsdAsset& asset = b.asset;
            std::printf("[cynsd-bench] baked %u vertices, K = %u in %.1f s: LBS %.3f mm -> CyNSD %.3f mm\n", v, k,
                        nowSeconds() - t0, double(asset.metrics.lbsMeanErrorMm), double(asset.metrics.nsdMeanErrorMm));
            const double cpuMs = cpuDeformMs(asset, c);
            for (uint32_t n : {1u, 16u}) {
                vk::VkNsdMemoryStats ms;
                const Timing t = measureSession(h, bench, asset, c, c.rig.mesh, n, false, opt.iterations, &ms);
                addComparisons(cmp, h, bench, asset, c, n, opt);
                char cpuCol[32] = "-";
                if (n == 1u) {
                    std::snprintf(cpuCol, sizeof(cpuCol), "%.3f", cpuMs);
                }
                char line[512];
                std::snprintf(line, sizeof(line),
                              "| %u | %u | %u | %.4f | %.4f | %.4f | %.4f | %s | %.3f / %.2f (%.2f / %.1f) |\n", v, k,
                              n, t.mlpMs, t.deformMs, t.totalMs, t.totalMs / n, cpuCol,
                              double(asset.metrics.nsdMeanErrorMm), double(asset.metrics.nsdMaxErrorMm),
                              double(asset.metrics.lbsMeanErrorMm), double(asset.metrics.lbsMaxErrorMm));
                md << line;
                std::printf("%s", line);
                if (n == 1u) {
                    const uint64_t raw = uint64_t(c.trainPoses) * v * 12u;
                    std::snprintf(line, sizeof(line), "| %u | %u | %s | %.1f KiB / %s | %s | %s (%u poses) | %.1f%% |\n",
                                  v, k, mib(asset.basisBytes()).c_str(), double(asset.networkBytes.size()) / 1024.0,
                                  mib(ms.network).c_str(), mib(ms.restMesh).c_str(), mib(raw).c_str(), c.trainPoses,
                                  100.0 * double(asset.basisBytes() + asset.networkBytes.size()) / double(raw));
                    mem << line;
                }
            }
            if (!opt.dumpDir.empty() && k == 64u && (target == 50000u || (!dumpAsset && target == sizes.back()))) {
                dumpAssetCopy = asset;
                dumpAsset = &dumpAssetCopy;
            }
        }
        if (opt.residual && target <= 50000u) {
            const double t0 = nowSeconds();
            bake::BakeResult b = bakeOn(gctx, c, train.value(), DeformerMode::PerVertexResidual, 0u, 3000u);
            std::printf("[cynsd-bench] baked Mode 2, %u vertices in %.1f s\n", v, nowSeconds() - t0);
            for (uint32_t n : {1u, 16u}) {
                const Timing t = measureSession(h, bench, b.asset, c, c.rig.mesh, n, false, opt.iterations);
                addComparisons(cmp, h, bench, b.asset, c, n, opt);
                char line[256];
                std::snprintf(line, sizeof(line), "| %u | %u | %.4f | %.3f / %.2f (%.2f / %.1f) |\n", v, n, t.totalMs,
                              double(b.asset.metrics.nsdMeanErrorMm), double(b.asset.metrics.nsdMaxErrorMm),
                              double(b.asset.metrics.lbsMeanErrorMm), double(b.asset.metrics.lbsMaxErrorMm));
                res << line;
                std::printf("[mode 2] %s", line);
            }
        }
        if (dumpAsset == &dumpAssetCopy && !dumpChar) {
            dumpChar = std::move(ch);
        }
    }
    md << mem.str();
    if (opt.residual) {
        md << res.str();
    }
    if (opt.previous) {
        md << cmp.previous.str();
    }
    if (opt.influences) {
        md << cmp.influences.str();
    }
    if (dumpAsset != nullptr && dumpChar) {
        dumpMeshes(h, opt, *dumpChar, *dumpAsset, md);
    }
    std::printf("\n%s\n", md.str().c_str());
    if (!opt.report.empty()) {
        std::ofstream(opt.report) << md.str();
        std::printf("[cynsd-bench] report written to %s\n", opt.report.c_str());
    }
}

} // namespace
