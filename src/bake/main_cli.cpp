// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// cynsd-bake: bakes a .cynsd deformer for the built-in torso + arm + sleeve character.
//
//   cynsd-bake --out arm.cynsd [--backend auto|gpu|cpu] [--pca-modes 32|64] [--preset tiny|balanced]
//              [--mode pca|residual] [--skinning lbs|dqs] [--vertices N] [--poses N]
//              [--validation-poses N] [--steps N] [--batch N] [--lr F] [--sparse]
//              [--sparse-threshold-mm F] [--no-normals] [--no-sleeve] [--seed N]
//              [--dump-obj DIR] [--quiet]

#include "cynsd/bake/baker.hpp"
#include "cynsd/core/arm_rig.hpp"
#include "cynsd/core/cpu_session.hpp"
#include "cynsd/core/mesh_utils.hpp"
#include "cynsd/core/skinning.hpp"
#include "cynsd/version.hpp"

#include "cynnl/core/executor.hpp"

#if CYNSD_HAS_VK_HEADLESS
#include "cynsd/vk/vk_trainer.hpp"
#include "cynnl/vk/headless_host.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

namespace {

void usage() {
    std::printf(
        "cynsd-bake %s - CyNSD offline baker (built-in torso + arm + sleeve character)\n"
        "  --out FILE               output .cynsd (default arm.cynsd)\n"
        "  --backend auto|gpu|cpu   MLP training backend (default auto)\n"
        "  --pca-modes N            PCA modes K (16, 32, 64, 128; default 32)\n"
        "  --preset tiny|balanced   network size / training length (default tiny)\n"
        "  --mode pca|residual      Mode 1 NeuralPca (default) or Mode 2 PerVertexResidual\n"
        "  --skinning lbs|dqs       skinning the deltas are baked for (default lbs)\n"
        "  --vertices N             character vertex count (default 20000)\n"
        "  --poses N                training poses (default 400)\n"
        "  --validation-poses N     unseen validation poses (default 64)\n"
        "  --steps N --batch N --lr F   training overrides\n"
        "  --sparse                 store deltas only for vertices that move\n"
        "  --sparse-threshold-mm F  sparse threshold (default 0.05)\n"
        "  --no-normals             no normal-delta basis\n"
        "  --no-sleeve              body only\n"
        "  --seed N                 random seed (default 7)\n"
        "  --dump-obj DIR           export rest / gt / skinning / CyNSD meshes of a validation pose\n"
        "  --quiet                  no progress output\n",
        cynsd::kVersionString);
}

bool arg(int argc, char** argv, int& i, const char* name, const char*& value) {
    if (std::strcmp(argv[i], name) != 0) {
        return false;
    }
    if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", name);
        std::exit(2);
    }
    value = argv[++i];
    return true;
}

} // namespace

int main(int argc, char** argv) {
    using namespace cynsd;
    std::string outPath = "arm.cynsd";
    std::string dumpDir;
    bool quiet = false;
    uint32_t vertices = 20000;
    uint32_t trainPoses = 400;
    uint32_t validationPoses = 64;
    bool sleeve = true;
    bake::BakeSettings settings;

    for (int i = 1; i < argc; ++i) {
        const char* v = nullptr;
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            usage();
            return 0;
        } else if (arg(argc, argv, i, "--out", v)) {
            outPath = v;
        } else if (arg(argc, argv, i, "--backend", v)) {
            if (std::strcmp(v, "cpu") == 0) settings.backend = bake::BakeBackend::Cpu;
            else if (std::strcmp(v, "gpu") == 0) settings.backend = bake::BakeBackend::Gpu;
            else if (std::strcmp(v, "auto") == 0) settings.backend = bake::BakeBackend::Auto;
            else { std::fprintf(stderr, "unknown backend %s\n", v); return 2; }
        } else if (arg(argc, argv, i, "--pca-modes", v)) {
            settings.pcaModes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg(argc, argv, i, "--preset", v)) {
            if (std::strcmp(v, "tiny") == 0) settings.preset = bake::BakePreset::Tiny;
            else if (std::strcmp(v, "balanced") == 0) settings.preset = bake::BakePreset::Balanced;
            else { std::fprintf(stderr, "unknown preset %s\n", v); return 2; }
        } else if (arg(argc, argv, i, "--mode", v)) {
            if (std::strcmp(v, "pca") == 0) settings.mode = DeformerMode::NeuralPca;
            else if (std::strcmp(v, "residual") == 0) settings.mode = DeformerMode::PerVertexResidual;
            else { std::fprintf(stderr, "unknown mode %s\n", v); return 2; }
        } else if (arg(argc, argv, i, "--skinning", v)) {
            if (std::strcmp(v, "lbs") == 0) settings.skinning = SkinningMethod::Linear;
            else if (std::strcmp(v, "dqs") == 0) settings.skinning = SkinningMethod::DualQuaternion;
            else { std::fprintf(stderr, "unknown skinning %s\n", v); return 2; }
        } else if (arg(argc, argv, i, "--vertices", v)) {
            vertices = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg(argc, argv, i, "--poses", v)) {
            trainPoses = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg(argc, argv, i, "--validation-poses", v)) {
            validationPoses = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg(argc, argv, i, "--steps", v)) {
            settings.trainSteps = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg(argc, argv, i, "--batch", v)) {
            settings.batchSize = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg(argc, argv, i, "--lr", v)) {
            settings.learningRate = std::strtof(v, nullptr);
        } else if (std::strcmp(argv[i], "--sparse") == 0) {
            settings.sparse = true;
        } else if (arg(argc, argv, i, "--sparse-threshold-mm", v)) {
            settings.sparseThresholdMm = std::strtof(v, nullptr);
        } else if (std::strcmp(argv[i], "--no-normals") == 0) {
            settings.normalBasis = false;
        } else if (std::strcmp(argv[i], "--no-sleeve") == 0) {
            sleeve = false;
        } else if (arg(argc, argv, i, "--seed", v)) {
            settings.seed = std::strtoull(v, nullptr, 10);
        } else if (arg(argc, argv, i, "--dump-obj", v)) {
            dumpDir = v;
        } else if (std::strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        } else {
            std::fprintf(stderr, "unknown argument %s (see --help)\n", argv[i]);
            return 2;
        }
    }
    if (!quiet) {
        settings.log = [](const std::string& s) { std::printf("%s\n", s.c_str()); std::fflush(stdout); };
    }

    ArmRigSettings rs;
    rs.targetVertices = vertices;
    rs.sleeve = sleeve;
    auto rig = buildArmRig(rs);
    if (!rig.ok()) {
        std::fprintf(stderr, "error: %s\n", rig.status().message.c_str());
        return 1;
    }
    if (!quiet) {
        std::printf("[cynsd-bake] character: %u vertices, %zu triangles, mode %s, skinning %s, K = %u\n",
                    rig.value().mesh.vertexCount(), rig.value().mesh.indices.size() / 3u,
                    settings.mode == DeformerMode::NeuralPca ? "pca" : "residual",
                    settings.skinning == SkinningMethod::Linear ? "lbs" : "dqs", settings.pcaModes);
    }

    auto train = bake::makeArmGroundTruth(rig.value(), generateArmPoses(rig.value(), trainPoses, settings.seed, true));
    auto valid = bake::makeArmGroundTruth(rig.value(),
                                          generateArmPoses(rig.value(), validationPoses, settings.seed + 1000003u, false));
    if (!train.ok() || !valid.ok()) {
        std::fprintf(stderr, "error: ground truth generation failed\n");
        return 1;
    }

#if CYNSD_HAS_VK_HEADLESS
    std::unique_ptr<cynnl::vk::HeadlessHost> host;
    cynsd::vk::GpuTrainerContext gctx{};
    if (settings.backend != bake::BakeBackend::Cpu) {
        auto h = cynnl::vk::HeadlessHost::create();
        if (h.ok()) {
            host = std::move(h.value());
            gctx.ctx = host->ctx();
            gctx.queue = host->queue();
            gctx.commandPool = host->commandPool();
            settings.gpu.context = &gctx;
            if (!quiet) {
                std::printf("[cynsd-bake] GPU: %s\n", host->ctx().capabilities().deviceName.c_str());
            }
        } else if (settings.backend == bake::BakeBackend::Gpu) {
            std::fprintf(stderr, "error: no Vulkan device: %s\n", h.status().message.c_str());
            return 1;
        }
    }
#else
    if (settings.backend == bake::BakeBackend::Gpu) {
        std::fprintf(stderr, "error: this cynsd-bake was built without Vulkan (CYNSD_ENABLE_VULKAN=OFF)\n");
        return 1;
    }
#endif

    bake::BakeInput input;
    input.mesh = &rig.value().mesh;
    input.skeleton = &rig.value().skeleton;
    input.activeBones = rig.value().activeBones;
    input.metersPerUnit = rig.value().metersPerUnit;
    input.train = &train.value();
    input.validation = &valid.value();
    auto res = bake::bakeDeformer(input, settings);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status().message.c_str());
        return 1;
    }
    const NsdAsset& asset = res.value().asset;
    if (auto st = saveAsset(asset, outPath); !st.ok()) {
        std::fprintf(stderr, "error: %s\n", st.message.c_str());
        return 1;
    }
    const auto fileBytes = std::filesystem::file_size(outPath);
    std::printf("[cynsd-bake] wrote %s (%.2f MiB, basis %.2f MiB FP16, network %.1f KiB, %s) in %.1f s\n",
                outPath.c_str(), double(fileBytes) / (1024.0 * 1024.0), double(asset.basisBytes()) / (1024.0 * 1024.0),
                double(asset.networkBytes.size()) / 1024.0, res.value().report.networkBackend.c_str(),
                double(asset.metrics.bakeSeconds));
    std::printf("[cynsd-bake] validation: skinning %.3f mm mean (max %.2f) -> CyNSD %.3f mm mean (max %.2f), gain x%.1f\n",
                double(asset.metrics.lbsMeanErrorMm), double(asset.metrics.lbsMaxErrorMm),
                double(asset.metrics.nsdMeanErrorMm), double(asset.metrics.nsdMaxErrorMm),
                double(asset.metrics.lbsMeanErrorMm / std::max(asset.metrics.nsdMeanErrorMm, 1e-6f)));

    if (!dumpDir.empty()) {
        std::filesystem::create_directories(dumpDir);
        const ArmRig& r = rig.value();
        const uint32_t v = r.mesh.vertexCount();
        const auto& gt = valid.value();
        const uint32_t p = 0u;
        std::vector<Mat3x4> skin(r.skeleton.boneCount());
        (void)r.skeleton.computeSkinningMatrices(gt.poses[p], skin);
        std::vector<Vec3> lbsP(v), lbsN(v), nsdP(v), nsdN(v);
        (void)skinMesh(asset.skinning, r.mesh.view(), {}, {}, skin, DeformOutput{lbsP, lbsN, {}});
        auto session = CpuNsdSession::create(asset);
        if (session.ok()) {
            (void)session.value().evaluate(r.mesh.view(), gt.poses[p].localRotations, skin, DeformOutput{nsdP, nsdN, {}});
        }
        const auto gtP = std::span<const Vec3>(gt.positions).subspan(0, v);
        const auto gtN = std::span<const Vec3>(gt.normals).subspan(0, v);
        const std::filesystem::path d(dumpDir);
        (void)writeObj(d / "rest.obj", r.mesh.positions, r.mesh.normals, r.mesh.indices, "rest pose");
        (void)writeObj(d / "gt_pose.obj", gtP, gtN, r.mesh.indices, "reference (non-linear solver)");
        (void)writeObj(d / "lbs_only.obj", lbsP, lbsN, r.mesh.indices, "plain skinning");
        (void)writeObj(d / "cynsd_deformed.obj", nsdP, nsdN, r.mesh.indices, "CyNSD");
        std::printf("[cynsd-bake] meshes written to %s\n", dumpDir.c_str());
    }
    cynnl::shutdownThreadPool();
    return 0;
}
