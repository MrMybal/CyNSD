// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// GPU bake (CyNNL GatherKernel + recordTrainStepIndirect) of a 20k-50k vertex character.

#include "vk_test_helpers.hpp"

#include "cynsd/vk/vk_trainer.hpp"

#include <string>

using namespace cynsd_vk_test;

TEST_CASE("vk bake: GPU-trained deformer, mean validation error < 1 mm on unseen poses") {
    CYNSD_REQUIRE_HOST();
    const bool small = smallTests() || !kFastBuild;
    for (uint32_t target : small ? std::vector<uint32_t>{6000u} : std::vector<uint32_t>{20000u, 50000u}) {
        CAPTURE(target);
        ArmRigSettings rs;
        rs.targetVertices = target;
        auto rig = buildArmRig(rs);
        REQUIRE(rig.ok());
        const ArmRig& r = rig.value();
        auto train = bake::makeArmGroundTruth(r, generateArmPoses(r, small ? 250u : 400u, 7u, true));
        auto valid = bake::makeArmGroundTruth(r, generateArmPoses(r, 48u, 1000010u, false));
        REQUIRE(train.ok());
        REQUIRE(valid.ok());

        vk::GpuTrainerContext gctx{h->ctx(), h->queue(), h->commandPool()};
        bake::BakeInput in;
        in.mesh = &r.mesh;
        in.skeleton = &r.skeleton;
        in.activeBones = r.activeBones;
        in.metersPerUnit = r.metersPerUnit;
        in.train = &train.value();
        in.validation = &valid.value();
        bake::BakeSettings s;
        s.backend = bake::BakeBackend::Gpu;
        s.gpu.context = &gctx;
        s.pcaModes = 32u;
        s.preset = bake::BakePreset::Tiny;
        s.log = [](const std::string& m) { std::printf("%s\n", m.c_str()); };
        auto res = bake::bakeDeformer(in, s);
        REQUIRE_MESSAGE(res.ok(), res.status().message);
        const NsdAsset& a = res.value().asset;
        const bake::BakeReport& rep = res.value().report;
        std::printf("[vk bake] %u vertices: %s, train %.2f s, total %.2f s, LBS %.3f mm -> CyNSD %.3f mm (max %.2f)\n",
                    r.mesh.vertexCount(), rep.networkBackend.c_str(), rep.trainSeconds, double(a.metrics.bakeSeconds),
                    double(a.metrics.lbsMeanErrorMm), double(a.metrics.nsdMeanErrorMm), double(a.metrics.nsdMaxErrorMm));
        CHECK(rep.backendUsed == bake::BakeBackend::Gpu);
        CHECK(a.metrics.nsdMeanErrorMm < 1.0f);
        CHECK(a.metrics.nsdMeanErrorMm * 5.0f < a.metrics.lbsMeanErrorMm);
    }
}
