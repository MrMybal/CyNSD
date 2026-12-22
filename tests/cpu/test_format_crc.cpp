// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynsd/core/asset.hpp"
#include "cynsd/core/mesh_utils.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

using namespace cynsd;
using namespace cynsd_test;

namespace {

NsdAsset makeSmallAsset(DeformerMode mode, bool sparse) {
    std::vector<Bone> bones = {{"root", -1, Vec3{}, Quat{}}, {"child", 0, Vec3{10.0f, 0.0f, 0.0f}, Quat{}}};
    auto sk = Skeleton::create(bones);
    REQUIRE(sk.ok());
    NsdAsset a;
    a.mode = mode;
    a.skinning = SkinningMethod::DualQuaternion;
    a.vertexCount = 40u;
    a.skeleton = sk.value();
    a.activeBones = {1u};
    a.restMeshCrc = 0x12345678u;
    a.metrics.lbsMeanErrorMm = 4.5f;
    a.metrics.nsdMeanErrorMm = 0.25f;
    a.metrics.trainPoses = 300u;
    if (sparse) {
        a.vertexSlots.assign(a.vertexCount, kInvalidSlot);
        uint32_t next = 0;
        for (uint32_t v = 0; v < a.vertexCount; v += 3u) {
            a.vertexSlots[v] = next++;
        }
        a.activeVertexCount = next;
    } else {
        a.activeVertexCount = a.vertexCount;
    }
    cynnl::Rng rng(5u);
    if (mode == DeformerMode::NeuralPca) {
        a.modeCount = 4u;
        a.basisPacked.resize(size_t(a.modeCount + 1u) * a.activeVertexCount * 3u);
        for (size_t i = 0; i < a.basisPacked.size() / 3u; ++i) {
            packBasisEntry(Vec3{rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)},
                           Vec3{rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)},
                           &a.basisPacked[i * 3u]);
        }
        a.modeScales.resize(size_t(a.modeCount + 1u) * 2u, 0.5f);
    } else {
        a.residualBoxMin = Vec3{-1.0f, -2.0f, -3.0f};
        a.residualBoxInvExtent = Vec3{0.1f, 0.2f, 0.3f};
        a.residualPosScale = 2.5f;
        a.residualNrmScale = 0.75f;
    }
    auto cfg = bake::networkConfigFor(mode, bake::BakePreset::Tiny, a.inputDim(), a.outputDim(), 1e-3f, 3u);
    auto net = cynnl::CpuNetwork::create(cfg);
    REQUIRE(net.ok());
    auto bytes = cynnl::serializeNetwork(net.value());
    REQUIRE(bytes.ok());
    a.networkBytes = bytes.value();
    REQUIRE(a.validate().ok());
    return a;
}

void checkSame(const NsdAsset& a, const NsdAsset& b) {
    CHECK(a.mode == b.mode);
    CHECK(a.skinning == b.skinning);
    CHECK(a.vertexCount == b.vertexCount);
    CHECK(a.activeVertexCount == b.activeVertexCount);
    CHECK(a.modeCount == b.modeCount);
    CHECK(a.restMeshCrc == b.restMeshCrc);
    CHECK(a.activeBones == b.activeBones);
    CHECK(a.vertexSlots == b.vertexSlots);
    CHECK(a.basisPacked == b.basisPacked);
    CHECK(a.modeScales == b.modeScales);
    CHECK(a.networkBytes == b.networkBytes);
    CHECK(a.skeleton.boneCount() == b.skeleton.boneCount());
    CHECK(a.skeleton.bones()[1].name == b.skeleton.bones()[1].name);
    CHECK(a.metrics.nsdMeanErrorMm == b.metrics.nsdMeanErrorMm);
    CHECK(a.residualPosScale == b.residualPosScale);
}

} // namespace

TEST_CASE("format: FP16 basis packing round trip") {
    cynnl::Rng rng(1u);
    for (int i = 0; i < 1000; ++i) {
        const Vec3 p{rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)};
        const Vec3 n{rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)};
        uint32_t w[3];
        packBasisEntry(p, n, w);
        Vec3 p2, n2;
        unpackBasisEntry(w, p2, n2);
        CHECK(distance(p, p2) < 1e-3f);
        CHECK(distance(n, n2) < 1e-3f);
    }
}

TEST_CASE("format: .cynsd round trip (dense, sparse, residual)") {
    for (int variant = 0; variant < 3; ++variant) {
        const NsdAsset a = makeSmallAsset(variant == 2 ? DeformerMode::PerVertexResidual : DeformerMode::NeuralPca,
                                          variant == 1);
        auto bytes = serializeAsset(a);
        REQUIRE(bytes.ok());
        CHECK(bytes.value().size() % kCynsdSectionAlignment == 0u);
        auto back = deserializeAsset(bytes.value());
        REQUIRE_MESSAGE(back.ok(), back.status().message);
        checkSame(a, back.value());
    }
}

TEST_CASE("format: CRC32 detects every kind of corruption") {
    const NsdAsset a = makeSmallAsset(DeformerMode::NeuralPca, true);
    auto bytes = serializeAsset(a);
    REQUIRE(bytes.ok());
    const std::vector<uint8_t> good = bytes.value();

    // Flip one bit in every 97th byte of the payload: always rejected.
    uint32_t rejected = 0;
    uint32_t tried = 0;
    for (size_t i = 64; i < good.size(); i += 97) {
        std::vector<uint8_t> bad = good;
        bad[i] ^= 0x10u;
        auto r = deserializeAsset(bad);
        ++tried;
        if (!r.ok()) {
            ++rejected;
            CHECK((r.status().code == StatusCode::ChecksumMismatch || r.status().code == StatusCode::InvalidFormat));
        }
    }
    CHECK(rejected == tried);

    std::vector<uint8_t> badHeader = good;
    badHeader[20] ^= 1u; // sectionCount
    auto r1 = deserializeAsset(badHeader);
    CHECK(!r1.ok());
    CHECK(r1.status().code == StatusCode::ChecksumMismatch);

    std::vector<uint8_t> truncated(good.begin(), good.end() - 64);
    CHECK(!deserializeAsset(truncated).ok());
    CHECK(!deserializeAsset(std::span<const uint8_t>(good.data(), 10)).ok());

    std::vector<uint8_t> badMagic = good;
    badMagic[0] = 'X';
    auto r2 = deserializeAsset(badMagic);
    CHECK(r2.status().code == StatusCode::InvalidFormat);
}

TEST_CASE("format: save / load file and structural validation") {
    const NsdAsset a = makeSmallAsset(DeformerMode::NeuralPca, false);
    const auto path = std::filesystem::temp_directory_path() / "cynsd_test_roundtrip.cynsd";
    REQUIRE(saveAsset(a, path).ok());
    auto back = loadAsset(path);
    REQUIRE_MESSAGE(back.ok(), back.status().message);
    checkSame(a, back.value());
    std::filesystem::remove(path);

    NsdAsset broken = a;
    broken.basisPacked.pop_back();
    CHECK(!broken.validate().ok());
    CHECK(!serializeAsset(broken).ok());
    broken = a;
    broken.activeBones = {7u};
    CHECK(!broken.validate().ok());
    broken = a;
    broken.modeScales[0] = std::nanf("");
    CHECK(!broken.validate().ok());
}

TEST_CASE("format: a save that fails keeps the previous file (B2)") {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "cynsd_test_failed_save";
    fs::remove_all(dir);
    REQUIRE(fs::create_directories(dir));
    const auto files = [&] { return std::distance(fs::directory_iterator(dir), fs::directory_iterator()); };
    const NsdAsset before = makeSmallAsset(DeformerMode::NeuralPca, false);
    const NsdAsset after = makeSmallAsset(DeformerMode::NeuralPca, true);
    const std::vector<Vec3> points(3);
    const std::vector<uint32_t> triangle{0u, 1u, 2u};

    SUBCASE("another program holds the temporary file of an earlier version") {
        const fs::path target = dir / "asset.cynsd";
        const fs::path tmp = dir / "asset.cynsd.tmp";
        REQUIRE(saveAsset(before, target).ok());
        std::ofstream(tmp, std::ios::binary) << "x";
        {
            // Windows refuses to rename a file that is open: the rename failed, the target was
            // deleted, then the second rename failed too.
            std::ifstream holder(tmp, std::ios::binary);
            REQUIRE(holder.good());
            CHECK(saveAsset(after, target).ok());
            auto back = loadAsset(target);
            REQUIRE_MESSAGE(back.ok(), back.status().message);
            CHECK(back.value().isSparse());
        }
        CHECK(files() == 2);
    }
    SUBCASE("a directory has the name of the target") {
        const fs::path target = dir / "taken";
        REQUIRE(fs::create_directory(target));
        CHECK(saveAsset(before, target).code == StatusCode::IoError);
        CHECK(fs::is_directory(target));
        CHECK(writeObj(target, points, {}, triangle).code == StatusCode::IoError);
        CHECK(fs::is_directory(target));
        CHECK(files() == 1);
    }
    SUBCASE("another program reads the target (Windows refuses to replace it, POSIX accepts)") {
        const fs::path target = dir / "open.cynsd";
        REQUIRE(saveAsset(before, target).ok());
        bool saved = false;
        {
            std::ifstream reader(target, std::ios::binary);
            REQUIRE(reader.good());
            saved = saveAsset(after, target).ok();
        }
        auto back = loadAsset(target);
        REQUIRE_MESSAGE(back.ok(), back.status().message);
        CHECK(back.value().isSparse() == saved);
        CHECK(files() == 1); // no temporary file is left
        REQUIRE(saveAsset(after, target).ok());
        CHECK(loadAsset(target).value().isSparse());
    }
    SUBCASE("a name outside the system code page") {
        const fs::path target = dir / fs::path(u8"\u624b\u8155.cynsd");
        REQUIRE(saveAsset(before, target).ok());
        CHECK(loadAsset(target).ok());
        CHECK(writeObj(dir / fs::path(u8"\u624b\u8155.obj"), points, {}, triangle).ok());
        CHECK(loadAsset(dir / fs::path(u8"\u624b.cynsd")).status().code == StatusCode::IoError);
        CHECK(saveAsset(before, dir / fs::path(u8"\u624b") / "x.cynsd").code == StatusCode::IoError);
        CHECK(writeObj(dir / fs::path(u8"\u624b") / "x.obj", points, {}, triangle).code == StatusCode::IoError);
    }
    fs::remove_all(dir);
}
