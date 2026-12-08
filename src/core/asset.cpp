// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT

#include "cynsd/core/asset.hpp"

#include "cynnl/core/serializer.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <string>

namespace cynsd {

static_assert(std::endian::native == std::endian::little, "CyNSD's .cynsd format requires a little-endian host");

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'S', 'D', '\0', '\r', '\n'};
constexpr uint32_t kFlagNormalBasis = 1u;
constexpr uint32_t kFlagSparse = 2u;

struct FileHeader {
    char magic[8];
    uint32_t formatVersion;
    uint32_t flags;
    uint32_t sectionCount;
    uint32_t headerSize;
    uint64_t totalFileSize;
    uint32_t payloadCrc32; // over [headerSize, totalFileSize)
    uint32_t headerCrc32;  // over [0, 36)
    uint8_t reserved[24];
};
static_assert(sizeof(FileHeader) == 64, "FileHeader must be 64 bytes");

struct SectionEntry {
    char tag[4];
    uint32_t flags;
    uint64_t offset;
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(SectionEntry) == 32, "SectionEntry must be 32 bytes");

struct MetaBlock {
    uint32_t deformerMode;
    uint32_t skinningMethod;
    uint32_t vertexCount;
    uint32_t activeVertexCount;
    uint32_t modeCount;
    uint32_t boneCount;
    uint32_t activeBoneCount;
    uint32_t inputDim;
    uint32_t outputDim;
    uint32_t flags;
    uint32_t restMeshCrc;
    uint32_t reserved0;
    float metersPerUnit;
    float residualPosScale;
    float residualNrmScale;
    float reserved1;
    float residualBoxMin[3];
    float residualBoxInvExtent[3];
    float lbsMeanErrorMm;
    float lbsMaxErrorMm;
    float nsdMeanErrorMm;
    float nsdMaxErrorMm;
    float explainedVariance;
    float bakeSeconds;
    uint32_t trainPoses;
    uint32_t validationPoses;
    uint8_t reserved[136];
};
static_assert(sizeof(MetaBlock) == 256, "MetaBlock must be 256 bytes");

struct BoneRecord {
    char name[32];
    int32_t parent;
    float t[3];
    float q[4];
};
static_assert(sizeof(BoneRecord) == 64, "BoneRecord must be 64 bytes");

enum class Tag : uint32_t { Meta, Bone, Actb, Vmap, Base, Mscl, Nnet, Count };
constexpr const char* kTags[] = {"META", "BONE", "ACTB", "VMAP", "BASE", "MSCL", "NNET"};

int tagIndex(const char t[4]) {
    for (int i = 0; i < static_cast<int>(Tag::Count); ++i) {
        if (std::memcmp(t, kTags[i], 4) == 0) {
            return i;
        }
    }
    return -1;
}

uint32_t crcOf(const void* data, size_t bytes, uint32_t seed = 0u) {
    return cynnl::crc32(std::span<const uint8_t>(static_cast<const uint8_t*>(data), bytes), seed);
}

template <typename T>
std::span<const uint8_t> asBytes(const std::vector<T>& v) {
    return std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(T));
}

bool allFinite(std::span<const float> v) {
    for (float f : v) {
        if (!std::isfinite(f)) {
            return false;
        }
    }
    return true;
}

} // namespace

void packBasisEntry(Vec3 dp, Vec3 dn, uint32_t out[3]) noexcept {
    const uint32_t h[6] = {cynnl::floatToHalfBits(dp.x), cynnl::floatToHalfBits(dp.y), cynnl::floatToHalfBits(dp.z),
                           cynnl::floatToHalfBits(dn.x), cynnl::floatToHalfBits(dn.y), cynnl::floatToHalfBits(dn.z)};
    out[0] = h[0] | (h[1] << 16);
    out[1] = h[2] | (h[3] << 16);
    out[2] = h[4] | (h[5] << 16);
}

void unpackBasisEntry(const uint32_t in[3], Vec3& dp, Vec3& dn) noexcept {
    auto lo = [](uint32_t w) { return cynnl::halfBitsToFloat(static_cast<uint16_t>(w & 0xFFFFu)); };
    auto hi = [](uint32_t w) { return cynnl::halfBitsToFloat(static_cast<uint16_t>(w >> 16)); };
    dp = Vec3{lo(in[0]), hi(in[0]), lo(in[1])};
    dn = Vec3{hi(in[1]), lo(in[2]), hi(in[2])};
}

uint32_t positionsCrc(std::span<const Vec3> positions) noexcept {
    return crcOf(positions.data(), positions.size_bytes());
}

Status NsdAsset::validate() const {
    if (vertexCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: vertexCount is 0");
    }
    if (skeleton.boneCount() == 0u) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: empty skeleton");
    }
    if (activeBones.empty() || activeBones.size() > kMaxActiveBones) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: activeBones must hold 1..10 bones");
    }
    for (uint32_t b : activeBones) {
        if (b >= skeleton.boneCount()) {
            return Status::error(StatusCode::OutOfRange, "NsdAsset: active bone out of range");
        }
    }
    if (!std::isfinite(metersPerUnit) || !(metersPerUnit > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: metersPerUnit must be > 0");
    }
    if (!vertexSlots.empty()) {
        if (vertexSlots.size() != vertexCount) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: vertexSlots size != vertexCount");
        }
        std::vector<uint8_t> used(activeVertexCount, 0u);
        uint32_t valid = 0u;
        for (uint32_t s : vertexSlots) {
            if (s == kInvalidSlot) {
                continue;
            }
            if (s >= activeVertexCount || used[s] != 0u) {
                return Status::error(StatusCode::InvalidArgument, "NsdAsset: vertexSlots out of range or duplicated");
            }
            used[s] = 1u;
            ++valid;
        }
        if (valid != activeVertexCount) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: vertexSlots does not cover activeVertexCount");
        }
    } else if (activeVertexCount != vertexCount) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: dense asset needs activeVertexCount == vertexCount");
    }
    if (networkBytes.empty()) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: no network");
    }
    if (mode == DeformerMode::NeuralPca) {
        if (modeCount == 0u || modeCount > kMaxPcaModes) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: modeCount must be in [1, 128]");
        }
        if (basisPacked.size() != size_t(modeCount + 1u) * activeVertexCount * 3u) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: basisPacked size mismatch");
        }
        if (modeScales.size() != size_t(modeCount + 1u) * 2u || !allFinite(modeScales)) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: modeScales size mismatch or non-finite");
        }
    } else if (mode == DeformerMode::PerVertexResidual) {
        if (!basisPacked.empty() || !modeScales.empty()) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: residual mode carries no PCA basis");
        }
        const float f[8] = {residualBoxMin.x, residualBoxMin.y, residualBoxMin.z, residualBoxInvExtent.x,
                            residualBoxInvExtent.y, residualBoxInvExtent.z, residualPosScale, residualNrmScale};
        if (!allFinite(f) || !(residualPosScale > 0.0f) || !(residualNrmScale > 0.0f)) {
            return Status::error(StatusCode::InvalidArgument, "NsdAsset: invalid residual normalisation");
        }
    } else {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: unknown deformer mode");
    }
    if (skinning != SkinningMethod::Linear && skinning != SkinningMethod::DualQuaternion) {
        return Status::error(StatusCode::InvalidArgument, "NsdAsset: unknown skinning method");
    }
    return Status::success();
}

Result<std::vector<uint8_t>> serializeAsset(const NsdAsset& asset) {
    if (auto st = asset.validate(); !st.ok()) {
        return st;
    }

    MetaBlock meta{};
    meta.deformerMode = static_cast<uint32_t>(asset.mode);
    meta.skinningMethod = static_cast<uint32_t>(asset.skinning);
    meta.vertexCount = asset.vertexCount;
    meta.activeVertexCount = asset.activeVertexCount;
    meta.modeCount = asset.modeCount;
    meta.boneCount = asset.skeleton.boneCount();
    meta.activeBoneCount = static_cast<uint32_t>(asset.activeBones.size());
    meta.inputDim = asset.inputDim();
    meta.outputDim = asset.outputDim();
    meta.flags = (asset.hasNormalBasis ? kFlagNormalBasis : 0u) | (asset.isSparse() ? kFlagSparse : 0u);
    meta.restMeshCrc = asset.restMeshCrc;
    meta.metersPerUnit = asset.metersPerUnit;
    meta.residualPosScale = asset.residualPosScale;
    meta.residualNrmScale = asset.residualNrmScale;
    meta.residualBoxMin[0] = asset.residualBoxMin.x;
    meta.residualBoxMin[1] = asset.residualBoxMin.y;
    meta.residualBoxMin[2] = asset.residualBoxMin.z;
    meta.residualBoxInvExtent[0] = asset.residualBoxInvExtent.x;
    meta.residualBoxInvExtent[1] = asset.residualBoxInvExtent.y;
    meta.residualBoxInvExtent[2] = asset.residualBoxInvExtent.z;
    meta.lbsMeanErrorMm = asset.metrics.lbsMeanErrorMm;
    meta.lbsMaxErrorMm = asset.metrics.lbsMaxErrorMm;
    meta.nsdMeanErrorMm = asset.metrics.nsdMeanErrorMm;
    meta.nsdMaxErrorMm = asset.metrics.nsdMaxErrorMm;
    meta.explainedVariance = asset.metrics.explainedVariance;
    meta.bakeSeconds = asset.metrics.bakeSeconds;
    meta.trainPoses = asset.metrics.trainPoses;
    meta.validationPoses = asset.metrics.validationPoses;

    std::vector<BoneRecord> bones(asset.skeleton.boneCount());
    for (size_t i = 0; i < bones.size(); ++i) {
        const Bone& b = asset.skeleton.bones()[i];
        BoneRecord r{};
        std::strncpy(r.name, b.name.c_str(), sizeof(r.name) - 1u);
        r.parent = b.parent;
        r.t[0] = b.restTranslation.x;
        r.t[1] = b.restTranslation.y;
        r.t[2] = b.restTranslation.z;
        r.q[0] = b.restRotation.x;
        r.q[1] = b.restRotation.y;
        r.q[2] = b.restRotation.z;
        r.q[3] = b.restRotation.w;
        bones[i] = r;
    }

    struct Pending {
        Tag tag;
        std::span<const uint8_t> bytes;
    };
    std::vector<Pending> sections;
    sections.push_back({Tag::Meta, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&meta), sizeof(meta))});
    sections.push_back({Tag::Bone, asBytes(bones)});
    sections.push_back({Tag::Actb, asBytes(asset.activeBones)});
    if (asset.isSparse()) {
        sections.push_back({Tag::Vmap, asBytes(asset.vertexSlots)});
    }
    if (asset.mode == DeformerMode::NeuralPca) {
        sections.push_back({Tag::Base, asBytes(asset.basisPacked)});
        sections.push_back({Tag::Mscl, asBytes(asset.modeScales)});
    }
    sections.push_back({Tag::Nnet, asBytes(asset.networkBytes)});

    const uint64_t tableBytes = sections.size() * sizeof(SectionEntry);
    uint64_t cursor = cynnl::alignUp64(sizeof(FileHeader) + tableBytes, kCynsdSectionAlignment);
    std::vector<SectionEntry> table(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        SectionEntry e{};
        std::memcpy(e.tag, kTags[static_cast<int>(sections[i].tag)], 4);
        e.offset = cursor;
        e.byteSize = sections[i].bytes.size();
        e.crc32 = crcOf(sections[i].bytes.data(), sections[i].bytes.size());
        table[i] = e;
        cursor = cynnl::alignUp64(cursor + e.byteSize, kCynsdSectionAlignment);
    }
    const uint64_t total = cursor;
    if (total > kCynsdMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "serializeAsset: asset larger than 4 GiB");
    }

    std::vector<uint8_t> out(static_cast<size_t>(total), 0u);
    std::memcpy(out.data() + sizeof(FileHeader), table.data(), tableBytes);
    for (size_t i = 0; i < sections.size(); ++i) {
        if (!sections[i].bytes.empty()) {
            std::memcpy(out.data() + table[i].offset, sections[i].bytes.data(), sections[i].bytes.size());
        }
    }
    FileHeader h{};
    std::memcpy(h.magic, kMagic, sizeof(kMagic));
    h.formatVersion = kCynsdFormatVersion;
    h.flags = meta.flags;
    h.sectionCount = static_cast<uint32_t>(sections.size());
    h.headerSize = sizeof(FileHeader);
    h.totalFileSize = total;
    h.payloadCrc32 = crcOf(out.data() + sizeof(FileHeader), out.size() - sizeof(FileHeader));
    h.headerCrc32 = crcOf(&h, 36);
    std::memcpy(out.data(), &h, sizeof(h));
    return out;
}

Result<NsdAsset> deserializeAsset(std::span<const uint8_t> bytes) {
    auto fail = [](StatusCode c, const char* msg) { return Status::error(c, std::string("deserializeAsset: ") + msg); };
    if (bytes.size() < sizeof(FileHeader)) {
        return fail(StatusCode::InvalidFormat, "truncated header");
    }
    FileHeader h{};
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) {
        return fail(StatusCode::InvalidFormat, "bad magic");
    }
    if (crcOf(&h, 36) != h.headerCrc32) {
        return fail(StatusCode::ChecksumMismatch, "header CRC32 mismatch");
    }
    if (h.formatVersion != kCynsdFormatVersion) {
        return fail(StatusCode::Unsupported, "unsupported format version");
    }
    if (h.headerSize != sizeof(FileHeader) || h.totalFileSize != bytes.size() || h.sectionCount == 0u ||
        h.sectionCount > static_cast<uint32_t>(Tag::Count)) {
        return fail(StatusCode::InvalidFormat, "inconsistent header sizes");
    }
    for (uint8_t r : h.reserved) {
        if (r != 0u) {
            return fail(StatusCode::InvalidFormat, "non-zero reserved header bytes");
        }
    }
    if (crcOf(bytes.data() + sizeof(FileHeader), bytes.size() - sizeof(FileHeader)) != h.payloadCrc32) {
        return fail(StatusCode::ChecksumMismatch, "payload CRC32 mismatch");
    }
    const uint64_t tableEnd = sizeof(FileHeader) + uint64_t(h.sectionCount) * sizeof(SectionEntry);
    if (tableEnd > bytes.size()) {
        return fail(StatusCode::InvalidFormat, "truncated section table");
    }

    std::span<const uint8_t> sec[static_cast<int>(Tag::Count)];
    bool present[static_cast<int>(Tag::Count)] = {};
    uint64_t prevEnd = tableEnd;
    for (uint32_t i = 0; i < h.sectionCount; ++i) {
        SectionEntry e{};
        std::memcpy(&e, bytes.data() + sizeof(FileHeader) + size_t(i) * sizeof(SectionEntry), sizeof(e));
        const int t = tagIndex(e.tag);
        if (t < 0) {
            return fail(StatusCode::InvalidFormat, "unknown section tag");
        }
        if (present[t]) {
            return fail(StatusCode::InvalidFormat, "duplicate section");
        }
        if (e.flags != 0u || e.reserved != 0u || (e.offset % kCynsdSectionAlignment) != 0u || e.offset < prevEnd ||
            e.byteSize > bytes.size() || e.offset > bytes.size() - e.byteSize) {
            return fail(StatusCode::InvalidFormat, "section out of bounds, misaligned or overlapping");
        }
        const auto view = bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
        if (crcOf(view.data(), view.size()) != e.crc32) {
            return fail(StatusCode::ChecksumMismatch, "section CRC32 mismatch");
        }
        present[t] = true;
        sec[t] = view;
        prevEnd = e.offset + e.byteSize;
    }
    for (Tag req : {Tag::Meta, Tag::Bone, Tag::Actb, Tag::Nnet}) {
        if (!present[static_cast<int>(req)]) {
            return fail(StatusCode::InvalidFormat, "missing required section");
        }
    }
    const auto& metaBytes = sec[static_cast<int>(Tag::Meta)];
    if (metaBytes.size() != sizeof(MetaBlock)) {
        return fail(StatusCode::InvalidFormat, "META size mismatch");
    }
    MetaBlock meta{};
    std::memcpy(&meta, metaBytes.data(), sizeof(meta));
    if (meta.flags != h.flags || (meta.flags & ~(kFlagNormalBasis | kFlagSparse)) != 0u) {
        return fail(StatusCode::InvalidFormat, "META flags disagree with the header");
    }
    const bool sparse = (meta.flags & kFlagSparse) != 0u;
    if (sparse != present[static_cast<int>(Tag::Vmap)]) {
        return fail(StatusCode::InvalidFormat, "VMAP presence disagrees with the sparse flag");
    }
    if (meta.deformerMode > 1u || meta.skinningMethod > 1u) {
        return fail(StatusCode::InvalidFormat, "unknown deformer mode or skinning method");
    }
    const bool pca = meta.deformerMode == 0u;
    if (pca != present[static_cast<int>(Tag::Base)] || pca != present[static_cast<int>(Tag::Mscl)]) {
        return fail(StatusCode::InvalidFormat, "BASE/MSCL presence disagrees with the deformer mode");
    }

    NsdAsset a;
    a.mode = static_cast<DeformerMode>(meta.deformerMode);
    a.skinning = static_cast<SkinningMethod>(meta.skinningMethod);
    a.vertexCount = meta.vertexCount;
    a.activeVertexCount = meta.activeVertexCount;
    a.modeCount = meta.modeCount;
    a.restMeshCrc = meta.restMeshCrc;
    a.metersPerUnit = meta.metersPerUnit;
    a.hasNormalBasis = (meta.flags & kFlagNormalBasis) != 0u;
    a.residualPosScale = meta.residualPosScale;
    a.residualNrmScale = meta.residualNrmScale;
    a.residualBoxMin = Vec3{meta.residualBoxMin[0], meta.residualBoxMin[1], meta.residualBoxMin[2]};
    a.residualBoxInvExtent = Vec3{meta.residualBoxInvExtent[0], meta.residualBoxInvExtent[1], meta.residualBoxInvExtent[2]};
    a.metrics.lbsMeanErrorMm = meta.lbsMeanErrorMm;
    a.metrics.lbsMaxErrorMm = meta.lbsMaxErrorMm;
    a.metrics.nsdMeanErrorMm = meta.nsdMeanErrorMm;
    a.metrics.nsdMaxErrorMm = meta.nsdMaxErrorMm;
    a.metrics.explainedVariance = meta.explainedVariance;
    a.metrics.bakeSeconds = meta.bakeSeconds;
    a.metrics.trainPoses = meta.trainPoses;
    a.metrics.validationPoses = meta.validationPoses;

    // Bounded sizes before any allocation.
    auto expectSize = [&](Tag t, uint64_t expected) {
        return sec[static_cast<int>(t)].size() == expected;
    };
    if (meta.boneCount == 0u || !expectSize(Tag::Bone, uint64_t(meta.boneCount) * sizeof(BoneRecord))) {
        return fail(StatusCode::InvalidFormat, "BONE size mismatch");
    }
    if (meta.activeBoneCount == 0u || meta.activeBoneCount > kMaxActiveBones ||
        !expectSize(Tag::Actb, uint64_t(meta.activeBoneCount) * 4u)) {
        return fail(StatusCode::InvalidFormat, "ACTB size mismatch");
    }
    if (sparse && !expectSize(Tag::Vmap, uint64_t(meta.vertexCount) * 4u)) {
        return fail(StatusCode::InvalidFormat, "VMAP size mismatch");
    }
    if (pca) {
        if (meta.modeCount == 0u || meta.modeCount > kMaxPcaModes ||
            !expectSize(Tag::Base, uint64_t(meta.modeCount + 1u) * meta.activeVertexCount * 12u) ||
            !expectSize(Tag::Mscl, uint64_t(meta.modeCount + 1u) * 8u)) {
            return fail(StatusCode::InvalidFormat, "BASE/MSCL size mismatch");
        }
    }

    std::vector<Bone> bones(meta.boneCount);
    for (uint32_t i = 0; i < meta.boneCount; ++i) {
        BoneRecord r{};
        std::memcpy(&r, sec[static_cast<int>(Tag::Bone)].data() + size_t(i) * sizeof(r), sizeof(r));
        r.name[sizeof(r.name) - 1u] = '\0';
        bones[i].name = r.name;
        bones[i].parent = r.parent;
        bones[i].restTranslation = Vec3{r.t[0], r.t[1], r.t[2]};
        bones[i].restRotation = Quat{r.q[0], r.q[1], r.q[2], r.q[3]};
    }
    auto sk = Skeleton::create(std::move(bones));
    if (!sk.ok()) {
        return sk.status();
    }
    a.skeleton = std::move(sk.value());

    auto copyWords = [](std::span<const uint8_t> src, auto& dst) {
        using T = typename std::decay_t<decltype(dst)>::value_type;
        dst.resize(src.size() / sizeof(T));
        if (!src.empty()) {
            std::memcpy(dst.data(), src.data(), src.size());
        }
    };
    copyWords(sec[static_cast<int>(Tag::Actb)], a.activeBones);
    if (sparse) {
        copyWords(sec[static_cast<int>(Tag::Vmap)], a.vertexSlots);
    }
    if (pca) {
        copyWords(sec[static_cast<int>(Tag::Base)], a.basisPacked);
        copyWords(sec[static_cast<int>(Tag::Mscl)], a.modeScales);
    }
    const auto& nn = sec[static_cast<int>(Tag::Nnet)];
    a.networkBytes.assign(nn.begin(), nn.end());

    if (auto st = a.validate(); !st.ok()) {
        return st;
    }
    if (meta.inputDim != a.inputDim() || meta.outputDim != a.outputDim()) {
        return fail(StatusCode::InvalidFormat, "META network dimensions disagree with the asset");
    }
    auto net = cynnl::deserializeNetwork(a.networkBytes);
    if (!net.ok()) {
        return net.status();
    }
    if (net.value().inputDim() != a.inputDim() || net.value().outputDim() != a.outputDim()) {
        return fail(StatusCode::InvalidFormat, "network dimensions disagree with META");
    }
    return a;
}

Status saveAsset(const NsdAsset& asset, const std::filesystem::path& path) {
    auto bytes = serializeAsset(asset);
    if (!bytes.ok()) {
        return bytes.status();
    }
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return Status::error(StatusCode::IoError, "saveAsset: cannot open " + tmp.string());
        }
        f.write(reinterpret_cast<const char*>(bytes.value().data()), static_cast<std::streamsize>(bytes.value().size()));
        f.close();
        if (!f) {
            return Status::error(StatusCode::IoError, "saveAsset: write failed for " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "saveAsset: rename failed: " + ec.message());
        }
    }
    return Status::success();
}

Result<NsdAsset> loadAsset(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "loadAsset: cannot stat " + path.string());
    }
    if (size > kCynsdMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "loadAsset: file larger than 4 GiB");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return Status::error(StatusCode::IoError, "loadAsset: cannot open " + path.string());
    }
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) {
        return Status::error(StatusCode::IoError, "loadAsset: read failed for " + path.string());
    }
    return deserializeAsset(bytes);
}

} // namespace cynsd
