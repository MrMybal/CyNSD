# The `.cynsd` file format (version 1)

A `.cynsd` file holds one baked deformer: the skeleton it was baked for, the active bones that drive
the network, the optional sparse vertex map, the FP16 PCA corrective basis (Mode 1) and the CyNNL
network (`.cynnl` image). It contains no Vulkan object and no engine data; it is read and written by
`cynsd::core` (`serializeAsset`, `deserializeAsset`, `saveAsset`, `loadAsset`, `include/cynsd/core/asset.hpp`).

## Layout

All integers and floats are little-endian. The file is

```
FileHeader (64 bytes)
SectionEntry[sectionCount] (32 bytes each)
padding to 64 bytes
section payloads, each starting on a 64-byte boundary (zero padding in between)
```

The total size is a multiple of 64 bytes and at most 4 GiB.

### FileHeader (64 bytes)

| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | char[8] | magic | `C Y N S D \0 \r \n` |
| 8 | u32 | formatVersion | 1 (strict equality) |
| 12 | u32 | flags | bit 0: normal basis present, bit 1: sparse (VMAP present) |
| 16 | u32 | sectionCount | number of SectionEntry records |
| 20 | u32 | headerSize | 64 (size of this header) |
| 24 | u64 | totalFileSize | file size in bytes |
| 32 | u32 | payloadCrc32 | CRC32 of bytes [headerSize, totalFileSize): section table, padding and payloads |
| 36 | u32 | headerCrc32 | CRC32 of bytes [0, 36) |
| 40 | u8[24] | reserved | zero |

CRC32 is IEEE 802.3 (`cynnl::crc32`, polynomial 0xEDB88320, initial value and final xor 0xFFFFFFFF).

### SectionEntry (32 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | char[4] | tag |
| 4 | u32 | flags (0) |
| 8 | u64 | offset (from the start of the file, multiple of 64) |
| 16 | u64 | byteSize |
| 24 | u32 | crc32 of the payload |
| 28 | u32 | reserved (0) |

A reader rejects unknown tags, duplicate tags, sections that overlap or leave the file, and any CRC
mismatch (`StatusCode::ChecksumMismatch`); structural errors return `StatusCode::InvalidFormat`.
Every size is checked against the size of its section before anything is allocated. The vertex count of
a Mode 2 file has no such section, hence its limit of 16 777 216 (`kMaxVertices`, in both modes).
Bone translations and rotations (unit), MSCL values and BASE values must be finite (`InvalidArgument`).

### Sections

| Tag | Required | Payload |
|---|---|---|
| `META` | always | MetaBlock, 256 bytes (below) |
| `BONE` | always | `boneCount` x BoneRecord (64 bytes) |
| `ACTB` | always | `activeBoneCount` x u32, bone indices whose local rotations feed the network |
| `VMAP` | sparse only | `vertexCount` x u32, slot of each vertex or 0xFFFFFFFF (no correction) |
| `BASE` | Mode 1 | `(K + 1) x activeVertexCount x 3` u32 (packed FP16 basis) |
| `MSCL` | Mode 1 | `2 x (K + 1)` f32 (position / normal scale of each basis row) |
| `NNET` | always | the network, a `.cynnl` image (`cynnl::serializeNetwork`) |

#### MetaBlock (256 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | u32 | deformerMode (0 = NeuralPca, 1 = PerVertexResidual) |
| 4 | u32 | skinningMethod (0 = linear blend, 1 = dual quaternion) |
| 8 | u32 | vertexCount (1 .. 16 777 216) |
| 12 | u32 | activeVertexCount (slots; <= vertexCount, equal to it when dense) |
| 16 | u32 | modeCount K (Mode 1), 0 otherwise |
| 20 | u32 | boneCount |
| 24 | u32 | activeBoneCount (<= 10) |
| 28 | u32 | inputDim of the network (6 x activeBoneCount, + 3 in Mode 2) |
| 32 | u32 | outputDim of the network (K in Mode 1, 6 in Mode 2) |
| 36 | u32 | flags (same bits as the header) |
| 40 | u32 | restMeshCrc: CRC32 of the rest positions as FP32 bytes (0 = not checked) |
| 44 | u32 | reserved |
| 48 | f32 | metersPerUnit (mesh unit -> metres; metrics only) |
| 52 | f32 | residualPosScale (Mode 2) |
| 56 | f32 | residualNrmScale (Mode 2) |
| 60 | f32 | reserved |
| 64 | f32[3] | residualBoxMin (Mode 2) |
| 76 | f32[3] | residualBoxInvExtent (Mode 2) |
| 88 | f32 | lbsMeanErrorMm: plain skinning vs ground truth on the validation poses |
| 92 | f32 | lbsMaxErrorMm |
| 96 | f32 | nsdMeanErrorMm: CyNSD vs ground truth on the validation poses |
| 100 | f32 | nsdMaxErrorMm |
| 104 | f32 | explainedVariance of the K PCA modes on the training deltas |
| 108 | f32 | bakeSeconds |
| 112 | u32 | trainPoses |
| 116 | u32 | validationPoses |
| 120 | u8[136] | reserved (zero) |

#### BoneRecord (64 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | char[32] | name (UTF-8, zero padded) |
| 32 | i32 | parent index (-1 = root; parents precede children) |
| 36 | f32[3] | rest translation relative to the parent |
| 48 | f32[4] | rest rotation relative to the parent (x, y, z, w) |

## Semantics

### Pose features

For every active bone `b` (ACTB order) the network receives the first two columns of its local
rotation matrix minus the identity's (the 6D representation of Zhou et al., zero in the rest pose):

```
c0 = R e_x, c1 = R e_y
features[6 i .. 6 i + 5] = (c0.x - 1, c0.y, c0.z, c1.x, c1.y - 1, c1.z)
```

Local rotations are relative to the parent bone, so the features (and the corrections) do not change
under a global rigid motion of the character.

### Mode 1 (NeuralPca)

The network maps the pose features to K coefficients `c_1..c_K`; `c_0 = 1`. Each BASE row `r`
holds one entry per slot `s` of three words:

```
word0 = half(dp.x) | half(dp.y) << 16
word1 = half(dp.z) | half(dn.x) << 16
word2 = half(dn.y) | half(dn.z) << 16
```

Row 0 is the mean correction, row k >= 1 is PCA mode k - 1. The rest-space corrections of slot `s` are

```
dp = sum_{r=0..K} c_r * MSCL[2 r]     * BASE[r][s].dp
dn = sum_{r=0..K} c_r * MSCL[2 r + 1] * BASE[r][s].dn
```

(the per-row scales keep every FP16 value within [-1, 1]). A vertex whose slot is 0xFFFFFFFF has no
correction.

### Mode 2 (PerVertexResidual)

The network is evaluated once per vertex with slot != 0xFFFFFFFF:

```
input  = ((p_rest - residualBoxMin) * residualBoxInvExtent, pose features)
output = (dp / residualPosScale, dn / residualNrmScale)
```

### Skinning

With `M` the blend of the vertex's influences, 4 or 8 (LBS: weighted sum of the 3x4 skinning matrices;
DQS: hemisphere-aligned weighted sum of unit dual quaternions, normalised; the pivot is the
influence of largest weight, the first one of equals):

```
p' = M (p_rest + dp)
n' = normalize(M_3x3 (n_rest + dn))
t' = Gram-Schmidt(normalize(M_3x3 t_rest), n'), handedness t_rest.w unchanged
```

Skinning matrices are `global(bone) * inverse(bind(bone))`, row-major 3x4.

The file holds no bone index and no weight: the host gives them with its rest mesh, so an asset is the same
for 4 and for 8 influences. The corrections are the difference between the target and *this* skinning: give
the same weights at runtime as for the bake (a mesh cut from 8 to 4 influences needs its own bake).

## Versioning

`formatVersion` changes on any incompatible layout change and readers refuse other versions. New
optional sections would get new tags in a new version (unknown tags are errors in version 1).
