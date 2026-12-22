// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Mode 1 (NeuralPca) deformation pass: one thread per vertex, CYNSD_INSTANCE_TILE instances per
// thread (dispatch z = tiles of instances). For every instance:
//   dp, dn = sum_{r=0..K} c_r * scale_r * basis[r][slot]    (rest space, FP16 basis, c_0 = 1)
//   p' = M (p + dp),  n' = normalize(M (n + dn)),  t' = Gram-Schmidt(M t, n')
// with M the LBS or DQS blend of the instance's bones, written straight into the engine's vertex
// buffer (FP32 attributes at the given byte offsets). The coefficients c_r are the outputs of the
// instance's MLP evaluation (VkNetwork::recordInfer, one sample per instance).
//
// CYNSD_PREVIOUS_POSITION (program cynsd_deform_previous): also writes the position of the vertex in
// the previous pose of the instance, for motion vectors. The basis is read once for both poses.

import cynsd;

[[vk::binding(0, 0)]] StructuredBuffer<float> gRestPos;     // 3 floats per vertex
[[vk::binding(1, 0)]] StructuredBuffer<float> gRestNrm;     // 3 floats per vertex
[[vk::binding(2, 0)]] StructuredBuffer<float4> gRestTan;    // optional (CYNSD_FLAG_TANGENTS)
[[vk::binding(3, 0)]] StructuredBuffer<uint4> gSkinIdx;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gSkinW;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gSlotMap;      // optional (CYNSD_FLAG_SPARSE)
[[vk::binding(6, 0)]] StructuredBuffer<uint> gBasis;        // (K + 1) x A x 3 words
[[vk::binding(7, 0)]] StructuredBuffer<float> gModeScales;  // 2 x (K + 1)
[[vk::binding(8, 0)]] StructuredBuffer<float> gCoeffs;      // [instance][coeffStride]
[[vk::binding(9, 0)]] StructuredBuffer<CynsdBone> gBones;   // [instance][boneCount]
[[vk::binding(10, 0)]] StructuredBuffer<uint> gInstanceOffsets; // byte offset of each instance in gOut
[[vk::binding(11, 0)]] RWByteAddressBuffer gOut;
#ifdef CYNSD_PREVIOUS_POSITION
[[vk::binding(12, 0)]] RWByteAddressBuffer gOutPrevious;
#endif

[[vk::push_constant]] CynsdDeformPush pc;

static const uint kGroupSize = 128u;
groupshared float2 sCoef[CYNSD_INSTANCE_TILE][CYNSD_MAX_MODES + 1u];
#ifdef CYNSD_PREVIOUS_POSITION
groupshared float sPreviousCoef[CYNSD_INSTANCE_TILE][CYNSD_MAX_MODES + 1u];
#endif

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint v = gid.x * kGroupSize + tid.x;
    uint firstLocal = gid.z * CYNSD_INSTANCE_TILE;
    uint tileCount = min(CYNSD_INSTANCE_TILE, pc.instanceCount - min(firstLocal, pc.instanceCount));
    uint rows = pc.modeCount + 1u;

    // Scaled coefficients of the tile's instances, shared by the workgroup.
    for (uint e = tid.x; e < tileCount * rows; e += kGroupSize) {
        uint j = e / rows;
        uint r = e - j * rows;
        uint inst = pc.instanceBase + firstLocal + j;
        float c = (r == 0u) ? 1.0 : gCoeffs[inst * pc.coeffStride + (r - 1u)];
        sCoef[j][r] = float2(c * gModeScales[r * 2u], c * gModeScales[r * 2u + 1u]);
#ifdef CYNSD_PREVIOUS_POSITION
        float cp = (r == 0u) ? 1.0 : gCoeffs[inst * pc.coeffStride + pc.modeCount + (r - 1u)];
        sPreviousCoef[j][r] = cp * gModeScales[r * 2u];
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    if (v >= pc.vertexCount || tileCount == 0u) {
        return;
    }

    uint slot = ((pc.flags & CYNSD_FLAG_SPARSE) != 0u) ? gSlotMap[v] : v;
    float3 accP[CYNSD_INSTANCE_TILE];
    float3 accN[CYNSD_INSTANCE_TILE];
#ifdef CYNSD_PREVIOUS_POSITION
    float3 accPrevious[CYNSD_INSTANCE_TILE];
#endif
    [ForceUnroll]
    for (uint j = 0u; j < CYNSD_INSTANCE_TILE; ++j) {
        accP[j] = float3(0.0);
        accN[j] = float3(0.0);
#ifdef CYNSD_PREVIOUS_POSITION
        accPrevious[j] = float3(0.0);
#endif
    }
    if (slot != CYNSD_INVALID_SLOT) {
        bool withNormals = (pc.flags & CYNSD_FLAG_NORMAL_BASIS) != 0u;
        for (uint r = 0u; r < rows; ++r) {
            uint w = (r * pc.activeCount + slot) * 3u;
            float3 bp;
            float3 bn;
            cynsdUnpackBasis(gBasis[w], gBasis[w + 1u], gBasis[w + 2u], bp, bn);
            [ForceUnroll]
            for (uint j = 0u; j < CYNSD_INSTANCE_TILE; ++j) {
                if (j < tileCount) {
                    float2 c = sCoef[j][r];
                    accP[j] += c.x * bp;
                    if (withNormals) {
                        accN[j] += c.y * bn;
                    }
#ifdef CYNSD_PREVIOUS_POSITION
                    accPrevious[j] += sPreviousCoef[j][r] * bp;
#endif
                }
            }
        }
    }

    float3 restPos = float3(gRestPos[v * 3u], gRestPos[v * 3u + 1u], gRestPos[v * 3u + 2u]);
    float3 restNrm = float3(gRestNrm[v * 3u], gRestNrm[v * 3u + 1u], gRestNrm[v * 3u + 2u]);
    bool hasTangent = (pc.flags & CYNSD_FLAG_TANGENTS) != 0u;
    float4 restTan = hasTangent ? gRestTan[v] : float4(1.0, 0.0, 0.0, 1.0);
    uint4 idx = gSkinIdx[v];
    float4 wts = gSkinW[v];

    [ForceUnroll]
    for (uint j = 0u; j < CYNSD_INSTANCE_TILE; ++j) {
        if (j < tileCount) {
            uint inst = pc.instanceBase + firstLocal + j;
            uint boneBase = inst * pc.boneCount;
            CynsdBone b[4];
            b[0] = gBones[boneBase + idx.x];
            b[1] = gBones[boneBase + idx.y];
            b[2] = gBones[boneBase + idx.z];
            b[3] = gBones[boneBase + idx.w];
            uint vertexByte = gInstanceOffsets[inst] + v * pc.stride;
            cynsdSkinAndStore(gOut, vertexByte, pc.positionOffset, pc.normalOffset, pc.tangentOffset, pc.skinning, b,
                              wts, restPos, restNrm, restTan, hasTangent, accP[j], accN[j]);
#ifdef CYNSD_PREVIOUS_POSITION
            uint previousBase = boneBase + pc.previousBone;
            b[0] = gBones[previousBase + idx.x];
            b[1] = gBones[previousBase + idx.y];
            b[2] = gBones[previousBase + idx.z];
            b[3] = gBones[previousBase + idx.w];
            uint previousByte = gInstanceOffsets[pc.previousOffsetBase + inst] + v * pc.previousStride;
            cynsdStoreFloat3(gOutPrevious, previousByte,
                             cynsdTransformPoint(cynsdVertexTransform(pc.skinning, b, wts), restPos + accPrevious[j]));
#endif
        }
    }
}
