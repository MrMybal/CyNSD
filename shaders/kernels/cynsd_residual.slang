// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 (PerVertexResidual) deformation pass: one thread per (vertex, instance). Each thread
// evaluates the CyNNL network inline (cynnlEvalInline, FP16 path) on
//   [ (p_rest - boxMin) * boxInvExtent , pose features of the instance ]
// to get the rest-space residual (dp, dn), then skins and writes the vertex like cynsd_deform.
//
// CYNSD_PREVIOUS_POSITION (program cynsd_residual_previous): also writes the position of the vertex in
// the previous pose of the instance, for motion vectors. The network is evaluated a second time.

import cynnl;
import cynsd;

[[vk::binding(0, 0)]] StructuredBuffer<float> gRestPos;
[[vk::binding(1, 0)]] StructuredBuffer<float> gRestNrm;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gRestTan;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> gSkinIdx;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gSkinW;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gSlotMap;
[[vk::binding(6, 0)]] StructuredBuffer<float> gFeatures;          // [instance][featureDim]
[[vk::binding(7, 0)]] StructuredBuffer<CynsdBone> gBones;
[[vk::binding(8, 0)]] StructuredBuffer<uint> gInstanceOffsets;
[[vk::binding(9, 0)]] RWByteAddressBuffer gOut;
[[vk::binding(10, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(12, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(13, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(14, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(15, 0)]] ByteAddressBuffer gMlpFp16;
// CoopVec buffers of CynnlInlineBuffers: not read by the FP16 path (absent from this SPIR-V).
[[vk::binding(16, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(17, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(18, 0)]] ByteAddressBuffer gCoopBiases;

#ifdef CYNSD_PREVIOUS_POSITION
[[vk::binding(19, 0)]] RWByteAddressBuffer gOutPrevious;
#endif

[[vk::push_constant]] CynsdResidualPush pc;

// Network of one vertex for the pose features starting at `firstFeature`.
void residual(float3 restPos, uint firstFeature, out float3 dp, out float3 dn) {
    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }
    inVec[0] = (restPos.x - pc.boxMinX) * pc.boxInvExtentX;
    inVec[1] = (restPos.y - pc.boxMinY) * pc.boxInvExtentY;
    inVec[2] = (restPos.z - pc.boxMinZ) * pc.boxInvExtentZ;
    for (uint f = 0u; f < pc.featureDim; ++f) {
        inVec[3u + f] = gFeatures[firstFeature + f];
    }
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(gEvalDesc[0], pc.networkId, net, inVec, outVec);
    dp = float3(outVec[0], outVec[1], outVec[2]) * pc.posScale;
    dn = float3(outVec[3], outVec[4], outVec[5]) * pc.nrmScale;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint v = dtid.x;
    if (v >= pc.vertexCount || dtid.z >= pc.instanceCount) {
        return;
    }
    uint inst = pc.instanceBase + dtid.z;
    float3 restPos = float3(gRestPos[v * 3u], gRestPos[v * 3u + 1u], gRestPos[v * 3u + 2u]);
    float3 restNrm = float3(gRestNrm[v * 3u], gRestNrm[v * 3u + 1u], gRestNrm[v * 3u + 2u]);

    uint slot = ((pc.flags & CYNSD_FLAG_SPARSE) != 0u) ? gSlotMap[v] : v;
    float3 dp = float3(0.0);
    float3 dn = float3(0.0);
    if (slot != CYNSD_INVALID_SLOT) {
        residual(restPos, inst * pc.featureStride, dp, dn);
    }

    bool hasTangent = (pc.flags & CYNSD_FLAG_TANGENTS) != 0u;
    float4 restTan = hasTangent ? gRestTan[v] : float4(1.0, 0.0, 0.0, 1.0);
    uint4 idx = gSkinIdx[v];
    float4 wts = gSkinW[v];
    uint boneBase = inst * pc.boneCount;
    CynsdBone b[4];
    b[0] = gBones[boneBase + idx.x];
    b[1] = gBones[boneBase + idx.y];
    b[2] = gBones[boneBase + idx.z];
    b[3] = gBones[boneBase + idx.w];
    uint vertexByte = gInstanceOffsets[inst] + v * pc.stride;
    cynsdSkinAndStore(gOut, vertexByte, pc.positionOffset, pc.normalOffset, pc.tangentOffset, pc.skinning, b, wts,
                      restPos, restNrm, restTan, hasTangent, dp, dn);
#ifdef CYNSD_PREVIOUS_POSITION
    dp = float3(0.0);
    if (slot != CYNSD_INVALID_SLOT) {
        residual(restPos, inst * pc.featureStride + pc.featureDim, dp, dn);
    }
    uint previousBase = boneBase + pc.previousBone;
    b[0] = gBones[previousBase + idx.x];
    b[1] = gBones[previousBase + idx.y];
    b[2] = gBones[previousBase + idx.z];
    b[3] = gBones[previousBase + idx.w];
    uint previousByte = gInstanceOffsets[pc.previousOffsetBase + inst] + v * pc.previousStride;
    cynsdStoreFloat3(gOutPrevious, previousByte,
                     cynsdTransformPoint(cynsdVertexTransform(pc.skinning, b, wts), restPos + dp));
#endif
}
