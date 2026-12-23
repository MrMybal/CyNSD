// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module of CyNSD (Cy Neural Skinning Deformer).
//
//   import cynsd;
//
// Everything an engine shader needs to apply a baked .cynsd deformer itself (for example inside its
// own skinning compute pass or a vertex shader): FP16 basis decoding, LBS / DQS blending with the
// exact formulas of the C++ reference (include/cynsd/core/math.hpp, src/core/skinning.cpp), the
// corrected normal / tangent frame and the engine vertex-buffer writer used by cynsd_deform.slang.
//
// Compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name

module cynsd;

public static const uint CYNSD_SKIN_LBS = 0u;
public static const uint CYNSD_SKIN_DQS = 1u;

public static const uint CYNSD_NO_ATTRIBUTE = 0xFFFFFFFFu;
public static const uint CYNSD_INVALID_SLOT = 0xFFFFFFFFu;

// CynsdDeformPush::flags / CynsdResidualPush::flags
public static const uint CYNSD_FLAG_SPARSE = 1u;        // slot map bound (else slot = vertex)
public static const uint CYNSD_FLAG_NORMAL_BASIS = 2u;  // basis carries normal deltas
public static const uint CYNSD_FLAG_TANGENTS = 4u;      // rest tangents bound

public static const uint CYNSD_INSTANCE_TILE = 4u;      // instances per thread in cynsd_deform
public static const uint CYNSD_MAX_MODES = 128u;

// Mirrors cynsd::vk::GpuBone (80 bytes): skinning matrix rows (global * inverse bind) and the unit
// dual quaternion of the same rigid transform (real = rotation (x, y, z, w), dual = 0.5 (0, t) real).
public struct CynsdBone {
    public float4 row0;
    public float4 row1;
    public float4 row2;
    public float4 real;
    public float4 dual;
};

// Affine transform as three rows (p' = dot(row.xyz, p) + row.w).
public struct CynsdAffine {
    public float4 row0;
    public float4 row1;
    public float4 row2;
};

// Mirrors cynsd::vk::DeformPush (64 bytes).
public struct CynsdDeformPush {
    public uint vertexCount;
    public uint activeCount;    // slots (A)
    public uint modeCount;      // K
    public uint boneCount;      // bones per instance in the bone buffer (current + previous palettes)
    public uint instanceBase;   // first instance of this dispatch
    public uint instanceCount;  // instances of this dispatch
    public uint skinning;       // CYNSD_SKIN_*
    public uint flags;          // CYNSD_FLAG_*
    public uint stride;         // output vertex stride, bytes
    public uint positionOffset; // bytes, CYNSD_NO_ATTRIBUTE = not written
    public uint normalOffset;
    public uint tangentOffset;
    public uint coeffStride;    // floats per instance in the coefficient buffer (current + previous)
    // cynsd_deform_previous only: position of the previous pose. Inside an instance, the previous
    // coefficients follow the modeCount current ones and the previous palette starts at previousBone.
    public uint previousStride;     // bytes between two vertices of the previous positions
    public uint previousBone;
    public uint previousOffsetBase; // first previous offset in the instance offset buffer
};

// Mirrors cynsd::vk::ResidualPush (104 bytes).
public struct CynsdResidualPush {
    public uint vertexCount;
    public uint activeCount;
    public uint featureDim;     // 6 x active bones
    public uint boneCount;
    public uint instanceBase;
    public uint instanceCount;
    public uint skinning;
    public uint flags;
    public uint stride;
    public uint positionOffset;
    public uint normalOffset;
    public uint tangentOffset;
    public uint networkId;
    public uint featureStride;  // floats per instance in the feature buffer (current + previous)
    public float boxMinX;
    public float boxMinY;
    public float boxMinZ;
    public float boxInvExtentX;
    public float boxInvExtentY;
    public float boxInvExtentZ;
    public float posScale;
    public float nrmScale;
    // cynsd_residual_previous only (see CynsdDeformPush). The previous features follow the
    // featureDim current ones.
    public uint previousStride;
    public uint previousBone;
    public uint previousOffsetBase;
    public uint reserved0;
};

// ---------------------------------------------------------------------------------------------
// FP16 basis (BASE section of .cynsd): 3 uint32 per entry = half3 position + half3 normal delta.
// ---------------------------------------------------------------------------------------------
public void cynsdUnpackBasis(uint w0, uint w1, uint w2, out float3 dp, out float3 dn) {
    dp = float3(f16tof32(w0 & 0xFFFFu), f16tof32(w0 >> 16u), f16tof32(w1 & 0xFFFFu));
    dn = float3(f16tof32(w1 >> 16u), f16tof32(w2 & 0xFFFFu), f16tof32(w2 >> 16u));
}

// ---------------------------------------------------------------------------------------------
// Quaternions (x, y, z vector part, w scalar part; Hamilton product)
// ---------------------------------------------------------------------------------------------
public float4 cynsdQuatMul(float4 a, float4 b) {
    return float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                  a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                  a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

public float3 cynsdQuatRotate(float4 q, float3 v) {
    float3 u = q.xyz;
    float3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

public CynsdAffine cynsdAffineFromRT(float4 q, float3 t) {
    float3 c0 = cynsdQuatRotate(q, float3(1.0, 0.0, 0.0));
    float3 c1 = cynsdQuatRotate(q, float3(0.0, 1.0, 0.0));
    float3 c2 = cynsdQuatRotate(q, float3(0.0, 0.0, 1.0));
    CynsdAffine m;
    m.row0 = float4(c0.x, c1.x, c2.x, t.x);
    m.row1 = float4(c0.y, c1.y, c2.y, t.y);
    m.row2 = float4(c0.z, c1.z, c2.z, t.z);
    return m;
}

public CynsdAffine cynsdIdentityAffine() {
    CynsdAffine m;
    m.row0 = float4(1.0, 0.0, 0.0, 0.0);
    m.row1 = float4(0.0, 1.0, 0.0, 0.0);
    m.row2 = float4(0.0, 0.0, 1.0, 0.0);
    return m;
}

public float3 cynsdTransformPoint(CynsdAffine m, float3 p) {
    return float3(dot(m.row0.xyz, p) + m.row0.w, dot(m.row1.xyz, p) + m.row1.w, dot(m.row2.xyz, p) + m.row2.w);
}

public float3 cynsdTransformVector(CynsdAffine m, float3 v) {
    return float3(dot(m.row0.xyz, v), dot(m.row1.xyz, v), dot(m.row2.xyz, v));
}

// normalizeOr of the C++ reference.
public float3 cynsdNormalizeOr(float3 a, float3 fallback) {
    float l2 = dot(a, a);
    if (!(l2 > 1e-30) || isinf(l2) || isnan(l2)) {
        return fallback;
    }
    return a * (1.0 / sqrt(l2));
}

// ---------------------------------------------------------------------------------------------
// Skinning (N influences, 4 or 8): exactly cynsd::vertexTransform.
// ---------------------------------------------------------------------------------------------
public CynsdAffine cynsdBlendLbs<let N : int>(CynsdBone b[N], float w[N]) {
    CynsdAffine r;
    r.row0 = float4(0.0);
    r.row1 = float4(0.0);
    r.row2 = float4(0.0);
    [ForceUnroll]
    for (int k = 0; k < N; ++k) {
        float wk = w[k];
        if (wk != 0.0) {
            r.row0 += wk * b[k].row0;
            r.row1 += wk * b[k].row1;
            r.row2 += wk * b[k].row2;
        }
    }
    return r;
}

public CynsdAffine cynsdBlendDqs<let N : int>(CynsdBone b[N], float w[N]) {
    float4 real = float4(0.0);
    float4 dual = float4(0.0);
    // Signs follow the influence of largest weight (the first one of equals): an influence that does
    // not count must not decide for the others.
    float4 pivot = b[0].real;
    float pivotWeight = w[0];
    [ForceUnroll]
    for (int k = 1; k < N; ++k) {
        if (w[k] > pivotWeight) {
            pivot = b[k].real;
            pivotWeight = w[k];
        }
    }
    [ForceUnroll]
    for (int k = 0; k < N; ++k) {
        float wk = w[k];
        if (wk != 0.0) {
            if (dot(b[k].real, pivot) < 0.0) {
                wk = -wk;
            }
            real += wk * b[k].real;
            dual += wk * b[k].dual;
        }
    }
    float len = sqrt(dot(real, real));
    if (!(len > 1e-20)) {
        return cynsdIdentityAffine();
    }
    float inv = 1.0 / len;
    real *= inv;
    dual *= inv;
    float4 t = 2.0 * cynsdQuatMul(dual, float4(-real.xyz, real.w));
    return cynsdAffineFromRT(real, t.xyz);
}

// b[k] = bone of influence k. The bones of influences without weight are not used.
public CynsdAffine cynsdVertexTransform<let N : int>(uint skinning, CynsdBone b[N], float w[N]) {
    if (skinning == CYNSD_SKIN_DQS) {
        return cynsdBlendDqs<N>(b, w);
    }
    return cynsdBlendLbs<N>(b, w);
}

// The same with the 4 weights in a vector.
public CynsdAffine cynsdBlendLbs(CynsdBone b[4], float4 w) {
    float a[4] = { w.x, w.y, w.z, w.w };
    return cynsdBlendLbs<4>(b, a);
}

public CynsdAffine cynsdBlendDqs(CynsdBone b[4], float4 w) {
    float a[4] = { w.x, w.y, w.z, w.w };
    return cynsdBlendDqs<4>(b, a);
}

public CynsdAffine cynsdVertexTransform(uint skinning, CynsdBone b[4], float4 w) {
    float a[4] = { w.x, w.y, w.z, w.w };
    return cynsdVertexTransform<4>(skinning, b, a);
}

// Bones and weights of one vertex. With 4 influences per vertex the second row is not used.
public struct CynsdSkin {
    public uint4 bones[2];
    public float4 weights[2];
};

// Skin data of a vertex, stored as one row of 4 influences or two (influences 0 to 3, then 4 to 7).
// `influences`: 4 or 8, best a constant or a specialization constant.
public CynsdSkin cynsdLoadSkin(StructuredBuffer<uint4> bones, StructuredBuffer<float4> weights, uint influences,
                               uint vertex) {
    CynsdSkin s;
    if (influences == 8u) {
        s.bones[0] = bones[vertex * 2u];
        s.bones[1] = bones[vertex * 2u + 1u];
        s.weights[0] = weights[vertex * 2u];
        s.weights[1] = weights[vertex * 2u + 1u];
    } else {
        s.bones[0] = bones[vertex];
        s.bones[1] = uint4(0u);
        s.weights[0] = weights[vertex];
        s.weights[1] = float4(0.0);
    }
    return s;
}

// Transform of a vertex in the palette that starts at palette[firstBone].
public CynsdAffine cynsdSkinTransform(uint skinning, uint influences, CynsdSkin s, StructuredBuffer<CynsdBone> palette,
                                      uint firstBone) {
    if (influences == 8u) {
        CynsdBone b[8];
        float w[8];
        [ForceUnroll]
        for (int k = 0; k < 8; ++k) {
            b[k] = palette[firstBone + s.bones[k / 4][k % 4]];
            w[k] = s.weights[k / 4][k % 4];
        }
        return cynsdVertexTransform<8>(skinning, b, w);
    }
    CynsdBone b[4];
    b[0] = palette[firstBone + s.bones[0].x];
    b[1] = palette[firstBone + s.bones[0].y];
    b[2] = palette[firstBone + s.bones[0].z];
    b[3] = palette[firstBone + s.bones[0].w];
    return cynsdVertexTransform(skinning, b, s.weights[0]);
}

// Skinned normal and Gram-Schmidt tangent of corrected rest-space normal / tangent (skinMesh).
public float3 cynsdSkinNormal(CynsdAffine m, float3 restNormal, float3 dn) {
    return cynsdNormalizeOr(cynsdTransformVector(m, restNormal + dn), float3(0.0, 0.0, 1.0));
}

public float3 cynsdSkinTangent(CynsdAffine m, float3 n, float3 restTangent) {
    float3 t = cynsdNormalizeOr(cynsdTransformVector(m, restTangent), float3(0.0, 0.0, 1.0));
    float3 r = t - n * dot(n, t);
    if (dot(r, r) > 1e-8) {
        return cynsdNormalizeOr(r, float3(0.0, 0.0, 1.0));
    }
    float3 a = abs(n.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    return cynsdNormalizeOr(a - n * dot(n, a), float3(0.0, 0.0, 1.0));
}

// ---------------------------------------------------------------------------------------------
// Engine vertex buffer writer (FP32 attributes at byte offsets of an interleaved or planar layout).
// ---------------------------------------------------------------------------------------------
public void cynsdStoreFloat3(RWByteAddressBuffer buf, uint offset, float3 v) {
    buf.Store(offset, asuint(v.x));
    buf.Store(offset + 4u, asuint(v.y));
    buf.Store(offset + 8u, asuint(v.z));
}

public void cynsdStoreFloat4(RWByteAddressBuffer buf, uint offset, float4 v) {
    buf.Store(offset, asuint(v.x));
    buf.Store(offset + 4u, asuint(v.y));
    buf.Store(offset + 8u, asuint(v.z));
    buf.Store(offset + 12u, asuint(v.w));
}

// Moves one vertex with rest-space corrections (dp, dn) by its transform m (cynsdSkinTransform) and
// writes the attributes the layout asks for.
public void cynsdTransformAndStore(
    RWByteAddressBuffer outBuf,
    uint vertexByte,
    uint positionOffset,
    uint normalOffset,
    uint tangentOffset,
    CynsdAffine m,
    float3 restPos,
    float3 restNrm,
    float4 restTan,
    bool hasTangent,
    float3 dp,
    float3 dn)
{
    if (positionOffset != CYNSD_NO_ATTRIBUTE) {
        cynsdStoreFloat3(outBuf, vertexByte + positionOffset, cynsdTransformPoint(m, restPos + dp));
    }
    bool wantTangent = tangentOffset != CYNSD_NO_ATTRIBUTE && hasTangent;
    if (normalOffset != CYNSD_NO_ATTRIBUTE || wantTangent) {
        float3 n = cynsdSkinNormal(m, restNrm, dn);
        if (normalOffset != CYNSD_NO_ATTRIBUTE) {
            cynsdStoreFloat3(outBuf, vertexByte + normalOffset, n);
        }
        if (wantTangent) {
            float3 t = cynsdSkinTangent(m, n, restTan.xyz);
            cynsdStoreFloat4(outBuf, vertexByte + tangentOffset, float4(t, restTan.w));
        }
    }
}

// The same from the 4 bones of the vertex.
public void cynsdSkinAndStore(
    RWByteAddressBuffer outBuf,
    uint vertexByte,
    uint positionOffset,
    uint normalOffset,
    uint tangentOffset,
    uint skinning,
    CynsdBone b[4],
    float4 w,
    float3 restPos,
    float3 restNrm,
    float4 restTan,
    bool hasTangent,
    float3 dp,
    float3 dn)
{
    cynsdTransformAndStore(outBuf, vertexByte, positionOffset, normalOffset, tangentOffset,
                           cynsdVertexTransform(skinning, b, w), restPos, restNrm, restTan, hasTangent, dp, dn);
}
