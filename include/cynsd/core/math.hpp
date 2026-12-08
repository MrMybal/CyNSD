// Copyright (c) 2026 CyNSD Contributors
// SPDX-License-Identifier: MIT
//
// Small inline math library (vectors, quaternions, 3x4 affine matrices, dual quaternions, 6D
// rotation features). The same formulas are mirrored in shaders/public/cynsd.slang.

#pragma once

#include "cynsd/core/types.hpp"

#include <algorithm>
#include <cmath>

namespace cynsd {

inline constexpr float kPi = 3.14159265358979323846f;

// ---------------------------------------------------------------------------------------------
// Vec3
// ---------------------------------------------------------------------------------------------
[[nodiscard]] constexpr Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a) noexcept { return {-a.x, -a.y, -a.z}; }
[[nodiscard]] constexpr Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 a) noexcept { return {a.x * s, a.y * s, a.z * s}; }
constexpr Vec3& operator+=(Vec3& a, Vec3 b) noexcept { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
constexpr Vec3& operator-=(Vec3& a, Vec3 b) noexcept { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
constexpr Vec3& operator*=(Vec3& a, float s) noexcept { a.x *= s; a.y *= s; a.z *= s; return a; }

[[nodiscard]] constexpr float dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float length(Vec3 a) noexcept { return std::sqrt(dot(a, a)); }
[[nodiscard]] inline Vec3 normalizeOr(Vec3 a, Vec3 fallback) noexcept {
    const float l2 = dot(a, a);
    if (!(l2 > 1e-30f) || !std::isfinite(l2)) {
        return fallback;
    }
    return a * (1.0f / std::sqrt(l2));
}
[[nodiscard]] inline Vec3 normalize(Vec3 a) noexcept { return normalizeOr(a, Vec3{0.0f, 0.0f, 1.0f}); }
[[nodiscard]] inline float distance(Vec3 a, Vec3 b) noexcept { return length(a - b); }

// ---------------------------------------------------------------------------------------------
// Quaternions (Hamilton product, unit quaternions for rotations)
// ---------------------------------------------------------------------------------------------
[[nodiscard]] constexpr Quat operator*(Quat a, Quat b) noexcept {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
[[nodiscard]] constexpr Quat conjugate(Quat q) noexcept { return {-q.x, -q.y, -q.z, q.w}; }
[[nodiscard]] constexpr float dot(Quat a, Quat b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
[[nodiscard]] constexpr Quat scale(Quat q, float s) noexcept { return {q.x * s, q.y * s, q.z * s, q.w * s}; }
[[nodiscard]] constexpr Quat add(Quat a, Quat b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }

[[nodiscard]] inline Quat normalize(Quat q) noexcept {
    const float l2 = dot(q, q);
    if (!(l2 > 1e-30f) || !std::isfinite(l2)) {
        return Quat{};
    }
    return scale(q, 1.0f / std::sqrt(l2));
}

// Hemisphere normalization: w >= 0 (q and -q are the same rotation).
[[nodiscard]] inline Quat canonicalize(Quat q) noexcept { return q.w < 0.0f ? scale(q, -1.0f) : q; }

[[nodiscard]] inline Quat quatFromAxisAngle(Vec3 axis, float angleRad) noexcept {
    const Vec3 a = normalize(axis);
    const float s = std::sin(0.5f * angleRad);
    return {a.x * s, a.y * s, a.z * s, std::cos(0.5f * angleRad)};
}

[[nodiscard]] constexpr Vec3 rotate(Quat q, Vec3 v) noexcept {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = 2.0f * cross(u, v);
    return v + q.w * t + cross(u, t);
}

[[nodiscard]] inline Quat slerp(Quat a, Quat b, float t) noexcept {
    float c = dot(a, b);
    if (c < 0.0f) {
        b = scale(b, -1.0f);
        c = -c;
    }
    if (c > 0.9995f) {
        return normalize(add(scale(a, 1.0f - t), scale(b, t)));
    }
    const float theta = std::acos(std::clamp(c, -1.0f, 1.0f));
    const float s = std::sin(theta);
    const float wa = std::sin((1.0f - t) * theta) / s;
    const float wb = std::sin(t * theta) / s;
    return normalize(add(scale(a, wa), scale(b, wb)));
}

// Smallest rotation taking unit vector `from` onto unit vector `to`.
[[nodiscard]] inline Quat quatFromTo(Vec3 from, Vec3 to) noexcept {
    const float c = dot(from, to);
    if (c < -0.999999f) {
        Vec3 axis = cross(Vec3{1.0f, 0.0f, 0.0f}, from);
        if (dot(axis, axis) < 1e-8f) {
            axis = cross(Vec3{0.0f, 1.0f, 0.0f}, from);
        }
        return quatFromAxisAngle(axis, kPi);
    }
    const Vec3 a = cross(from, to);
    return normalize(Quat{a.x, a.y, a.z, 1.0f + c});
}

// Twist of q around unit axis (swing-twist decomposition: q = swing * twist).
[[nodiscard]] inline Quat twistAround(Quat q, Vec3 axis) noexcept {
    const Vec3 v{q.x, q.y, q.z};
    const Vec3 p = axis * dot(v, axis);
    const Quat t{p.x, p.y, p.z, q.w};
    const float l2 = dot(t, t);
    if (l2 < 1e-12f) {
        return Quat{};
    }
    return normalize(t);
}

// Signed angle of a twist quaternion around `axis`, in (-pi, pi].
[[nodiscard]] inline float twistAngle(Quat twist, Vec3 axis) noexcept {
    Quat t = canonicalize(twist);
    const float s = dot(Vec3{t.x, t.y, t.z}, axis);
    return 2.0f * std::atan2(s, t.w);
}

// Rotation matrix columns (R e_x, R e_y, R e_z).
struct Mat3Cols {
    Vec3 c0;
    Vec3 c1;
    Vec3 c2;
};

[[nodiscard]] constexpr Mat3Cols quatToColumns(Quat q) noexcept {
    return {rotate(q, Vec3{1.0f, 0.0f, 0.0f}), rotate(q, Vec3{0.0f, 1.0f, 0.0f}), rotate(q, Vec3{0.0f, 0.0f, 1.0f})};
}

// Rotation matrix (rows r[i][j]) -> unit quaternion (Shepperd's method).
[[nodiscard]] inline Quat quatFromRotationRows(const float r[3][3]) noexcept {
    const float trace = r[0][0] + r[1][1] + r[2][2];
    Quat q{};
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (r[2][1] - r[1][2]) / s;
        q.y = (r[0][2] - r[2][0]) / s;
        q.z = (r[1][0] - r[0][1]) / s;
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        const float s = std::sqrt(1.0f + r[0][0] - r[1][1] - r[2][2]) * 2.0f;
        q.w = (r[2][1] - r[1][2]) / s;
        q.x = 0.25f * s;
        q.y = (r[0][1] + r[1][0]) / s;
        q.z = (r[0][2] + r[2][0]) / s;
    } else if (r[1][1] > r[2][2]) {
        const float s = std::sqrt(1.0f + r[1][1] - r[0][0] - r[2][2]) * 2.0f;
        q.w = (r[0][2] - r[2][0]) / s;
        q.x = (r[0][1] + r[1][0]) / s;
        q.y = 0.25f * s;
        q.z = (r[1][2] + r[2][1]) / s;
    } else {
        const float s = std::sqrt(1.0f + r[2][2] - r[0][0] - r[1][1]) * 2.0f;
        q.w = (r[1][0] - r[0][1]) / s;
        q.x = (r[0][2] + r[2][0]) / s;
        q.y = (r[1][2] + r[2][1]) / s;
        q.z = 0.25f * s;
    }
    return normalize(q);
}

// ---------------------------------------------------------------------------------------------
// 3x4 affine matrices
// ---------------------------------------------------------------------------------------------
[[nodiscard]] constexpr Mat3x4 identityMat3x4() noexcept { return Mat3x4{}; }

[[nodiscard]] constexpr Mat3x4 mat3x4FromRT(Quat q, Vec3 t) noexcept {
    const Mat3Cols c = quatToColumns(q);
    Mat3x4 m{};
    m.m[0][0] = c.c0.x; m.m[0][1] = c.c1.x; m.m[0][2] = c.c2.x; m.m[0][3] = t.x;
    m.m[1][0] = c.c0.y; m.m[1][1] = c.c1.y; m.m[1][2] = c.c2.y; m.m[1][3] = t.y;
    m.m[2][0] = c.c0.z; m.m[2][1] = c.c1.z; m.m[2][2] = c.c2.z; m.m[2][3] = t.z;
    return m;
}

[[nodiscard]] constexpr Vec3 transformPoint(const Mat3x4& m, Vec3 p) noexcept {
    return {m.m[0][0] * p.x + m.m[0][1] * p.y + m.m[0][2] * p.z + m.m[0][3],
            m.m[1][0] * p.x + m.m[1][1] * p.y + m.m[1][2] * p.z + m.m[1][3],
            m.m[2][0] * p.x + m.m[2][1] * p.y + m.m[2][2] * p.z + m.m[2][3]};
}

[[nodiscard]] constexpr Vec3 transformVector(const Mat3x4& m, Vec3 v) noexcept {
    return {m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z,
            m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
            m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z};
}

// a * b (b applied first).
[[nodiscard]] constexpr Mat3x4 operator*(const Mat3x4& a, const Mat3x4& b) noexcept {
    Mat3x4 r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = (j == 3) ? a.m[i][3] : 0.0f;
            for (int k = 0; k < 3; ++k) {
                s += a.m[i][k] * b.m[k][j];
            }
            r.m[i][j] = s;
        }
    }
    return r;
}

// General affine inverse (3x3 inverse by cofactors). Returns identity for a singular matrix.
[[nodiscard]] inline Mat3x4 inverseAffine(const Mat3x4& a) noexcept {
    const float (&m)[3][4] = a.m;
    const float c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    const float c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    const float c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const float det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if (!(std::fabs(det) > 1e-20f)) {
        return Mat3x4{};
    }
    const float inv = 1.0f / det;
    Mat3x4 r{};
    r.m[0][0] = c00 * inv;
    r.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv;
    r.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv;
    r.m[1][0] = c01 * inv;
    r.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv;
    r.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv;
    r.m[2][0] = c02 * inv;
    r.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv;
    r.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv;
    const Vec3 t{m[0][3], m[1][3], m[2][3]};
    for (int i = 0; i < 3; ++i) {
        r.m[i][3] = -(r.m[i][0] * t.x + r.m[i][1] * t.y + r.m[i][2] * t.z);
    }
    return r;
}

// Rotation part of a rigid matrix as a quaternion (the matrix is assumed orthonormal).
[[nodiscard]] inline Quat rotationOf(const Mat3x4& m) noexcept {
    const float r[3][3] = {{m.m[0][0], m.m[0][1], m.m[0][2]},
                           {m.m[1][0], m.m[1][1], m.m[1][2]},
                           {m.m[2][0], m.m[2][1], m.m[2][2]}};
    return quatFromRotationRows(r);
}

[[nodiscard]] constexpr Vec3 translationOf(const Mat3x4& m) noexcept { return {m.m[0][3], m.m[1][3], m.m[2][3]}; }

// ---------------------------------------------------------------------------------------------
// Dual quaternions (rigid transforms)
// ---------------------------------------------------------------------------------------------
[[nodiscard]] constexpr DualQuat dualQuatFromRT(Quat q, Vec3 t) noexcept {
    const Quat tq{t.x, t.y, t.z, 0.0f};
    return DualQuat{q, scale(tq * q, 0.5f)};
}

[[nodiscard]] inline DualQuat dualQuatFromMat3x4(const Mat3x4& m) noexcept {
    return dualQuatFromRT(canonicalize(rotationOf(m)), translationOf(m));
}

[[nodiscard]] constexpr Vec3 dualQuatTranslation(const DualQuat& d) noexcept {
    const Quat t = scale(d.dual * conjugate(d.real), 2.0f);
    return {t.x, t.y, t.z};
}

// ---------------------------------------------------------------------------------------------
// 6D rotation features (Zhou et al. continuity representation): first two columns of R, minus
// identity so that the rest pose maps to the zero vector.
// ---------------------------------------------------------------------------------------------
inline constexpr uint32_t kFeaturesPerBone = 6u;

inline void rotationTo6D(Quat q, float out[6]) noexcept {
    const Vec3 c0 = rotate(q, Vec3{1.0f, 0.0f, 0.0f});
    const Vec3 c1 = rotate(q, Vec3{0.0f, 1.0f, 0.0f});
    out[0] = c0.x - 1.0f;
    out[1] = c0.y;
    out[2] = c0.z;
    out[3] = c1.x;
    out[4] = c1.y - 1.0f;
    out[5] = c1.z;
}

[[nodiscard]] inline float smoothstep01(float t) noexcept {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace cynsd
