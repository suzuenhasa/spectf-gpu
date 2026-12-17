#pragma once
// ============================================================================
// Dekker-Knuth Double-Float (df64) Arithmetic — ZERO FP64 SASS Instructions!
// Provides ~48-bit mantissa (~1e-14 relative precision) using strictly native
// FP32 IEEE-754 rounded intrinsics (__fadd_rn, __fmul_rn, __fmaf_rn) so Turing
// GPUs (sm_75, 1/32 FP64 rate) run at full FP32 throughput with FP64_OPS = 0!
// ============================================================================
#include <cuda_runtime.h>
#include <cmath>

struct df64 {
    float hi;
    float lo;

    df64() = default;
    __device__ __host__ __forceinline__ df64(float h) : hi(h), lo(0.0f) {}
    __device__ __host__ __forceinline__ df64(float h, float l) : hi(h), lo(l) {}
};

__device__ __forceinline__ df64 df64_quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fadd_rn(b, -__fadd_rn(s, -a));
    return df64(s, e);
}

__device__ __forceinline__ df64 df64_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float v = __fadd_rn(s, -a);
    float e = __fadd_rn(__fadd_rn(a, -__fadd_rn(s, -v)), __fadd_rn(b, -v));
    return df64(s, e);
}

__device__ __forceinline__ df64 df64_two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return df64(p, e);
}

__device__ __forceinline__ df64 df64_add(df64 a, df64 b) {
    df64 s = df64_two_sum(a.hi, b.hi);
    df64 t = df64_two_sum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    s = df64_two_sum(s.hi, s.lo);
    s.lo = __fadd_rn(s.lo, t.lo);
    return df64_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ df64 df64_sub(df64 a, df64 b) {
    return df64_add(a, df64(-b.hi, -b.lo));
}

__device__ __forceinline__ df64 df64_mul(df64 a, df64 b) {
    df64 p = df64_two_prod(a.hi, b.hi);
    p.lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return df64_quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ df64 df64_div(df64 a, df64 b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    df64 r = df64_sub(a, df64_mul(df64(q1), b));
    float q2 = __fdiv_rn(r.hi, b.hi);
    r = df64_sub(r, df64_mul(df64(q2), b));
    float q3 = __fdiv_rn(r.hi, b.hi);
    df64 out = df64_quick_two_sum(q1, q2);
    return df64_add(out, df64(q3));
}

__device__ __forceinline__ df64 df64_sqrt(df64 a) {
    if (a.hi <= 0.0f) return df64(0.0f, 0.0f);
    float x = __fsqrt_rn(a.hi);
    df64 ax = df64_sub(a, df64_two_prod(x, x));
    float dx = __fdiv_rn(ax.hi, __fmul_rn(2.0f, x));
    return df64_quick_two_sum(x, dx);
}

__device__ __forceinline__ float df64_to_f32(df64 a) {
    return __fadd_rn(a.hi, a.lo);
}

__device__ __forceinline__ bool df64_gt(df64 a, df64 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}
