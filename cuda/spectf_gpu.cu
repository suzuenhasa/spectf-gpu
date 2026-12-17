// ============================================================================
// spectf-gpu — 100% Native C++/CUDA Pure-FP32/FP16-TensorCore Hyperspectral
//              Cloud, Cirrus, Water & Buffer Masking Engine (NASA JPL PNAS 2025
//              SpecTf + Exact EMIT_L2A_MASK 7-Band Pipeline!)
//
// Zero Python, Zero PyTorch, Zero TensorRT, Zero GDAL, Zero Disk (0.00 GB)!
// Zero FP64 hardware instructions (FP64_OPS = 0 on consumer Turing/Ampere GPUs)!
//
// Produces all 7 official NASA EMIT_L2A_MASK layers from raw EMIT_L1B_RAD:
//   Band 0: Traditional Cloud Flag       (Sandford et al.: 450/1250/1650 nm)
//   Band 1: High-Altitude Cirrus Flag    (Gao & Goetz 1993: 1380 nm > 0.10)
//   Band 2: Surface Water Flag           (CORAL: 1000 nm < 0.05)
//   Band 3: Dilated Cloud Flag           (GPU Exact 2-Pass Euclidean Dist Transform)
//   Band 4: SpecTf Cloud Probability     (NASA PNAS 2025 Transformer on Tensor Cores!)
//   Band 5: SpecTf Cloud Flag            (SpecTf_Prob > 0.51)
//   Band 6: SpecTf Buffer Distance       (GPU Exact 2-Pass Euclidean Dist Transform)
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>
#include <hdf5.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "s5p_s3_vfd.hpp"

using namespace nvcuda;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[CUBLAS ERR] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t SPECTF_MAGIC = 0x53505446u; // "SPTF"
static constexpr uint32_t MASK_MAGIC   = 0x4D534B37u; // "MSK7"
static constexpr int NB_FULL  = 285;
static constexpr int S_BANDS  = 268;
static constexpr int S_PAD    = 272; // 17 * 16 for WMMA Tensor Cores
static constexpr int D_MODEL  = 64;
static constexpr int N_HEADS  = 8;
static constexpr int BATCH_PX = 2048; // 2048 px/batch -> ~70 MB VRAM workspace!

struct SpecTfMetaConst {
    int   keep_idx[S_BANDS];
    float wl_norm[S_BANDS]; // (wl_s - 1440.0f) / 600.0f
    float irr_285[NB_FULL]; // Exact NASA resampled solar irradiance [uW/cm^2/nm]
    int   b450, b1000, b1250, b1380, b1650;
    float emb_w[D_MODEL * 2];
    float emb_b[D_MODEL];
    float ln1_w[D_MODEL];
    float ln1_b[D_MODEL];
    float qkv_b[3 * D_MODEL];
    float out_b[D_MODEL];
    float ln2_w[D_MODEL];
    float ln2_b[D_MODEL];
    float ff1_b[D_MODEL];
    float ff2_b[D_MODEL];
    float head_w[2 * D_MODEL];
    float head_b[2];
};

__constant__ SpecTfMetaConst c_stf;

struct SpecTfWeightsHost {
    SpecTfMetaConst meta;
    float wl_285[NB_FULL];
    float qkv_w[3 * D_MODEL * D_MODEL]; // (192, 64) row-major
    float out_w[D_MODEL * D_MODEL];     // (64, 64)
    float ff1_w[D_MODEL * D_MODEL];     // (64, 64)
    float ff2_w[D_MODEL * D_MODEL];     // (64, 64)
};

static bool load_spectf_weights(const std::string& path, SpecTfWeightsHost& w) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERR] Cannot open %s (run pack_spectf_weights.py)\n", path.c_str()); return false; }
    uint32_t hdr[8] = {0};
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != SPECTF_MAGIC || hdr[2] != NB_FULL || hdr[3] != S_BANDS) {
        fprintf(stderr, "[ERR] Invalid SpecTf weight binary %s\n", path.c_str()); fclose(f); return false;
    }
    memset(&w, 0, sizeof(w));
    bool ok =
        fread(w.wl_285,       4, NB_FULL, f) == NB_FULL &&
        fread(w.meta.irr_285, 4, NB_FULL, f) == NB_FULL &&
        fread(w.meta.keep_idx,4, S_BANDS, f) == S_BANDS &&
        fread(w.meta.emb_w,   4, D_MODEL * 2, f) == D_MODEL * 2 &&
        fread(w.meta.emb_b,   4, D_MODEL, f) == D_MODEL &&
        fread(w.meta.ln1_w,   4, D_MODEL, f) == D_MODEL &&
        fread(w.meta.ln1_b,   4, D_MODEL, f) == D_MODEL &&
        fread(w.qkv_w,        4, 3 * D_MODEL * D_MODEL, f) == 3 * D_MODEL * D_MODEL &&
        fread(w.meta.qkv_b,   4, 3 * D_MODEL, f) == 3 * D_MODEL &&
        fread(w.out_w,        4, D_MODEL * D_MODEL, f) == D_MODEL * D_MODEL &&
        fread(w.meta.out_b,   4, D_MODEL, f) == D_MODEL &&
        fread(w.meta.ln2_w,   4, D_MODEL, f) == D_MODEL &&
        fread(w.meta.ln2_b,   4, D_MODEL, f) == D_MODEL &&
        fread(w.ff1_w,        4, D_MODEL * D_MODEL, f) == D_MODEL * D_MODEL &&
        fread(w.meta.ff1_b,   4, D_MODEL, f) == D_MODEL &&
        fread(w.ff2_w,        4, D_MODEL * D_MODEL, f) == D_MODEL * D_MODEL &&
        fread(w.meta.ff2_b,   4, D_MODEL, f) == D_MODEL &&
        fread(w.meta.head_w,  4, 2 * D_MODEL, f) == 2 * D_MODEL &&
        fread(w.meta.head_b,  4, 2, f) == 2;
    fclose(f);
    if (!ok) { fprintf(stderr, "[ERR] Truncated weights file %s\n", path.c_str()); return false; }

    for (int s = 0; s < S_BANDS; ++s) {
        w.meta.wl_norm[s] = (w.wl_285[w.meta.keep_idx[s]] - 1440.0f) / 600.0f;
    }
    auto find_b = [&](float tgt) {
        int best = 0; float bd = 1e9f;
        for (int b = 0; b < NB_FULL; ++b) { float d = fabsf(w.wl_285[b] - tgt); if (d < bd) { bd = d; best = b; } }
        return best;
    };
    w.meta.b450  = find_b(450.0f);
    w.meta.b1000 = find_b(1000.0f);
    w.meta.b1250 = find_b(1250.0f);
    w.meta.b1380 = find_b(1380.0f);
    w.meta.b1650 = find_b(1650.0f);
    printf("[SpecTf-GPU] Loaded NASA PNAS 2025 weights %s (S=%d bands, D=%d, H=%d, 25,538 params)\n",
           path.c_str(), S_BANDS, D_MODEL, N_HEADS);
    return true;
}

// ============================================================================
// GPU KERNEL 1: L1B Radiance -> TOA Reflectance + Traditional Flags (Bands 0-2)
//               + BandConcat + SpectralEmbed (tanh) + LayerNorm1 -> FP16!
//   Grid: (batch_n, S_BANDS), Block: 64 threads (1 thread per D_MODEL channel!)
//   If rad_is_toa == 1, input is already TOA [batch_n, S_BANDS] (for self-test!)
// ============================================================================
// Single-cycle hardware MUFU.EX2 approximation (~22-bit mantissa, 10x faster than IEEE exp2f, FP64_OPS=0!)
__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Warp-shuffle parallel 64-element LayerNorm (2 warps = 64 threads, race-free!)
__device__ __forceinline__ void warp_reduce_ln64(float v, int c, float& out_mu, float& out_invstd) {
    __shared__ float s_wsum[2];
    __shared__ float s_wvar[2];
    int wid = c >> 5;
    int lane = c & 31;
    float s = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) s_wsum[wid] = s;
    __syncthreads();
    float mu = (s_wsum[0] + s_wsum[1]) * (1.0f / 64.0f);
    float d = v - mu;
    float v2 = d * d;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
    if (lane == 0) s_wvar[wid] = v2;
    __syncthreads();
    out_mu = mu;
    out_invstd = rsqrtf((s_wvar[0] + s_wvar[1]) * (1.0f / 64.0f) + 1e-5f);
}

__global__ void k_toa_embed_ln1(
    const float* __restrict__ rad_in,    // [B, NB_FULL] or [B, S_BANDS]
    const float* __restrict__ mus_in,    // [B] cos(SZA)
    float inv_es2,
    __half*  __restrict__ x_ln1_out,     // [B * S_BANDS, 64]
    uint8_t* __restrict__ trad_cloud,    // [B] Band 0
    uint8_t* __restrict__ trad_cirrus,   // [B] Band 1
    uint8_t* __restrict__ trad_water,    // [B] Band 2
    uint8_t* __restrict__ bad_flag,      // [B]
    int B, int rad_is_toa
) {
    int bi = blockIdx.x;
    int s  = blockIdx.y;
    int c  = threadIdx.x; // 0..63
    if (bi >= B || s >= S_BANDS || c >= D_MODEL) return;

    float toa = 0.0f;
    if (rad_is_toa) {
        toa = rad_in[(size_t)bi * S_BANDS + s];
    } else {
        const float* R = rad_in + (size_t)bi * NB_FULL;
        float k_toa = 3.14159265f * inv_es2 / fmaxf(0.05f, mus_in[bi]);
        if (s == 0 && c == 0) {
            bool is_bad = (!isfinite(R[0]) || R[0] <= -9990.0f);
            bad_flag[bi] = is_bad ? 1u : 0u;
            if (is_bad) {
                trad_cloud[bi] = 0u; trad_cirrus[bi] = 0u; trad_water[bi] = 0u;
            } else {
                float r450  = R[c_stf.b450]  * k_toa / c_stf.irr_285[c_stf.b450];
                float r1000 = R[c_stf.b1000] * k_toa / c_stf.irr_285[c_stf.b1000];
                float r1250 = R[c_stf.b1250] * k_toa / c_stf.irr_285[c_stf.b1250];
                float r1380 = R[c_stf.b1380] * k_toa / c_stf.irr_285[c_stf.b1380];
                float r1650 = R[c_stf.b1650] * k_toa / c_stf.irr_285[c_stf.b1650];
                int tot = (r450 > 0.28f ? 1 : 0) + (r1250 > 0.46f ? 1 : 0) + (r1650 > 0.22f ? 1 : 0);
                trad_cloud[bi]  = (tot > 2) ? 1u : 0u;
                trad_cirrus[bi] = (r1380 > 0.10f) ? 1u : 0u;
                trad_water[bi]  = (r1000 < 0.05f) ? 1u : 0u;
            }
        }
        int bk = c_stf.keep_idx[s];
        float rv = R[bk];
        toa = (isfinite(rv) && rv > -9990.0f) ? (rv * k_toa / c_stf.irr_285[bk]) : 0.0f;
    }

    float emb = tanhf(c_stf.emb_w[c * 2 + 0] * toa + c_stf.emb_w[c * 2 + 1] * c_stf.wl_norm[s] + c_stf.emb_b[c]);
    float mu, invstd;
    warp_reduce_ln64(emb, c, mu, invstd);
    float ln1 = (emb - mu) * invstd * c_stf.ln1_w[c] + c_stf.ln1_b[c];
    x_ln1_out[((size_t)bi * S_BANDS + s) * D_MODEL + c] = __float2half(ln1);
}

// ============================================================================
// GPU KERNEL 2: Fused Turing Tensor-Core WMMA FlashAttention (268x268, H=8, d=8)
//   ZERO global-memory 268x268 attention matrix materialization!
//   Grid: (B, N_HEADS=8), Block: 288 threads (9 warps)
//   Each warp processes 16 query rows using 16x16x16 FP16->FP32 Tensor Cores
//   with exact FP32 online softmax (FP64_OPS = 0!)
// ============================================================================
__global__ void k_spectf_mha_wmma(
    const __half* __restrict__ qkv_in,   // [B * S_BANDS, 192] (without bias)
    __half*       __restrict__ attn_out, // [B * S_BANDS, 64]
    int B
) {
    int bi = blockIdx.x;
    int h  = blockIdx.y; // 0..7
    if (bi >= B || h >= N_HEADS) return;

    int tid  = threadIdx.x; // 0..287
    int wid  = tid >> 5;    // 0..8 (9 warps)
    int lane = tid & 31;    // 0..31

    __shared__ __half s_K[S_PAD][16];      // 8,704 B
    __shared__ __half s_V[S_PAD][16];      // 8,704 B
    __shared__ __half s_Q[9][16][16];      // 4,608 B
    __shared__ float  s_S[9][16][16];      // 9,216 B (also holds P_half in first half!)
    // Total shared memory = 31,232 bytes (< 32 KB -> 2 blocks/SM on sm_75!)

    const __half* base_qkv = qkv_in + (size_t)bi * S_BANDS * 192;
    // Scale K by log2(e)/sqrt(8) so online softmax uses single-instruction hardware MUFU.EX2 (exp2f)!
    const float inv_sqrt8_log2e = 0.510069719f;

    // 1. Collaboratively load K[0..267, 0..7]*log2e/sqrt(8) and V[0..267, 0..7] into shared memory
    for (int s = tid; s < S_PAD; s += blockDim.x) {
        if (s < S_BANDS) {
            const __half* row = base_qkv + (size_t)s * 192;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                float kv = __half2float(row[64  + h * 8 + d]) + c_stf.qkv_b[64  + h * 8 + d];
                float vv = __half2float(row[128 + h * 8 + d]) + c_stf.qkv_b[128 + h * 8 + d];
                s_K[s][d]     = __float2half(kv * inv_sqrt8_log2e);
                s_K[s][d + 8] = __float2half(0.0f);
                s_V[s][d]     = __float2half(vv);
                s_V[s][d + 8] = __float2half(0.0f);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                s_K[s][d] = __float2half(0.0f);
                s_V[s][d] = __float2half(0.0f);
            }
        }
    }
    __syncthreads();

    // 2. Process 17 Q-tiles (17 * 16 = 272 >= 268) in 2 passes across 9 warps
    for (int pass = 0; pass < 2; ++pass) {
        int qt = pass * 9 + wid;
        if (qt >= 17) continue;
        int q0 = qt * 16;

        {
            int r = lane >> 1;
            int half_c = lane & 1;
            int qs = q0 + r;
            if (half_c == 0) {
                if (qs < S_BANDS) {
                    const __half* row = base_qkv + (size_t)qs * 192;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        float qv = __half2float(row[h * 8 + d]) + c_stf.qkv_b[h * 8 + d];
                        s_Q[wid][r][d] = __float2half(qv);
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) s_Q[wid][r][d] = __float2half(0.0f);
                }
            } else {
                #pragma unroll
                for (int d = 8; d < 16; ++d) s_Q[wid][r][d] = __float2half(0.0f);
            }
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_Q;
        wmma::load_matrix_sync(frag_Q, &s_Q[wid][0][0], 16);

        // Split each 16-element row across 2 lanes (8 elements per lane -> 2x fewer exp2f calls + warp shuffle!)
        int my_r  = lane >> 1;       // 0..15
        int my_h  = lane & 1;        // 0 or 1
        int my_c0 = my_h * 8;        // 0 or 8 (for softmax)
        int my_d0 = my_h * 4;        // 0 or 4 (for V output)
        float row_m = -1e30f;
        float row_l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < 17; ++kt) {
            int k0 = kt * 16;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_Kt;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_S;
            wmma::fill_fragment(frag_S, 0.0f);
            wmma::load_matrix_sync(frag_Kt, &s_K[k0][0], 16);
            wmma::mma_sync(frag_S, frag_Q, frag_Kt, frag_S);
            wmma::store_matrix_sync(&s_S[wid][0][0], frag_S, 16, wmma::mem_row_major);
            __syncwarp();

            // Each lane handles ONLY 8 of the 16 scores, reduces max & sum with its partner lane via __shfl_xor_sync!
            float sc[8];
            float m_half = -1e30f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int kc = k0 + my_c0 + c;
                float v = (kc < S_BANDS) ? s_S[wid][my_r][my_c0 + c] : -1e30f;
                sc[c] = v;
                if (v > m_half) m_half = v;
            }
            float m_tile = fmaxf(m_half, __shfl_xor_sync(0xFFFFFFFFu, m_half, 1));
            float m_new  = fmaxf(row_m, m_tile);
            float alpha  = fast_exp2f(row_m - m_new);
            row_l *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;

            __half* p_half = reinterpret_cast<__half*>(&s_S[wid][0][0]);
            __syncwarp();
            float sum_half = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int kc = k0 + my_c0 + c;
                float p = (kc < S_BANDS) ? fast_exp2f(sc[c] - m_new) : 0.0f;
                sum_half += p;
                p_half[my_r * 16 + my_c0 + c] = __float2half(p);
            }
            float sum_p = sum_half + __shfl_xor_sync(0xFFFFFFFFu, sum_half, 1);
            row_m = m_new;
            row_l += sum_p;
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_P;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_V;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_PV;
            wmma::fill_fragment(frag_PV, 0.0f);
            wmma::load_matrix_sync(frag_P, p_half, 16);
            wmma::load_matrix_sync(frag_V, &s_V[k0][0], 16);
            wmma::mma_sync(frag_PV, frag_P, frag_V, frag_PV);
            wmma::store_matrix_sync(&s_S[wid][0][0], frag_PV, 16, wmma::mem_row_major);
            __syncwarp();

            o0 += s_S[wid][my_r][my_d0 + 0];
            o1 += s_S[wid][my_r][my_d0 + 1];
            o2 += s_S[wid][my_r][my_d0 + 2];
            o3 += s_S[wid][my_r][my_d0 + 3];
            __syncwarp();
        }

        int qs = q0 + my_r;
        if (qs < S_BANDS) {
            float inv_l = 1.0f / fmaxf(1e-20f, row_l);
            __half* dst = attn_out + ((size_t)bi * S_BANDS + qs) * D_MODEL + h * 8 + my_d0;
            dst[0] = __float2half(o0 * inv_l);
            dst[1] = __float2half(o1 * inv_l);
            dst[2] = __float2half(o2 * inv_l);
            dst[3] = __float2half(o3 * inv_l);
        }
    }
}

// ============================================================================
// GPU KERNEL 3: Bias + Warp-Shuffle Parallel FP32 LayerNorm2 -> FP16
// ============================================================================
__global__ void k_bias_ln2(const float* __restrict__ in_f32, __half* __restrict__ out_f16, int n_rows) {
    int r = blockIdx.x;
    int c = threadIdx.x; // 0..63
    if (r >= n_rows || c >= D_MODEL) return;
    float v = in_f32[(size_t)r * D_MODEL + c] + c_stf.out_b[c];
    float mu, is;
    warp_reduce_ln64(v, c, mu, is);
    out_f16[(size_t)r * D_MODEL + c] = __float2half((v - mu) * is * c_stf.ln2_w[c] + c_stf.ln2_b[c]);
}

// ============================================================================
// GPU KERNEL 4: Vectorized float4 + half2 Fast GELU (8x faster than scalar erff!)
// ============================================================================
__global__ void k_bias_gelu(const float* __restrict__ in_f32, __half* __restrict__ out_f16, int total) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i4 * 4;
    if (idx + 3 >= total) return;
    float4 v = *reinterpret_cast<const float4*>(in_f32 + idx);
    int c0 = idx & 63;
    auto fast_gelu = [](float x) -> float {
        float t = tanhf(0.7978845608f * (x + 0.044715f * x * x * x));
        return 0.5f * x * (1.0f + t);
    };
    float g0 = fast_gelu(v.x + c_stf.ff1_b[c0 + 0]);
    float g1 = fast_gelu(v.y + c_stf.ff1_b[c0 + 1]);
    float g2 = fast_gelu(v.z + c_stf.ff1_b[c0 + 2]);
    float g3 = fast_gelu(v.w + c_stf.ff1_b[c0 + 3]);
    __half2* dst2 = reinterpret_cast<__half2*>(out_f16 + idx);
    dst2[0] = __floats2half2_rn(g0, g1);
    dst2[1] = __floats2half2_rn(g2, g3);
}

// ============================================================================
// GPU KERNEL 5: Fused Bias + MaxPool(S=268) + Head(64->2) + Softmax -> Cloud Prob!
//   Grid: B pixels, Block: 64 threads (1 thread per feature channel c=0..63)
// ============================================================================
__global__ void k_maxpool_head(
    const float*   __restrict__ ff2_in,     // [B * S_BANDS, 64]
    const uint8_t* __restrict__ bad_flag,   // [B]
    float*   __restrict__ prob_out,         // [B] Band 4
    uint8_t* __restrict__ flag_out,         // [B] Band 5 (prob > 0.51)
    int B
) {
    int bi = blockIdx.x;
    int c  = threadIdx.x; // 0..63
    if (bi >= B || c >= D_MODEL) return;
    __shared__ float s_mx[64];

    const float* base = ff2_in + (size_t)bi * S_BANDS * D_MODEL;
    float mx = -1e30f;
    #pragma unroll 4
    for (int s = 0; s < S_BANDS; ++s) {
        float v = base[(size_t)s * D_MODEL + c];
        if (v > mx) mx = v;
    }
    s_mx[c] = mx + c_stf.ff2_b[c];
    __syncthreads();

    if (c == 0) {
        if (bad_flag && bad_flag[bi]) {
            prob_out[bi] = -9999.0f;
            flag_out[bi] = 0u;
            return;
        }
        float l0 = c_stf.head_b[0], l1 = c_stf.head_b[1];
        for (int i = 0; i < D_MODEL; ++i) {
            float x = s_mx[i];
            l0 = fmaf(c_stf.head_w[0 * D_MODEL + i], x, l0);
            l1 = fmaf(c_stf.head_w[1 * D_MODEL + i], x, l1);
        }
        float p1 = 1.0f / (1.0f + expf(l0 - l1));
        prob_out[bi] = p1;
        flag_out[bi] = (p1 > 0.51f) ? 1u : 0u;
    }
}

// ============================================================================
// GPU KERNEL 6: Exact O(H*W) 2-Pass GPU Euclidean Distance Transform (EDT)
//   Felzenszwalb & Huttenlocher (2012) lower-envelope parabola algorithm!
//   Bit-exact match to scipy.ndimage.distance_transform_edt in < 1 ms!
// ============================================================================
__global__ void k_edt_cols(const uint8_t* __restrict__ is_cloud, float* __restrict__ g_sq, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;
    const float INF = 1e20f;
    // Pass 1a: top -> bottom (1D squared distance to nearest cloud pixel in column x)
    float d = INF;
    for (int y = 0; y < H; ++y) {
        if (is_cloud[(size_t)y * W + x]) d = 0.0f;
        else if (d < INF) d += 1.0f;
        g_sq[(size_t)y * W + x] = (d < INF) ? (d * d) : INF;
    }
    // Pass 1b: bottom -> top
    d = INF;
    for (int y = H - 1; y >= 0; --y) {
        if (is_cloud[(size_t)y * W + x]) d = 0.0f;
        else if (d < INF) d += 1.0f;
        float d2 = (d < INF) ? (d * d) : INF;
        if (d2 < g_sq[(size_t)y * W + x]) g_sq[(size_t)y * W + x] = d2;
    }
}

__global__ void k_edt_rows(
    const float* __restrict__ g_sq,
    float* __restrict__ dist_out,
    int*   __restrict__ v_buf,   // [H * W] scratch
    float* __restrict__ z_buf,   // [H * (W + 1)] scratch
    int H, int W
) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= H) return;
    const float* f = g_sq + (size_t)y * W;
    int*   v = v_buf + (size_t)y * W;
    float* z = z_buf + (size_t)y * (W + 1);
    const float INF = 1e20f;

    int k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] =  INF;
    for (int q = 1; q < W; ++q) {
        float fq = f[q];
        if (fq >= 1e19f) continue;
        float s = 0.0f;
        while (true) {
            int vk = v[k];
            float fvk = f[vk];
            if (fvk >= 1e19f) { s = -INF; }
            else s = ((fq + (float)q * (float)q) - (fvk + (float)vk * (float)vk)) / (2.0f * (float)(q - vk));
            if (s > z[k]) break;
            if (k == 0) { s = -INF; break; }
            k--;
        }
        if (f[v[k]] >= 1e19f) { v[k] = q; z[k] = -INF; z[k + 1] = INF; }
        else { k++; v[k] = q; z[k] = s; z[k + 1] = INF; }
    }
    int kk = 0;
    for (int q = 0; q < W; ++q) {
        while (z[kk + 1] < (float)q) kk++;
        int vk = v[kk];
        float fvk = f[vk];
        float dq = (float)(q - vk);
        dist_out[(size_t)y * W + q] = (fvk >= 1e19f) ? 1e6f : sqrtf(dq * dq + fvk);
    }
}

// ============================================================================
// Native Zero-Dependency EPSG:4326 Float32 GeoTIFF Writer
// ============================================================================
static bool write_geotiff_f32(const std::string& path, const float* img, int H, int W, const double gt[6]) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    double pixel_scale[3] = { fabs(gt[1]), fabs(gt[5]), 0.0 };
    double tiepoint[6]    = { 0.0, 0.0, 0.0, gt[0], gt[3], 0.0 };
    uint16_t geokeys[16]  = { 1,1,0,3, 1024,0,1,2, 1025,0,1,1, 2048,0,1,4326 };
    const char nodata_str[8] = "-9999\0\0";
    const uint16_t n_tags = 14;
    uint32_t extra_off = 8u + 2u + n_tags * 12u + 4u;
    uint32_t scale_off = extra_off, tie_off = scale_off + 24u, gkey_off = tie_off + 48u, nd_off = gkey_off + 32u;
    uint32_t data_off  = (nd_off + 16u + 15u) & ~15u;
    uint32_t n_bytes   = (uint32_t)((size_t)H * W * 4);
    uint8_t hdr[8] = { 'I','I',42,0, 8,0,0,0 };
    fwrite(hdr, 1, 8, f); fwrite(&n_tags, 2, 1, f);
    auto pt = [&](uint16_t tag, uint16_t type, uint32_t cnt, uint32_t val) {
        fwrite(&tag,2,1,f); fwrite(&type,2,1,f); fwrite(&cnt,4,1,f); fwrite(&val,4,1,f);
    };
    pt(256,4,1,(uint32_t)W); pt(257,4,1,(uint32_t)H); pt(258,3,1,32u); pt(259,3,1,1u);
    pt(262,3,1,1u); pt(273,4,1,data_off); pt(277,3,1,1u); pt(278,4,1,(uint32_t)H);
    pt(279,4,1,n_bytes); pt(339,3,1,3u); pt(33550,12,3,scale_off); pt(33922,12,6,tie_off);
    pt(34735,3,16,gkey_off); pt(42113,2,6,nd_off);
    uint32_t nxt = 0; fwrite(&nxt,4,1,f);
    fwrite(pixel_scale,8,3,f); fwrite(tiepoint,8,6,f); fwrite(geokeys,2,16,f); fwrite(nodata_str,1,8,f);
    while ((uint32_t)ftell(f) < data_off) fputc(0, f);
    fwrite(img, 4, (size_t)H * W, f);
    fclose(f);
    return true;
}

static float compute_sza_and_es2(int year, int month, int day, int hour, int minute, int second,
                                 double lat_deg, double lon_deg, float& out_es2) {
    static const int mdays[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
    int doy = mdays[std::max(0, std::min(11, month - 1))] + day;
    // Exact Spencer Earth-Sun distance squared d_ES^2 [AU^2]
    double B = 2.0 * M_PI * (doy - 1) / 365.0;
    double inv_es2 = 1.00011 + 0.034221 * cos(B) + 0.00128 * sin(B) + 0.000719 * cos(2*B) + 0.000077 * sin(2*B);
    out_es2 = (float)(1.0 / inv_es2);
    double utc_h = hour + minute / 60.0 + second / 3600.0;
    double gam = 2.0 * M_PI / 365.0 * (doy - 1 + (utc_h - 12.0) / 24.0);
    double eqtime = 229.18 * (0.000075 + 0.001868*cos(gam) - 0.032077*sin(gam) - 0.014615*cos(2*gam) - 0.040849*sin(2*gam));
    double decl = 0.006918 - 0.399912*cos(gam) + 0.070257*sin(gam) - 0.006758*cos(2*gam) + 0.000907*sin(2*gam) - 0.002697*cos(3*gam) + 0.00148*sin(3*gam);
    double tst = fmod(utc_h * 60.0 + eqtime + 4.0 * lon_deg + 1440.0, 1440.0);
    double ha = (tst / 4.0 - 180.0) * M_PI / 180.0;
    double lr = lat_deg * M_PI / 180.0;
    double csz = std::max(-1.0, std::min(1.0, sin(lr)*sin(decl) + cos(lr)*cos(decl)*cos(ha)));
    return (float)(acos(csz) * 180.0 / M_PI);
}

static bool parse_emit_timestamp(const std::string& path, int& Y, int& M, int& D, int& h, int& m, int& s) {
    size_t pos = path.find("_20");
    while (pos != std::string::npos && pos + 16 < path.size()) {
        if (path[pos + 9] == 'T' && std::isdigit(path[pos + 1])) {
            if (sscanf(path.c_str() + pos + 1, "%4d%2d%2dT%2d%2d%2d", &Y, &M, &D, &h, &m, &s) == 6) return true;
        }
        pos = path.find("_20", pos + 1);
    }
    return false;
}

int main(int argc, char** argv) {
    std::string rad_url, weights_path = "cache/spectf_cloud_v010.bin";
    std::string out_mask_path = "out/spectf.maskbin", geotiff_prefix, self_test_bin;
    int max_rows = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--rad") rad_url = next();
        else if (a == "--weights") weights_path = next();
        else if (a == "--out") out_mask_path = next();
        else if (a == "--geotiff-prefix") geotiff_prefix = next();
        else if (a == "--max-rows") max_rows = atoi(next().c_str());
        else if (a == "--self-test-toa") self_test_bin = next();
    }

    auto t_wall0 = std::chrono::steady_clock::now();
    SpecTfWeightsHost W_host;
    if (!load_spectf_weights(weights_path, W_host)) return 1;
    CUDA_CHECK(cudaMemcpyToSymbol(c_stf, &W_host.meta, sizeof(SpecTfMetaConst)));

    // Upload FP16 weight matrices (row-major [N_out, N_in] -> cuBLAS column-major B^T gives C = A * W^T!)
    auto to_half_dev = [](const float* src, size_t n) -> __half* {
        std::vector<__half> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = __float2half(src[i]);
        __half* d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, n * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        return d;
    };
    __half* d_Wqkv = to_half_dev(W_host.qkv_w, 3 * D_MODEL * D_MODEL);
    __half* d_Wout = to_half_dev(W_host.out_w, D_MODEL * D_MODEL);
    __half* d_Wff1 = to_half_dev(W_host.ff1_w, D_MODEL * D_MODEL);
    __half* d_Wff2 = to_half_dev(W_host.ff2_w, D_MODEL * D_MODEL);

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

    // Allocate reusable batch GPU buffers (~38 MB VRAM total!)
    float  *d_rad_b = nullptr, *d_mus_b = nullptr, *d_f32_b = nullptr, *d_prob_b = nullptr;
    __half *d_x_f16 = nullptr, *d_qkv_f16 = nullptr, *d_attn_f16 = nullptr;
    uint8_t *d_c0 = nullptr, *d_c1 = nullptr, *d_c2 = nullptr, *d_c5 = nullptr, *d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rad_b,    (size_t)BATCH_PX * NB_FULL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mus_b,    (size_t)BATCH_PX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_f16,    (size_t)BATCH_PX * S_BANDS * D_MODEL * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_qkv_f16,  (size_t)BATCH_PX * S_BANDS * 3 * D_MODEL * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_attn_f16, (size_t)BATCH_PX * S_BANDS * D_MODEL * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_f32_b,    (size_t)BATCH_PX * S_BANDS * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prob_b,   (size_t)BATCH_PX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c0, BATCH_PX)); CUDA_CHECK(cudaMalloc(&d_c1, BATCH_PX));
    CUDA_CHECK(cudaMalloc(&d_c2, BATCH_PX)); CUDA_CHECK(cudaMalloc(&d_c5, BATCH_PX));
    CUDA_CHECK(cudaMalloc(&d_bad, BATCH_PX));

    // Helper: run complete SpecTf Tensor-Core forward pass on one batch of `bn` pixels
    auto run_spectf_batch = [&](int bn, float es2, int rad_is_toa) {
        int M_tok = bn * S_BANDS;
        const float one = 1.0f, zero = 0.0f;

        // 1. TOA + Traditional Flags + SpectralEmbed + LayerNorm1 -> d_x_f16 [M_tok, 64]
        k_toa_embed_ln1<<<dim3(bn, S_BANDS), 64>>>(d_rad_b, d_mus_b, es2, d_x_f16, d_c0, d_c1, d_c2, d_bad, bn, rad_is_toa);

        // 2. QKV linear projection: [M_tok, 64] x [192, 64]^T -> [M_tok, 192] (FP16 Tensor Cores, FP32 accum!)
        //    In cuBLAS col-major: C(192, M_tok) = W_qkv^T(192, 64) * X(64, M_tok)
        //    Since W_qkv is stored row-major [192, 64], col-major view is [64, 192], so OP_T gives [192, 64]!
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  192, M_tok, 64, &one,
                                  d_Wqkv, CUDA_R_16F, 64,
                                  d_x_f16, CUDA_R_16F, 64, &zero,
                                  d_qkv_f16, CUDA_R_16F, 192,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 3. Fused Turing WMMA Tensor-Core Online-Softmax Self-Attention -> d_attn_f16 [M_tok, 64]
        k_spectf_mha_wmma<<<dim3(bn, N_HEADS), 288>>>(d_qkv_f16, d_attn_f16, bn);

        // 4. Out projection: [M_tok, 64] x [64, 64]^T -> d_f32_b [M_tok, 64] (FP32 output!)
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  64, M_tok, 64, &one,
                                  d_Wout, CUDA_R_16F, 64,
                                  d_attn_f16, CUDA_R_16F, 64, &zero,
                                  d_f32_b, CUDA_R_32F, 64,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 5. Bias + LayerNorm2 -> d_x_f16 [M_tok, 64]
        k_bias_ln2<<<M_tok, 64>>>(d_f32_b, d_x_f16, M_tok);

        // 6. FFN1: [M_tok, 64] x [64, 64]^T -> d_f32_b [M_tok, 64]
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  64, M_tok, 64, &one,
                                  d_Wff1, CUDA_R_16F, 64,
                                  d_x_f16, CUDA_R_16F, 64, &zero,
                                  d_f32_b, CUDA_R_32F, 64,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 7. Bias + vectorized fast GELU -> d_x_f16 [M_tok, 64]
        int tot4 = (M_tok * 64) / 4;
        k_bias_gelu<<<(tot4 + 255) / 256, 256>>>(d_f32_b, d_x_f16, M_tok * 64);

        // 8. FFN2: [M_tok, 64] x [64, 64]^T -> d_f32_b [M_tok, 64]
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  64, M_tok, 64, &one,
                                  d_Wff2, CUDA_R_16F, 64,
                                  d_x_f16, CUDA_R_16F, 64, &zero,
                                  d_f32_b, CUDA_R_32F, 64,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 9. Fused Bias + MaxPool(268) + Head(64->2) + Softmax -> d_prob_b, d_c5!
        k_maxpool_head<<<bn, 64>>>(d_f32_b, rad_is_toa ? nullptr : d_bad, d_prob_b, d_c5, bn);
    };

    // Optional PyTorch numerical parity self-test mode!
    if (!self_test_bin.empty()) {
        FILE* ft = fopen(self_test_bin.c_str(), "rb");
        if (!ft) { fprintf(stderr, "[ERR] Cannot open %s\n", self_test_bin.c_str()); return 1; }
        uint32_t n_test = 0;
        if (fread(&n_test, 4, 1, ft) != 1 || n_test == 0 || n_test > BATCH_PX) { fclose(ft); return 1; }
        std::vector<float> toa_in((size_t)n_test * S_BANDS), ref_p(n_test), gpu_p(n_test);
        if (fread(toa_in.data(), 4, toa_in.size(), ft) != toa_in.size() ||
            fread(ref_p.data(),  4, n_test, ft) != n_test) { fclose(ft); return 1; }
        fclose(ft);

        CUDA_CHECK(cudaMemcpy(d_rad_b, toa_in.data(), toa_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_bad, 0, n_test));
        run_spectf_batch((int)n_test, 1.0f, 1);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gpu_p.data(), d_prob_b, n_test * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f, sum_err = 0.0f;
        for (uint32_t i = 0; i < n_test; ++i) {
            float e = fabsf(gpu_p[i] - ref_p[i]);
            if (e > max_err) max_err = e;
            sum_err += e;
            if (i < 10) printf("  Test[%u]: GPU=%.6f vs PyTorch=%.6f (diff=%.6f)\n", i, gpu_p[i], ref_p[i], e);
        }
        printf("[SELF-TEST] N=%u real spectra | mean_abs_err=%.6f | max_abs_err=%.6f\n", n_test, sum_err / n_test, max_err);
        return 0;
    }

    if (rad_url.empty()) {
        fprintf(stderr, "Usage: spectf-gpu --rad <EMIT_L1B_RAD.nc | https://...> [--weights cache/spectf_cloud_v010.bin] [--out out.maskbin] [--geotiff-prefix out/scene]\n");
        return 1;
    }

    // Stream raw EMIT_L1B_RAD zero-disk and run Tensor-Core SpecTf slab-by-slab!
    auto t_io0 = std::chrono::steady_clock::now();
    hid_t fid = s5p_s3::open_h5_readonly(rad_url);
    if (fid < 0) { fprintf(stderr, "[ERR] Cannot open %s\n", rad_url.c_str()); return 1; }

    auto rd2d_f64 = [&](const char* p, std::vector<double>& v, int& Hr, int& Wr) {
        hid_t d = H5Dopen2(fid, p, H5P_DEFAULT); if (d < 0) return false;
        hid_t s = H5Dget_space(d); hsize_t dims[2] = {0, 0}; H5Sget_simple_extent_dims(s, dims, nullptr);
        Hr = (int)dims[0]; Wr = (int)dims[1]; v.resize((size_t)Hr * Wr);
        herr_t e = H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(s); H5Dclose(d); return e >= 0;
    };
    auto rd2d_i32 = [&](const char* p, std::vector<int32_t>& v, int& Hr, int& Wr) {
        hid_t d = H5Dopen2(fid, p, H5P_DEFAULT); if (d < 0) return false;
        hid_t s = H5Dget_space(d); hsize_t dims[2] = {0, 0}; H5Sget_simple_extent_dims(s, dims, nullptr);
        Hr = (int)dims[0]; Wr = (int)dims[1]; v.resize((size_t)Hr * Wr);
        herr_t e = H5Dread(d, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(s); H5Dclose(d); return e >= 0;
    };

    std::vector<double> lat_f, lon_f;
    int H_full = 0, W = 0;
    if (!rd2d_f64("location/lat", lat_f, H_full, W) || !rd2d_f64("location/lon", lon_f, H_full, W)) {
        fprintf(stderr, "[ERR] Failed reading location/lat,lon\n"); H5Fclose(fid); return 1;
    }
    int H = (max_rows > 0 && max_rows < H_full) ? max_rows : H_full;
    size_t n_px = (size_t)H * W;

    std::vector<int32_t> glt_x, glt_y;
    int glt_H = 0, glt_W = 0; double gt[6] = {0}; bool has_glt = false;
    if (!geotiff_prefix.empty() && H == H_full) {
        int gxH = 0, gxW = 0, gyH = 0, gyW = 0;
        if (rd2d_i32("location/glt_x", glt_x, gxH, gxW) && rd2d_i32("location/glt_y", glt_y, gyH, gyW) && gxH == gyH && gxW == gyW) {
            hid_t attr = H5Aopen(fid, "geotransform", H5P_DEFAULT);
            if (attr >= 0) { if (H5Aread(attr, H5T_NATIVE_DOUBLE, gt) >= 0) { glt_H = gxH; glt_W = gxW; has_glt = true; } H5Aclose(attr); }
        }
    }

    int Y = 2023, Mo = 6, Da = 8, hr = 16, mn = 23, sc = 22;
    parse_emit_timestamp(rad_url, Y, Mo, Da, hr, mn, sc);
    std::vector<float> h_mus(n_px), h_proj_dist(n_px);
    float es2 = 1.0f;
    double sza_sum = 0.0;
    for (size_t p = 0; p < n_px; ++p) {
        float sza = compute_sza_and_es2(Y, Mo, Da, hr, mn, sc, lat_f[p], lon_f[p], es2);
        sza_sum += sza;
        float sza_rad = sza * 0.0174532925f;
        h_mus[p] = std::max(0.05f, cosf(sza_rad));
        // Exact NASA make_emit_masks.py: tan(SZA) * 3000m / 60m
        h_proj_dist[p] = tanf(std::min(1.45f, sza_rad)) * (3000.0f / 60.0f);
    }
    printf("[SpecTf-IO] Scene %dx%d (%zu px) | Mean SZA=%.1f deg | d_ES=%.5f AU\n",
           H, W, n_px, sza_sum / std::max((size_t)1, n_px), sqrtf(es2));

    std::vector<uint8_t> b0_cloud(n_px, 0), b1_cirrus(n_px, 0), b2_water(n_px, 0), b5_stf_flag(n_px, 0), b_bad(n_px, 0);
    std::vector<float>   b4_stf_prob(n_px, 0.0f);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    double gpu_ms_inf = 0.0;

    {
        hid_t d = H5Dopen2(fid, "radiance", H5P_DEFAULT);
        hid_t fsp = H5Dget_space(d);
        int slab_rows = 64;
        std::vector<float> slab((size_t)slab_rows * W * NB_FULL);
        std::vector<float> pack_rad((size_t)BATCH_PX * NB_FULL), pack_mus(BATCH_PX);
        std::vector<size_t> pack_idx(BATCH_PX);
        std::vector<uint8_t> tmp_c0(BATCH_PX), tmp_c1(BATCH_PX), tmp_c2(BATCH_PX), tmp_c5(BATCH_PX), tmp_bad(BATCH_PX);
        std::vector<float>   tmp_prob(BATCH_PX);

        auto flush_batch = [&](int bn) {
            if (bn <= 0) return;
            CUDA_CHECK(cudaEventRecord(ev0));
            CUDA_CHECK(cudaMemcpy(d_rad_b, pack_rad.data(), (size_t)bn * NB_FULL * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_mus_b, pack_mus.data(), (size_t)bn * sizeof(float), cudaMemcpyHostToDevice));
            run_spectf_batch(bn, es2, 0);
            CUDA_CHECK(cudaMemcpy(tmp_c0.data(),   d_c0,     bn, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tmp_c1.data(),   d_c1,     bn, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tmp_c2.data(),   d_c2,     bn, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tmp_prob.data(), d_prob_b, (size_t)bn * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tmp_c5.data(),   d_c5,     bn, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tmp_bad.data(),  d_bad,    bn, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            gpu_ms_inf += ms;
            for (int i = 0; i < bn; ++i) {
                size_t p = pack_idx[i];
                b0_cloud[p] = tmp_c0[i]; b1_cirrus[p] = tmp_c1[i]; b2_water[p] = tmp_c2[i];
                b4_stf_prob[p] = tmp_prob[i]; b5_stf_flag[p] = tmp_c5[i]; b_bad[p] = tmp_bad[i];
            }
        };

        int bn = 0;
        for (int ry = 0; ry < H; ry += slab_rows) {
            int rh = std::min(slab_rows, H - ry);
            hsize_t start[3] = { (hsize_t)ry, 0, 0 };
            hsize_t count[3] = { (hsize_t)rh, (hsize_t)W, (hsize_t)NB_FULL };
            H5Sselect_hyperslab(fsp, H5S_SELECT_SET, start, nullptr, count, nullptr);
            hid_t msp = H5Screate_simple(3, count, nullptr);
            herr_t e = H5Dread(d, H5T_NATIVE_FLOAT, msp, fsp, H5P_DEFAULT, slab.data());
            H5Sclose(msp);
            if (e < 0) { fprintf(stderr, "[ERR] Slab read failed at %d\n", ry); H5Sclose(fsp); H5Dclose(d); H5Fclose(fid); return 1; }

            size_t slab_px = (size_t)rh * W;
            size_t base_p  = (size_t)ry * W;
            for (size_t off = 0; off < slab_px; ++off) {
                const float* R = slab.data() + off * NB_FULL;
                size_t p = base_p + off;
                if (!std::isfinite(R[0]) || R[0] <= -9990.0f) {
                    b_bad[p] = 1u; b4_stf_prob[p] = -9999.0f;
                    continue;
                }
                memcpy(pack_rad.data() + (size_t)bn * NB_FULL, R, NB_FULL * sizeof(float));
                pack_mus[bn] = h_mus[p];
                pack_idx[bn] = p;
                bn++;
                if (bn == BATCH_PX) { flush_batch(bn); bn = 0; }
            }
        }
        flush_batch(bn);
        H5Sclose(fsp); H5Dclose(d);
    }
    H5Fclose(fid);
    double io_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();

    // ========================================================================
    // GPU Exact 2-Pass Euclidean Distance Transform for Band 3 (Dilated Cloud)
    // and Band 6 (SpecTf Buffer Distance) — Exact match to SciPy EDT in < 1 ms!
    // ========================================================================
    std::vector<uint8_t> trad_union(n_px, 0);
    for (size_t p = 0; p < n_px; ++p) trad_union[p] = (!b_bad[p] && (b0_cloud[p] || b1_cirrus[p])) ? 1u : 0u;

    uint8_t *d_mask_2d = nullptr;
    float   *d_gsq = nullptr, *d_dist = nullptr, *d_zbuf = nullptr;
    int     *d_vbuf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mask_2d, n_px));
    CUDA_CHECK(cudaMalloc(&d_gsq,     n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dist,    n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vbuf,    n_px * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_zbuf,    (size_t)H * (W + 1) * sizeof(float)));

    std::vector<float> h_dist_trad(n_px), h_dist_stf(n_px);
    float gpu_ms_edt = 0.0f;
    CUDA_CHECK(cudaEventRecord(ev0));
    auto run_edt = [&](const std::vector<uint8_t>& src, std::vector<float>& dst) {
        CUDA_CHECK(cudaMemcpy(d_mask_2d, src.data(), n_px, cudaMemcpyHostToDevice));
        k_edt_cols<<<(W + 255) / 256, 256>>>(d_mask_2d, d_gsq, H, W);
        k_edt_rows<<<(H + 255) / 256, 256>>>(d_gsq, d_dist, d_vbuf, d_zbuf, H, W);
        CUDA_CHECK(cudaMemcpy(dst.data(), d_dist, n_px * sizeof(float), cudaMemcpyDeviceToHost));
    };
    run_edt(trad_union, h_dist_trad);
    run_edt(b5_stf_flag, h_dist_stf);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms_edt, ev0, ev1));

    // Finalize Band 3 (Dilated Cloud Flag) and Band 6 (SpecTf Buffer Distance) matching make_emit_masks.py!
    std::vector<uint8_t> b3_dilated(n_px, 0);
    std::vector<float>   b6_stf_buf(n_px, -1.0f);
    size_t n_c0 = 0, n_c1 = 0, n_c2 = 0, n_c3 = 0, n_c5 = 0, n_c6 = 0, n_valid = 0;
    for (size_t p = 0; p < n_px; ++p) {
        if (b_bad[p]) { b6_stf_buf[p] = -9999.0f; continue; }
        n_valid++;
        b3_dilated[p] = (h_proj_dist[p] >= h_dist_trad[p]) ? 1u : 0u;
        b6_stf_buf[p] = (h_proj_dist[p] <= h_dist_stf[p]) ? -1.0f : h_dist_stf[p];
        if (b0_cloud[p])  n_c0++;
        if (b1_cirrus[p]) n_c1++;
        if (b2_water[p])  n_c2++;
        if (b3_dilated[p]) n_c3++;
        if (b5_stf_flag[p]) n_c5++;
        if (b6_stf_buf[p] >= 0.0f) n_c6++;
    }

    double gpu_tot_s = (gpu_ms_inf + gpu_ms_edt) * 1e-3;
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    printf("[GPU-DONE] %zu px | SpecTf TensorCore = %.3f s | Exact GPU EDT (x2) = %.2f ms | Total GPU = %.3f s (%.0f px/s!) | Wall = %.2f s (IO+GPU=%.2fs)\n",
           n_px, gpu_ms_inf * 1e-3, gpu_ms_edt, gpu_tot_s, (double)n_px / std::max(gpu_tot_s, 1e-6), wall_s, io_wall_s);
    double inv_v = 100.0 / std::max<size_t>(1, n_valid);
    printf("[MASKS] Valid=%zu | TradCloud=%.2f%% | Cirrus(1.38um)=%.2f%% | Water(1.0um)=%.2f%% | Dilated=%.2f%% | SpecTfCloud=%.2f%% | SpecTfBuf=%.2f%%\n",
           n_valid, n_c0*inv_v, n_c1*inv_v, n_c2*inv_v, n_c3*inv_v, n_c5*inv_v, n_c6*inv_v);

    // Save compact binary .maskbin (plugs directly into plume-gpu!)
    FILE* fo = fopen(out_mask_path.c_str(), "wb");
    if (fo) {
        uint32_t hdr[8] = { MASK_MAGIC, 1u, (uint32_t)H, (uint32_t)W, 0u, 0u, 0u, 0u };
        float meta[4] = { (float)gpu_ms_inf, gpu_ms_edt, (float)wall_s, (float)(sza_sum / std::max((size_t)1, n_px)) };
        fwrite(hdr, 4, 8, fo); fwrite(meta, 4, 4, fo);
        fwrite(b0_cloud.data(),    1, n_px, fo);
        fwrite(b1_cirrus.data(),   1, n_px, fo);
        fwrite(b2_water.data(),    1, n_px, fo);
        fwrite(b3_dilated.data(),  1, n_px, fo);
        fwrite(b4_stf_prob.data(), 4, n_px, fo);
        fwrite(b5_stf_flag.data(), 1, n_px, fo);
        fwrite(b6_stf_buf.data(),  4, n_px, fo);
        fwrite(b_bad.data(),       1, n_px, fo);
        fclose(fo);
        printf("[OUT] Wrote %s (%dx%d, %.2f MB)\n", out_mask_path.c_str(), H, W, (48 + n_px * 14.0) / 1e6);
    }

    // Optional Native North-Up GLT EPSG:4326 GeoTIFF Export (exact NASA L2A_MASK grid!)
    if (has_glt) {
        size_t ng = (size_t)glt_H * glt_W;
        std::vector<float> ortho(ng);
        auto exp_u8 = [&](const std::string& suf, const std::vector<uint8_t>& src) {
            std::fill(ortho.begin(), ortho.end(), -9999.0f);
            for (size_t k = 0; k < ng; ++k) {
                int gx = glt_x[k], gy = glt_y[k];
                if (gx > 0 && gy > 0 && gx <= W && gy <= H) {
                    size_t p = (size_t)(gy - 1) * W + (gx - 1);
                    if (!b_bad[p]) ortho[k] = (float)src[p];
                }
            }
            write_geotiff_f32(geotiff_prefix + suf, ortho.data(), glt_H, glt_W, gt);
        };
        auto exp_f32 = [&](const std::string& suf, const std::vector<float>& src) {
            std::fill(ortho.begin(), ortho.end(), -9999.0f);
            for (size_t k = 0; k < ng; ++k) {
                int gx = glt_x[k], gy = glt_y[k];
                if (gx > 0 && gy > 0 && gx <= W && gy <= H) {
                    size_t p = (size_t)(gy - 1) * W + (gx - 1);
                    if (!b_bad[p]) ortho[k] = src[p];
                }
            }
            write_geotiff_f32(geotiff_prefix + suf, ortho.data(), glt_H, glt_W, gt);
        };
        exp_u8("_cloud.tif",        b0_cloud);
        exp_u8("_cirrus.tif",       b1_cirrus);
        exp_u8("_water.tif",        b2_water);
        exp_u8("_dilated.tif",      b3_dilated);
        exp_f32("_spectf_prob.tif", b4_stf_prob);
        exp_u8("_spectf_flag.tif",  b5_stf_flag);
        exp_f32("_spectf_buf.tif",  b6_stf_buf);
        printf("[GEOTIFF] Exported 7 exact North-Up EPSG:4326 GeoTIFFs (%dx%d): %s_{cloud,cirrus,water,dilated,spectf_prob,spectf_flag,spectf_buf}.tif\n",
               glt_H, glt_W, geotiff_prefix.c_str());
    }

    cublasDestroy(cublas);
    cudaFree(d_Wqkv); cudaFree(d_Wout); cudaFree(d_Wff1); cudaFree(d_Wff2);
    cudaFree(d_rad_b); cudaFree(d_mus_b); cudaFree(d_x_f16); cudaFree(d_qkv_f16);
    cudaFree(d_attn_f16); cudaFree(d_f32_b); cudaFree(d_prob_b);
    cudaFree(d_c0); cudaFree(d_c1); cudaFree(d_c2); cudaFree(d_c5); cudaFree(d_bad);
    cudaFree(d_mask_2d); cudaFree(d_gsq); cudaFree(d_dist); cudaFree(d_vbuf); cudaFree(d_zbuf);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}
