// src/kernels/cuda/stq_prompt_nvfp4.cu - NVFP4 (kind::mxf4nvf4.m16n8k64) prompt path for dense STQ-Trellis
// (PAIR1) projections:
//   - PAIR1 -> NVFP4_PLANES (E2M1 + UE4M3 per 16 K, constant PAIR1 tensor scale 4 / (6 * 448)) strip dequantization
//     into existing aliased prompt scratch (0 B extra VRAM; ~2x smaller strip traffic than MXFP8)
//   - Reuses prefill/fp4_dense.cu's warp-specialized TMA NVFP4 GEMM (~4x tensor-core throughput on GeForce sm_120)
//   - STQ inputs & weights are Hadamard-128 rotated (near-Gaussian, zero outliers) -> low quantization error
//   - 100% bitwise row-invariant and chunk-split-invariant across M and chunk splits
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace basalt::kernels::stq_detail {
namespace {

namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;

// PAIR1 decoded weights satisfy |w| <= 4.0, so a fixed global tensor scale of 4 / (6 * 448) maps amax_16 in [0, 4]
// into UE4M3 [0, 448] without any matrix-wide reduction pass.
constexpr float kPair1Nvfp4WScale = 4.0f / (6.0f * 448.0f);
__device__ float g_pair1_nvfp4_wscale = kPair1Nvfp4WScale;

const float* pair1_wscale_dev() {
    static std::atomic<const float*> ptrs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        throw_runtime("stq_prompt_nvfp4: invalid CUDA device");
    }
    const float* p = ptrs[dev].load(std::memory_order_acquire);
    if (!p) {
        void* addr = nullptr;
        const cudaError_t e = cudaGetSymbolAddress(&addr, g_pair1_nvfp4_wscale);
        if (e != cudaSuccess) {
            throw_runtime("stq_prompt_nvfp4: wscale symbol: %s", cudaGetErrorString(e));
        }
        p = static_cast<const float*>(addr);
        ptrs[dev].store(p, std::memory_order_release);
    }
    return p;
}

void check_cuda_fp4(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }
int padded256(int m) { return ((m + 255) / 256) * 256; }

// ---- Stage 1: Hadamard-128 (+ optional FP32 RMS norm) + NVFP4 activation quantization --------------------------------

constexpr int kInThreads = 1024;
constexpr int kInHeld = 8;

__device__ __forceinline__ float block_reduce_max_1024(float v, float* part) {
    const int tid = (int) threadIdx.x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float m = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < kInThreads / 32; ++i) m = fmaxf(m, part[i]);
        part[0] = m;
    }
    __syncthreads();
    return part[0];
}

// Quantizes 128 post-Hadamard floats held by a 128-thread group (i128 = 0..127, 4 warps = 8 NVFP4 groups of 16)
// directly into fp4_dense activation planes (codes [M][K/2], scales in 256x256 tiles of 4096 B).
__device__ __forceinline__ void quant128_nvfp4_act(float vh, float g, float inv_g, uint8_t* codes, uint8_t* scales,
                                                   int t, int K, int blk, int i128) {
    const int w = i128 >> 5;
    const int lane = i128 & 31;
    // 16-element half-warp reduction (lanes 0..15 and 16..31 are disjoint under xor 8, 4, 2, 1).
    float m16 = fabsf(vh);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) m16 = fmaxf(m16, __shfl_xor_sync(0xffffffffu, m16, o));
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m16 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g = sd * g;
    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;

    const float v_even = vh * inv;
    const float v_odd = __shfl_down_sync(0xffffffffu, v_even, 1);
    unsigned short c = 0;
    if ((i128 & 1) == 0) {
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(v_even), "f"(v_odd));
    }
    const uint32_t b0 = (uint32_t) (c & 0xffu);
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 4);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 6);
    const uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t q0 = __shfl_sync(0xffffffffu, word, 0);
    const uint32_t q1 = __shfl_sync(0xffffffffu, word, 8);
    const uint32_t q2 = __shfl_sync(0xffffffffu, word, 16);
    const uint32_t q3 = __shfl_sync(0xffffffffu, word, 24);
    const uint32_t sb_hi = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    if (lane == 0) {
        *reinterpret_cast<uint4*>(codes + (size_t) t * (size_t) (K >> 1) + (size_t) blk * 64u + (size_t) w * 16u) =
            make_uint4(q0, q1, q2, q3);
        const int b_grp = 8 * blk + 2 * w;
        const size_t tile = (size_t) (t / 256) * (size_t) (K / 256) + (size_t) (b_grp / 16);
        uint8_t* dst_s = scales + tile * 4096u + (size_t) (t % 256) * 16u + (size_t) (b_grp & 15);
        dst_s[0] = (uint8_t) sb;
        dst_s[1] = (uint8_t) sb_hi;
    }
}

__global__ void __launch_bounds__(kInThreads) stq_prompt_nvfp4_in_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps,
    const uint16_t* suh0, const uint16_t* suh1,
    uint8_t* act0, float* gs0, uint8_t* act1, float* gs1,
    int K, int M) {
    __shared__ float part[kInThreads / 32];
    __shared__ float inv_s;
    __shared__ float sm[8][kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int n_mat = suh1 ? 2 : 1;

    // Padding tokens in the final 256-token scale tile: zero their scales so TMA reads defined zeros.
    if (t >= M) {
        const int ktiles = K / 256;
        const size_t tile_base = (size_t) (t / 256) * (size_t) ktiles;
        for (int m = 0; m < n_mat; ++m) {
            uint8_t* scales = (m == 0 ? act0 : act1) + (size_t) M * (size_t) (K >> 1);
            uint8_t* srow = scales + (size_t) (t % 256) * 16u;
            for (int kt = tid; kt < ktiles; kt += kInThreads) {
                *reinterpret_cast<uint4*>(srow + (tile_base + (size_t) kt) * 4096u) = make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }

    const int grp = tid >> 7;
    const int i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;

    if (nb <= kInHeld * 8) {
        float xv[kInHeld];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kInHeld; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) {
                const float v = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128);
                xv[j] = v;
                ss += v * v;
            } else {
                xv[j] = 0.0f;
            }
        }
        if (norm_w) {
            float wsum = ss;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
            if ((tid & 31) == 0) part[tid >> 5] = wsum;
            __syncthreads();
            if (tid == 0) {
                float s = 0.0f;
                for (int i = 0; i < kInThreads / 32; ++i) s += part[i];
                inv_s = 1.0f / sqrtf(s / (float) K + eps);
            }
            __syncthreads();
            const float inv_rms = inv_s;
#pragma unroll
            for (int j = 0; j < kInHeld; ++j) {
                const int blk = j * 8 + grp;
                if (blk < nb) xv[j] = xv[j] * inv_rms * norm_w[blk * kHad + i128];
            }
        }
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            uint8_t* codes = m == 0 ? act0 : act1;
            uint8_t* scales = codes + (size_t) M * (size_t) (K >> 1);
            float* gs = m == 0 ? gs0 : gs1;
            float vh[kInHeld];
            float my_max = 0.0f;
            for (int j = 0; j < n_iter; ++j) {
                const int blk = j * 8 + grp;
                const bool live = blk < nb;
                const float sv = live ? __half2float(__ushort_as_half(suh[blk * kHad + i128])) : 0.0f;
                const float h = fwht128(live ? xv[j] * sv : 0.0f, sm[grp], i128);
                vh[j] = h;
                if (live) my_max = fmaxf(my_max, fabsf(h));
            }
            const float row_amax = block_reduce_max_1024(my_max, part);
            const float g = row_amax * (1.0f / (6.0f * 448.0f));
            if (tid == 0) gs[t] = g;
            const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
            const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
            for (int j = 0; j < n_iter; ++j) {
                const int blk = j * 8 + grp;
                if (blk < nb) quant128_nvfp4_act(vh[j], g, inv_g, codes, scales, t, K, blk, i128);
            }
            __syncthreads();
        }
        return;
    }

    // Wide K > 8192 fallback (e.g. standalone stq_prompt_gemm on down K=19968): 2-pass Hadamard + quantize.
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = m == 0 ? suh0 : suh1;
        uint8_t* codes = m == 0 ? act0 : act1;
        uint8_t* scales = codes + (size_t) M * (size_t) (K >> 1);
        float* gs = m == 0 ? gs0 : gs1;
        float my_max = 0.0f;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            const bool live = blk < nb;
            const float xv = live ? load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128) : 0.0f;
            const float sv = live ? __half2float(__ushort_as_half(suh[blk * kHad + i128])) : 0.0f;
            const float h = fwht128(xv * sv, sm[grp], i128);
            if (live) my_max = fmaxf(my_max, fabsf(h));
        }
        const float row_amax = block_reduce_max_1024(my_max, part);
        const float g = row_amax * (1.0f / (6.0f * 448.0f));
        if (tid == 0) gs[t] = g;
        const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
        const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            const bool live = blk < nb;
            const float xv = live ? load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128) : 0.0f;
            const float sv = live ? __half2float(__ushort_as_half(suh[blk * kHad + i128])) : 0.0f;
            const float h = fwht128(xv * sv, sm[grp], i128);
            if (live) quant128_nvfp4_act(h, g, inv_g, codes, scales, t, K, blk, i128);
        }
        __syncthreads();
    }
}

// ---- Stage 2a: PAIR1 -> NVFP4_PLANES strip dequantization ------------------------------------------------------------

struct DequantFp4Args {
    const uint32_t* w0;
    const uint32_t* w1;
    uint8_t* w_planes0;
    uint8_t* w_planes1;
    int K, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    uint32_t cw_mask, cw_mask1;
};

template<int N>
struct StaticDqFp4Policy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DequantFp4Args&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.cw_mask, af);
    }
};

template<int KIND>
struct DynDqFp4Policy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DequantFp4Args& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, pp.cw_mask, af);
    }
};

// Packs 16 weights of one row held across tig = 0..3 (f0 = elements 2*tig, 2*tig+1; f1 = elements 8+2*tig, 8+2*tig+1)
// into 8 E2M1 bytes (w_lo, w_hi) and 1 UE4M3 scale byte (sb_out, valid on tig == 0).
__device__ __forceinline__ void pack_group16_nvfp4(uint32_t h0, uint32_t h1, uint32_t& w_lo, uint32_t& w_hi,
                                                   uint8_t& sb_out, int tig) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    constexpr float kInv6Ws = 448.0f / 4.0f;
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(amax * kInv6Ws, __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g = sd * kPair1Nvfp4WScale;
    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    unsigned short c0, c1;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c0) : "f"(f0.x * inv), "f"(f0.y * inv));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c1) : "f"(f1.x * inv), "f"(f1.y * inv));
    uint32_t lo = (uint32_t) (c0 & 0xffu) << (8 * tig);
    lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
    lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
    uint32_t hi = (uint32_t) (c1 & 0xffu) << (8 * tig);
    hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
    hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
    w_lo = lo;
    w_hi = hi;
    if (tig == 0) sb_out = (uint8_t) sb;
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_nvfp4_kernel(DequantFp4Args a) {
    alignas(16) __shared__ uint4 smem_w[32][4];     // 2 KiB: 32 rows x 64 bytes (128 E2M1 codes)
    alignas(4) __shared__ uint8_t smem_s[32][8];    // 256 B: 32 rows x 8 UE4M3 scales (per 16 K)
    bk::pdl_wait();
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_strip = a.strip_rows / 32;
    const int m = (int) blockIdx.x / pb_strip;
    const PairParams pp{a.mult, a.mask0, a.mask1, (m == 0) ? a.cw_mask : a.cw_mask1};
    const int pb_local = (int) blockIdx.x % pb_strip;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = (m == 0 ? a.w0 : a.w1) + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
        lw.load_ldg(p0, w0);
        Policy::frag(lw, w0, pp, af0);
        lw.load_ldg(p1, w0);
        Policy::frag(lw, w0, pp, af1);

        uint32_t lo0, hi0, lo1, hi1;
        uint8_t sb0 = 0, sb1 = 0;
        pack_group16_nvfp4(af0[0], af0[2], lo0, hi0, sb0, tig);
        pack_group16_nvfp4(af1[0], af1[2], lo1, hi1, sb1, tig);
        if (tig == 0) {
            smem_w[16 * bd + gid][warp] = make_uint4(lo0, hi0, lo1, hi1);
            smem_s[16 * bd + gid][2 * warp] = sb0;
            smem_s[16 * bd + gid][2 * warp + 1] = sb1;
        }
        pack_group16_nvfp4(af0[1], af0[3], lo0, hi0, sb0, tig);
        pack_group16_nvfp4(af1[1], af1[3], lo1, hi1, sb1, tig);
        if (tig == 0) {
            smem_w[16 * bd + gid + 8][warp] = make_uint4(lo0, hi0, lo1, hi1);
            smem_s[16 * bd + gid + 8][2 * warp] = sb0;
            smem_s[16 * bd + gid + 8][2 * warp + 1] = sb1;
        }
    }
    __syncthreads();

    uint8_t* w_planes = (m == 0) ? a.w_planes0 : a.w_planes1;
    uint8_t* w_codes = w_planes;
    uint8_t* w_scales = w_planes + (size_t) a.strip_rows * (size_t) (a.K >> 1);
    const int r32 = tx >> 2, w4 = tx & 3;
    const size_t dst_row = (size_t) (32 * pb_local + r32);
    *reinterpret_cast<uint4*>(w_codes + dst_row * (size_t) (a.K >> 1) + (size_t) (4 * (int) blockIdx.y + w4) * 16u) =
        smem_w[r32][w4];
    if (tx < 64) {
        const int sr = tx & 31, k64 = tx >> 5;
        const size_t tile_off =
            ((size_t) (pb_local >> 2) * (size_t) (a.K / 64) + (size_t) (2 * (int) blockIdx.y + k64)) * 512u;
        const size_t elem_off = (size_t) sr * 16u + (size_t) (pb_local & 3) * 4u;
        *reinterpret_cast<uint32_t*>(w_scales + tile_off + elem_off) =
            *reinterpret_cast<const uint32_t*>(&smem_s[sr][4 * k64]);
    }
    bk::pdl_launch_dependents();
}

void launch_dequant_fp4(const StqDenseMat& m0, const StqDenseMat* m1, uint8_t* w_planes0, uint8_t* w_planes1,
                        int row0, int strip_rows, cudaStream_t st) {
    const PairRow pr = pair_row(m0.rate_n);
    DequantFp4Args a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.w_planes0 = w_planes0;
    a.w_planes1 = w_planes1;
    a.K = (int) m0.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.cw_mask = pair_cw_mask(m0.window);
    a.cw_mask1 = pair_cw_mask(m1 ? m1->window : m0.window);
    const dim3 grd((unsigned) (a.n_mat * (strip_rows / 32)), (unsigned) (a.K / kHad));
    const dim3 blk(128);
    switch (a.n) {
        case 24: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<24>>, grd, blk, 0, st, a); break;
        case 26: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<26>>, grd, blk, 0, st, a); break;
        case 28: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<28>>, grd, blk, 0, st, a); break;
        case 30: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<30>>, grd, blk, 0, st, a); break;
        case 32: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<32>>, grd, blk, 0, st, a); break;
        case 34: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<34>>, grd, blk, 0, st, a); break;
        case 36: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<36>>, grd, blk, 0, st, a); break;
        case 38: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<38>>, grd, blk, 0, st, a); break;
        case 40: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<40>>, grd, blk, 0, st, a); break;
        case 42: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<42>>, grd, blk, 0, st, a); break;
        case 44: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<44>>, grd, blk, 0, st, a); break;
        case 46: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<46>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<48>>, grd, blk, 0, st, a); break;
        case 50: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<50>>, grd, blk, 0, st, a); break;
        case 52: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<52>>, grd, blk, 0, st, a); break;
        case 54: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<54>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<56>>, grd, blk, 0, st, a); break;
        case 58: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<58>>, grd, blk, 0, st, a); break;
        case 60: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<60>>, grd, blk, 0, st, a); break;
        case 62: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<62>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticDqFp4Policy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<DynDqFp4Policy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<DynDqFp4Policy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda_fp4("stq_dequant_pair1_nvfp4");
}

// ---- Stage 3: Output Hadamard-128 * svh, and stripped SwiGLU + down Hadamard-128 -> BF16 + exact row amax ------------

__global__ void __launch_bounds__(kHad) stq_prompt_nvfp4_out_inplace_kernel(
    float* y, const uint16_t* svh, int row0, int64_t ld_y) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) r;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[r]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_nvfp4_swiglu_strip_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u,
    int row0, int strip_rows, int total_rows,
    float* y_f32, uint16_t* act_h,
    const uint16_t* down_suh, uint16_t* down_bf16, float* down_amax) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int i128 = (int) threadIdx.x;
    const int r_local = (int) blockIdx.x * kHad + i128;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, i128) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, i128) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, i128);
        const __nv_bfloat16 hv = __float2bfloat16_rn(dv);
        down_bf16[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(hv);
        float mx = fabsf(__bfloat162float(hv));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((i128 & 31) == 0) smax[i128 >> 5] = mx;
        __syncthreads();
        if (i128 == 0) {
            const float bmax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
            atomicMax(reinterpret_cast<int*>(down_amax + t), __float_as_int(bmax));
        }
    }
}

// ---- Strip sizing and orchestration ----------------------------------------------------------------------------------

int pick_fp4_strip_rows(size_t free_bytes, int K, int total, int M, int n_mat, int cap_rows) {
    const size_t row_bytes = (size_t) n_mat * ((size_t) K * 9u / 16u);
    if (free_bytes <= 512u || row_bytes == 0) return 0;
    const int fit = std::min(cap_rows, (int) (((free_bytes - 512u) / row_bytes) / 128u) * 128);
    if (fit < 128) return 0;
    if (fit >= total) return total;
    // Choose a wave-friendly strip width (fp4_dense tile is 128 rows x 256 tokens).
    const int sms = current_device_sm_count();
    const int tok = (M + 255) / 256;
    const int all = total / 128;
    const int max_t = std::min(fit / 128, all);
    if (max_t <= 1) return 128;
    const auto rounds = [&](int t) { return (t * tok + sms - 1) / sms; };
    int best_t = max_t;
    int best_rounds = (all / max_t) * rounds(max_t) + (all % max_t ? rounds(all % max_t) : 0);
    for (int t = 1; t < max_t; ++t) {
        const int r = (all / t) * rounds(t) + (all % t ? rounds(all % t) : 0);
        if (r < best_rounds || (r == best_rounds && t > best_t)) {
            best_t = t;
            best_rounds = r;
        }
    }
    return best_t * 128;
}

bool run_single_nvfp4_strips(const StqDenseMat& m, const uint8_t* a_planes, const float* gs,
                             uint8_t* w_pool, size_t w_pool_bytes, float* y, int64_t ld_y, int M, cudaStream_t st) {
    const int total = (int) m.rows;
    const int strip_max = pick_fp4_strip_rows(w_pool_bytes, (int) m.K, total, M, 1, total);
    if (strip_max < 128) return false;
    const float* wscale = pair1_wscale_dev();
    for (int r0 = 0; r0 < total; r0 += strip_max) {
        const int strip = std::min(strip_max, total - r0);
        launch_dequant_fp4(m, nullptr, w_pool, nullptr, r0, strip, st);
        fp4d::product(w_pool, wscale, strip, m.K, a_planes, gs, M, y + r0, ld_y, false, st);
        bk::launch_pdl(stq_prompt_nvfp4_out_inplace_kernel, dim3((unsigned) (strip / kHad), (unsigned) M),
                       dim3(kHad), 0, st, y, m.svh, r0, ld_y);
        check_cuda_fp4("stq_prompt_nvfp4_out_inplace");
    }
    return true;
}

bool run_swiglu_nvfp4_impl(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                           const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                           const uint16_t* down_suh, uint16_t* down_bf16, float* down_amax,
                           uint8_t* a_gate, uint8_t* a_up, float* gs_gate, float* gs_up,
                           uint8_t* w_pool, size_t w_pool_bytes, const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    const int F = (int) gate.rows;
    int n_mat = 2;
    int strip_max = pick_fp4_strip_rows(w_pool_bytes, K, F, M, 2, StqPromptScratch::kStripRows);
    if (strip_max < 128) {
        n_mat = 1;
        strip_max = pick_fp4_strip_rows(w_pool_bytes, K, F, M, 1, StqPromptScratch::kStripRows);
    }
    if (strip_max < 128) return false;

    bk::launch_pdl(stq_prompt_nvfp4_in_kernel, dim3((unsigned) padded256(M)), dim3(kInThreads), 0, st,
                   x, x_bf16, norm_w, eps, gate.suh, up.suh, a_gate, gs_gate, a_up, gs_up, K, M);
    check_cuda_fp4("stq_prompt_nvfp4_in_gu");
    if (down_suh) {
        if (cudaMemsetAsync(down_amax, 0, (size_t) M * sizeof(float), st) != cudaSuccess)
            check_cuda_fp4("stq_prompt_nvfp4_amax_zero");
    }

    const float* wscale = pair1_wscale_dev();
    const bool fused = gate.rate_n == up.rate_n;
    // Dequantize several strips together, retaining only one strip of FP32 outputs.
    // Balance the batches and keep all internal boundaries on complete strips.
    const size_t mat_bytes = align256(bk::nvfp4p::bytes(strip_max, K));
    const int strips = (F + strip_max - 1) / strip_max;
    const int fit = n_mat == 2 ? (int) std::min<size_t>(strips, w_pool_bytes / (2 * mat_bytes)) : 1;
    const int batches = (strips + fit - 1) / fit;
    const int batch_max = ((strips + batches - 1) / batches) * strip_max;
    uint8_t* w0 = w_pool;
    uint8_t* w1 = n_mat == 2 ? w_pool + bk::nvfp4p::bytes(batch_max, K) : w_pool;

    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        float* g_out = sc.u_gu;
        float* u_out = sc.u_gu + (size_t) M * (size_t) strip;
        if (n_mat == 2) {
            const int offset = f0 % batch_max;
            const int batch = std::min(batch_max, F - f0 + offset);
            if (!offset) {
                if (fused) {
                    launch_dequant_fp4(gate, &up, w0, w1, f0, batch, st);
                } else {
                    launch_dequant_fp4(gate, nullptr, w0, nullptr, f0, batch, st);
                    launch_dequant_fp4(up, nullptr, w1, nullptr, f0, batch, st);
                }
            }
            const size_t codes = (size_t) offset * K / 2;
            const size_t scales = (size_t) batch * K / 2 + (size_t) offset * K / 16;
            fp4d::product(w0 + codes, wscale, strip, K, a_gate, gs_gate, M, g_out, strip, false, st, w0 + scales);
            fp4d::product(w1 + codes, wscale, strip, K, a_up, gs_up, M, u_out, strip, false, st, w1 + scales);
        } else {
            launch_dequant_fp4(gate, nullptr, w0, nullptr, f0, strip, st);
            fp4d::product(w0, wscale, strip, K, a_gate, gs_gate, M, g_out, strip, false, st);
            launch_dequant_fp4(up, nullptr, w0, nullptr, f0, strip, st);
            fp4d::product(w0, wscale, strip, K, a_up, gs_up, M, u_out, strip, false, st);
        }
        bk::launch_pdl(stq_prompt_nvfp4_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M),
                       dim3(kHad), 0, st, g_out, u_out, gate.svh, up.svh, f0, strip, F, y_f32, act_h,
                       down_suh, down_bf16, down_amax);
        check_cuda_fp4("stq_prompt_nvfp4_swiglu_strip");
    }
    return true;
}

}  // namespace

bool stq_prompt_nvfp4_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    if (m.K % 256 != 0 || m.rows % 128 != 0 || (ld_y & 1) != 0 || ((uintptr_t) y & 7u) != 0) return false;
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const size_t a_bytes = align256(fp4d::act_bytes(M, m.K));
    if (a_bytes >= pool_bytes) return false;
    uint8_t* a_planes = pool;
    uint8_t* w_pool = pool + a_bytes;
    size_t w_pool_bytes = pool_bytes - a_bytes;
    if (sc.spare_bytes > w_pool_bytes) w_pool = sc.spare, w_pool_bytes = sc.spare_bytes;
    if (w_pool_bytes < bk::nvfp4p::bytes(128, m.K) + 512u) return false;

    float* gs = sc.inv_in;
    bk::launch_pdl(stq_prompt_nvfp4_in_kernel, dim3((unsigned) padded256(M)), dim3(kInThreads), 0, st,
                   x, x_bf16, nullptr, 0.0f, m.suh, nullptr, a_planes, gs, nullptr, nullptr, (int) m.K, M);
    check_cuda_fp4("stq_prompt_nvfp4_in");
    return run_single_nvfp4_strips(m, a_planes, gs, w_pool, w_pool_bytes, y, ld_y, M, st);
}

bool stq_prompt_nvfp4_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st) {
    if (gate.K % 256 != 0 || gate.rows % 128 != 0) return false;
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_one = align256(fp4d::act_bytes(M, gate.K));
    if (2u * a_one + bk::nvfp4p::bytes(128, gate.K) + 512u > pool_bytes) return false;
    uint8_t* a_gate = pool;
    uint8_t* a_up = pool + a_one;
    uint8_t* w_pool = a_up + a_one;
    const size_t w_pool_bytes = pool_bytes - 2u * a_one;
    float* gs_gate = sc.inv_in;
    float* gs_up = sc.inv_in + (size_t) M;
    return run_swiglu_nvfp4_impl(gate, up, x, x_bf16, nullptr, 0.0f, M, y_f32, act_h, nullptr, nullptr, nullptr,
                                 a_gate, a_up, gs_gate, gs_up, w_pool, w_pool_bytes, sc, st);
}

bool stq_prompt_nvfp4_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st) {
    if (gate.K % 256 != 0 || gate.rows % 128 != 0 || down.K % 256 != 0 || down.rows % 128 != 0 ||
        (ld_y & 1) != 0 || ((uintptr_t) y & 7u) != 0)
        return false;
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t dv_b = align256((size_t) M * (size_t) down.K * sizeof(uint16_t));
    const size_t a_in_one = align256(fp4d::act_bytes(M, gate.K));
    const size_t a_dn_b = align256(fp4d::act_bytes(M, down.K));
    const size_t min_gu_w = bk::nvfp4p::bytes(128, gate.K) + 512u;
    const size_t min_dn_w = bk::nvfp4p::bytes(128, down.K) + 512u;
    // Phase 1 (gate+up): [dv_bf16 | a_gate | a_up | w_pool_gu]
    // Phase 2 (quantize_amax): [dv_bf16 | a_dn]  (a_dn sits at pool_bytes - a_dn_b, non-overlapping with dv_bf16)
    // Phase 3 (down): [w_pool_dn = dv_bf16 .. a_dn | a_dn]
    if (dv_b + 2u * a_in_one + min_gu_w > pool_bytes) return false;
    if (dv_b + a_dn_b > pool_bytes) return false;
    const size_t dn_w_bytes = pool_bytes - a_dn_b;
    if (dn_w_bytes < min_dn_w) return false;

    uint16_t* dv_bf16 = reinterpret_cast<uint16_t*>(pool);
    uint8_t* a_gate = pool + dv_b;
    uint8_t* a_up = a_gate + a_in_one;
    uint8_t* w_pool_gu = a_up + a_in_one;
    const size_t w_pool_gu_bytes = pool_bytes - (dv_b + 2u * a_in_one);

    float* gs_gate = sc.inv_in;
    float* gs_up = sc.inv_in + (size_t) M;
    float* down_amax = sc.inv_down;
    float* gs_dn = sc.inv_down + (size_t) M;

    if (!run_swiglu_nvfp4_impl(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr, down.suh, dv_bf16, down_amax,
                               a_gate, a_up, gs_gate, gs_up, w_pool_gu, w_pool_gu_bytes, sc, st)) {
        return false;
    }
    // Quantize dv_bf16 -> a_dn at the tail of pool (disjoint from dv_bf16), then reuse [pool .. a_dn) for down strips!
    uint8_t* a_dn = pool + ((pool_bytes - a_dn_b) & ~(size_t) 255u);
    fp4d::quantize_amax(dv_bf16, down_amax, M, down.K, down.K, a_dn, gs_dn, st);
    return run_single_nvfp4_strips(down, a_dn, gs_dn, pool, (size_t) (a_dn - pool), y, ld_y, M, st);
}

}  // namespace basalt::kernels::stq_detail
