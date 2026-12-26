// src/kernels/cuda/mxfp4_uva.cuh - bounded-CTA zero-copy PCIe UVA MXFP4 gateless expert kernels.
//
// Reads host-pinned (Host VMM / UVA) MXFP4 expert weights directly over PCIe via ld.global.nc.v4.u32 (no cp.async on
// host memory, which is illegal on SM80+/WDDM). Keeps grid bounded to 24 CTAs so dense HBM kernels and on-card experts
// retain >85% of RTX 5090 SMs while PCIe 5.0 x16 streams off-card experts in parallel with the CPU AVX-512 pool.
#pragma once

#include "mxfp4_expert_staged.cuh"
#include "mxfp4_down_sparse.cuh"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ uint4 ld_uva_v4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Bounded-CTA up + squared-ReLU + Q8_1 + sparse act_mask kernel for gateless MXFP4 experts (n_embd=768, n_ff=4096)
// reading weights over PCIe UVA. Arithmetic and reduction order match native_gu_relu2_halfwarp_kernel<true> bit-for-bit.
__global__ void __launch_bounds__(256, 4)
native_gu_relu2_uva_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                           const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq,
                           uint32_t* __restrict__ act_mask) {
    const int ngrp = *n_groups;
    if (ngrp <= 0) return;

    constexpr int kEnt = 4;
    __shared__ float tile[kEnt * 32];
    __shared__ alignas(16) uint8_t stage[32 * 408];
    __shared__ alignas(16) uint8_t sx[kEnt * 864];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, l = lane & 15, pair = (lane >> 4) * 2;
    const int n_tiles = (int) (L.n_ff / 32);
    const int total_tasks = ngrp * n_tiles;
    const uint8_t* weights = stage + warp * 1632 + pair * 408;

    bool ran = false;
    for (int task = (int) blockIdx.x; task < total_tasks; task += (int) gridDim.x) {
        const int g = task / n_tiles;
        const int tile_x = task - g * n_tiles;
        const int start = grp_start[g], end = grp_start[g + 1];
        if (start >= end) continue;
        if (ran) __syncthreads();
        ran = true;

        // 32 rows * 408 B = 13,056 B = 816 x 16B over PCIe UVA; issue 3-4 independent ld.global.nc.v4 per thread.
        const uint4* src4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.up_off + (size_t) tile_x * 13056u);
        uint4* dst4 = reinterpret_cast<uint4*>(stage);
        const uint4 v0 = ld_uva_v4(src4 + tid);
        const uint4 v1 = ld_uva_v4(src4 + tid + 256);
        const uint4 v2 = ld_uva_v4(src4 + tid + 512);
        uint4 v3{};
        if (tid < 816 - 768) v3 = ld_uva_v4(src4 + tid + 768);
        dst4[tid] = v0;
        dst4[tid + 256] = v1;
        dst4[tid + 512] = v2;
        if (tid < 816 - 768) dst4[tid + 768] = v3;

        for (int e = start; e < end; e += kEnt) {
            const int n = min(kEnt, end - e);
            if (e != start) __syncthreads();
            if (warp < n) {
                const uint4* xsrc = reinterpret_cast<const uint4*>(xq + (size_t) ent_tok[e + warp] * 24u);
                uint4* xdst = reinterpret_cast<uint4*>(sx + warp * 864);
                xdst[lane] = xsrc[lane];
                if (lane < 22) xdst[lane + 32] = xsrc[lane + 32];
            }
            __syncthreads();

            auto apply = [&]<int N>() {
                float acc[N][2] = {};
#pragma unroll
                for (int pass = 0; pass < 3; pass++) {
                    const int p = pass == 0 ? 0 : 3 - pass;
                    Mxfp4Q8Half x[N];
#pragma unroll
                    for (int c = 0; c < N; c++)
                        x[c] = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + 24 * c + (l >> 1) + 8 * p, (l & 1) << 1);
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const auto w = mxfp4_load_smem<true, true>(weights + r * 408, (l >> 1) + 8 * p, (l & 1) << 1);
#pragma unroll
                        for (int c = 0; c < N; c++) {
                            const float product = mxfp4_apply_q8_half(w, x[c]);
                            if (pass == 2) acc[c][r] = __fadd_rn(acc[c][r], product);
                            else acc[c][r] += product;
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < N; c++) {
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        float v = acc[c][r];
#pragma unroll
                        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                        if (l == r) tile[32 * c + warp * 4 + pair + r] = v;
                    }
                }
            };
            auto apply_wide = [&](int n_ent) {
                float acc[kEnt][2] = {};
#pragma unroll 1
                for (int pass = 0; pass < 3; pass++) {
                    const int p = pass == 0 ? 0 : 3 - pass;
                    const int kbx = (l >> 1) + 8 * p;
                    const int iqs = (l & 1) << 1;
                    const auto w0 = mxfp4_load_smem<true, true>(weights, kbx, iqs);
                    const auto w1 = mxfp4_load_smem<true, true>(weights + 408, kbx, iqs);
#pragma unroll
                    for (int c = 0; c < kEnt; c++) {
                        if (c < 3 || n_ent == 4) {
                            const Mxfp4Q8Half xc = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + 24 * c + kbx, iqs);
                            const float p0 = mxfp4_apply_q8_half(w0, xc);
                            const float p1 = mxfp4_apply_q8_half(w1, xc);
                            if (pass == 2) {
                                acc[c][0] = __fadd_rn(acc[c][0], p0);
                                acc[c][1] = __fadd_rn(acc[c][1], p1);
                            } else {
                                acc[c][0] += p0;
                                acc[c][1] += p1;
                            }
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < kEnt; c++) {
                    if (c < 3 || n_ent == 4) {
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            float v = acc[c][r];
#pragma unroll
                            for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                            if (l == r) tile[32 * c + warp * 4 + pair + r] = v;
                        }
                    }
                }
            };
            if (n == 1) apply.template operator()<1>();
            else if (n == 2) apply.template operator()<2>();
            else apply_wide(n);
            __syncthreads();
            if (warp < n) {
                const float u = tile[32 * warp + lane];
                const float r = u <= 0.0f ? 0.0f : fmaxf(L.relu2_cap * tanhf(u / L.relu2_cap), 0.0f);
                const long long i = (long long) (e + warp) * L.n_ff + 32 * (long long) tile_x + lane;
                const int8_t q = q8_1_store_code(__fmul_rn(r, r), hq, i);
                const uint32_t b = __ballot_sync(0xffffffffu, q != 0);
                if (lane == 0) act_mask[i >> 5] = b;
            }
        }
    }
}

// Bounded-CTA column-major sparse down kernel reading scales and active columns over PCIe UVA (no cp.async).
// Grid: dim3(6, 4) = 24 CTAs for n_embd=768, CH=2 (ROWS=128). Bit-identical to native_down_colmajor_sparse_kernel.
template<int CH>
__global__ void __launch_bounds__(kSpWarps * 32, kSpMinBlocks) native_down_colmajor_sparse_uva_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    const uint32_t* __restrict__ act_mask, NativeExpertLayout L, float* __restrict__ out) {
    const int ng_exp = *n_groups;
    if (ng_exp <= 0) return;

    constexpr int ROWS = 64 * CH, R = 2 * CH;
    extern __shared__ __align__(16) uint8_t sp_smem[];
    const int e_end = grp_start[ng_exp];
    const int n_embd = (int) L.n_embd, ng = (int) (L.n_ff >> 5);
    const int r0 = (int) blockIdx.x * ROWS;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    uint8_t* sq = sp_smem;
    uint8_t* ssc = sp_smem + sp_a_bytes(ng, CH);
    float* sred = reinterpret_cast<float*>(sp_smem);
    const size_t gbytes = (size_t) n_embd * 17u;
    const int cw0 = (warp * ng) / kSpWarps, cw1 = ((warp + 1) * ng) / kSpWarps;
    const uint8_t* hqb = reinterpret_cast<const uint8_t*>(hq);
    const int lo = ((lane * CH) >> 5) * 64 + ((lane * CH) & 31);
    int g = 0, staged = -1;

    for (int e = grp_start[0] + (int) blockIdx.y; e < e_end; e += (int) gridDim.y) {
        for (;; g += 32) {
            const int gi = g + lane;
            const uint32_t past = __ballot_sync(0xffffffffu, gi < ng_exp && grp_start[gi + 1] > e);
            if (past) {
                g += __ffs(past) - 1;
                break;
            }
        }
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        // Stage entry's q8_1 row from VRAM via 16B loads (ng=128 -> 288 uint4s).
        const uint4* hsrc4 = reinterpret_cast<const uint4*>(hqb + (size_t) e * ng * kSpQ8);
        uint4* sq4 = reinterpret_cast<uint4*>(sq);
        const int nq4 = (ng * kSpQ8) / 16;
        for (int u = tid; u < nq4; u += kSpWarps * 32) sq4[u] = hsrc4[u];
        // Stage E8M0 scales from UVA host memory via 4x unrolled ld.global.nc.v4.u32.
        if (g != staged) {
            constexpr int kParts = ROWS / 16;
            const int total_u = ng * kParts;
            for (int u0 = tid; u0 < total_u; u0 += kSpWarps * 32 * 4) {
                const int u1 = u0 + 256, u2 = u0 + 512, u3 = u0 + 768;
                uint4 v0{}, v1{}, v2{}, v3{};
                if (u0 < total_u) v0 = ld_uva_v4(reinterpret_cast<const uint4*>(wd + (size_t) (u0 / kParts) * gbytes + r0 + (u0 % kParts) * 16));
                if (u1 < total_u) v1 = ld_uva_v4(reinterpret_cast<const uint4*>(wd + (size_t) (u1 / kParts) * gbytes + r0 + (u1 % kParts) * 16));
                if (u2 < total_u) v2 = ld_uva_v4(reinterpret_cast<const uint4*>(wd + (size_t) (u2 / kParts) * gbytes + r0 + (u2 % kParts) * 16));
                if (u3 < total_u) v3 = ld_uva_v4(reinterpret_cast<const uint4*>(wd + (size_t) (u3 / kParts) * gbytes + r0 + (u3 % kParts) * 16));
                if (u0 < total_u) reinterpret_cast<uint4*>(ssc + (u0 / kParts) * ROWS + (u0 % kParts) * 16)[0] = v0;
                if (u1 < total_u) reinterpret_cast<uint4*>(ssc + (u1 / kParts) * ROWS + (u1 % kParts) * 16)[0] = v1;
                if (u2 < total_u) reinterpret_cast<uint4*>(ssc + (u2 / kParts) * ROWS + (u2 % kParts) * 16)[0] = v2;
                if (u3 < total_u) reinterpret_cast<uint4*>(ssc + (u3 / kParts) * ROWS + (u3 % kParts) * 16)[0] = v3;
            }
            staged = g;
        }
        __syncthreads();
        float acc[R];
        sp_entry<CH>(wd, n_embd, ng, r0, act_mask + (size_t) e * ng, sq, ssc, cw0, cw1, lane, acc);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < R; ++b) sred[warp * ROWS + sp_row(b, lo)] = acc[b];
        __syncthreads();
        if (tid < ROWS) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kSpWarps; ++w) sum += sred[w * ROWS + tid];
            out[(size_t) ent_dst[e] * n_embd + r0 + tid] = sum;
        }
        __syncthreads();
    }
}

}  // namespace
}  // namespace basalt::kernels
