// src/models/mistral5/kernels/mxfp4_to_iq3.cu - fast GPU MXFP4 -> IQ3_XXS quantizer for HOBBIT cold-RAM CPU mirrors.
//
// Each warp (32 lanes) quantizes one 256-weight superblock (8 consecutive block_mxfp4 = 136 bytes -> 1 block_iq3_xxs =
// 98 bytes): lane l handles 8 weights (subblock ib32 = l >> 2, 8-weight group g4 = l & 3) using exact GGML block_mxfp4
// split-half nibble layout and exact block_iq3_xxs grid/parity-sign/subblock-scale layout.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

__device__ __constant__ float c_kvalues_mxfp4[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
    0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
};

// Exact copy of GGML iq3xxs_grid[256] from include/basalt/ggml/ggml_common.h.
__device__ __constant__ uint32_t c_iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2u ? (0x00200000u << x) : ((uint32_t) (x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t find_best_grid(const float4* __restrict__ s_grid, const float* __restrict__ s_n2,
                                                  float t0, float t1, float t2, float t3, float db,
                                                  float& out_dot, float& out_n2) {
    float best_score = -1e30f;
    float best_dot = 0.f;
    float best_n2 = 64.f;
    uint8_t best_idx = 0;
    const float half_db = 0.5f * db;
#pragma unroll 4
    for (int i = 0; i < 256; ++i) {
        const float4 g = s_grid[i];
        const float d = fmaf(t0, g.x, fmaf(t1, g.y, fmaf(t2, g.z, t3 * g.w)));
        const float n2 = s_n2[i];
        const float sc = fmaf(-half_db, n2, d);
        if (sc > best_score) {
            best_score = sc;
            best_dot = d;
            best_n2 = n2;
            best_idx = (uint8_t) i;
        }
    }
    out_dot = best_dot;
    out_n2 = best_n2;
    return best_idx;
}

__global__ void __launch_bounds__(256)
quantize_mxfp4_to_iq3_xxs_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    __shared__ float4 s_grid[256];
    __shared__ float s_n2[256];
    {
        const uint32_t v = c_iq3xxs_grid[threadIdx.x];
        const float g0 = (float) (v & 0xFFu);
        const float g1 = (float) ((v >> 8) & 0xFFu);
        const float g2 = (float) ((v >> 16) & 0xFFu);
        const float g3 = (float) ((v >> 24) & 0xFFu);
        s_grid[threadIdx.x] = make_float4(g0, g1, g2, g3);
        s_n2[threadIdx.x] = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3;
    }
    __syncthreads();

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_id = (int64_t) blockIdx.x * 8 + warp_in_blk;
    if (blk_id >= n_blocks) return;

    const int ib32 = lane >> 2;
    const int g4 = lane & 3;
    const uint8_t* mx = src + blk_id * 136 + ib32 * 17;
    const float d_mx = e8m0_to_fp32_half(mx[0]);
    const int q_off = (g4 & 1) * 8;
    const int shift = (g4 >> 1) * 4;

    float w[8];
    uint32_t sm = 0u;
    float min_abs = 1e30f;
    int min_j = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t nib = (mx[1 + q_off + j] >> shift) & 0x0Fu;
        const float v = d_mx * c_kvalues_mxfp4[nib];
        w[j] = v;
        if (v < 0.f) sm |= (1u << j);
        const float av = fabsf(v);
        if (av < min_abs) {
            min_abs = av;
            min_j = j;
        }
    }
    if (__popc(sm) & 1) sm ^= (1u << min_j);
    const uint32_t si7 = sm & 127u;

    float t[8];
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        t[j] = ((sm >> j) & 1u) ? -w[j] : w[j];
        amax = fmaxf(amax, fabsf(t[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    float db = amax > 0.f ? (amax / 54.0f) : 0.f;
    uint8_t q0 = 0, q1 = 0;
    float dot0 = 0.f, n20 = 64.f, dot1 = 0.f, n21 = 64.f;
    for (int it = 0; it < 2; ++it) {
        q0 = find_best_grid(s_grid, s_n2, t[0], t[1], t[2], t[3], db, dot0, n20);
        q1 = find_best_grid(s_grid, s_n2, t[4], t[5], t[6], t[7], db, dot1, n21);
        float sdot = dot0 + dot1;
        float sn2 = n20 + n21;
        sdot += __shfl_xor_sync(0xffffffffu, sdot, 1);
        sdot += __shfl_xor_sync(0xffffffffu, sdot, 2);
        sn2 += __shfl_xor_sync(0xffffffffu, sn2, 1);
        sn2 += __shfl_xor_sync(0xffffffffu, sn2, 2);
        db = (sn2 > 0.f && sdot > 0.f) ? (sdot / sn2) : 0.f;
    }

    // Superblock scale d across all 8 subblocks (32 lanes): db_q = d * (2 * ls + 1) * 0.25f.
    float max_db = db;
    max_db = fmaxf(max_db, __shfl_xor_sync(0xffffffffu, max_db, 4));
    max_db = fmaxf(max_db, __shfl_xor_sync(0xffffffffu, max_db, 8));
    max_db = fmaxf(max_db, __shfl_xor_sync(0xffffffffu, max_db, 16));

    __half d_h = __float2half(max_db / 7.75f);
    float d_val = __half2float(d_h);
    int ls = 0;
    if (d_val > 0.f) {
        ls = (int) rintf((db / (d_val * 0.25f) - 1.0f) * 0.5f);
        ls = ls < 0 ? 0 : (ls > 15 ? 15 : ls);
    }
    const float db_q = d_val * (float) (2 * ls + 1) * 0.25f;
    q0 = find_best_grid(s_grid, s_n2, t[0], t[1], t[2], t[3], db_q, dot0, n20);
    q1 = find_best_grid(s_grid, s_n2, t[4], t[5], t[6], t[7], db_q, dot1, n21);

    // Final optimal superblock d refinement given fixed quantized (ls, q0, q1).
    const float w_sc = (float) (2 * ls + 1) * 0.25f;
    float num = w_sc * (dot0 + dot1);
    float den = w_sc * w_sc * (n20 + n21);
    for (int o = 16; o > 0; o >>= 1) {
        num += __shfl_xor_sync(0xffffffffu, num, o);
        den += __shfl_xor_sync(0xffffffffu, den, o);
    }
    if (den > 0.f && num > 0.f) d_h = __float2half(num / den);

    uint8_t* out = dst + blk_id * 98;
    if (lane == 0) {
        const uint16_t dh_bits = __half_as_ushort(d_h);
        out[0] = (uint8_t) (dh_bits & 0xFFu);
        out[1] = (uint8_t) (dh_bits >> 8);
    }
    out[2 + 2 * lane + 0] = q0;
    out[2 + 2 * lane + 1] = q1;

    const uint32_t s0 = __shfl_sync(0xffffffffu, si7, ib32 * 4 + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, si7, ib32 * 4 + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, si7, ib32 * 4 + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, si7, ib32 * 4 + 3);
    if (g4 == 0) {
        const uint32_t aux = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | ((uint32_t) ls << 28);
        uint8_t* ss = out + 66 + 4 * ib32;
        ss[0] = (uint8_t) (aux & 0xFFu);
        ss[1] = (uint8_t) ((aux >> 8) & 0xFFu);
        ss[2] = (uint8_t) ((aux >> 16) & 0xFFu);
        ss[3] = (uint8_t) ((aux >> 24) & 0xFFu);
    }
}

}  // namespace

bool quantize_mxfp4_to_iq3_xxs(const uint8_t* d_mxfp4, uint8_t* d_iq3, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0) return true;
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);
    quantize_mxfp4_to_iq3_xxs_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(d_mxfp4, d_iq3, n_blocks);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::models::mistral5
