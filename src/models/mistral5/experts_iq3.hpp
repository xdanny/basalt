// src/models/mistral5/experts_iq3.hpp - build the optional CPU mirror of cold expert up projections.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

template <class Experts>
void build_iq3_mirror(Experts& p, core::ExpertTier& tier, const Geometry& g, bool uva_overridden) {
    // HOBBIT asymmetric cold-RAM IQ3_XXS CPU mirror (up projection only; VRAM, SM-UVA, and sparse down stay 100% MXFP4).
    const bool cold_iq3_env = [] {
        const char* v = std::getenv("BASALT_COLD_IQ3");
        return !v || !*v || std::atoi(v) != 0;
    }();
    if (cold_iq3_env && p.off && tier.sparse_down() && !tier.fmt(0).down_sectors && tier.peers().empty() &&
        !tier.reads_open() && g.n_latent == 768 && g.n_ff_exp == 4096 && p.learn_layers > 0 && kernels::cpu::cpu_avx512_ok()) {
        platform::HostMemory memory;
        if (!platform::host_available_memory(memory)) memory = {};
        const uint64_t avail_phys = memory.physical().available;
        const uint64_t avail_commit = memory.physical_available ? memory.commit_available : avail_phys;
        const uint64_t avail = std::min(avail_phys, avail_commit);
        constexpr uint64_t kReserve = 8ull << 30;
        const size_t mx_up_bytes = (size_t) g.n_ff_exp * (size_t) (g.n_latent / 32) * 17u;
        const size_t iq3_exp_bytes = (size_t) g.n_ff_exp * (size_t) (g.n_latent / 256) * 98u;
        const uint64_t budget = avail > kReserve ? (avail - kReserve) : 0;
        const size_t max_exps = std::min<size_t>((size_t) p.learn_layers * (size_t) g.n_expert, budget / iq3_exp_bytes);
        const size_t per_layer = max_exps / (size_t) p.learn_layers;
        if (per_layer >= 32) {
            std::vector<std::pair<int, int>> picked;
            picked.reserve((size_t) p.learn_layers * per_layer);
            for (int l = 0; l < p.learn_layers; ++l) {
                const size_t base = (size_t) l * (size_t) g.n_expert;
                size_t got = 0;
                for (int pass = 0; pass < 2 && got < per_layer; ++pass) {
                    for (int e = 0; e < g.n_expert && got < per_layer; ++e) {
                        const bool on_card = p.residency.on_card[base + e] != 0;
                        if ((pass == 0) == on_card) continue;
                        if (!tier.host_blob(l, e)) continue;
                        picked.emplace_back(l, e);
                        ++got;
                    }
                }
            }
            const size_t total_bytes = picked.size() * iq3_exp_bytes;
            uint8_t* buf = total_bytes > 0 ? (uint8_t*) platform::alloc_aligned(total_bytes, 64) : nullptr;
            uint8_t *d_mx = nullptr, *d_iq = nullptr;
            size_t batch = 0;
            if (buf) {
                for (size_t b : {size_t{16}, size_t{4}, size_t{1}}) {
                    if (cudaMalloc(&d_mx, b * mx_up_bytes) == cudaSuccess &&
                        cudaMalloc(&d_iq, b * iq3_exp_bytes) == cudaSuccess) {
                        batch = b;
                        break;
                    }
                    if (d_mx) { cudaFree(d_mx); d_mx = nullptr; }
                    if (d_iq) { cudaFree(d_iq); d_iq = nullptr; }
                    (void) cudaGetLastError();
                }
            }
            if (buf && batch > 0) {
                const auto t0 = std::chrono::steady_clock::now();
                bool qok = true;
                const int64_t blks_per_exp = (int64_t) g.n_ff_exp * (int64_t) (g.n_latent / 256);
                for (size_t i = 0; i < picked.size() && qok; i += batch) {
                    const size_t nb = std::min(batch, picked.size() - i);
                    for (size_t k = 0; k < nb && qok; ++k) {
                        const auto [l, e] = picked[i + k];
                        const uint8_t* src = tier.host_blob(l, e) + tier.fmt(l).up_off;
                        if (cudaMemcpy(d_mx + k * mx_up_bytes, src, mx_up_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            qok = false;
                    }
                    if (qok && !quantize_mxfp4_to_iq3_xxs(d_mx, d_iq, (int64_t) nb * blks_per_exp, nullptr))
                        qok = false;
                    if (qok && cudaMemcpy(buf + i * iq3_exp_bytes, d_iq, nb * iq3_exp_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                        qok = false;
                }
                cudaFree(d_mx);
                cudaFree(d_iq);
                if (qok) {
                    p.iq3_buf = buf;
                    p.iq3_up.assign(p.tab_n(), nullptr);
                    for (size_t i = 0; i < picked.size(); ++i) {
                        const auto [l, e] = picked[i];
                        p.iq3_up[(size_t) l * (size_t) g.n_expert + (size_t) e] = buf + i * iq3_exp_bytes;
                    }
                    p.iq3_fmt.resize((size_t) p.n_layers);
                    for (int l = 0; l < p.n_layers; ++l) {
                        kernels::cpu::NativeFmt nf = tier.fmt(l);
                        nf.gu_type = GGML_TYPE_IQ3_XXS;
                        nf.up_type = GGML_TYPE_IQ3_XXS;
                        nf.gu_act = GGML_TYPE_Q8_K;
                        nf.gu_row = nf.up_row = (size_t) (g.n_latent / 256) * 98u;
                        nf.up_off = 0;
                        nf.act_bytes = (size_t) (g.n_latent / 256) * 292u;
                        p.iq3_fmt[(size_t) l] = nf;
                    }
                    p.quant_iq3.assign((size_t) p.rows_cap, 0);
                    p.iq3_on = true;
                    // Rebalance PCIe UVA spillover down from 38% -> 28% when IQ3_XXS accelerates the CPU pool by ~30%.
                    if (p.uva_on && !uva_overridden) p.uva_pct = 28;
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    basalt::log::info("basalt mistral5",
                                      "experts: HOBBIT cold-RAM IQ3_XXS up mirror active (%zu/%d per layer, %.2f GiB RAM, "
                                      "avail phys %.1f / commit %.1f GiB, uva=%d%%, built on GPU in %.2f s)",
                                      per_layer, g.n_expert, (double) total_bytes / (double) (1ull << 30),
                                      (double) avail_phys / (double) (1ull << 30),
                                      (double) avail_commit / (double) (1ull << 30), p.uva_pct, dt);
                } else {
                    (void) cudaGetLastError();
                    platform::free_aligned(buf);
                    basalt::log::warn("basalt mistral5", "experts: HOBBIT cold-RAM IQ3_XXS mirror failed during GPU quantize; using MXFP4");
                }
            } else {
                if (buf) platform::free_aligned(buf);
                basalt::log::warn("basalt mistral5", "experts: HOBBIT cold-RAM IQ3_XXS mirror skipped (alloc failed; avail phys %.1f / commit %.1f GiB)",
                                  (double) avail_phys / (double) (1ull << 30), (double) avail_commit / (double) (1ull << 30));
            }
        } else {
            basalt::log::info("basalt mistral5", "experts: HOBBIT cold-RAM IQ3_XXS mirror skipped (avail phys %.1f / commit %.1f GiB < 8 GiB reserve)",
                              (double) avail_phys / (double) (1ull << 30), (double) avail_commit / (double) (1ull << 30));
        }
    }
}

}  // namespace basalt::models::mistral5
