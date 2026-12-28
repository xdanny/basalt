// include/basalt/kernels/route_lossy.hpp - the opt-in routing changes that trade accuracy for fewer missed experts
// (--route-tail-skip, --route-prior, --route-tail-skip-share, --route-substitution-gap; basalt/model/route_flags.hpp):
// which experts the GPUs hold, the tail skip's rule, and the share and swap changes.
//
// All change the output, so a model applies them to its decode windows only.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ROUTE_LOSSY_HD __host__ __device__
#else
#define ROUTE_LOSSY_HD
#endif

namespace basalt::kernels {

/// One layer's residency tables, one per GPU tier ([n_expert]: the expert's slot, or -1). A GPU holds an expert
/// when any table has a slot for it.
struct ResidentTabs {
    static constexpr int kMax = 4;
    const int32_t* t[kMax] = {};
    int n = 0;
    void add(const int32_t* tab) { if (tab != nullptr && n < kMax) t[n++] = tab; }
    ROUTE_LOSSY_HD bool held(int32_t e) const {
        bool in = false;
        for (int q = 0; q < n; ++q) in |= t[q][e] >= 0;
        return in;
    }
};

/// The most window entries (tokens x k) one route_tail_skip call takes.
constexpr int kRouteTailSkipMax = 128;

/// The rank (0-based) of entry i by router weight among its token's k entries: the heavier first, a tie to the lower slot.
ROUTE_LOSSY_HD inline int route_weight_rank(const float* w, int i, int k) {
    const float wi = w[i];
    const int base = i - i % k;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        rank += wj > wi || (wj == wi && base + j < i);
    }
    return rank;
}

/// Whether entry i is dropped: its expert `miss`es every GPU and every entry of the window naming that expert is in its
/// token's tail (`tail[j]`: rank R or lower).
ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && !tail[j]) drop = false;
    return drop;
}

/// --route-tail-skip: an entry whose expert no GPU holds and that every entry naming that expert ranks `rank` or lower by
/// router weight in its token (0-based, of k) gets id -1 and weight 0; the other weights are kept. n_entries <= 128;
/// rank outside 1..k-1 leaves the window as it is.
/// counts (device, optional): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream);

/// The tokens of one route_good_lossy window, and the most routed experts per token it takes.
constexpr int kRouteGoodLossyRows = 32;
constexpr int kRouteGoodLossyMaxK = 16;

/// --route-tail-skip-share (`share`) and --route-substitution-gap (`gap`; 0 = off) over a router's choice: ids and
/// weights [n_tokens][k], picked from `logits` [n_tokens][n_expert] under `gate` (RouterGate: SqrtSoftplus or Sigmoid,
/// `bias` [n_expert] or null), each weight the expert's score over the chosen ones' sum times weight_scale.  Each window
/// of kRouteGoodLossyRows tokens (the last may be shorter) on its own:
///   p, an entry's share: its gate score over the sum of its token's k (a token whose sum is not finite and positive is
///   left as it is, its p 0);
///   share: a token's entries no GPU holds, lightest first (a tie to the later slot), are drop candidates while their p
///   sums to `share` or less;
///   gap: each other entry no GPU holds with finite gate score and biased score (`s + bias`), in slot order, takes the held
///   expert its token does not name with the highest finite biased score `b = s + bias` (then the higher gate score `s`,
///   then the lower id) when that biased score is at most `gap` times the token's summed gate score below the entry's own
///   biased score; its weight becomes `min(s(c*), s_entry)` over the token's sum times `weight_scale`;
///   share: a candidate whose expert no other entry of the window still runs from the CPU gets id -1 and weight 0.
/// The other weights are kept.  orig_ids and orig_p ([n_tokens][k], optional): the ids as given and each entry's p.
/// counts (device, optional; ExpertTier::route_counts): [6] entries, [7] entries no GPU holds, [8] entries dropped,
/// [9] entries swapped (added to).  k <= 16, n_expert <= 512.
void route_good_lossy(const float* logits, const float* bias, const ResidentTabs& held, int n_tokens, int k, int n_expert,
                      int gate, float weight_scale, float share, float gap, int32_t* ids, float* weights,
                      int32_t* orig_ids, float* orig_p, unsigned long long* counts, void* stream);

}  // namespace basalt::kernels
