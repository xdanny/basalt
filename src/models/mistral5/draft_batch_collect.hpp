// src/models/mistral5/draft_batch_collect.hpp - settle, history-flush, and pending-draft cleanup for draft_batch
// (kept free of CUDA headers so CPU tests can exercise failure paths directly).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

inline constexpr int kBatchIoPlanes = 3;
inline constexpr int kHistoryIoPlanes = 2;

// Offset in int32_t elements for staging slot `slot` of `b.io_h` (shared by batch_init, batch_stage, and history_flush).
inline constexpr size_t batch_io_slot_offset(int slot, int rows) {
    return (size_t) slot * (size_t) kBatchIoPlanes * (size_t) rows;
}

// One chain's picks followed by its probabilities (log probabilities for a full head), both [depth][rows].
// A slot reads its column after draft_end synchronizes the shared stream.
struct BatchDraftOutput {
    int32_t* picks = nullptr;
    int rows = 0, depth = 0;

    size_t count() const { return (size_t) rows * depth; }
    size_t bytes() const { return count() * (sizeof(int32_t) + sizeof(float)); }
    float* probs() const { return reinterpret_cast<float*>(picks + count()); }
    size_t index(int step, int row) const { return (size_t) step * rows + row; }
};

// Calls `ready(i)` for each slot in order, stopping at the first failing result while still calling `flush(herr)` for
// rows queued by earlier slots. Calls `clear()` to drop unissued pending drafts whenever either `ready` or `flush`
// fails, preserving `herr` in the returned message when both fail.
template <class Result, class ReadyFn, class FlushFn, class ClearFn, class MakeErrorFn>
Result collect_draft_batch(int count, ReadyFn&& ready, FlushFn&& flush, ClearFn&& clear, MakeErrorFn&& make_error) {
    Result bad{};
    for (int i = 0; i < count; ++i) {
        Result r = ready(i);
        if (!r.ok()) {
            bad = r;
            break;
        }
    }
    std::string herr;
    const bool flushed = flush(herr);
    if (!bad.ok() || !flushed) {
        clear();
        if (!bad.ok()) {
            if (!flushed && !herr.empty()) bad.message += "; history flush: " + herr;
            return bad;
        }
        return make_error(herr);
    }
    return bad;
}

}  // namespace basalt::models::mistral5
