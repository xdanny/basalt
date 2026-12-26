// include/basalt/spec/suffix_drafter.hpp - the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// A suffix automaton tracks the newest end of each distinct suffix up to max_match. The last insertion
// saves its previous match, so an idle propose() needs no search. A second, optional automaton sees escaped
// prompt text and follows the generated tokens without inserting them. Neither index retains tokenizer state.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace basalt::spec {

class SuffixDrafter {
public:
    static constexpr int LONG_ORDER = 8;

    /// The rows a copy may fill. A greedy, unconstrained one takes the verifier's whole width. A sampled continuation, or
    /// one under a grammar, tends to diverge earlier, leaving most of a wide verification unused: it goes as wide as
    /// `wide_cap`, the width its own copies have earned (WideCopy, draft_policy.hpp; 0: the regular window). Keep the
    /// regular window at a short tail.
    static constexpr int lookup_rows(int neural, int lookup, int64_t room, bool greedy, bool constrained, int wide_cap = 0) {
        if (room <= neural) return neural;
        if (!greedy || constrained) {
            if (wide_cap <= neural || lookup <= neural) return neural;
            if (wide_cap < lookup) lookup = wide_cap;
        }
        return room < lookup ? (int) room : lookup;
    }

    /// Whether a lookup proposal may replace neural drafts when `allow_override` is false.
    /// Under sampling, conditioning adoption on `lookup0 == draft0` changes whether row 0 uses the p/q check
    /// or a direct draw from p, biasing the marginal away from `lookup0`.
    static constexpr bool lookup_adopt_allowed(int n_draft, int32_t lookup0, int32_t draft0,
                                               bool allow_override, bool sampled) noexcept {
        if (n_draft <= 0 || allow_override) return true;
        if (sampled) return false;
        return lookup0 == draft0;
    }

    /// The proposals that let a lookup window replace a drafter's launch: the window's own room (window - 1 tokens) up
    /// to the drafter's fill cap. The cap is LONG_ORDER unless the model raises it (ModelSession::lookup_fill_cap): a
    /// model with a per-token side table fills its window's whole room, every other model asks at most LONG_ORDER's.
    int fill_tokens(int window) const { return window - 1 < fill_cap_ ? window - 1 : fill_cap_; }

    /// Whether a lookup proposal may replace this round's drafter launch: a long match behind the tail, proposals that
    /// fill the window (fill_tokens), and a policy that trusts the lookup. A request whose grammar is on never skips:
    /// the grammar may prune every lookup proposal, and the launch is what leaves the neural drafts behind them.
    bool replaces_launch(int match, int proposals, int window, bool policy_trusts, bool grammar) const {
        return window >= 2 && !grammar && policy_trusts && match >= 2 * LONG_ORDER && proposals >= fill_tokens(window);
    }

    /// At most two epochs of capacity_tokens retained. Rollover rebuilds from the newest complete epoch.
    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19,
                           int fill_cap = LONG_ORDER);

    void reset();
    /// Synchronize the history to `tokens[0..n)`: extends incrementally if the current history is a prefix, else resets.
    void sync(const int32_t* tokens, size_t n);
    /// Sync then append the first pick. Returns true when a prepared index replaces a rebuild.
    bool sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Mark the boundary of the current reply, including a prompt tail still pending in a slot.
    void start_reply(size_t prompt_tokens);
    /// Empty bytes separate ordinary spans. The encoder treats its entire argument as plain text.
    /// Both callbacks run synchronously, only at admission.
    using Bytes = std::function<std::string_view(int32_t)>;
    using Encode = std::function<bool(std::string_view, std::vector<int32_t>&)>;
    void index_escaped(const int32_t* tokens, size_t n, const Bytes& bytes, const Encode& encode);

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    /// Idempotent: repeated calls without an append() in between return the same proposals.
    int propose(int max_k, int32_t* out);
    /// Propose next tokens as if `extra[0..extra_n)` were appended to the history, without mutating the index.
    int propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out = nullptr) const;

    /// A periodic continuation from the last generated tokens. Only a proposal, every row needs verification.
    /// With prompt_numbers, one irregular numeric field may follow an unambiguous list in the prompt.
    int propose_series(size_t generated, int cap, int32_t* out, const std::function<std::string_view(int32_t)>& bytes,
                       const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers = false) const;

    /// Reordered fields from the prompt, when three completed reply rows agree on one mapping.
    /// A control token has no bytes. The encoder uses only immutable tables and local scratch.
    int propose_fields(size_t generated, int cap, int32_t* out, const std::function<std::string_view(int32_t)>& bytes,
                       const std::function<bool(std::string_view, std::vector<int32_t>&)>& encode) const;

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    /// A shared round cannot widen. Skip the policy comparison for incidental short repeats.
    bool has_long_match() const {
        return hist_.size() + dropped_ >= boundary_ + LONG_ORDER &&
               (previous_.length >= LONG_ORDER || quoted_.length >= LONG_ORDER);
    }
    size_t size() const { return hist_.size(); }

private:
    struct Match {
        size_t next = 0;
        int length = 0;
    };
    struct Path {
        uint32_t state = 0;
        uint32_t length = 0;
    };
    struct Automaton {
        struct State {
            uint32_t length = 0, link = 0, first = 0, end = 0;
        };
        struct Edge {
            uint32_t from = 0, to = 0, next = 0;
            int32_t token = 0;
        };
        std::vector<State> states{{}};
        std::vector<Edge> edges{{}};
        std::vector<uint32_t> table;
        uint32_t last = 0;
        Path tail{};
        void clear();
        size_t slot(uint32_t from, int32_t token) const;
        void add(uint32_t from, int32_t token, uint32_t to);
        Match extend(int32_t token, uint32_t limit);
        void advance(Path& path, int32_t token, uint32_t limit) const;
        Match match(Path path) const { return {states[path.state].end, (int) path.length}; }
    };
    bool is_prefix_of(const int32_t* tokens, size_t n) const;
    void sync_prefix(const int32_t* tokens, size_t n, bool extend);
    int query(const int32_t* extra, size_t count, int max_k, int32_t* out, Match& match, bool& escaped) const;

    int min_match_, max_match_, fill_cap_;
    size_t capacity_, dropped_ = 0, boundary_ = 0;
    std::vector<int32_t> hist_, escaped_;
    Automaton raw_, shadow_;
    Path quoted_{};
    Match previous_{};
    int last_match_ = 0;
    size_t cursor_next_ = 0;   // keep following a verified source even when another match ties at max_match
};

}  // namespace basalt::spec
