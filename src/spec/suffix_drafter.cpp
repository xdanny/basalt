// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <string>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

void SuffixDrafter::Automaton::clear() {
    states.assign(1, {});
    edges.assign(1, {});
    table.clear();
    last = 0;
    tail = {};
}

size_t SuffixDrafter::Automaton::slot(uint32_t from, int32_t token) const {
    const size_t mask = table.size() - 1;
    size_t i = mix(((uint64_t) from << 32) | (uint32_t) token) & mask;
    while (table[i]) {
        const Edge& e = edges[table[i]];
        if (e.from == from && e.token == token) break;
        i = (i + 1) & mask;
    }
    return i;
}

void SuffixDrafter::Automaton::add(uint32_t from, int32_t token, uint32_t to) {
    if (edges.size() * 3 > table.size() * 2) {
        table.assign(std::max<size_t>(64, 2 * table.size()), 0);
        for (uint32_t i = 1; i < edges.size(); ++i)
            table[slot(edges[i].from, edges[i].token)] = i;
    }
    const uint32_t id = (uint32_t) edges.size();
    edges.push_back({from, to, states[from].first, token});
    table[slot(from, token)] = id;
    states[from].first = id;
}

// A state represents lengths strictly above its suffix link's length through its own. Falling back
// loses at least one matched token. A successful transition adds one, subject to the query limit.
void SuffixDrafter::Automaton::advance(Path& path, int32_t token, uint32_t limit) const {
    if (table.empty()) return;
    for (;;) {
        if (const uint32_t e = table[slot(path.state, token)]) {
            path.state = edges[e].to;
            path.length = std::min(limit, path.length + 1);
            while (states[states[path.state].link].length >= path.length) path.state = states[path.state].link;
            return;
        }
        if (!path.state) return;
        path.state = states[path.state].link;
        path.length = states[path.state].length;
    }
}

SuffixDrafter::Match SuffixDrafter::Automaton::extend(int32_t token, uint32_t limit) {
    const uint32_t cur = (uint32_t) states.size(), n = states[last].length + 1;
    states.push_back({n, 0, 0, 0});
    uint32_t p = last;
    for (;;) {
        const uint32_t e = table.empty() ? 0 : table[slot(p, token)];
        if (e) {
            const uint32_t q = edges[e].to;
            if (states[q].length == states[p].length + 1) {
                states[cur].link = q;
            } else {
                const uint32_t clone = (uint32_t) states.size();
                states.push_back({states[p].length + 1, states[q].link, 0, states[q].end});
                for (uint32_t j = states[q].first; j; j = edges[j].next)
                    add(clone, edges[j].token, edges[j].to);
                states[cur].link = states[q].link = clone;
                if (tail.state == q && tail.length <= states[clone].length) tail.state = clone;
                for (;;) {
                    const uint32_t id = table[slot(p, token)];
                    if (!id || edges[id].to != q) break;
                    edges[id].to = clone;
                    if (!p) break;
                    p = states[p].link;
                }
            }
            break;
        }
        add(p, token, cur);
        if (!p) break;
        p = states[p].link;
    }
    last = cur;
    // Start at the bounded tail, never at the head of a potentially million-link run of identical tokens.
    // Save the newest previous occurrence before marking this prefix's suffixes (at most limit links).
    if (n <= limit) tail = {cur, n};
    else advance(tail, token, limit);
    Match best;
    for (uint32_t v = tail.state; v; v = states[v].link) {
        State& s = states[v];
        if (!best.length && s.end) best = {s.end, (int) std::min(limit, s.length)};
        s.end = n;
    }
    return best;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, int fill_cap)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)), fill_cap_(std::max(1, fill_cap)),
      capacity_(std::clamp<size_t>(capacity_tokens, 1, UINT32_MAX / 6)) {}

void SuffixDrafter::reset() {
    hist_.clear();
    raw_.clear();
    dropped_ = 0;
    previous_ = {};
    start_reply(0);
}

void SuffixDrafter::start_reply(size_t prompt_tokens) {
    boundary_ = prompt_tokens;
    last_match_ = 0;
    cursor_next_ = 0;
    shadow_.clear();
    escaped_.clear();
    quoted_ = {};
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    return !dropped_ && hist_.size() <= n &&
           (hist_.empty() || std::memcmp(hist_.data(), tokens, hist_.size() * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend) {
    if (!extend) reset();
    else start_reply(0);
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend = is_prefix_of(tokens, n);
    if ((!extend || hist_.empty()) && prepared && !prepared->dropped_ && capacity_ == prepared->capacity_ &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && fill_cap_ == prepared->fill_cap_ &&
        prepared->hist_.size() == n + 1 && prepared->hist_.back() == pick &&
        (!n || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        *this = *prepared;
        start_reply(0);
        return true;
    }
    sync_prefix(tokens, n, extend);
    append(pick);
    return false;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // Keep one full epoch at rollover. Each token is indexed at most twice, with a hard two-epoch bound.
        if (hist_.size() == 2 * capacity_) {
            hist_.erase(hist_.begin(), hist_.begin() + capacity_);
            dropped_ += capacity_;
            cursor_next_ = cursor_next_ > capacity_ ? cursor_next_ - capacity_ : 0;
            raw_.clear();
            for (int32_t t : hist_) raw_.extend(t, max_match_);
        }
        const int32_t token = tokens[i];
        if (cursor_next_)
            cursor_next_ = cursor_next_ < hist_.size() && hist_[cursor_next_] == token ? cursor_next_ + 1 : 0;
        if (!escaped_.empty() && dropped_ + hist_.size() >= boundary_) shadow_.advance(quoted_, token, max_match_);
        hist_.push_back(token);
        previous_ = raw_.extend(token, max_match_);
    }
}

void SuffixDrafter::index_escaped(const int32_t* tokens, size_t n, const Bytes& bytes, const Encode& encode) {
    shadow_.clear();
    escaped_.clear();
    quoted_ = {};
    if (!bytes || !encode) return;
    // Bound token decoding, BPE work and shadow storage independently of context. Keep the newest passages.
    constexpr size_t max_bytes = 96 * 1024, max_tokens = 32768;
    const size_t floor = n - std::min({n, capacity_, max_tokens});
    size_t begin = n, left = max_bytes;
    while (begin > floor) {
        const size_t width = bytes(tokens[begin - 1]).size();
        if (width > left) break;
        left -= width;
        --begin;
    }
    std::vector<int32_t> ids;
    std::string text;
    text.reserve(max_bytes - left);
    int lines = 0;
    bool code = false;
    // Visit passages newest first so the token cap bounds stored IDs even for dense input.
    size_t end = n;
    while (end > begin) {
        size_t first = end;
        while (first > begin && !bytes(tokens[first - 1]).empty()) --first;
        for (size_t i = first; i < end; ++i) {
            const auto piece = bytes(tokens[i]);
            for (unsigned char c : piece) {
                switch (c) {
                case '\n': text += "\\n"; ++lines; break;
                case '\t': text += "\\t"; code = true; break;
                case '\r': text += "\\r"; break;
                case '\b': text += "\\b"; break;
                case '\f': text += "\\f"; break;
                case '"': case '\\': text += '\\'; text += (char) c; code = true; break;
                default:
                    if (c < 32) {
                        constexpr char hex[] = "0123456789abcdef";
                        text += "\\u00";
                        text += hex[c >> 4];
                        text += hex[c & 15];
                    } else {
                        if (c == '{' || c == '=' || c == ';' || c == '(' || c == '`') code = true;
                        text += (char) c;
                    }
                }
            }
        }
        ids.clear();
        if (lines >= 2 && code && encode(text, ids) && !ids.empty()) {
            if (!escaped_.empty()) escaped_.push_back(-1);
            const size_t keep = std::min(ids.size(), max_tokens - escaped_.size());
            escaped_.insert(escaped_.end(), ids.rbegin(), ids.rbegin() + keep);
            if (escaped_.size() == max_tokens) break;
        }
        text.clear();
        lines = 0;
        code = false;
        end = first > begin ? first - 1 : begin;
    }
    if (escaped_.empty()) return;
    std::reverse(escaped_.begin(), escaped_.end());
    shadow_.states.reserve(2 * escaped_.size());
    shadow_.edges.reserve(3 * escaped_.size());
    size_t slots = 64;
    while (slots < 4 * escaped_.size()) slots *= 2;
    shadow_.table.assign(slots, 0);
    for (int32_t t : escaped_) shadow_.extend(t, max_match_);
    for (size_t i = boundary_ > dropped_ ? boundary_ - dropped_ : 0; i < hist_.size(); ++i)
        shadow_.advance(quoted_, hist_[i], max_match_);
}

int SuffixDrafter::query(const int32_t* extra, size_t count, int max_k, int32_t* out, Match& best, bool& escaped) const {
    const size_t n = hist_.size(), total = n + count;
    if (max_k <= 0 || total + dropped_ < boundary_ + min_match_) return 0;
    const int limit = (int) std::min<size_t>(max_match_, dropped_ + total - boundary_);
    const auto at = [&](size_t i) { return i < n ? hist_[i] : extra[i - n]; };
    const auto length = [&](size_t pos) {
        int len = 0;
        while (len < limit && pos > (size_t) len && at(pos - 1 - len) == at(total - 1 - len)) ++len;
        return len;
    };
    size_t pos = cursor_next_;
    for (size_t i = 0; pos && i < count; ++i) pos = pos < n + i && at(pos) == extra[i] ? pos + 1 : 0;
    if (pos && pos < total) best = {pos, length(pos)};
    if (best.length < min_match_) {
        best = previous_;
        if (count) {
            Path path = raw_.tail;
            for (size_t i = 0; i < count; ++i) raw_.advance(path, extra[i], max_match_);
            best = raw_.match(path);
            // Occurrences ending inside the hypothetical extension are absent from the index.
            for (size_t p = n + 1; p < total; ++p) {
                const int len = length(p);
                if (len >= std::min(limit, best.length)) best = {p, len};
            }
        }
        best.length = std::min(limit, best.length);
    }
    if (!escaped_.empty()) {
        Path path = quoted_;
        for (size_t i = 0; i < count; ++i) shadow_.advance(path, extra[i], max_match_);
        const Match alt = shadow_.match(path);
        if (alt.length >= std::max(LONG_ORDER, min_match_) && alt.length > best.length &&
            alt.next < escaped_.size() && escaped_[alt.next] >= 0) {
            escaped = true;
            best = alt;
            int k = 0;
            for (size_t i = best.next; i < escaped_.size() && k < max_k && escaped_[i] >= 0; ++i) out[k++] = escaped_[i];
            return k;
        }
    }
    if (best.length < min_match_) return 0;
    int k = 0;
    for (size_t i = best.next; i < total && k < max_k; ++i) out[k++] = at(i);
    return k;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    Match best;
    bool escaped = false;
    const int k = query(nullptr, 0, max_k, out, best, escaped);
    last_match_ = k ? best.length : 0;
    cursor_next_ = k && !escaped ? best.next : 0;
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t count, int max_k, int32_t* out, int* match_out) const {
    Match best;
    bool escaped = false;
    const int k = query(extra, count, max_k, out, best, escaped);
    if (match_out) *match_out = k ? best.length : 0;
    return k;
}

// Look for a repeated layout in committed output. At least half the positions must be identical in
// three successive blocks. Others can repeat over a longer cycle, advance in equal
// steps or follow a list in the prompt. Stop at the first unknown piece.
int SuffixDrafter::propose_series(size_t generated, int cap, int32_t* out,
                                  const std::function<std::string_view(int32_t)>& bytes,
                                  const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers) const {
    constexpr int max_stride = 256;   // bound the search independently of context length
    constexpr int max_cycle = 4;
    const int n = (int) std::min({generated, hist_.size(), (size_t) max_stride * 2 * max_cycle});
    if (n < 3 * LONG_ORDER || cap < LONG_ORDER) return 0;
    const int32_t* end = hist_.data() + hist_.size();
    if (bytes(end[-1]).empty()) return 0;
    auto number = [](std::string_view s, uint32_t& value) {
        if (s.empty() || s.front() < '0' || s.front() > '9' || (s.size() > 1 && s.front() == '0')) return false;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    };
    // Scan the prompt tail at most once per window. Control tokens separate lists.
    auto following = [&](const int32_t* col, int stride) -> int32_t {
        const size_t stop = hist_.size() - generated;
        int32_t x = -1, y = -1, z = -1, next = -1;
        for (size_t i = stop - std::min<size_t>(stop, 2048); i < stop; ++i) {
            const int32_t id = hist_[i];
            const auto s = bytes(id);
            if (s.empty()) { x = y = z = -1; continue; }
            uint32_t value;
            if (!number(s, value)) continue;
            if (x == col[-2 * stride] && y == col[-stride] && z == col[0]) {
                if (next >= 0 && next != id) return -1;
                next = id;
            }
            x = y;
            y = z;
            z = id;
        }
        return next;
    };
    // Some tokenizers split every decimal digit. Advance a fixed-width counter
    // as one number so a carry can change a previously constant column.
    auto digit = [&](int32_t token) {
        const std::string_view s = bytes(token);
        return s.size() == 1 && s[0] >= '0' && s[0] <= '9' ? s[0] - '0' : -1;
    };
    auto digit_run = [&](const int32_t* col, int stride, int k) {
        if (digit(*col) < 0) return 0;
        const int32_t* first = col;
        const int32_t* last = col + 1;
        while (first - 2 * stride > end - n && digit(first[-1]) >= 0) --first;
        while (last < end && digit(*last) >= 0) ++last;
        const int width = (int) (last - first);
        if (width < 2 || width > 9 || last == end || first - 2 * stride == end - n) return 0;
        int value[3] = {};
        for (int row = 0; row < 3; ++row) {
            const int32_t* r = first - row * stride;
            if (digit(r[-1]) >= 0 || digit(r[width]) >= 0) return 0;
            for (int i = 0; i < width; ++i) {
                const int d = digit(r[i]);
                if (d < 0 || (i == 0 && d == 0)) return 0;
                value[row] = 10 * value[row] + d;
            }
        }
        const int64_t step = value[0] - value[1];
        if (step != value[1] - value[2]) return 0;
        const int64_t next = value[0] + step * (1 + k / stride);
        if (next < 0 || next > 999999999) return 0;
        char digits[9];
        const auto r = std::to_chars(digits, digits + sizeof digits, next);
        if (r.ptr - digits != width) return 0;
        const int count = std::min(cap - k, (int) (last - col));
        for (int i = 0; i < count; ++i) {
            const int32_t id = piece({digits + (col - first) + i, 1});
            if (id < 0) return 0;
            out[k + i] = id;
        }
        return count;
    };
    // Require three blocks of evidence, even for short periods. A few delimited numbers
    // can otherwise extrapolate an entire window in the middle of ordinary text.
    for (int stride = LONG_ORDER; stride <= std::min(n / 3, max_stride); ++stride) {
        if (end[-1] != end[-1 - stride] && end[-2] != end[-2 - stride]) continue;
        int changes = 0;
        for (int i = 1; i <= stride; ++i) {
            if (end[-i] == end[-i - stride] && end[-i] == end[-i - 2 * stride]) continue;
            if (++changes > stride / 2) break;
        }
        if (changes > stride / 2) continue;
        int k = 0;
        for (; k < cap; ++k) {
            const int32_t* col = end - stride + k % stride;
            int32_t id = -1;
            const int digits = digit_run(col, stride, k);
            if (digits > 0) {
                k += digits - 1;
                continue;
            }
            // Require two full repetitions of a cycle (three observations for a constant).
            for (int cycle = 1; cycle <= max_cycle; ++cycle) {
                const int count = std::max(3, 2 * cycle);
                if (count * stride > n) break;
                int j = cycle;
                while (j < count && col[-j * stride] == col[(cycle - j) * stride]) ++j;
                if (j == count) {
                    id = col[(k / stride % cycle + 1 - cycle) * stride];
                    break;
                }
            }
            if (id < 0) {
                uint32_t a, b, c;
                if (!number(bytes(col[0]), a) || !number(bytes(col[-stride]), b) || !number(bytes(col[-2 * stride]), c)) break;
                const int64_t step = (int64_t) a - b;
                if (step != (int64_t) b - c) {
                    if (!prompt_numbers || generated >= hist_.size() || k >= stride ||
                        stride < LONG_ORDER || stride - changes < 6) break;
                    prompt_numbers = false;
                    id = following(col, stride);
                } else {
                    const int64_t next = a + step * (1 + k / stride);
                    if (next < 0 || next > UINT32_MAX) break;
                    char digits[10];
                    const auto r = std::to_chars(digits, digits + sizeof digits, (uint32_t) next);
                    id = piece({digits, (size_t) (r.ptr - digits)});
                }
            }
            if (id < 0 || bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= LONG_ORDER) return k;
    }
    return 0;
}

}  // namespace basalt::spec
