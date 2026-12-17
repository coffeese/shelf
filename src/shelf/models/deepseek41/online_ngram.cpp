#include <shelf/models/deepseek41/online_ngram.h>

#include <algorithm>
#include <array>

namespace shelf::deepseek41 {
namespace {

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

std::uint32_t bucket_index_2(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t packed = (static_cast<std::uint64_t>(a) << 32u) | static_cast<std::uint64_t>(b);
    return static_cast<std::uint32_t>(splitmix64(packed) & OnlineNgram::kBucketMask);
}

std::uint32_t bucket_index_4(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                             std::uint32_t d) noexcept {
    const std::uint64_t h0 =
        splitmix64((static_cast<std::uint64_t>(a) << 32u) | static_cast<std::uint64_t>(b));
    const std::uint64_t h1 =
        splitmix64((static_cast<std::uint64_t>(c) << 32u) | static_cast<std::uint64_t>(d));
    return static_cast<std::uint32_t>(splitmix64(h0 ^ (h1 + 0x9E3779B97F4A7C15ULL)) &
                                      OnlineNgram::kBucketMask);
}

void push_bucket_entry(std::uint32_t* bucket, std::uint32_t encoded_pos) noexcept {
    bucket[3] = bucket[2];
    bucket[2] = bucket[1];
    bucket[1] = bucket[0];
    bucket[0] = encoded_pos;
}

}

void OnlineNgram::configure(const OnlineNgramConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.enabled) {
        ensure_storage();
    }
}

void OnlineNgram::ensure_storage() {
    if (initialized_) return;
    ring_.assign(kWindowCapacity, 0u);
    buckets2_.assign(static_cast<std::size_t>(kBucketCount) * kBucketWays, 0u);
    buckets4_.assign(static_cast<std::size_t>(kBucketCount) * kBucketWays, 0u);
    initialized_ = true;
}

void OnlineNgram::reset() noexcept {
    if (initialized_) {
        std::fill(buckets2_.begin(), buckets2_.end(), 0u);
        std::fill(buckets4_.begin(), buckets4_.end(), 0u);
    }
    total_tokens_ = 0u;
    cursor_source_ = 0u;
    cursor_limit_ = 0u;
    cursor_context_ = 0u;
    consecutive_zero_accepts_ = 0u;
    cooldown_remaining_ = 0u;
}

void OnlineNgram::push_token_unlocked(std::uint32_t token_id) noexcept {
    const std::uint64_t pos = total_tokens_;
    if (cursor_source_ < cursor_limit_ && pos == cursor_context_ &&
        pos - cursor_source_ < kWindowCapacity &&
        ring_[static_cast<std::size_t>(cursor_source_ & kWindowMask)] == token_id) {
        ++cursor_source_;
        ++cursor_context_;
    }
    ring_[static_cast<std::size_t>(pos & kWindowMask)] = token_id;
    total_tokens_ = pos + 1u;

    const std::uint32_t encoded_pos = static_cast<std::uint32_t>(pos + 1u);
    if (pos >= 1u) {
        const std::uint32_t t0 = ring_[static_cast<std::size_t>((pos - 1u) & kWindowMask)];
        const std::uint32_t idx2 = bucket_index_2(t0, token_id);
        push_bucket_entry(&buckets2_[static_cast<std::size_t>(idx2) * kBucketWays], encoded_pos);
    }
    if (pos >= 3u) {
        const std::uint32_t t0 = ring_[static_cast<std::size_t>((pos - 3u) & kWindowMask)];
        const std::uint32_t t1 = ring_[static_cast<std::size_t>((pos - 2u) & kWindowMask)];
        const std::uint32_t t2 = ring_[static_cast<std::size_t>((pos - 1u) & kWindowMask)];
        const std::uint32_t idx4 = bucket_index_4(t0, t1, t2, token_id);
        push_bucket_entry(&buckets4_[static_cast<std::size_t>(idx4) * kBucketWays], encoded_pos);
    }
}

void OnlineNgram::ingest(std::uint32_t token_id) {
    if (!cfg_.enabled) return;
    ensure_storage();
    push_token_unlocked(token_id);
}

void OnlineNgram::ingest_span(const std::uint32_t* tokens, std::size_t count) {
    if (!cfg_.enabled || tokens == nullptr || count == 0u) return;
    ensure_storage();
    for (std::size_t i = 0; i < count; ++i) {
        push_token_unlocked(tokens[i]);
    }
}

std::uint32_t OnlineNgram::effective_min_match(bool stochastic) const noexcept {
    if (cfg_.min_match != 0u) return std::max(2u, cfg_.min_match);
    return stochastic ? 6u : 4u;
}

std::uint32_t OnlineNgram::match_backward_len(std::uint64_t end_pos, std::uint64_t cand_pos,
                                              std::uint64_t oldest_valid,
                                              std::uint32_t max_len) const noexcept {
    const std::uint64_t avail_back = cand_pos - oldest_valid + 1u;
    const std::uint32_t limit = static_cast<std::uint32_t>(std::min<std::uint64_t>(max_len, avail_back));
    std::uint32_t len = 0u;
    while (len < limit) {
        if (ring_[static_cast<std::size_t>((end_pos - len) & kWindowMask)] !=
            ring_[static_cast<std::size_t>((cand_pos - len) & kWindowMask)]) {
            break;
        }
        ++len;
    }
    return len;
}

OnlineNgramPrep OnlineNgram::prepare_direct(std::uint32_t max_drafts, bool stochastic,
                                            bool has_neural_drafter) {
    OnlineNgramPrep prep{};
    if (!cfg_.enabled || max_drafts == 0u) return prep;
    if (cooldown_remaining_ > 0u) {
        --cooldown_remaining_;
        prep.cooling = true;
        return prep;
    }
    ensure_storage();
    const std::uint32_t eff_min = effective_min_match(stochastic);
    const std::uint32_t max_match = std::max(eff_min, cfg_.max_match);
    if (total_tokens_ < static_cast<std::uint64_t>(eff_min) + 1u) return prep;

    const std::uint64_t end_pos = total_tokens_ - 1u;
    const std::uint64_t oldest_valid =
        total_tokens_ > kWindowCapacity ? (total_tokens_ - kWindowCapacity) : 0u;

    std::array<std::uint64_t, 2u * kBucketWays> seen_cands{};
    std::uint32_t seen_cnt = 0u;
    std::uint32_t best_len = 0u;
    std::uint64_t best_cand = 0u;

    auto eval_bucket = [&](const std::uint32_t* bucket) {
        for (std::uint32_t w = 0u; w < kBucketWays; ++w) {
            const std::uint32_t encoded = bucket[w];
            if (encoded == 0u) break;
            const std::uint64_t cand_pos = static_cast<std::uint64_t>(encoded) - 1u;
            if (cand_pos >= end_pos || cand_pos < oldest_valid) continue;
            if (std::find(seen_cands.begin(), seen_cands.begin() + seen_cnt, cand_pos) !=
                seen_cands.begin() + seen_cnt) {
                continue;
            }
            seen_cands[seen_cnt++] = cand_pos;
            const std::uint32_t mlen = match_backward_len(end_pos, cand_pos, oldest_valid, max_match);
            if (mlen >= eff_min) {
                if (mlen > best_len || (mlen == best_len && cand_pos > best_cand)) {
                    best_len = mlen;
                    best_cand = cand_pos;
                }
            }
        }
    };

    if (end_pos >= 3u) {
        const std::uint32_t idx4 = bucket_index_4(
            ring_[static_cast<std::size_t>((end_pos - 3u) & kWindowMask)],
            ring_[static_cast<std::size_t>((end_pos - 2u) & kWindowMask)],
            ring_[static_cast<std::size_t>((end_pos - 1u) & kWindowMask)],
            ring_[static_cast<std::size_t>(end_pos & kWindowMask)]);
        eval_bucket(&buckets4_[static_cast<std::size_t>(idx4) * kBucketWays]);
    }
    if (end_pos >= 1u) {
        const std::uint32_t idx2 = bucket_index_2(
            ring_[static_cast<std::size_t>((end_pos - 1u) & kWindowMask)],
            ring_[static_cast<std::size_t>(end_pos & kWindowMask)]);
        eval_bucket(&buckets2_[static_cast<std::size_t>(idx2) * kBucketWays]);
    }

    if (best_len >= eff_min) {
        const std::uint64_t avail = end_pos - best_cand;
        if (avail >= 2u) {
            const std::uint32_t n_copy =
                static_cast<std::uint32_t>(std::min<std::uint64_t>(max_drafts, avail));
            prep.tokens.reserve(n_copy);
            for (std::uint32_t j = 0u; j < n_copy; ++j) {
                prep.tokens.push_back(ring_[static_cast<std::size_t>((best_cand + 1u + j) & kWindowMask)]);
            }
            prep.has_medium = true;
            prep.match_len = best_len;
            prep.source = best_cand + 1u;

            const std::uint32_t strong_min = std::max(eff_min, stochastic ? 10u : 8u);
            if ((has_neural_drafter && best_len >= strong_min && n_copy >= 4u) || !has_neural_drafter) {
                prep.skip_drafter = true;
                cursor_source_ = prep.source;
                cursor_limit_ = total_tokens_;
                cursor_context_ = total_tokens_;
            }
        }
    }
    return prep;
}

bool OnlineNgram::extend_drafts(const OnlineNgramPrep& prep, std::vector<std::uint32_t>& drafts,
                                std::vector<std::uint8_t>& is_ngram, std::uint32_t max_drafts,
                                bool stochastic, bool has_neural_drafter) {
    if (!cfg_.enabled || prep.cooling || max_drafts == 0u) return false;
    ensure_storage();
    const std::uint32_t eff_min = effective_min_match(stochastic);

    if (drafts.empty()) {
        const std::uint32_t req = has_neural_drafter ? std::max(eff_min, stochastic ? 8u : 6u) : eff_min;
        if (prep.has_medium && prep.match_len >= req && !prep.tokens.empty()) {
            const std::uint32_t cap = has_neural_drafter ? std::min(max_drafts, 4u) : max_drafts;
            const std::uint32_t take =
                static_cast<std::uint32_t>(std::min<std::size_t>(prep.tokens.size(), cap));
            drafts.assign(prep.tokens.begin(), prep.tokens.begin() + take);
            is_ngram.assign(take, 1u);
            if (prep.source != UINT64_MAX) {
                cursor_source_ = prep.source;
                cursor_limit_ = total_tokens_;
                cursor_context_ = total_tokens_;
            }
            return true;
        }
        return false;
    }

    if (prep.has_medium && prep.tokens.size() > drafts.size() && drafts.size() < max_drafts &&
        std::equal(drafts.begin(), drafts.end(), prep.tokens.begin())) {
        const std::size_t target_len = std::min<std::size_t>(prep.tokens.size(), max_drafts);
        for (std::size_t i = drafts.size(); i < target_len; ++i) {
            drafts.push_back(prep.tokens[i]);
            is_ngram.push_back(1u);
        }
        if (prep.source != UINT64_MAX) {
            cursor_source_ = prep.source;
            cursor_limit_ = total_tokens_;
            cursor_context_ = total_tokens_;
        }
        return true;
    }

    if (drafts.size() >= max_drafts) return false;

    const std::uint64_t oldest =
        total_tokens_ > kWindowCapacity ? (total_tokens_ - kWindowCapacity) : 0u;
    const std::uint64_t joined = total_tokens_ + static_cast<std::uint64_t>(drafts.size());
    auto from_end = [&](std::uint32_t distance) -> std::uint32_t {
        if (distance <= drafts.size()) {
            return drafts[drafts.size() - distance];
        }
        return ring_[static_cast<std::size_t>((joined - distance) & kWindowMask)];
    };

    std::uint64_t source = total_tokens_;
    std::uint64_t limit = total_tokens_;
    const std::uint32_t cur_k = static_cast<std::uint32_t>(drafts.size());
    const std::uint32_t required = std::max({4u, eff_min, cur_k + 2u});
    const std::uint32_t max_back = std::max(required, cfg_.max_match);

    if (joined >= oldest + required) {
        const std::uint32_t bkt = bucket_index_4(from_end(4u), from_end(3u), from_end(2u), from_end(1u));
        std::uint32_t longest = required - 1u;
        for (std::uint32_t i = 0u; i < kBucketWays; ++i) {
            const std::uint64_t end = buckets4_[static_cast<std::size_t>(bkt) * kBucketWays + i];
            if (end <= oldest || end >= total_tokens_) continue;
            std::uint32_t matched = 0u;
            while (matched < max_back && matched < end - oldest &&
                   ring_[static_cast<std::size_t>((end - matched - 1u) & kWindowMask)] ==
                       from_end(matched + 1u)) {
                ++matched;
            }
            if (matched > longest) {
                longest = matched;
                source = end;
            }
        }
    }

    if (source == total_tokens_ && joined >= oldest + 3u &&
        cursor_source_ >= oldest && cursor_source_ < cursor_limit_ &&
        cursor_context_ <= total_tokens_ && total_tokens_ - cursor_context_ <= 48u) {
        const std::uint32_t f3 = from_end(3u);
        const std::uint32_t f2 = from_end(2u);
        const std::uint32_t f1 = from_end(1u);
        for (std::uint64_t start = cursor_source_;
             start <= cursor_source_ + 48u && start + 3u < cursor_limit_; ++start) {
            if (ring_[static_cast<std::size_t>(start & kWindowMask)] == f3 &&
                ring_[static_cast<std::size_t>((start + 1u) & kWindowMask)] == f2 &&
                ring_[static_cast<std::size_t>((start + 2u) & kWindowMask)] == f1) {
                source = start + 3u;
                limit = cursor_limit_;
                break;
            }
        }
    }

    if (source >= limit) return false;
    const std::uint32_t avail =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(max_drafts - cur_k, limit - source));
    if (avail == 0u) return false;
    for (std::uint32_t i = 0u; i < avail; ++i) {
        drafts.push_back(ring_[static_cast<std::size_t>((source + i) & kWindowMask)]);
        is_ngram.push_back(1u);
    }
    cursor_source_ = source;
    cursor_limit_ = limit;
    cursor_context_ = joined;
    return true;
}

void OnlineNgram::record_ngram_outcome(std::uint32_t accepted_ngram) noexcept {
    if (accepted_ngram == 0u) {
        ++consecutive_zero_accepts_;
        if (cfg_.cooldown_threshold > 0u && consecutive_zero_accepts_ >= cfg_.cooldown_threshold) {
            cooldown_remaining_ = cfg_.cooldown_rounds;
            consecutive_zero_accepts_ = 0u;
            cursor_limit_ = 0u;
        }
    } else {
        consecutive_zero_accepts_ = 0u;
    }
}

}
