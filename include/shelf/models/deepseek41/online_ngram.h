#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::deepseek41 {

struct OnlineNgramConfig {
    bool enabled = true;
    std::uint32_t max_drafts = 7u;
    std::uint32_t min_match = 0u;
    std::uint32_t max_match = 32u;
    std::uint32_t cooldown_threshold = 2u;
    std::uint32_t cooldown_rounds = 16u;
};

struct OnlineNgramPrep {
    bool skip_drafter = false;
    bool has_medium = false;
    bool cooling = false;
    std::uint32_t match_len = 0u;
    std::vector<std::uint32_t> tokens;
    std::uint64_t source = UINT64_MAX;
};

class OnlineNgram {
  public:
    static constexpr std::uint32_t kWindowCapacity = 131072u;
    static constexpr std::uint32_t kWindowMask = kWindowCapacity - 1u;
    static constexpr std::uint32_t kBucketCount = 16384u;
    static constexpr std::uint32_t kBucketMask = kBucketCount - 1u;
    static constexpr std::uint32_t kBucketWays = 4u;

    OnlineNgram() = default;

    void configure(const OnlineNgramConfig& cfg);
    void reset() noexcept;

    void ingest(std::uint32_t token_id);
    void ingest_span(const std::uint32_t* tokens, std::size_t count);

    OnlineNgramPrep prepare_direct(std::uint32_t max_drafts, bool stochastic,
                                   bool has_neural_drafter);
    bool extend_drafts(const OnlineNgramPrep& prep, std::vector<std::uint32_t>& drafts,
                       std::vector<std::uint8_t>& is_ngram, std::uint32_t max_drafts,
                       bool stochastic, bool has_neural_drafter);
    void record_ngram_outcome(std::uint32_t accepted_ngram) noexcept;

    bool enabled() const noexcept { return cfg_.enabled; }
    const OnlineNgramConfig& config() const noexcept { return cfg_; }
    std::uint64_t total_tokens() const noexcept { return total_tokens_; }

  private:
    void ensure_storage();
    void push_token_unlocked(std::uint32_t token_id) noexcept;
    std::uint32_t effective_min_match(bool stochastic) const noexcept;
    std::uint32_t match_backward_len(std::uint64_t end_pos, std::uint64_t cand_pos,
                                     std::uint64_t oldest_valid,
                                     std::uint32_t max_len) const noexcept;

    OnlineNgramConfig cfg_{};
    std::vector<std::uint32_t> ring_{};
    std::vector<std::uint32_t> buckets2_{};
    std::vector<std::uint32_t> buckets4_{};
    std::uint64_t total_tokens_ = 0u;
    std::uint64_t cursor_source_ = 0u;
    std::uint64_t cursor_limit_ = 0u;
    std::uint64_t cursor_context_ = 0u;
    std::uint32_t consecutive_zero_accepts_ = 0u;
    std::uint32_t cooldown_remaining_ = 0u;
    bool initialized_ = false;
};

}
