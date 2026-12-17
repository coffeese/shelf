#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::deepseek41 {

struct KvSourceCheckpoint {
    std::uint32_t layer_id = 0;
    std::uint32_t ratio = 1;
    std::vector<std::uint8_t> comp_kv;
    std::vector<std::uint8_t> idx_k;
    std::vector<float> comp_kv_state;
    std::vector<float> comp_sc_state;
};

struct PrefixCheckpoint {
    std::vector<std::uint32_t> tokens;
    std::uint32_t n_layers = 0;
    std::uint32_t sliding_window = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t index_head_dim = 0;
    bool kv_packed_v41 = false;
    std::vector<std::uint8_t> win_kv;
    std::vector<KvSourceCheckpoint> kv_sources;
    bool has_dspark_kv = false;
    std::vector<std::uint16_t> dspark_win_kv;
    std::size_t host_bytes = 0;
    std::uint64_t last_used_tick = 0;
};

class PrefixCache {
  public:
    PrefixCache() = default;

    void configure(bool enabled, std::uint32_t max_checkpoints, std::size_t max_bytes);
    void clear() noexcept;

    bool enabled() const noexcept { return enabled_; }
    std::uint32_t max_checkpoints() const noexcept { return max_checkpoints_; }
    std::size_t max_bytes() const noexcept { return max_bytes_; }
    std::size_t used_bytes() const noexcept { return total_bytes_; }
    std::size_t size() const noexcept { return entries_.size(); }

    const PrefixCheckpoint* find_best_strict_prefix(const std::uint32_t* tokens, std::size_t len,
                                                    bool require_dspark_kv);
    bool has_exact(const std::uint32_t* tokens, std::size_t len, bool require_dspark_kv);
    void put(PrefixCheckpoint cp);

  private:
    bool enabled_ = false;
    std::uint32_t max_checkpoints_ = 32u;
    std::size_t max_bytes_ = std::size_t{2} << 30;
    std::size_t total_bytes_ = 0u;
    std::uint64_t tick_ = 0u;
    std::vector<PrefixCheckpoint> entries_;
};

}
