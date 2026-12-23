#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace shelf::deepseek41 {

struct KvPage {
    std::vector<std::uint8_t> data;
};

struct KvSourceCheckpoint {
    std::uint32_t layer_id = 0;
    std::uint32_t ratio = 1;
    std::vector<std::uint8_t> comp_kv;
    std::vector<std::uint8_t> idx_k;
    std::uint32_t page_rows = 0;
    std::uint32_t comp_row_bytes = 0;
    std::uint32_t idx_k_row_bytes = 0;
    std::uint32_t comp_rows = 0;
    bool has_idx_k = false;
    std::vector<std::shared_ptr<const KvPage>> comp_kv_pages;
    std::vector<std::shared_ptr<const KvPage>> idx_k_pages;
    std::vector<std::uint8_t> comp_kv_tail;
    std::vector<std::uint8_t> idx_k_tail;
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
    bool paged = false;
    std::vector<std::uint8_t> win_kv;
    std::vector<KvSourceCheckpoint> kv_sources;
    bool has_dspark_kv = false;
    std::vector<std::uint16_t> dspark_win_kv;
    std::size_t host_bytes = 0;
    std::size_t logical_bytes = 0;
    std::uint64_t last_used_tick = 0;
    std::uint64_t generation = 0;
};

class PrefixCache {
  public:
    static constexpr std::uint32_t kDefaultPageRows = 256u;

    PrefixCache() = default;

    void configure(bool enabled, std::uint32_t max_checkpoints, std::size_t max_bytes);
    void clear() noexcept;

    bool enabled() const noexcept { return enabled_; }
    std::uint32_t max_checkpoints() const noexcept { return max_checkpoints_; }
    std::size_t max_bytes() const noexcept { return max_bytes_; }
    std::size_t used_bytes() const noexcept { return total_bytes_; }
    std::size_t logical_bytes() const noexcept { return logical_bytes_; }
    std::size_t page_count() const noexcept { return page_refs_.size(); }
    std::uint64_t evictions() const noexcept { return evictions_; }
    std::size_t size() const noexcept { return entries_.size(); }

    const PrefixCheckpoint* find_best_strict_prefix(const std::uint32_t* tokens, std::size_t len,
                                                    bool require_dspark_kv);
    const PrefixCheckpoint* find_best_prefix_for_save(const std::uint32_t* tokens, std::size_t len,
                                                      std::uint32_t n_layers,
                                                      std::uint32_t sliding_window,
                                                      std::uint32_t head_dim,
                                                      std::uint32_t index_head_dim,
                                                      bool kv_packed_v41) const;
    bool has_exact(const std::uint32_t* tokens, std::size_t len, bool require_dspark_kv);
    void put(PrefixCheckpoint cp);

  private:
    std::size_t own_bytes(const PrefixCheckpoint& cp) const noexcept;
    std::size_t logical_checkpoint_bytes(const PrefixCheckpoint& cp) const noexcept;
    void add_entry_refs(const PrefixCheckpoint& cp);
    void remove_entry_refs(const PrefixCheckpoint& cp) noexcept;

    bool enabled_ = false;
    std::uint32_t max_checkpoints_ = 32u;
    std::size_t max_bytes_ = std::size_t{2} << 30;
    std::size_t total_bytes_ = 0u;
    std::size_t logical_bytes_ = 0u;
    std::uint64_t evictions_ = 0u;
    std::uint64_t tick_ = 0u;
    std::uint64_t next_gen_ = 1u;
    std::unordered_map<const KvPage*, std::size_t> page_refs_;
    std::vector<std::shared_ptr<PrefixCheckpoint>> entries_;
};

}
