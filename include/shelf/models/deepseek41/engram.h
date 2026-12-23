#pragma once

#include <shelf/core/status.h>
#include <shelf/models/deepseek41/config.h>
#include <shelf/models/deepseek41/safetensors_index.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shelf::deepseek41 {

enum class EngramScaleCacheMode : std::uint8_t {
    Off = 0u,
    Ram = 1u,
};

struct EngramIoStats {
    std::uint64_t jobs = 0;
    std::uint64_t weight_reqs = 0;
    std::uint64_t weight_bytes = 0;
    std::uint64_t scale_reqs = 0;
    std::uint64_t scale_bytes = 0;
    std::uint64_t direct_reqs = 0;
    std::uint64_t fallback_reqs = 0;
    std::uint64_t cache_hits = 0;
    double prefetch_wait_ms = 0.0;
    double scale_load_s = 0.0;
    std::uint64_t scale_ram_bytes = 0;
    std::uint64_t rss_bytes = 0;
    std::uint64_t hwm_bytes = 0;
};

struct EngramLayerTable {
    std::uint32_t layer_id = 0;
    TensorEntry weight_entry{};
    TensorEntry scale_entry{};
    std::vector<std::int64_t> multipliers;
    std::vector<std::uint64_t> primes;
    std::vector<std::uint64_t> offsets;
};

class NvmeEngram {
  public:
    NvmeEngram();
    ~NvmeEngram() noexcept;
    NvmeEngram(const NvmeEngram&) = delete;
    NvmeEngram& operator=(const NvmeEngram&) = delete;
    NvmeEngram(NvmeEngram&& other) noexcept;
    NvmeEngram& operator=(NvmeEngram&& other) noexcept;

    static Result<NvmeEngram> create(
        const Config& cfg, const SafetensorsIndex& index,
        const std::string& token_map_path, bool advise_dontneed = true,
        EngramScaleCacheMode scale_cache_mode = EngramScaleCacheMode::Off,
        std::uint64_t ram_reserve_bytes = std::uint64_t{4} << 30);

    bool enabled() const noexcept { return !layers_.empty(); }
    std::uint32_t hash_cols() const noexcept { return hash_cols_; }
    std::uint32_t head_dim() const noexcept { return head_dim_; }
    std::size_t num_layers() const noexcept { return layers_.size(); }
    bool direct_io_enabled() const noexcept;
    bool scale_ram_enabled() const noexcept;
    double scale_load_seconds() const noexcept;
    std::uint64_t scale_ram_bytes() const noexcept;
    void reset_io_stats() const noexcept;
    EngramIoStats io_stats() const noexcept;

    void reset_sequence() noexcept { history_.clear(); }
    void restore_history(const std::uint32_t* token_ids, std::size_t count);
    void truncate_history(std::size_t new_len) noexcept {
        if (history_.size() > new_len) {
            history_.resize(new_len);
        }
    }
    std::size_t history_size() const noexcept { return history_.size(); }
    void compute_hashes(const std::uint32_t* token_ids, std::size_t count,
                        std::vector<std::uint64_t>& out_hashes);

    Status fetch_layer_bf16(std::size_t slot, const std::uint64_t* hashes, std::size_t count,
                            const SafetensorsIndex& index, std::vector<std::uint16_t>& out_bf16) const;

    void start_prefetch(std::size_t slot, const std::uint64_t* hashes, std::size_t count,
                        const SafetensorsIndex& index, std::vector<std::uint16_t>& out_bf16) const;
    Status wait_prefetch() const;

  private:
    struct RuntimeState;

    std::uint32_t max_ngram_ = 0;
    std::uint32_t n_heads_ = 0;
    std::uint32_t hash_cols_ = 0;
    std::uint32_t head_dim_ = 0;
    std::uint32_t fp8_block_ = 32;
    std::int32_t compressed_pad_id_ = 0;
    bool advise_dontneed_ = true;
    std::vector<std::int32_t> token_map_;
    std::vector<EngramLayerTable> layers_;
    std::vector<std::int32_t> history_;
    std::unique_ptr<RuntimeState> rt_;
};

}
