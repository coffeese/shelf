#pragma once

#include <shelf/core/status.h>
#include <shelf/models/deepseek41/config.h>
#include <shelf/models/deepseek41/cpu_mxfp4_moe.h>
#include <shelf/models/deepseek41/engram.h>
#include <shelf/models/deepseek41/safetensors_index.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::deepseek41 {

struct DevLinear {
    const void* weight = nullptr;
    const std::uint8_t* scale = nullptr;
    std::uint32_t out_dim = 0;
    std::uint32_t in_dim = 0;
    TensorDType dtype = TensorDType::BF16;
};

struct DevMxfp4Matrix {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    std::uint32_t out_dim = 0;
    std::uint32_t in_dim = 0;
};

struct DevMxfp4Expert {
    DevMxfp4Matrix w1;
    DevMxfp4Matrix w2;
    DevMxfp4Matrix w3;
    std::uint8_t* slot_base = nullptr;
};

struct ExpertSlotLayout {
    std::size_t w1_codes_off = 0;
    std::size_t w1_codes_bytes = 0;
    std::size_t w1_scales_off = 0;
    std::size_t w1_scales_bytes = 0;
    std::size_t w2_codes_off = 0;
    std::size_t w2_codes_bytes = 0;
    std::size_t w2_scales_off = 0;
    std::size_t w2_scales_bytes = 0;
    std::size_t w3_codes_off = 0;
    std::size_t w3_codes_bytes = 0;
    std::size_t w3_scales_off = 0;
    std::size_t w3_scales_bytes = 0;
    std::size_t total_bytes = 0;
};

struct ExpertLocation {
    std::int32_t device_slot = -1;
    std::uint32_t expert_index = 0;
};

struct LayerWeights {
    const float* hc_attn_fn = nullptr;
    const float* hc_attn_scale = nullptr;
    const float* hc_attn_base = nullptr;
    const float* hc_ffn_fn = nullptr;
    const float* hc_ffn_scale = nullptr;
    const float* hc_ffn_base = nullptr;

    const std::uint16_t* attn_norm = nullptr;
    const std::uint16_t* q_norm = nullptr;
    const std::uint16_t* kv_norm = nullptr;
    const std::uint16_t* ffn_norm = nullptr;
    const float* attn_sink = nullptr;

    DevLinear wq_a{};
    DevLinear wq_b{};
    DevLinear wkv{};
    DevLinear wo_a{};
    DevLinear wo_b{};

    bool has_compressor = false;
    const std::uint16_t* comp_norm = nullptr;
    const void* comp_wkv = nullptr;
    TensorDType comp_wkv_dtype = TensorDType::BF16;
    const float* comp_wgate = nullptr;

    bool has_indexer = false;
    bool owns_index_k = false;
    DevLinear idx_wq_b{};
    const std::uint16_t* idx_weights_proj = nullptr;
    const std::uint16_t* idx_wk = nullptr;
    const std::uint16_t* idx_k_norm = nullptr;

    std::int32_t engram_slot = -1;
    DevLinear engram_wkv{};
    const float* engram_qk_weight = nullptr;

    const std::uint16_t* gate_weight = nullptr;
    TensorDType gate_weight_dtype = TensorDType::BF16;
    const float* gate_bias = nullptr;

    DevLinear shared_w1{};
    DevLinear shared_w2{};
    DevLinear shared_w3{};

    std::vector<ExpertLocation> expert_loc;
    std::vector<std::vector<DevMxfp4Expert>> gpu_experts;
    std::vector<HostMxfp4Expert> host_experts;
    std::vector<float> expert_prior;
};

enum class HostExpertAdvise : std::uint8_t {
    Off = 0,
    Sequential = 1,
    WillNeed = 2,
};

struct LoadOptions {
    std::vector<int> devices = {0};
    std::vector<std::uint32_t> gpu_experts_per_layer;
    std::uint32_t max_layers = 0;
    std::string engram_token_map_path;
    std::string expert_profile_path;
    float expert_profile_decode_weight = -1.0f;
    std::string expert_keep_map_path;
    float gpu_protect_ratio = 1.0f / 3.0f;
    bool disable_engram = false;
    bool disable_dspark = false;
    std::uint32_t dspark_gpu_experts_per_layer = 0;
    std::string dspark_expert_profile_path;
    bool quantize_lm_head_int8 = true;
    bool embed_on_host = true;
    bool engram_advise_dontneed = true;
    EngramScaleCacheMode engram_scale_cache = EngramScaleCacheMode::Off;
    std::size_t primary_reserve_bytes = std::size_t{1024} << 20;
    std::size_t peer_reserve_bytes = std::size_t{256} << 20;
    std::uint64_t expert_vram_margin_mib = 0u;
    HostExpertAdvise host_expert_advise = HostExpertAdvise::Off;
    std::uint64_t host_expert_willneed_mib = 4096u;
};

struct DSparkWeights {
    bool loaded = false;
    std::uint32_t num_layers = 0;
    DevLinear main_proj{};
    const std::uint16_t* main_norm = nullptr;
    const std::uint16_t* norm = nullptr;
    const std::uint16_t* markov_embed = nullptr;
    const std::uint16_t* markov_head = nullptr;
    const float* confidence_proj = nullptr;
    std::vector<LayerWeights> layers;
};

struct DevicePool {
    int device_id = 0;
    std::uint8_t* base = nullptr;
    std::size_t capacity = 0;
    std::size_t offset = 0;
};

class Checkpoint {
  public:
    Checkpoint() = default;
    ~Checkpoint() noexcept;

    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;
    Checkpoint(Checkpoint&& other) noexcept;
    Checkpoint& operator=(Checkpoint&& other) noexcept;

    static Result<Checkpoint> load(const std::string& model_dir, const LoadOptions& options);

    Status shutdown() noexcept;

    const Config& config() const noexcept { return cfg_; }
    const SafetensorsIndex& index() const noexcept { return index_; }
    NvmeEngram& engram() noexcept { return engram_; }
    const NvmeEngram& engram() const noexcept { return engram_; }
    const std::vector<int>& devices() const noexcept { return devices_; }
    std::uint32_t active_layers() const noexcept { return active_layers_; }

    const std::uint16_t* embed_weight() const noexcept { return embed_weight_; }
    bool embed_is_on_host() const noexcept { return host_embed_weight_ != nullptr; }
    const std::uint16_t* host_embed_weight() const noexcept { return host_embed_weight_; }
    const std::uint16_t* norm_weight() const noexcept { return norm_weight_; }
    const std::uint16_t* head_weight() const noexcept { return head_weight_; }
    bool head_is_int8() const noexcept { return head_codes_ != nullptr; }
    const std::int8_t* head_codes() const noexcept { return head_codes_; }
    const std::uint16_t* head_scales() const noexcept { return head_scales_; }
    const LayerWeights& layer(std::uint32_t l) const noexcept { return layers_[l]; }
    const DSparkWeights& dspark() const noexcept { return dspark_; }
    bool has_dspark() const noexcept { return dspark_.loaded; }
    const ExpertSlotLayout& expert_slot_layout() const noexcept { return expert_layout_; }
    float gpu_protect_ratio() const noexcept { return gpu_protect_ratio_; }
    std::size_t gpu_protect_count(std::size_t n_slots) const noexcept;
    std::uint32_t masked_expert_count() const noexcept { return masked_expert_count_; }
    std::uint64_t host_advise_experts() const noexcept { return host_advise_experts_; }
    std::size_t host_advise_bytes() const noexcept { return host_advise_bytes_; }
    std::size_t device_used_bytes(std::size_t slot) const noexcept { return pools_[slot].offset; }
    std::size_t device_expert_count(std::size_t slot) const noexcept {
        std::size_t total = 0;
        for (const auto& lw : layers_) {
            if (slot < lw.gpu_experts.size()) total += lw.gpu_experts[slot].size();
        }
        return total;
    }
    std::size_t device_dspark_expert_count(std::size_t slot) const noexcept {
        std::size_t total = 0;
        for (const auto& lw : dspark_.layers) {
            if (slot < lw.gpu_experts.size()) total += lw.gpu_experts[slot].size();
        }
        return total;
    }

  private:
    Config cfg_{};
    SafetensorsIndex index_{};
    NvmeEngram engram_{};
    std::vector<int> devices_;
    std::vector<DevicePool> pools_;
    std::uint32_t active_layers_ = 0;

    const std::uint16_t* embed_weight_ = nullptr;
    const std::uint16_t* host_embed_weight_ = nullptr;
    std::vector<std::uint16_t> host_embed_owned_;
    const std::uint16_t* norm_weight_ = nullptr;
    const std::uint16_t* head_weight_ = nullptr;
    const std::int8_t* head_codes_ = nullptr;
    const std::uint16_t* head_scales_ = nullptr;
    ExpertSlotLayout expert_layout_{};
    float gpu_protect_ratio_ = 1.0f / 3.0f;
    std::uint32_t masked_expert_count_ = 0u;
    std::uint64_t host_advise_experts_ = 0u;
    std::size_t host_advise_bytes_ = 0u;
    std::vector<LayerWeights> layers_;
    DSparkWeights dspark_{};
};

std::size_t compute_gpu_protect_count(std::size_t n_slots, float ratio) noexcept;

Result<std::vector<std::vector<float>>> load_expert_priors(const Config& cfg,
                                                           std::uint32_t active_layers,
                                                           const std::string& profile_path,
                                                           float decode_weight = -1.0f);

Result<std::vector<std::vector<std::uint8_t>>> load_expert_keep_mask(const Config& cfg,
                                                                     std::uint32_t active_layers,
                                                                     const std::string& keep_map_path);

Result<std::vector<std::vector<std::uint32_t>>> load_dspark_expert_order(
    const Config& cfg, const std::string& profile_path);

}
