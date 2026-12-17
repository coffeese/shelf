#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace shelf::deepseek41 {

struct Config {
    std::uint32_t vocab_size = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t moe_intermediate_size = 0;
    std::uint32_t num_hidden_layers = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 1;
    std::uint32_t head_dim = 0;
    std::uint32_t qk_rope_head_dim = 0;
    std::uint32_t q_lora_rank = 0;
    std::uint32_t o_lora_rank = 0;
    std::uint32_t o_groups = 0;
    std::uint32_t sliding_window = 0;
    std::uint32_t max_position_embeddings = 0;

    std::uint32_t n_routed_experts = 0;
    std::uint32_t n_shared_experts = 1;
    std::uint32_t num_experts_per_tok = 0;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;
    float swiglu_limit = 10.0f;
    float rms_norm_eps = 1e-20f;

    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float yarn_factor = 1.0f;
    std::uint32_t yarn_original_max_pos = 0;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;

    std::vector<std::uint32_t> compress_ratios;
    std::vector<std::uint32_t> kv_source_layer_ids;
    std::vector<std::uint32_t> index_source_layer_ids;
    std::uint32_t index_n_heads = 0;
    std::uint32_t index_head_dim = 0;
    std::uint32_t index_topk = 0;
    std::int32_t candidate_source_layer_id = -1;
    std::uint32_t candidate_topk_blocks = 0;
    std::uint32_t candidate_block_size = 0;

    std::uint32_t hc_mult = 4;
    std::uint32_t hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    std::vector<std::uint32_t> engram_layer_ids;
    std::vector<std::uint64_t> engram_num_embeddings;
    std::uint32_t engram_max_ngram_size = 0;
    std::uint64_t engram_vocab_size = 0;
    std::uint32_t engram_n_heads = 0;
    std::uint32_t engram_head_dim = 0;
    std::int32_t engram_pad_token_id = 2;
    std::uint32_t engram_compressed_vocab_size = 0;

    std::uint32_t bos_token_id = 0;
    std::uint32_t eos_token_id = 1;
    std::uint32_t pad_token_id = 2;

    std::uint32_t num_nextn_predict_layers = 0;
    std::uint32_t dspark_block_size = 0;
    std::uint32_t dspark_noise_token_id = 0;
    std::vector<std::uint32_t> dspark_target_layer_ids;
    std::uint32_t dspark_markov_rank = 0;
    std::uint32_t dspark_n_routed_experts = 0;
    std::uint32_t dspark_num_experts_per_tok = 0;

    std::uint32_t fp8_block_size = 32;
    bool expert_fp4 = true;

    std::vector<std::int32_t> kv_src_of;
    std::vector<std::int32_t> idx_src_of;
    std::vector<std::int32_t> engram_slot_of;
    std::vector<std::int32_t> dspark_target_slot_of;

    bool is_kv_source(std::uint32_t layer) const noexcept;
    bool is_index_source(std::uint32_t layer) const noexcept;
    std::int32_t engram_index(std::uint32_t layer) const noexcept;
    bool has_dspark() const noexcept {
        return num_nextn_predict_layers > 0u && dspark_block_size > 0u && !dspark_target_layer_ids.empty();
    }
    std::int32_t dspark_target_slot(std::uint32_t layer) const noexcept {
        return layer < dspark_target_slot_of.size() ? dspark_target_slot_of[layer] : -1;
    }
};

Result<std::optional<Config>> probe_config(const std::string& model_dir);
Result<Config> load_config(const std::string& model_dir);

}
