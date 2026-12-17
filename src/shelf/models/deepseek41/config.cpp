#include <shelf/models/deepseek41/config.h>

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace shelf::deepseek41 {
namespace {

using Json = nlohmann::json;

std::uint32_t read_u32(const Json& obj, const char* key) {
    const auto& v = obj.at(key);
    if (!v.is_number_unsigned() || v.get<std::uint64_t>() > UINT32_MAX) {
        throw std::invalid_argument(key);
    }
    return v.get<std::uint32_t>();
}

std::uint32_t read_pos_u32(const Json& obj, const char* key) {
    const std::uint32_t v = read_u32(obj, key);
    if (v == 0) {
        throw std::invalid_argument(key);
    }
    return v;
}

float read_pos_f32(const Json& obj, const char* key) {
    const float v = obj.at(key).get<float>();
    if (!std::isfinite(v) || v <= 0.0f) {
        throw std::invalid_argument(key);
    }
    return v;
}

std::vector<std::uint32_t> read_u32_array(const Json& obj, const char* key) {
    std::vector<std::uint32_t> out;
    if (!obj.contains(key)) {
        return out;
    }
    const auto& arr = obj.at(key);
    if (!arr.is_array()) {
        throw std::invalid_argument(key);
    }
    out.reserve(arr.size());
    for (const auto& item : arr) {
        if (!item.is_number_unsigned() || item.get<std::uint64_t>() > UINT32_MAX) {
            throw std::invalid_argument(key);
        }
        out.push_back(item.get<std::uint32_t>());
    }
    return out;
}

std::vector<std::uint64_t> read_u64_array(const Json& obj, const char* key) {
    std::vector<std::uint64_t> out;
    if (!obj.contains(key)) {
        return out;
    }
    const auto& arr = obj.at(key);
    if (!arr.is_array()) {
        throw std::invalid_argument(key);
    }
    out.reserve(arr.size());
    for (const auto& item : arr) {
        if (!item.is_number_unsigned()) {
            throw std::invalid_argument(key);
        }
        out.push_back(item.get<std::uint64_t>());
    }
    return out;
}

}

bool Config::is_kv_source(std::uint32_t layer) const noexcept {
    for (std::uint32_t id : kv_source_layer_ids) {
        if (id == layer) {
            return true;
        }
    }
    return false;
}

bool Config::is_index_source(std::uint32_t layer) const noexcept {
    for (std::uint32_t id : index_source_layer_ids) {
        if (id == layer) {
            return true;
        }
    }
    return false;
}

std::int32_t Config::engram_index(std::uint32_t layer) const noexcept {
    if (layer >= engram_slot_of.size()) {
        return -1;
    }
    return engram_slot_of[layer];
}

Result<std::optional<Config>> probe_config(const std::string& model_dir) {
    try {
        std::ifstream file(model_dir + "/config.json");
        if (!file.is_open()) {
            return Status::invalid_argument("deepseek41: cannot open config.json", __FILE__, __LINE__);
        }
        const auto root = Json::parse(file);
        if (!root.contains("model_type") || root.at("model_type") != "deepseek_v41") {
            return std::optional<Config>{};
        }
        const auto& t = root.contains("text_config") ? root.at("text_config") : root;
        if (root.contains("text_config") && t.value("model_type", "") != "deepseek_v41_text") {
            return Status::unsupported("deepseek41: unexpected text_config.model_type", __FILE__, __LINE__);
        }

        Config c{};
        c.vocab_size = read_pos_u32(t, "vocab_size");
        c.hidden_size = read_pos_u32(t, "hidden_size");
        c.moe_intermediate_size = read_pos_u32(t, "moe_intermediate_size");
        c.num_hidden_layers = read_pos_u32(t, "num_hidden_layers");
        c.num_attention_heads = read_pos_u32(t, "num_attention_heads");
        c.num_key_value_heads = t.contains("num_key_value_heads") ? read_pos_u32(t, "num_key_value_heads") : 1u;
        c.head_dim = read_pos_u32(t, "head_dim");
        c.qk_rope_head_dim = read_pos_u32(t, "qk_rope_head_dim");
        c.q_lora_rank = read_pos_u32(t, "q_lora_rank");
        c.o_lora_rank = read_pos_u32(t, "o_lora_rank");
        c.o_groups = read_pos_u32(t, "o_groups");
        c.sliding_window = read_pos_u32(t, "sliding_window");
        c.max_position_embeddings = read_pos_u32(t, "max_position_embeddings");

        c.n_routed_experts = read_pos_u32(t, "n_routed_experts");
        c.n_shared_experts = t.contains("n_shared_experts") ? read_pos_u32(t, "n_shared_experts") : 1u;
        c.num_experts_per_tok = read_pos_u32(t, "num_experts_per_tok");
        c.norm_topk_prob = t.value("norm_topk_prob", true);
        c.routed_scaling_factor = t.value("routed_scaling_factor", 1.0f);
        c.swiglu_limit = t.value("swiglu_limit", 10.0f);
        c.rms_norm_eps = read_pos_f32(t, "rms_norm_eps");

        if (t.value("scoring_func", "sqrtsoftplus") != "sqrtsoftplus") {
            return Status::unsupported("deepseek41: only sqrtsoftplus scoring_func is supported", __FILE__, __LINE__);
        }
        if (c.num_key_value_heads != 1u || c.n_shared_experts != 1u) {
            return Status::unsupported("deepseek41: requires num_key_value_heads==1 and n_shared_experts==1", __FILE__, __LINE__);
        }
        if ((c.num_attention_heads * c.head_dim) % c.o_groups != 0u) {
            return Status::invalid_argument("deepseek41: num_attention_heads*head_dim not divisible by o_groups", __FILE__, __LINE__);
        }
        if (c.qk_rope_head_dim > c.head_dim || (c.qk_rope_head_dim % 2u) != 0u) {
            return Status::invalid_argument("deepseek41: invalid qk_rope_head_dim", __FILE__, __LINE__);
        }

        c.rope_theta = read_pos_f32(t, "rope_theta");
        c.compress_rope_theta = t.contains("compress_rope_theta") ? read_pos_f32(t, "compress_rope_theta") : c.rope_theta;
        if (t.contains("rope_scaling") && t.at("rope_scaling").is_object()) {
            const auto& rs = t.at("rope_scaling");
            if (rs.value("rope_type", "") == "yarn") {
                c.yarn_factor = rs.value("factor", 1.0f);
                c.yarn_original_max_pos = rs.value("original_max_position_embeddings", 0u);
                c.yarn_beta_fast = rs.value("beta_fast", 32.0f);
                c.yarn_beta_slow = rs.value("beta_slow", 1.0f);
            }
        }

        c.compress_ratios = read_u32_array(t, "compress_ratios");
        if (c.compress_ratios.size() < c.num_hidden_layers) {
            return Status::invalid_argument("deepseek41: compress_ratios shorter than num_hidden_layers", __FILE__, __LINE__);
        }
        c.kv_source_layer_ids = read_u32_array(t, "kv_source_layer_ids");
        c.index_source_layer_ids = read_u32_array(t, "index_source_layer_ids");
        c.index_n_heads = t.contains("index_n_heads") ? read_u32(t, "index_n_heads") : 0u;
        c.index_head_dim = t.contains("index_head_dim") ? read_u32(t, "index_head_dim") : 0u;
        c.index_topk = t.contains("index_topk") ? read_u32(t, "index_topk") : 0u;
        c.candidate_source_layer_id = t.value("candidate_source_layer_id", -1);
        c.candidate_topk_blocks = t.value("candidate_topk_blocks", 0u);
        c.candidate_block_size = t.value("candidate_block_size", 0u);

        c.hc_mult = read_pos_u32(t, "hc_mult");
        c.hc_sinkhorn_iters = read_pos_u32(t, "hc_sinkhorn_iters");
        c.hc_eps = read_pos_f32(t, "hc_eps");
        if (c.hc_mult > 8u) {
            return Status::unsupported("deepseek41: hc_mult > 8 unsupported", __FILE__, __LINE__);
        }

        c.engram_layer_ids = read_u32_array(t, "engram_layer_ids");
        c.engram_num_embeddings = read_u64_array(t, "engram_num_embeddings");
        c.engram_max_ngram_size = t.value("engram_max_ngram_size", 0u);
        c.engram_vocab_size = t.value("engram_vocab_size", std::uint64_t{0});
        c.engram_n_heads = t.value("engram_n_heads", 0u);
        c.engram_head_dim = t.value("engram_head_dim", 0u);
        c.engram_pad_token_id = t.value("engram_pad_token_id", 2);
        c.engram_compressed_vocab_size = t.value("engram_compressed_vocab_size", 0u);

        if (c.engram_layer_ids.size() != c.engram_num_embeddings.size()) {
            return Status::invalid_argument("deepseek41: engram_layer_ids and engram_num_embeddings mismatch", __FILE__, __LINE__);
        }

        c.bos_token_id = root.value("bos_token_id", 0u);
        c.eos_token_id = root.value("eos_token_id", 1u);
        c.pad_token_id = root.value("pad_token_id", 2u);

        c.num_nextn_predict_layers = t.value("num_nextn_predict_layers", 0u);
        c.dspark_block_size = t.value("dspark_block_size", 0u);
        c.dspark_noise_token_id = t.value("dspark_noise_token_id", 0u);
        c.dspark_target_layer_ids = read_u32_array(t, "dspark_target_layer_ids");
        c.dspark_markov_rank = t.value("dspark_markov_rank", 0u);
        c.dspark_n_routed_experts = t.value("dspark_n_routed_experts", c.n_routed_experts);
        c.dspark_num_experts_per_tok = t.value("dspark_num_experts_per_tok", c.num_experts_per_tok);

        c.dspark_target_slot_of.assign(c.num_hidden_layers, -1);
        for (std::size_t i = 0; i < c.dspark_target_layer_ids.size(); ++i) {
            if (c.dspark_target_layer_ids[i] >= c.num_hidden_layers) {
                return Status::invalid_argument("deepseek41: dspark_target_layer_ids out of range", __FILE__, __LINE__);
            }
            c.dspark_target_slot_of[c.dspark_target_layer_ids[i]] = static_cast<std::int32_t>(i);
        }

        if (root.contains("quantization_config") && root.at("quantization_config").is_object()) {
            const auto& qc = root.at("quantization_config");
            if (qc.contains("weight_block_size") && qc.at("weight_block_size").is_array() &&
                qc.at("weight_block_size").size() == 2u) {
                c.fp8_block_size = qc.at("weight_block_size")[0].get<std::uint32_t>();
            }
            c.expert_fp4 = qc.value("expert_dtype", "") == "fp4";
        } else {
            c.expert_fp4 = false;
        }

        c.kv_src_of.assign(c.num_hidden_layers, -1);
        c.idx_src_of.assign(c.num_hidden_layers, -1);
        c.engram_slot_of.assign(c.num_hidden_layers, -1);
        for (std::size_t i = 0; i < c.engram_layer_ids.size(); ++i) {
            if (c.engram_layer_ids[i] >= c.num_hidden_layers) {
                return Status::invalid_argument("deepseek41: engram layer id out of range", __FILE__, __LINE__);
            }
            c.engram_slot_of[c.engram_layer_ids[i]] = static_cast<std::int32_t>(i);
        }

        std::int32_t cur_kv = -1;
        std::int32_t cur_idx = -1;
        for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            if (c.is_kv_source(l)) {
                cur_kv = static_cast<std::int32_t>(l);
            }
            if (c.is_index_source(l)) {
                cur_idx = static_cast<std::int32_t>(l);
            }
            const std::uint32_t r = c.compress_ratios[l];
            if (r == 0u) {
                continue;
            }
            if (cur_kv < 0 || cur_idx < 0 ||
                c.compress_ratios[static_cast<std::size_t>(cur_kv)] != r ||
                c.compress_ratios[static_cast<std::size_t>(cur_idx)] != r) {
                return Status::invalid_argument("deepseek41: missing kv/index source for compressed layer", __FILE__, __LINE__);
            }
            c.kv_src_of[l] = cur_kv;
            c.idx_src_of[l] = cur_idx;
        }

        return std::optional<Config>{std::move(c)};
    } catch (const std::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__).with_context("deepseek41 config.json");
    }
}

Result<Config> load_config(const std::string& model_dir) {
    auto probed = probe_config(model_dir);
    if (!probed.ok()) {
        return probed.status();
    }
    if (!probed.value().has_value()) {
        return Status::unsupported("deepseek41: model_type is not deepseek_v41", __FILE__, __LINE__);
    }
    return std::move(*probed.value());
}

}
