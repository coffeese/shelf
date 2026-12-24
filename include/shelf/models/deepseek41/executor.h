#pragma once

#include <shelf/core/status.h>
#include <shelf/models/deepseek41/cache_policy.h>
#include <shelf/models/deepseek41/checkpoint.h>
#include <shelf/models/deepseek41/cpu_mxfp4_moe.h>
#include <shelf/models/deepseek41/online_ngram.h>
#include <shelf/models/deepseek41/ops.h>
#include <shelf/models/deepseek41/prefix_cache.h>
#include <shelf/models/deepseek41/spec_policy.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <hip/hip_runtime.h>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace shelf::deepseek41 {

enum class MoePhase : std::uint8_t {
    Prefill = 0u,
    Decode = 1u,
    Verify = 2u,
};

struct SparseDist {
    std::uint32_t best_idx = 0u;
    std::uint32_t sample_idx = 0u;
    float sample_prob = 0.0f;
    std::vector<std::pair<std::uint32_t, float>> probs;
};

struct SamplingScratch {
    struct Cand {
        float val;
        std::uint32_t idx;
    };
    std::vector<Cand> cands;
    std::vector<std::pair<std::uint32_t, float>> resid;
};

void build_filtered_sparse_dist(const float* logits, std::size_t vocab, float temperature,
                                float top_p, float min_p, std::uint32_t top_k,
                                SamplingScratch& scratch, SparseDist& out);
std::uint32_t sample_from_sparse_probs(const std::vector<std::pair<std::uint32_t, float>>& probs,
                                       std::uint32_t fallback_idx,
                                       std::mt19937_64& rng);
bool build_sparse_residual_dist(const SparseDist& p_dist, const SparseDist& q_dist,
                                SamplingScratch& scratch, double& out_sum);

struct ExecutorOptions {
    std::uint32_t max_seq_len = 4096;
    std::uint32_t max_prefill_tokens = 2048;
    std::uint32_t cpu_threads = 32;
    bool profile = false;
    bool record_expert_profile = false;
    bool record_dspark_profile = false;
    bool enable_dynamic_cache = true;
    bool enable_hip_graph = true;
    bool enable_dspark = true;
    std::uint32_t dspark_draft_tokens = 0;
    float dspark_conf_threshold = 0.30f;
    bool dspark_head_trim = false;
    bool dspark_adaptive = false;
    bool verify_async_d2h = false;
    std::uint32_t gpu_moe_small_mode = 0u;
    std::uint32_t gpu_moe_highprec = 0u;
    std::int32_t gpu_moe_decode = -1;
    std::int32_t gpu_moe_verify = -1;
    std::uint32_t gpu_moe_q85_prefill = 0u;
    std::uint32_t peer_sync_mode = 0u;
    bool enable_prefix_cache = true;
    std::uint32_t prefix_cache_mode = 0u;
    std::uint32_t sparse_opt = 0u;
    std::uint32_t sampling_opt = 0u;
    std::uint32_t index_small_opt = 0u;
    std::uint32_t index_prefill_wmma = 0u;
    std::uint32_t attn_kv_share = 0u;
    ExpertCachePolicy expert_cache_policy = ExpertCachePolicy::Legacy;
    SpecPolicy spec_policy = SpecPolicy::Fixed;
    std::uint32_t policy_coordination = 0u;
    std::uint32_t hip_graph_ext = 0u;
    CpuMoePinPolicy cpu_moe_pin = CpuMoePinPolicy::Seq;
    std::uint32_t cpu_moe_thp = 0u;
    std::uint32_t prefix_cache_max_checkpoints = 32u;
    std::size_t prefix_cache_max_bytes = std::size_t{2} << 30;
    bool enable_ngram = true;
    std::uint32_t ngram_max_drafts = 7u;
    std::uint32_t ngram_min_match = 0u;
    bool enable_stream_prefill = true;
    std::uint32_t stream_prefill_min_tokens = 64u;
    bool kv_cache_v41 = true;
    std::uint32_t gpu_argmax_mode = 0u;
};

struct GenerationStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t generated_tokens = 0;
    std::uint32_t restored_tokens = 0;
    std::uint32_t prefill_tokens = 0;
    std::uint32_t saved_checkpoint_tokens = 0;
    std::uint64_t gpu_expert_routes = 0;
    std::vector<std::uint64_t> gpu_dev_routes;
    std::uint64_t cpu_expert_routes = 0;
    std::uint64_t stream_expert_routes = 0;
    std::uint64_t cache_promotes = 0;
    DynamicCacheStats cache_stats{};
    CachePolicyAutoStats cache_policy_auto{};
    SpecPolicyStats spec_policy_stats{};
    SpecMode spec_policy_final_mode = SpecMode::DsparkNgram;
    std::uint64_t graph_captures = 0;
    std::uint64_t graph_launches = 0;
    std::uint64_t graph_fallbacks = 0;
    double graph_build_ms = 0.0;
    std::uint32_t cpu_moe_threads = 0;
    std::uint64_t spec_rounds = 0;
    std::uint64_t spec_proposed = 0;
    std::uint64_t spec_accepted = 0;
    std::uint64_t dspark_proposed = 0;
    std::uint64_t dspark_accepted = 0;
    std::uint64_t dspark_conf_stops = 0;
    std::uint64_t dspark_rem_limited = 0;
    std::uint64_t dspark_draft_calls = 0;
    std::uint64_t dspark_len_hist[9]{};
    std::uint64_t dspark_conf_stop_hist[9]{};
    std::uint64_t dspark_pos_proposed[8]{};
    std::uint64_t dspark_pos_verified[8]{};
    std::uint64_t dspark_pos_accepted[8]{};
    std::uint64_t dspark_pos_rejected[8]{};
    std::uint64_t dspark_adaptive_switches = 0;
    std::uint64_t dspark_adaptive_k_sum = 0;
    std::uint32_t dspark_limit_k = 0;
    std::uint64_t dspark_gpu_routes = 0;
    std::uint64_t dspark_cpu_routes = 0;
    std::uint64_t verify_rows = 0;
    std::uint64_t committed_tokens = 0;
    std::uint64_t logits_d2h_bytes = 0;
    std::uint64_t logits_d2h_syncs = 0;
    std::uint64_t ngram_direct_hits = 0;
    std::uint64_t ngram_tail_hits = 0;
    std::uint64_t ngram_dspark_skipped = 0;
    std::uint64_t ngram_proposed = 0;
    std::uint64_t ngram_accepted = 0;
    double prefix_restore_ms = 0.0;
    double prefix_search_ms = 0.0;
    double prefix_save_hint_ms = 0.0;
    double prefix_save_prompt_ms = 0.0;
    double prefix_save_final_ms = 0.0;
    std::uint64_t prefix_d2h_bytes = 0;
    std::uint64_t prefix_h2d_bytes = 0;
    std::uint64_t prefix_reused_rows = 0;
    std::uint64_t prefix_saved_rows = 0;
    std::uint64_t prefix_gpu_reused_rows = 0;
    std::uint32_t prefix_save_count = 0;
    std::size_t prefix_used_bytes = 0;
    std::size_t prefix_logical_bytes = 0;
    std::uint64_t prefix_evictions = 0;
    std::size_t prefix_entries = 0;
    std::size_t prefix_pages = 0;
    double engram_io_ms = 0.0;
    double prof_engram_gpu_ms = 0.0;
    double prof_mhc_ms = 0.0;
    double prof_attn_ms = 0.0;
    double prof_router_shared_ms = 0.0;
    double prof_moe_gpu_ms = 0.0;
    double prof_moe_cpu_ms = 0.0;
    double prof_head_ms = 0.0;
    double prof_dspark_ms = 0.0;
    double prof_verify_ms = 0.0;
    double prof_commit_ms = 0.0;
    std::uint64_t verify_w_rounds[9]{};
    std::uint64_t verify_w_rows[9]{};
    std::uint64_t verify_w_accepted[9]{};
    std::uint64_t verify_w_committed[9]{};
    double verify_w_ms[9]{};
    std::uint64_t moe_calls_batched = 0;
    std::uint64_t moe_calls_grouped = 0;
    std::uint64_t moe_calls_wmma = 0;
    std::uint64_t moe_group_tok_hist[9]{};
    std::uint64_t moe_unique_experts_sum = 0;
    std::uint64_t moe_gpu_calls = 0;
    double wait_router_ms = 0.0;
    std::uint64_t wait_router_busy = 0;
    double wait_xd2h_ms = 0.0;
    std::uint64_t wait_xd2h_busy = 0;
    double wait_peer_ms = 0.0;
    std::uint64_t wait_peer_busy = 0;
    double host_merge_ms = 0.0;
    double h2d_merge_ms = 0.0;
    double wait_verify_id_ms = 0.0;
    std::uint64_t wait_verify_id_busy = 0;
    std::uint64_t peer_prelaunch_calls = 0;
    std::uint64_t peer_done_ev_records = 0;
    std::uint64_t peer_pipeline_merges = 0;
    std::uint64_t hp_seq_calls = 0;
    std::uint64_t hp_grp_calls = 0;
    std::uint64_t hp_q85_calls = 0;
    std::uint64_t moe_phase_fp8_calls[3]{};
    std::uint64_t moe_phase_hp4_calls[3]{};
    std::uint64_t moe_phase_hp5_calls[3]{};
    std::uint64_t moe_phase_hp_fallback[3]{};
    std::uint64_t moe_phase_q85_wmma_calls[3]{};
    std::uint64_t moe_dev_hp_calls[4]{};
    double prof_verify_mhc_ms = 0.0;
    double prof_verify_attn_ms = 0.0;
    double prof_verify_router_ms = 0.0;
    double prof_verify_moe_cpu_ms = 0.0;
    double prof_verify_moe_gpu_ms = 0.0;
    double prof_verify_head_ms = 0.0;
    double prof_idx_score_ms = 0.0;
    double prof_idx_cand_ms = 0.0;
    double prof_idx_topk_ms = 0.0;
    double prof_sparse_attn_ms = 0.0;
    std::uint64_t prof_idx_score_calls = 0;
    std::uint64_t prof_idx_topk_calls = 0;
    std::uint64_t prof_idx_topk_large = 0;
    std::uint64_t prof_idx_comp_len_sum = 0;
    std::uint64_t prof_idx_tile_hist[4]{};
    double sampling_cpu_ms = 0.0;
    std::uint64_t sampling_q_reused = 0;
    std::uint64_t sampling_draft_logits_saved_bytes = 0;
    std::uint64_t sampling_reject_ops = 0;
    std::uint64_t sampling_rejects = 0;
    EngramIoStats engram_io_stats{};
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::uint32_t top_k = 0;
    float presence_penalty = 0.0f;
    std::uint64_t seed = 0;
    bool ignore_eos = false;
    bool has_post_thinking = false;
    float post_temperature = 0.0f;
    float post_top_p = 1.0f;
    float post_min_p = 0.0f;
    std::uint32_t post_top_k = 0;
    float post_presence_penalty = 0.0f;
    std::uint32_t reasoning_budget_tokens = 0;
    std::int32_t reasoning_open_token = -1;
    std::int32_t reasoning_close_token = -1;
    std::vector<std::uint32_t> reasoning_soft_close_tokens;
};

struct GenerationResult {
    std::vector<std::uint32_t> tokens;
    std::string finish_reason;
    GenerationStats stats{};
};

struct PeerScratch {
    int device_id = 0;
    hipStream_t stream = nullptr;
    hipEvent_t done_ev = nullptr;
    std::uint8_t* pool = nullptr;
    std::size_t capacity = 0;
    std::uint16_t* x_bf16 = nullptr;
    std::uint8_t* x_fp8 = nullptr;
    std::uint8_t* x_scale = nullptr;
    std::uint16_t* gate_bf16 = nullptr;
    std::uint16_t* up_bf16 = nullptr;
    std::uint16_t* mid_bf16 = nullptr;
    std::uint8_t* mid_fp8 = nullptr;
    std::uint8_t* mid_scale = nullptr;
    float* out_f32 = nullptr;
    float* host_out_f32 = nullptr;
    std::uint32_t* tok_idx = nullptr;
    float* weights = nullptr;
    GpuMxfp4ExpertDesc* meta_experts = nullptr;
    GpuMxfp4Job* meta_jobs = nullptr;
    std::uint32_t meta_expert_cap = 0;
    std::uint32_t meta_job_cap = 0;
    std::uint32_t* h_tok_idx = nullptr;
    float* h_weights = nullptr;
    GpuMxfp4ExpertDesc* h_meta_experts = nullptr;
    GpuMxfp4Job* h_meta_jobs = nullptr;
};

class Executor {
  public:
    Executor() = default;
    ~Executor() noexcept;

    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
    Executor(Executor&& other) noexcept;
    Executor& operator=(Executor&& other) noexcept;

    static Result<Executor> create(Checkpoint& checkpoint, const ExecutorOptions& options);

    static std::size_t estimate_primary_vram_bytes(const Config& cfg,
                                                   std::uint32_t active_layers,
                                                   bool has_dspark,
                                                   bool has_engram,
                                                   std::uint32_t engram_hash_cols,
                                                   const ExecutorOptions& options) noexcept;

    static std::size_t estimate_peer_vram_bytes(const Config& cfg,
                                                const ExecutorOptions& options) noexcept;

    Status shutdown() noexcept;
    Status reset();

    Status forward(const std::uint32_t* token_ids, std::uint32_t count,
                   std::vector<float>& out_last_logits);

    Result<std::vector<float>> eval_logprobs(const std::vector<std::uint32_t>& token_ids);
    Result<std::vector<float>> eval_logprobs_phased(const std::vector<std::uint32_t>& token_ids,
                                                    std::uint32_t prefix_tokens,
                                                    std::uint32_t tail_phase_mode,
                                                    std::uint32_t tail_verify_width);

    Result<std::vector<std::uint32_t>> generate_greedy(const std::vector<std::uint32_t>& prompt_ids,
                                                       std::uint32_t max_new_tokens,
                                                       GenerationStats* stats = nullptr,
                                                       std::vector<float>* prefill_logits = nullptr);

    Result<GenerationResult> generate(const std::vector<std::uint32_t>& prompt_ids,
                                      std::uint32_t max_new_tokens,
                                      const SamplingParams& sampling,
                                      const std::function<bool(std::uint32_t)>& on_token = {},
                                      const std::function<bool()>& should_cancel = {},
                                      std::vector<float>* prefill_logits = nullptr,
                                      std::uint32_t prefix_cache_save_hint = 0u);

    Status save_expert_profile(const std::string& path) const;
    Status save_dspark_expert_profile(const std::string& path) const;

    std::uint32_t position() const noexcept { return pos_; }
    std::uint32_t max_seq_len() const noexcept { return opt_.max_seq_len; }
    std::uint32_t max_prefill_tokens() const noexcept { return opt_.max_prefill_tokens; }
    std::uint64_t total_gpu_expert_routes() const noexcept { return stat_gpu_routes_; }
    std::uint64_t total_cpu_expert_routes() const noexcept { return stat_cpu_routes_; }
    std::uint64_t total_cache_promotes() const noexcept { return stat_cache_promotes_; }
    bool stream_prefill_enabled() const noexcept { return stream_prefill_ != nullptr; }
    bool dspark_active() const noexcept { return dspark_enabled_; }
    std::uint32_t dspark_draft_tokens() const noexcept { return dspark_draft_tokens_; }
    bool prefix_cache_enabled() const noexcept { return prefix_cache_.enabled(); }
    std::uint32_t prefix_cache_max_checkpoints() const noexcept { return prefix_cache_.max_checkpoints(); }
    std::size_t prefix_cache_max_bytes() const noexcept { return prefix_cache_.max_bytes(); }
    std::size_t prefix_cache_used_bytes() const noexcept { return prefix_cache_.used_bytes(); }
    std::size_t prefix_cache_logical_bytes() const noexcept { return prefix_cache_.logical_bytes(); }
    std::size_t prefix_cache_page_count() const noexcept { return prefix_cache_.page_count(); }
    std::uint64_t prefix_cache_evictions() const noexcept { return prefix_cache_.evictions(); }
    std::uint32_t prefix_cache_mode() const noexcept { return opt_.prefix_cache_mode; }
    std::uint32_t sparse_opt() const noexcept { return opt_.sparse_opt; }
    std::uint32_t sampling_opt() const noexcept { return opt_.sampling_opt; }
    std::uint32_t index_small_opt() const noexcept { return opt_.index_small_opt; }
    std::uint32_t index_prefill_wmma() const noexcept { return opt_.index_prefill_wmma; }
    std::uint32_t attn_kv_share() const noexcept { return opt_.attn_kv_share; }
    ExpertCachePolicy expert_cache_policy() const noexcept { return opt_.expert_cache_policy; }
    SpecPolicy spec_policy() const noexcept { return opt_.spec_policy; }
    std::uint32_t policy_coordination() const noexcept { return opt_.policy_coordination; }
    std::uint32_t hip_graph_ext() const noexcept { return opt_.hip_graph_ext; }
    CpuMoePinPolicy cpu_moe_pin() const noexcept { return opt_.cpu_moe_pin; }
    std::uint32_t cpu_moe_thp() const noexcept { return opt_.cpu_moe_thp; }
    std::uint32_t cpu_moe_threads() const noexcept { return cpu_moe_ ? cpu_moe_->threads() : 0u; }
    std::size_t prefix_cache_size() const noexcept { return prefix_cache_.size(); }
    bool ngram_active() const noexcept { return opt_.enable_ngram && ngram_.enabled(); }
    std::uint32_t ngram_max_drafts() const noexcept { return ngram_.config().max_drafts; }
    bool kv_cache_v41() const noexcept { return kv_v41_; }

  private:
    Status forward_chunk(const std::uint32_t* token_ids, std::uint32_t count,
                         std::vector<float>* out_last_logits,
                         bool verify_mode = false,
                         std::vector<float>* out_all_logits = nullptr,
                         bool capture_main_hidden = false,
                         const std::uint32_t* eval_next_targets = nullptr,
                         std::vector<float>* out_target_logprobs = nullptr,
                         std::vector<std::uint32_t>* out_all_argmax_ids = nullptr,
                         MoePhase moe_phase = MoePhase::Prefill);
    Status run_lm_head(const std::uint16_t* x_bf16, float* out_f32, std::uint32_t rows);
    Status embed_tokens_to_h(const std::uint32_t* token_ids, std::uint32_t count,
                             bool is_single_decode_graph);
    Status restore_prefix_checkpoint(const PrefixCheckpoint& cp);
    Status save_prefix_checkpoint(const std::uint32_t* tokens, std::uint32_t len, bool include_dspark,
                                  double* save_ms_bucket = nullptr);
    Status commit_verify(std::uint32_t start_pos, std::uint32_t accept_total,
                         std::size_t engram_hist_before);
    Status seed_dspark_kv(std::uint32_t start_pos, std::uint32_t count);
    Status run_dspark_layer_moe(std::uint32_t mtp_idx, std::uint32_t tokens,
                                const std::uint16_t* cur_h, std::uint16_t* alt_h);
    Status run_dspark_draft(std::uint32_t cur_pos, std::uint32_t anchor_tok,
                            std::uint32_t n_drafts, float temperature,
                            std::uint64_t& rng_state,
                            std::vector<std::uint32_t>& out_drafts,
                            std::vector<std::vector<float>>* out_draft_logits,
                            std::vector<SparseDist>* out_draft_dists = nullptr,
                            SamplingScratch* scratch = nullptr);
    Status run_layer_moe(std::uint32_t layer_idx, std::uint32_t tokens,
                         const std::uint16_t* cur_h, std::uint16_t* alt_h,
                         MoePhase moe_phase);
    Status run_layer_moe_body(std::uint32_t layer_idx, std::uint32_t tokens, bool shared_fp8,
                              const std::uint16_t* cur_h, std::uint16_t* alt_h,
                              std::chrono::steady_clock::time_point t_rs0,
                              bool async_x_d2h = false,
                              MoePhase moe_phase = MoePhase::Prefill);
    Status emit_decode_pre_moe(std::uint32_t layer_idx, std::uint8_t*& shared_comp_kv,
                               std::uint8_t*& shared_idx_k, bool& has_candidates);
    Status emit_decode_shared(std::uint32_t layer_idx);
    Status emit_shared_expert(std::uint32_t layer_idx, std::uint32_t tokens);
    Status emit_dspark_pre_moe(std::uint32_t ml, std::uint16_t* cur_h, std::uint16_t* alt_h,
                               float* cur_pre, float* nxt_pre, const std::uint32_t* d_pos);
    Status emit_dspark_shared(std::uint32_t ml, std::uint32_t tokens);
    void poll_dynamic_cache();
    void maybe_promote_expert(std::uint32_t layer_idx, bool is_prefill, std::uint32_t tokens);
    void drain_dynamic_cache();

    struct DynCacheState;
    struct StreamPrefillState;

    Checkpoint* ckpt_ = nullptr;
    ExecutorOptions opt_{};
    std::unique_ptr<CpuMxfp4Moe> cpu_moe_;
    std::unique_ptr<DynCacheState> dyn_cache_;
    std::unique_ptr<StreamPrefillState> stream_prefill_;
    hipStream_t stream0_ = nullptr;
    hipStream_t d2h_stream_ = nullptr;
    hipEvent_t router_done_ev_ = nullptr;
    hipEvent_t x_ready_ev_ = nullptr;
    hipEvent_t x_d2h_done_ev_ = nullptr;

    std::uint8_t* ws_base_ = nullptr;
    std::size_t ws_cap_ = 0;
    std::uint8_t* kv_base_ = nullptr;
    std::size_t kv_cap_ = 0;
    std::uint8_t* pinned_host_base_ = nullptr;
    std::size_t pinned_host_cap_ = 0;

    std::vector<PeerScratch> peers_;

    std::uint32_t* d_tokens_ = nullptr;
    std::uint32_t* d_decode_pos_ = nullptr;
    std::uint16_t* d_h_ = nullptr;
    std::uint16_t* d_h_alt_ = nullptr;
    float* d_pre_ = nullptr;
    float* d_next_pre_ = nullptr;
    float* d_post_ = nullptr;
    float* d_comb_ = nullptr;
    float* d_mhc_scratch_ = nullptr;
    std::uint16_t* d_x_ = nullptr;
    std::uint16_t* d_sub_out_ = nullptr;

    std::uint16_t* d_qr_ = nullptr;
    std::uint16_t* d_q_ = nullptr;
    std::uint16_t* d_kv_ = nullptr;
    std::uint8_t* d_kv_packed_ = nullptr;
    std::uint16_t* d_o_ = nullptr;
    std::uint16_t* d_oa_ = nullptr;

    float* d_comp_kv_f32_ = nullptr;
    float* d_comp_sc_f32_ = nullptr;
    std::uint16_t* d_latent_ = nullptr;

    std::uint16_t* d_iq_ = nullptr;
    std::uint16_t* d_iw_ = nullptr;
    std::uint16_t* d_ik_ = nullptr;
    float* d_idx_scores_ = nullptr;
    std::uint32_t* d_cand_mask_ = nullptr;
    std::int32_t* d_topk_idxs_ = nullptr;
    float* d_sa_split_out_ = nullptr;
    float* d_sa_split_ml_ = nullptr;

    std::uint16_t* d_engram_emb_ = nullptr;
    std::uint16_t* d_engram_kv_ = nullptr;

    std::int32_t* d_route_ids_ = nullptr;
    float* d_route_weights_ = nullptr;
    float* d_router_scores_ = nullptr;
    std::uint16_t* d_sh_gate_ = nullptr;
    std::uint16_t* d_sh_up_ = nullptr;
    std::uint16_t* d_sh_mid_ = nullptr;
    std::uint16_t* d_sh_out_ = nullptr;
    float* d_moe_out_f32_ = nullptr;
    float* d_moe_peer_f32_ = nullptr;
    std::uint16_t* d_ex_gate_ = nullptr;
    std::uint16_t* d_ex_up_ = nullptr;
    std::uint16_t* d_ex_mid_ = nullptr;
    std::uint32_t* d_ex_tok_idx_ = nullptr;
    float* d_ex_weights_ = nullptr;
    GpuMxfp4ExpertDesc* d_ex_meta_experts_ = nullptr;
    GpuMxfp4Job* d_ex_meta_jobs_ = nullptr;
    std::uint32_t ex_meta_expert_cap_ = 0;
    std::uint32_t ex_meta_job_cap_ = 0;
    std::uint32_t ws_token_cap_ = 1u;

    std::uint8_t* d_scratch_fp8_ = nullptr;
    std::uint8_t* d_scratch_scale_ = nullptr;
    float* d_logits_ = nullptr;

    std::vector<std::uint8_t*> d_win_kv_;
    std::vector<std::uint8_t*> d_comp_kv_cache_;
    std::vector<std::uint8_t*> d_idx_k_cache_;
    std::vector<float*> d_comp_kv_state_;
    std::vector<float*> d_comp_sc_state_;

    std::uint8_t* dspark_buf_base_ = nullptr;
    std::size_t dspark_buf_cap_ = 0;
    std::vector<std::uint8_t*> d_win_kv_staging_;
    std::vector<float*> d_comp_kv_staging_;
    std::vector<float*> d_comp_sc_staging_;
    float* d_verify_logits_ = nullptr;
    std::uint32_t* d_verify_ids_ = nullptr;
    std::uint16_t* d_main_hidden_ = nullptr;
    std::uint16_t* d_main_x_ = nullptr;
    std::vector<std::uint16_t*> d_dspark_win_kv_;
    float* d_dspark_logits_ = nullptr;
    std::uint32_t* d_dspark_ids_ = nullptr;
    std::uint16_t* d_dspark_markov_emb_ = nullptr;
    float* d_dspark_conf_ = nullptr;
    bool verify_enabled_ = false;
    bool dspark_enabled_ = false;
    std::uint32_t dspark_draft_tokens_ = 0;
    std::uint32_t max_verify_tokens_ = 0;
    std::uint32_t main_hidden_cap_ = 0;
    bool kv_v41_ = true;
    std::uint32_t win_row_bytes_ = 0;
    std::uint32_t comp_row_bytes_ = 0;
    std::uint32_t idx_k_row_bytes_ = 0;
    std::uint32_t idx_score_batch_ = 1u;
    std::uint32_t cand_words_stride_ = 1u;
    PrefixCache prefix_cache_{};
    OnlineNgram ngram_{};

    std::vector<std::uint64_t> h_engram_hashes_;
    std::vector<std::vector<std::uint16_t>> h_engram_slots_;
    std::int32_t* h_route_ids_ = nullptr;
    float* h_route_weights_ = nullptr;
    std::uint16_t* h_moe_in_bf16_ = nullptr;
    std::uint16_t* h_embed_staging_ = nullptr;
    float* h_moe_cpu_f32_ = nullptr;
    std::uint32_t* h_decode_tok_ = nullptr;
    std::uint32_t* h_decode_pos_ = nullptr;
    std::uint32_t* h_verify_ids_ = nullptr;
    std::uint32_t* h_dspark_ids_ = nullptr;
    float* h_dspark_conf_ = nullptr;
    std::uint32_t* h_ex_tok_idx_ = nullptr;
    float* h_ex_weights_ = nullptr;
    GpuMxfp4ExpertDesc* h_ex_meta_experts_ = nullptr;
    GpuMxfp4Job* h_ex_meta_jobs_ = nullptr;
    std::vector<std::vector<GpuMoeRoute>> dev_routes_;
    std::vector<CpuMoeRoute> cpu_routes_;
    std::vector<hipGraphExec_t> decode_pre_moe_graphs_;
    std::vector<hipGraphExec_t> decode_shared_graphs_;
    bool decode_graphs_captured_ = false;
    std::vector<hipGraphExec_t> verify_shared_graphs_[9];
    bool verify_shared_failed_[9]{};
    std::vector<hipGraphExec_t> dspark_pre_moe_graphs_;
    std::vector<hipGraphExec_t> dspark_shared_graphs_;
    bool dspark_graphs_captured_ = false;
    bool dspark_graphs_failed_ = false;
    std::uint64_t stat_graph_captures_ = 0;
    std::uint64_t stat_graph_launches_ = 0;
    std::uint64_t stat_graph_fallbacks_ = 0;
    double stat_graph_build_ms_ = 0.0;

    std::uint32_t pos_ = 0;
    std::vector<std::uint32_t> gpu_tokens_;
    std::uint32_t gpu_kv_valid_len_ = 0;
    bool gpu_kv_clean_ = false;
    std::uint64_t gpu_kv_gen_ = 0;
    double stat_prefix_save_hint_ms_ = 0.0;
    double stat_prefix_save_prompt_ms_ = 0.0;
    double stat_prefix_save_final_ms_ = 0.0;
    std::uint64_t stat_prefix_d2h_bytes_ = 0;
    std::uint64_t stat_prefix_h2d_bytes_ = 0;
    std::uint64_t stat_prefix_reused_rows_ = 0;
    std::uint64_t stat_prefix_saved_rows_ = 0;
    std::uint64_t stat_prefix_gpu_reused_rows_ = 0;
    std::uint32_t stat_prefix_save_count_ = 0;
    std::uint64_t stat_gpu_routes_ = 0;
    std::vector<std::uint64_t> stat_gpu_dev_routes_;
    std::uint64_t stat_cpu_routes_ = 0;
    std::uint64_t stat_stream_routes_ = 0;
    std::uint64_t stat_cache_promotes_ = 0;
    std::vector<double> stream_dev_cost_ratio_;
    double stat_engram_ms_ = 0.0;
    double prof_engram_gpu_ms_ = 0.0;
    double prof_mhc_ms_ = 0.0;
    double prof_attn_ms_ = 0.0;
    double prof_router_shared_ms_ = 0.0;
    double prof_moe_gpu_ms_ = 0.0;
    double prof_moe_cpu_ms_ = 0.0;
    double prof_head_ms_ = 0.0;
    double prof_dspark_ms_ = 0.0;
    double prof_verify_ms_ = 0.0;
    double prof_commit_ms_ = 0.0;
    std::uint64_t stat_verify_w_rounds_[9]{};
    std::uint64_t stat_verify_w_rows_[9]{};
    std::uint64_t stat_verify_w_accepted_[9]{};
    std::uint64_t stat_verify_w_committed_[9]{};
    double stat_verify_w_ms_[9]{};
    std::uint64_t stat_moe_calls_batched_ = 0;
    std::uint64_t stat_moe_calls_grouped_ = 0;
    std::uint64_t stat_moe_calls_wmma_ = 0;
    std::uint64_t stat_moe_group_tok_hist_[9]{};
    std::uint64_t stat_moe_unique_experts_sum_ = 0;
    std::uint64_t stat_moe_gpu_calls_ = 0;
    double stat_wait_router_ms_ = 0.0;
    std::uint64_t stat_wait_router_busy_ = 0;
    double stat_wait_xd2h_ms_ = 0.0;
    std::uint64_t stat_wait_xd2h_busy_ = 0;
    double stat_wait_peer_ms_ = 0.0;
    std::uint64_t stat_wait_peer_busy_ = 0;
    double stat_host_merge_ms_ = 0.0;
    double stat_h2d_merge_ms_ = 0.0;
    double stat_wait_verify_id_ms_ = 0.0;
    std::uint64_t stat_wait_verify_id_busy_ = 0;
    std::uint64_t stat_peer_prelaunch_calls_ = 0;
    std::uint64_t stat_peer_done_ev_records_ = 0;
    std::uint64_t stat_peer_pipeline_merges_ = 0;
    std::uint64_t stat_hp_seq_calls_ = 0;
    std::uint64_t stat_hp_grp_calls_ = 0;
    std::uint64_t stat_hp_q85_calls_ = 0;
    std::uint64_t stat_moe_phase_fp8_calls_[3]{};
    std::uint64_t stat_moe_phase_hp4_calls_[3]{};
    std::uint64_t stat_moe_phase_hp5_calls_[3]{};
    std::uint64_t stat_moe_phase_hp_fallback_[3]{};
    std::uint64_t stat_moe_phase_q85_wmma_calls_[3]{};
    std::uint64_t stat_moe_dev_hp_calls_[4]{};
    double prof_verify_mhc_ms_ = 0.0;
    double prof_verify_attn_ms_ = 0.0;
    double prof_verify_router_ms_ = 0.0;
    double prof_verify_moe_cpu_ms_ = 0.0;
    double prof_verify_moe_gpu_ms_ = 0.0;
    double prof_verify_head_ms_ = 0.0;
    double prof_idx_score_ms_ = 0.0;
    double prof_idx_cand_ms_ = 0.0;
    double prof_idx_topk_ms_ = 0.0;
    double prof_sparse_attn_ms_ = 0.0;
    std::uint64_t prof_idx_score_calls_ = 0;
    std::uint64_t prof_idx_topk_calls_ = 0;
    std::uint64_t prof_idx_topk_large_ = 0;
    std::uint64_t prof_idx_comp_len_sum_ = 0;
    std::uint64_t prof_idx_tile_hist_[4]{};
    std::uint64_t stat_spec_rounds_ = 0;
    std::uint64_t stat_spec_proposed_ = 0;
    std::uint64_t stat_spec_accepted_ = 0;
    std::uint64_t stat_dspark_proposed_ = 0;
    std::uint64_t stat_dspark_accepted_ = 0;
    std::uint64_t stat_dspark_conf_stops_ = 0;
    std::uint64_t stat_dspark_rem_limited_ = 0;
    std::uint64_t stat_dspark_draft_calls_ = 0;
    std::uint64_t stat_dspark_len_hist_[9]{};
    std::uint64_t stat_dspark_conf_stop_hist_[9]{};
    std::uint64_t stat_dspark_pos_proposed_[8]{};
    std::uint64_t stat_dspark_pos_verified_[8]{};
    std::uint64_t stat_dspark_pos_accepted_[8]{};
    std::uint64_t stat_dspark_pos_rejected_[8]{};
    std::uint64_t stat_dspark_adaptive_switches_ = 0;
    std::uint64_t stat_dspark_adaptive_k_sum_ = 0;
    std::uint64_t stat_dspark_gpu_routes_ = 0;
    std::uint64_t stat_dspark_cpu_routes_ = 0;
    std::uint64_t stat_verify_rows_ = 0;
    std::uint64_t stat_committed_tokens_ = 0;
    std::uint64_t stat_logits_d2h_bytes_ = 0;
    std::uint64_t stat_logits_d2h_syncs_ = 0;
    std::uint64_t stat_ngram_direct_hits_ = 0;
    std::uint64_t stat_ngram_tail_hits_ = 0;
    std::uint64_t stat_ngram_dspark_skipped_ = 0;
    std::uint64_t stat_ngram_proposed_ = 0;
    std::uint64_t stat_ngram_accepted_ = 0;

    std::vector<std::vector<std::uint64_t>> prefill_route_counts_;
    std::vector<std::vector<std::uint64_t>> decode_route_counts_;
    std::vector<std::vector<std::uint64_t>> decode_only_route_counts_;
    std::vector<std::vector<std::uint64_t>> verify_route_counts_;
    std::uint64_t recorded_prefill_tokens_ = 0;
    std::uint64_t recorded_decode_tokens_ = 0;
    std::uint64_t recorded_decode_only_tokens_ = 0;
    std::uint64_t recorded_verify_tokens_ = 0;
    std::vector<std::vector<std::uint64_t>> dspark_route_counts_;
    std::vector<std::uint64_t> dspark_recorded_rows_;
};

}
