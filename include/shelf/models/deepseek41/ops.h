#pragma once

#include <shelf/core/status.h>
#include <shelf/models/deepseek41/checkpoint.h>

#include <cstdint>
#include <hip/hip_runtime.h>

namespace shelf::deepseek41 {

struct RopeParams {
    float theta = 10000.0f;
    float yarn_factor = 1.0f;
    std::uint32_t yarn_orig_len = 0;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
};

inline std::uint32_t v41_win_row_bytes(std::uint32_t head_dim) noexcept {
    return (head_dim + (head_dim >> 5) + 15u) & ~15u;
}

inline std::uint32_t v41_comp_row_bytes(std::uint32_t head_dim) noexcept {
    return ((head_dim >> 1) + (head_dim >> 4) + 15u) & ~15u;
}

inline std::uint32_t v41_idx_k_row_bytes(std::uint32_t index_head_dim) noexcept {
    return ((index_head_dim >> 1) + (index_head_dim >> 5) + 3u) & ~3u;
}

struct GpuMoeRoute {
    std::uint32_t local_expert = 0;
    std::uint32_t token = 0;
    float weight = 0.0f;
};

struct GpuExpertGroup {
    static constexpr std::uint32_t kMaxTokens = 8u;
    const std::uint8_t* w1_codes = nullptr;
    const std::uint8_t* w1_scales = nullptr;
    const std::uint8_t* w2_codes = nullptr;
    const std::uint8_t* w2_scales = nullptr;
    const std::uint8_t* w3_codes = nullptr;
    const std::uint8_t* w3_scales = nullptr;
    std::uint8_t tok_cnt = 0;
    std::uint8_t mid_base = 0;
    std::uint16_t tok_idx[kMaxTokens]{};
    float weights[kMaxTokens]{};
};

struct GpuExpertGroupBatch {
    static constexpr std::uint32_t kMaxGroups = 32u;
    static constexpr std::uint32_t kMaxRoutes = 64u;
    GpuExpertGroup groups[kMaxGroups]{};
    std::uint32_t group_count = 0;
};
static_assert(sizeof(GpuExpertGroupBatch) <= 3840u);

struct GpuExpertBatch {
    static constexpr std::uint32_t kMaxExperts = 8u;
    std::uint32_t count = 0;
    const std::uint8_t* w1_codes[kMaxExperts]{};
    const std::uint8_t* w1_scales[kMaxExperts]{};
    const std::uint8_t* w2_codes[kMaxExperts]{};
    const std::uint8_t* w2_scales[kMaxExperts]{};
    const std::uint8_t* w3_codes[kMaxExperts]{};
    const std::uint8_t* w3_scales[kMaxExperts]{};
    float weights[kMaxExperts]{};
};

struct GpuMxfp4ExpertDesc {
    const std::uint8_t* w1_codes = nullptr;
    const std::uint8_t* w1_scales = nullptr;
    const std::uint8_t* w2_codes = nullptr;
    const std::uint8_t* w2_scales = nullptr;
    const std::uint8_t* w3_codes = nullptr;
    const std::uint8_t* w3_scales = nullptr;
    std::uint32_t row_begin = 0;
    std::uint32_t row_end = 0;
    std::uint32_t _pad0 = 0;
    std::uint32_t _pad1 = 0;
};

struct GpuMxfp4Job {
    std::uint32_t expert_idx = 0;
    std::uint32_t m_offset = 0;
};

Status launch_embed_expand(const std::uint32_t* d_token_ids, const std::uint16_t* embed_w,
                           std::uint16_t* h_out, float* pre_mix_out, std::uint32_t tokens,
                           std::uint32_t hc_mult, std::uint32_t hidden_size, hipStream_t stream);

Status launch_expand_embedded_rows(const std::uint16_t* src_rows, std::uint16_t* h_out,
                                   float* pre_mix_out, std::uint32_t tokens,
                                   std::uint32_t hc_mult, std::uint32_t hidden_size,
                                   hipStream_t stream);

Status launch_engram_gate_add(std::uint16_t* h, const std::uint16_t* kv, const float* qk_weight,
                              std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                              float eps, hipStream_t stream);

Status launch_mhc_mix(const std::uint16_t* h, const float* fn, const float* scale, const float* base,
                      float* next_pre, float* post, float* comb, float* scratch_rsqrt,
                      std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                      std::uint32_t sinkhorn_iters, float norm_eps, float hc_eps,
                      hipStream_t stream);

Status launch_mhc_pre_norm(const std::uint16_t* h, const float* pre_mix, const std::uint16_t* norm_w,
                           std::uint16_t* out, std::uint32_t tokens, std::uint32_t hc_mult,
                           std::uint32_t hidden_size, float eps, hipStream_t stream,
                           std::uint16_t* raw_out = nullptr);

Status launch_mhc_post(const std::uint16_t* sub_out, const std::uint16_t* residual,
                       const float* post, const float* comb, std::uint16_t* h_out,
                       std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                       hipStream_t stream);

Status launch_rmsnorm(const std::uint16_t* x, const std::uint16_t* w, std::uint16_t* y,
                      std::uint32_t rows, std::uint32_t dim, float eps, hipStream_t stream);

Status launch_act_quant_fp8_32(const std::uint16_t* x, std::uint8_t* x_fp8, std::uint8_t* x_scale,
                               std::uint32_t rows, std::uint32_t k, hipStream_t stream);

Status launch_act_quant_fp8_32_inplace(std::uint16_t* x, std::uint32_t rows, std::uint32_t k,
                                       hipStream_t stream);

Status launch_fp4_roundtrip_inplace(std::uint16_t* x, std::uint32_t rows, std::uint32_t k,
                                    std::uint32_t block_size, bool e4m3_scale, hipStream_t stream);

Status launch_kv_quant_fp8_32_pack(const std::uint16_t* x, std::uint8_t* dst, std::uint32_t rows,
                                   std::uint32_t k, std::uint32_t row_bytes, hipStream_t stream);

Status launch_kv_quant_fp4_pack(const std::uint16_t* x, std::uint8_t* dst, std::uint32_t rows,
                                std::uint32_t k, std::uint32_t row_bytes, std::uint32_t block_size,
                                bool e4m3_scale, hipStream_t stream,
                                const std::uint32_t* d_pos = nullptr, std::uint32_t comp_ratio = 0u);

Status launch_linear(const DevLinear& lin, const std::uint16_t* x_bf16, std::uint8_t* scratch_fp8,
                     std::uint8_t* scratch_scale, std::uint16_t* y_bf16, std::uint32_t rows,
                     hipStream_t stream);

Status launch_linear_prequant(const DevLinear& lin, const std::uint8_t* x_fp8,
                              const std::uint8_t* x_scale, std::uint16_t* y_bf16,
                              std::uint32_t rows, hipStream_t stream);

Status launch_linear_bf16_to_f32(const std::uint16_t* x_bf16, const std::uint16_t* w_bf16,
                                 float* y_f32, std::uint32_t rows, std::uint32_t out_dim,
                                 std::uint32_t in_dim, hipStream_t stream);

Status launch_linear_int8_w32_to_f32(const std::uint16_t* x_bf16, const std::int8_t* w_codes,
                                     const std::uint16_t* w_scales_f16, float* y_f32,
                                     std::uint32_t rows, std::uint32_t out_dim,
                                     std::uint32_t in_dim, hipStream_t stream);

Status launch_linear_bf16_w_f32_to_f32(const std::uint16_t* x_bf16, const float* w_f32,
                                       float* y_f32, std::uint32_t rows, std::uint32_t out_dim,
                                       std::uint32_t in_dim, hipStream_t stream);

Status launch_grouped_wo_a(const DevLinear& wo_a, const std::uint16_t* o_bf16,
                           std::uint8_t* scratch_fp8, std::uint8_t* scratch_scale,
                           std::uint16_t* y_bf16, std::uint32_t rows, std::uint32_t o_groups,
                           std::uint32_t o_lora_rank, std::uint32_t group_in_dim, hipStream_t stream);

Status launch_rope_tail(std::uint16_t* x, std::uint32_t rows, std::uint32_t heads,
                        std::uint32_t head_dim, std::uint32_t rope_dim, std::uint32_t pos_base,
                        std::uint32_t pos_stride, bool inverse, const RopeParams& rp,
                        hipStream_t stream, const std::uint32_t* d_pos = nullptr,
                        std::uint32_t comp_ratio = 0u);

Status launch_compressor_pool_r2(const float* kv_in, const float* score_in, float* kv_state,
                                 float* score_state, const std::uint16_t* norm_w,
                                 std::uint16_t* latent_out, std::uint32_t tokens,
                                 std::uint32_t start_pos, std::uint32_t head_dim, float eps,
                                 hipStream_t stream, const std::uint32_t* d_pos = nullptr);

Status launch_store_comp_slice_decode(const std::uint16_t* src, std::uint16_t* cache,
                                      const std::uint32_t* d_pos, std::uint32_t ratio,
                                      std::uint32_t dim, hipStream_t stream);

Status launch_index_score(const std::uint16_t* q, const void* k_cache, bool k_is_fp4,
                          std::uint32_t k_row_bytes, const std::uint16_t* weights,
                          const std::uint32_t* cand_bits, std::uint32_t cand_block_size,
                          std::uint32_t cand_words_stride, float* scores_out,
                          std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t ratio,
                          std::uint32_t comp_len, std::uint32_t index_heads,
                          std::uint32_t index_head_dim, hipStream_t stream,
                          const std::uint32_t* d_pos = nullptr, bool opt_shared_k = false,
                          bool opt_small = false, bool opt_prefill_all_widths = false);

Status launch_select_candidate_blocks(const float* scores, std::uint32_t* cand_bits_out,
                                      std::uint32_t cand_words_stride, std::uint32_t tokens,
                                      std::uint32_t start_pos, std::uint32_t ratio,
                                      std::uint32_t comp_len, std::uint32_t block_size,
                                      std::uint32_t topk_blocks, hipStream_t stream,
                                      const std::uint32_t* d_pos = nullptr);

Status launch_index_topk(const float* scores, std::int32_t* topk_out, std::uint32_t tokens,
                         std::uint32_t start_pos, std::uint32_t ratio, std::uint32_t comp_len,
                         std::uint32_t topk, std::uint32_t offset, hipStream_t stream,
                         const std::uint32_t* d_pos = nullptr, bool opt_vec = false);

Status launch_window_kv_store(const std::uint16_t* kv_in, std::uint16_t* win_cache,
                              std::uint32_t tokens, std::uint32_t start_pos,
                              std::uint32_t window_size, std::uint32_t head_dim, hipStream_t stream,
                              const std::uint32_t* d_pos = nullptr);

Status launch_window_kv_store_bytes(const std::uint8_t* kv_in, std::uint8_t* win_cache,
                                    std::uint32_t tokens, std::uint32_t start_pos,
                                    std::uint32_t window_size, std::uint32_t row_bytes,
                                    hipStream_t stream, const std::uint32_t* d_pos = nullptr);

Status launch_sparse_attn(const std::uint16_t* q, const std::uint16_t* win_kv,
                          const std::uint16_t* comp_kv, const float* attn_sink,
                          const std::int32_t* comp_topk_idxs, std::uint16_t* o_out,
                          std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t window_size,
                          std::uint32_t win_buf_len, bool prefill_direct_win,
                          std::uint32_t comp_topk, std::uint32_t comp_offset,
                          std::uint32_t n_heads, std::uint32_t head_dim, hipStream_t stream,
                          const std::uint32_t* d_pos = nullptr, std::uint32_t comp_ratio = 0u,
                          const std::uint16_t* cur_kv = nullptr, bool bidir_cur = false);

Status launch_sparse_attn_v41(const std::uint16_t* q, const std::uint8_t* win_kv,
                              std::uint32_t win_row_bytes, const std::uint8_t* comp_kv,
                              std::uint32_t comp_row_bytes, const float* attn_sink,
                              const std::int32_t* comp_topk_idxs, std::uint16_t* o_out,
                              std::uint32_t tokens, std::uint32_t start_pos,
                              std::uint32_t window_size, std::uint32_t win_buf_len,
                              bool prefill_direct_win, std::uint32_t comp_topk,
                              std::uint32_t comp_offset, std::uint32_t n_heads,
                              std::uint32_t head_dim, hipStream_t stream,
                              const std::uint32_t* d_pos = nullptr, std::uint32_t comp_ratio = 0u,
                              const std::uint8_t* cur_kv = nullptr, bool bidir_cur = false,
                              bool opt_kv_share = false, float* split_out = nullptr,
                              float* split_ml = nullptr);

Status launch_h_mean_hc(const std::uint16_t* h, std::uint16_t* dst, std::uint32_t tokens,
                        std::uint32_t hc_mult, std::uint32_t hidden_size, std::uint32_t dst_stride,
                        std::uint32_t dst_col_offset, hipStream_t stream);

Status launch_gather_bf16_row(const std::uint16_t* table, std::uint32_t token_id,
                              std::uint16_t* dst, std::uint32_t dim, hipStream_t stream);

Status launch_gather_bf16_row_from_ptr(const std::uint16_t* table, const std::uint32_t* d_token_id,
                                       std::uint16_t* dst, std::uint32_t dim, hipStream_t stream);

Status launch_argmax_rows_f32(const float* logits, std::uint32_t* out_ids, std::uint32_t rows,
                              std::uint32_t cols, hipStream_t stream);

Status launch_add_bf16_matvec_to_f32(const std::uint16_t* x_bf16, const std::uint16_t* w_bf16,
                                     float* y_f32_inout, std::uint32_t out_dim, std::uint32_t in_dim,
                                     hipStream_t stream);

Status launch_dspark_confidence(const std::uint16_t* x_bf16, const std::uint16_t* markov_bf16,
                                const float* proj_f32, float* out_f32, std::uint32_t rows,
                                std::uint32_t hidden_size, std::uint32_t markov_rank,
                                hipStream_t stream);

Status launch_moe_router(const std::uint16_t* x, const void* gate_w, TensorDType gate_dtype,
                         const float* gate_bias, float* scratch_scores, std::int32_t* topk_ids,
                         float* topk_weights, std::uint32_t tokens, std::uint32_t hidden_size,
                         std::uint32_t n_experts, std::uint32_t top_k, bool norm_topk,
                         float route_scale, hipStream_t stream);

Status launch_swiglu_clamped(const std::uint16_t* gate, const std::uint16_t* up,
                             std::uint16_t* out, std::uint32_t rows, std::uint32_t inter_size,
                             float limit, float scale, hipStream_t stream);

Status launch_mxfp4_linear(const DevMxfp4Matrix& mat, const std::uint8_t* x_fp8,
                           const std::uint8_t* x_scale, std::uint16_t* y_bf16, float* y_f32_accum,
                           std::uint32_t rows, hipStream_t stream);

Status launch_mxfp4_gate_up_swiglu_quant(const DevMxfp4Matrix& w1, const DevMxfp4Matrix& w3,
                                         const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
                                         std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
                                         std::uint32_t rows, float limit, float route_weight,
                                         hipStream_t stream);

Status launch_mxfp4_experts_batched(const GpuExpertBatch& batch, const std::uint8_t* x_fp8,
                                    const std::uint8_t* x_scale, std::uint8_t* mid_fp8,
                                    std::uint8_t* mid_scale, float* y_f32_accum,
                                    std::uint32_t hidden_size, std::uint32_t inter_size,
                                    float limit, hipStream_t stream);

Status launch_mxfp4_experts_grouped(const GpuExpertGroupBatch& batch, const std::uint8_t* x_fp8,
                                    const std::uint8_t* x_scale, std::uint8_t* mid_fp8,
                                    std::uint8_t* mid_scale, float* y_f32_accum,
                                    std::uint32_t hidden_size, std::uint32_t inter_size,
                                    float limit, hipStream_t stream);

Status launch_mxfp4_experts_grouped_small(const GpuExpertGroupBatch& batch,
                                          const std::uint8_t* x_fp8,
                                          const std::uint8_t* x_scale, std::uint8_t* mid_fp8,
                                          std::uint8_t* mid_scale, float* y_f32_accum,
                                          std::uint32_t hidden_size, std::uint32_t inter_size,
                                          float limit, hipStream_t stream);

struct GpuRouteReduceOrder {
    static constexpr std::uint32_t kMaxRoutes = 64u;
    std::uint32_t count = 0;
    std::uint16_t tok[kMaxRoutes]{};
    std::uint16_t slot[kMaxRoutes]{};
};

Status launch_mxfp4_expert_highprec_route(const DevMxfp4Matrix& w1, const DevMxfp4Matrix& w2,
                                          const DevMxfp4Matrix& w3,
                                          const std::uint16_t* x_bf16_row,
                                          const std::uint8_t* x_fp8_row,
                                          const std::uint8_t* x_scale_row,
                                          float* mid_f32, std::uint8_t* mid_fp8,
                                          std::uint8_t* mid_scale, float* y_f32_accum_row,
                                          std::uint32_t hidden_size, std::uint32_t inter_size,
                                          float limit, float route_weight,
                                          std::uint32_t mode, hipStream_t stream);

Status launch_mxfp4_experts_highprec_grouped(const GpuExpertGroupBatch& batch,
                                             const std::uint16_t* x_bf16,
                                             float* mid_f32, float* tmp_route_out,
                                             std::uint32_t hidden_size, std::uint32_t inter_size,
                                             float limit, hipStream_t stream);

Status launch_act_quant_q85_32(const std::uint16_t* x_bf16, std::int8_t* q_out,
                               float* scale_out, std::int32_t* neg_ma12_out,
                               std::uint32_t rows, std::uint32_t dim, hipStream_t stream);

Status launch_mxfp4_experts_q85_grouped(const GpuExpertGroupBatch& batch,
                                        const std::int8_t* x_q85,
                                        const float* x_scale,
                                        const std::int32_t* x_neg_ma12,
                                        std::int8_t* mid_q85,
                                        float* mid_scale,
                                        std::int32_t* mid_neg_ma12,
                                        float* tmp_route_out,
                                        std::uint32_t hidden_size, std::uint32_t inter_size,
                                        float limit, hipStream_t stream);

Status launch_reduce_route_outs_ordered(const GpuRouteReduceOrder& order,
                                        const float* tmp_route_out,
                                        float* out_f32_accum,
                                        std::uint32_t hidden_size, hipStream_t stream);

Status launch_mxfp4_multi_expert_q85_wmma(
    const GpuMxfp4ExpertDesc* d_experts, std::uint32_t expert_count,
    const GpuMxfp4Job* d_jobs, std::uint32_t job_count,
    const std::int8_t* x_q85, const float* x_scale, const std::int32_t* x_neg_ma12,
    const std::uint32_t* d_tok_idx, const float* d_weights,
    std::uint16_t* gate_bf16, std::uint16_t* up_bf16,
    std::int8_t* mid_q85, float* mid_scale, std::int32_t* mid_neg_ma12,
    float* y_f32_accum, std::uint32_t total_rows,
    std::uint32_t hidden_size, std::uint32_t inter_size,
    float limit, hipStream_t stream);

Status launch_mxfp4_single_expert_wmma(
    const DevMxfp4Matrix& w1, const DevMxfp4Matrix& w2, const DevMxfp4Matrix& w3,
    const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
    const std::uint32_t* d_tok_idx, const float* d_weights,
    std::uint16_t* gate_bf16, std::uint16_t* up_bf16,
    std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
    float* y_f32_accum, std::uint32_t rows,
    std::uint32_t hidden_size, std::uint32_t inter_size,
    float limit, hipStream_t stream);

Status launch_mxfp4_multi_expert_wmma(
    const GpuMxfp4ExpertDesc* d_experts, std::uint32_t expert_count,
    const GpuMxfp4Job* d_jobs, std::uint32_t job_count,
    const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
    const std::uint32_t* d_tok_idx, const float* d_weights,
    std::uint16_t* gate_bf16, std::uint16_t* up_bf16,
    std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
    float* y_f32_accum, std::uint32_t total_rows,
    std::uint32_t hidden_size, std::uint32_t inter_size,
    float limit, hipStream_t stream);

Status launch_f32_to_bf16(const float* src_f32, std::uint16_t* dst_bf16, std::uint32_t count,
                           hipStream_t stream);

Status launch_add_bf16_f32_to_bf16(const float* a_f32, const std::uint16_t* b_bf16,
                                   std::uint16_t* out_bf16, std::uint32_t count, hipStream_t stream);

Status launch_add_moe_peer_and_mhc_post(const float* moe_f32, const void* peer_moe,
                                        bool peer_is_bf16, const std::uint16_t* sh_bf16,
                                        const std::uint16_t* residual, const float* post,
                                        const float* comb, std::uint16_t* h_out,
                                        std::uint32_t tokens, std::uint32_t hc_mult,
                                        std::uint32_t hidden_size, hipStream_t stream);

Status launch_add_moe_and_mhc_post(const float* moe_f32, const std::uint16_t* sh_bf16,
                                   const std::uint16_t* residual, const float* post,
                                   const float* comb, std::uint16_t* h_out, std::uint32_t tokens,
                                   std::uint32_t hc_mult, std::uint32_t hidden_size,
                                   hipStream_t stream);

Status launch_add_f32_inplace(float* dst, const float* src, std::uint32_t count, hipStream_t stream);

}
