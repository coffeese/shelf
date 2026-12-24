#include <shelf/models/deepseek41/executor.h>
#include <shelf/models/deepseek41/ops.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <thread>

namespace shelf::deepseek41 {
namespace {

constexpr std::size_t kAlign = 256u;

std::size_t align_up(std::size_t v) noexcept {
    return (v + kAlign - 1u) & ~(kAlign - 1u);
}

std::vector<std::uint32_t> detect_physical_cpus(const cpu_set_t& avail) {
    std::vector<std::uint32_t> phys;
    std::uint8_t seen_first[CPU_SETSIZE]{};
    for (std::uint32_t c = 0u; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &avail)) continue;
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", c);
        std::uint32_t key = c;
        if (std::FILE* f = std::fopen(path, "r")) {
            unsigned first_sib = 0u;
            if (std::fscanf(f, "%u", &first_sib) == 1 && first_sib < CPU_SETSIZE) {
                key = static_cast<std::uint32_t>(first_sib);
            }
            std::fclose(f);
        }
        if (!seen_first[key]) {
            seen_first[key] = 1u;
            phys.push_back(c);
        }
    }
    return phys;
}

struct ExecLayoutDims {
    std::uint32_t eff_prefill = 1u;
    std::uint32_t max_v = 0u;
    std::uint32_t T = 1u;
    std::uint32_t S = 1u;
    std::uint32_t win_rb = 0u;
    std::uint32_t comp_rb = 0u;
    std::uint32_t idx_k_rb = 0u;
    std::uint32_t cand_words_stride = 1u;
    std::uint32_t idx_score_batch = 1u;
    std::size_t kv_bytes = 0u;
    std::size_t ws_bytes = 0u;
    std::size_t dspark_bytes = 0u;
};

ExecLayoutDims compute_exec_layout(const Config& c, std::uint32_t n_layers, bool want_dspark,
                                   bool has_engram, std::uint32_t eng_hash_cols,
                                   const ExecutorOptions& options) noexcept {
    ExecLayoutDims d{};
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::uint32_t HC = c.hc_mult;
    const std::uint32_t NH = c.num_attention_heads;
    const std::uint32_t o_total = c.o_groups * c.o_lora_rank;
    const std::uint32_t ih = c.index_n_heads;
    const std::uint32_t idim = c.index_head_dim;
    const std::uint32_t eng_in = has_engram ? (eng_hash_cols * c.engram_head_dim) : 0u;

    d.S = std::max<std::uint32_t>(1u, options.max_seq_len);
    d.eff_prefill = std::min(std::max<std::uint32_t>(1u, options.max_prefill_tokens), d.S);
    const std::uint32_t ng_drafts = std::clamp(options.ngram_max_drafts, 1u, 7u);
    const bool want_verify = want_dspark || options.enable_ngram;
    d.max_v = want_verify
                  ? std::min(8u, std::max(want_dspark ? (c.dspark_block_size + 1u) : 1u,
                                          options.enable_ngram ? (ng_drafts + 1u) : 1u))
                  : 0u;
    d.T = std::max(d.eff_prefill, want_verify ? d.max_v : 1u);

    d.win_rb = options.kv_cache_v41 ? v41_win_row_bytes(HD) : (HD * 2u);
    d.comp_rb = options.kv_cache_v41 ? v41_comp_row_bytes(HD) : (HD * 2u);
    d.idx_k_rb = options.kv_cache_v41 ? v41_idx_k_row_bytes(idim) : (idim * 2u);

    std::size_t kvb = 0u;
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        kvb += align_up(static_cast<std::size_t>(c.sliding_window) * d.win_rb);
        if (c.is_kv_source(l)) {
            const std::uint32_t r = c.compress_ratios[l];
            const std::size_t clen = std::max<std::size_t>(1u, d.S / r);
            kvb += align_up(clen * d.comp_rb);
            kvb += align_up(clen * d.idx_k_rb);
            if (r > 1u) {
                kvb += 2u * align_up(static_cast<std::size_t>(HD) * sizeof(float));
            }
        }
    }
    kvb += align_up(4096u);
    d.kv_bytes = kvb;

    const std::uint32_t cand_blk = std::max<std::uint32_t>(1u, c.candidate_block_size);
    const std::uint32_t n_cand_blocks = (d.S + cand_blk - 1u) / cand_blk;
    d.cand_words_stride = std::max<std::uint32_t>(1u, (n_cand_blocks + 31u) >> 5);
    constexpr std::size_t kIdxScoreBudgetBytes = std::size_t{32} << 20;
    const std::size_t per_tok_score_bytes = static_cast<std::size_t>(d.S) * sizeof(float);
    const std::uint32_t max_score_toks = static_cast<std::uint32_t>(
        std::max<std::size_t>(1u, kIdxScoreBudgetBytes / std::max<std::size_t>(1u, per_tok_score_bytes)));
    d.idx_score_batch = std::min(d.T, max_score_toks);

    const std::size_t dspark_main_in =
        want_dspark ? (static_cast<std::size_t>(H) * c.dspark_target_layer_ids.size()) : 0u;
    const std::size_t max_in_dim = std::max<std::size_t>(
        {static_cast<std::size_t>(H) + static_cast<std::size_t>(I), static_cast<std::size_t>(NH) * HD,
         static_cast<std::size_t>(o_total), static_cast<std::size_t>(eng_in), dspark_main_in});
    const std::size_t mhc_partials_per_tok = static_cast<std::size_t>((2u + HC) * HC + 1u) * 4u;
    const std::size_t max_mid_slots =
        std::max<std::size_t>({GpuExpertBatch::kMaxExperts, GpuExpertGroupBatch::kMaxRoutes,
                               static_cast<std::size_t>(d.T)});
    const std::uint32_t meta_expert_cap = std::max<std::uint32_t>(1u, c.n_routed_experts);
    const std::uint32_t meta_job_cap = std::max<std::uint32_t>(1u, d.T + c.n_routed_experts);

    std::size_t wsb = 0u;
    auto req = [&](std::size_t count, std::size_t esize) { wsb += align_up(count * esize); };
    req(d.T, sizeof(std::uint32_t));
    req(1u, sizeof(std::uint32_t));
    req(static_cast<std::size_t>(d.T) * HC * H, 2u);
    req(static_cast<std::size_t>(d.T) * HC * H, 2u);
    req(static_cast<std::size_t>(d.T) * HC, 4u);
    req(static_cast<std::size_t>(d.T) * HC, 4u);
    req(static_cast<std::size_t>(d.T) * HC, 4u);
    req(static_cast<std::size_t>(d.T) * HC * HC, 4u);
    req(static_cast<std::size_t>(d.T) * mhc_partials_per_tok, 4u);
    req(static_cast<std::size_t>(d.T) * H, 2u);
    req(static_cast<std::size_t>(d.T) * H, 2u);
    req(static_cast<std::size_t>(d.T) * c.q_lora_rank, 2u);
    req(static_cast<std::size_t>(d.T) * NH * HD, 2u);
    req(static_cast<std::size_t>(d.T) * HD, 2u);
    if (options.kv_cache_v41) {
        req(static_cast<std::size_t>(d.T) * d.win_rb, 1u);
    }
    req(static_cast<std::size_t>(d.T) * NH * HD, 2u);
    req(static_cast<std::size_t>(d.T) * o_total, 2u);
    req(static_cast<std::size_t>(d.T) * HD, 4u);
    req(static_cast<std::size_t>(d.T) * HD, 4u);
    req(static_cast<std::size_t>(d.T) * HD, 2u);
    req(static_cast<std::size_t>(d.T) * ih * idim, 2u);
    req(static_cast<std::size_t>(d.T) * ih, 2u);
    req(static_cast<std::size_t>(d.T) * idim, 2u);
    req(static_cast<std::size_t>(d.idx_score_batch) * d.S, 4u);
    req(static_cast<std::size_t>(d.T) * d.cand_words_stride, sizeof(std::uint32_t));
    req(static_cast<std::size_t>(d.T) * std::max<std::uint32_t>(1u, c.index_topk), 4u);
    req(static_cast<std::size_t>(d.T) * std::max<std::uint32_t>(1u, eng_in), 2u);
    req(static_cast<std::size_t>(d.T) * (HC + 1u) * H, 2u);
    req(static_cast<std::size_t>(d.T) * c.num_experts_per_tok, 4u);
    req(static_cast<std::size_t>(d.T) * c.num_experts_per_tok, 4u);
    req(static_cast<std::size_t>(d.T) * c.n_routed_experts * 2u, 4u);
    req(static_cast<std::size_t>(d.T) * I, 2u);
    req(static_cast<std::size_t>(d.T) * I, 2u);
    req(static_cast<std::size_t>(d.T) * I, 2u);
    req(static_cast<std::size_t>(d.T) * H, 2u);
    req(static_cast<std::size_t>(d.T) * H, 4u);
    req(static_cast<std::size_t>(d.T) * H, 4u);
    req(static_cast<std::size_t>(d.T) * I, 2u);
    req(static_cast<std::size_t>(d.T) * I, 2u);
    req(static_cast<std::size_t>(d.T) * I, 2u);
    req(static_cast<std::size_t>(d.T) * max_in_dim + max_mid_slots * I, 1u);
    req(static_cast<std::size_t>(d.T) * (max_in_dim / 32u + 1u) + max_mid_slots * (I / 32u + 1u), 1u);
    req(d.T, sizeof(std::uint32_t));
    req(d.T, sizeof(float));
    req(meta_expert_cap, sizeof(GpuMxfp4ExpertDesc));
    req(meta_job_cap, sizeof(GpuMxfp4Job));
    req(c.vocab_size, 4u);
    wsb += align_up(65536u);
    d.ws_bytes = wsb;

    if (want_verify) {
        const std::uint32_t B = c.dspark_block_size;
        const std::uint32_t mh_cap = std::max(c.sliding_window, d.max_v);
        const std::uint32_t n_targets = static_cast<std::uint32_t>(c.dspark_target_layer_ids.size());
        const std::uint32_t mr = std::max(1u, c.dspark_markov_rank);
        std::size_t db = 0u;
        auto dreq = [&](std::size_t count, std::size_t es) { db += align_up(count * es); };
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            dreq(static_cast<std::size_t>(d.max_v) * d.win_rb, 1u);
            if (c.is_kv_source(l) && c.compress_ratios[l] > 1u) {
                dreq(static_cast<std::size_t>(d.max_v) * HD, 4u);
                dreq(static_cast<std::size_t>(d.max_v) * HD, 4u);
            }
        }
        dreq(static_cast<std::size_t>(d.max_v) * c.vocab_size, 4u);
        dreq(static_cast<std::size_t>(d.max_v), sizeof(std::uint32_t));
        if (want_dspark) {
            dreq(static_cast<std::size_t>(mh_cap) * n_targets * H, 2u);
            dreq(static_cast<std::size_t>(mh_cap) * H, 2u);
            for (std::uint32_t ml = 0; ml < c.num_nextn_predict_layers; ++ml) {
                dreq(static_cast<std::size_t>(c.sliding_window) * HD, 2u);
            }
            dreq(static_cast<std::size_t>(B) * c.vocab_size, 4u);
            dreq(static_cast<std::size_t>(B) + 1u, sizeof(std::uint32_t));
            dreq(static_cast<std::size_t>(B) * mr, 2u);
            dreq(static_cast<std::size_t>(B), 4u);
        }
        db += align_up(4096u);
        d.dspark_bytes = db;
    }
    return d;
}

Status hip_check(hipError_t err, const char* expr, const char* file, int line) {
    if (err == hipSuccess) return Status::make_ok();
    return Status::hip_error(expr, hipGetErrorString(err), file, line);
}

template <typename T>
T* bump_alloc(std::uint8_t* base, std::size_t& off, std::size_t cap, std::size_t count) {
    const std::size_t bytes = count * sizeof(T);
    const std::size_t aligned = align_up(off);
    if (aligned + bytes > cap) return nullptr;
    off = aligned + bytes;
    return reinterpret_cast<T*>(base + aligned);
}

std::uint32_t sample_logits(std::vector<float>& logits,
                            const std::vector<std::uint8_t>& seen,
                            float temperature,
                            float top_p,
                            float min_p,
                            std::uint32_t top_k,
                            float presence_penalty,
                            std::mt19937_64& rng) {
    const std::size_t vocab = logits.size();
    if (presence_penalty != 0.0f) {
        for (std::size_t i = 0; i < vocab; ++i) {
            if (seen[i]) {
                logits[i] -= presence_penalty;
            }
        }
    }

    std::uint32_t best_idx = 0u;
    float max_logit = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > max_logit) {
            max_logit = v;
            best_idx = static_cast<std::uint32_t>(i);
        }
    }
    if (!std::isfinite(max_logit) || temperature <= 0.0f) {
        return best_idx;
    }

    const float inv_t = 1.0f / temperature;
    struct Cand {
        float val;
        std::uint32_t idx;
    };
    std::vector<Cand> cands;

    if (top_k > 0u && top_k < vocab) {
        cands.resize(vocab);
        for (std::size_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            cands[i] = {std::isfinite(v) ? v : -INFINITY, static_cast<std::uint32_t>(i)};
        }
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(),
                         [](const Cand& a, const Cand& b) {
                             return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                         });
        cands.resize(top_k);
        for (auto& c : cands) {
            c.val = std::isfinite(c.val) ? std::exp((c.val - max_logit) * inv_t) : 0.0f;
        }
        if (min_p > 0.0f) {
            const float thresh = min_p;
            cands.erase(std::remove_if(cands.begin(), cands.end(),
                                       [thresh](const Cand& c) { return c.val < thresh; }),
                        cands.end());
        }
        if (cands.empty()) return best_idx;
        if (top_p < 1.0f && cands.size() > 1u) {
            std::sort(cands.begin(), cands.end(),
                      [](const Cand& a, const Cand& b) {
                          return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                      });
            double total = 0.0;
            for (const auto& c : cands) total += static_cast<double>(c.val);
            const double cutoff = static_cast<double>(top_p) * total;
            double acc = 0.0;
            std::size_t keep = 0u;
            for (std::size_t i = 0; i < cands.size(); ++i) {
                acc += static_cast<double>(cands[i].val);
                keep = i + 1u;
                if (acc >= cutoff) break;
            }
            cands.resize(keep);
        }
        double total = 0.0;
        for (const auto& c : cands) total += static_cast<double>(c.val);
        if (!(total > 0.0)) return best_idx;
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng);
        for (const auto& c : cands) {
            r -= static_cast<double>(c.val);
            if (r <= 0.0) return c.idx;
        }
        return cands.back().idx;
    }

    const float min_keep_logit =
        (min_p > 0.0f) ? (max_logit + temperature * std::log(min_p)) : (max_logit - 24.0f * temperature);
    cands.reserve(256u);
    double total_p = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v) || v < min_keep_logit) continue;
        const float p = std::exp((v - max_logit) * inv_t);
        if (p > 0.0f) {
            cands.push_back({p, static_cast<std::uint32_t>(i)});
            total_p += static_cast<double>(p);
        }
    }
    if (cands.empty() || !(total_p > 0.0)) {
        return best_idx;
    }
    if (top_p < 1.0f && cands.size() > 1u) {
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) {
                      return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                  });
        const double cutoff = static_cast<double>(top_p) * total_p;
        double acc = 0.0;
        std::size_t keep = 0u;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            acc += static_cast<double>(cands[i].val);
            keep = i + 1u;
            if (acc >= cutoff) break;
        }
        cands.resize(keep);
        total_p = acc;
    }
    std::uniform_real_distribution<double> dist(0.0, total_p);
    double r = dist(rng);
    for (const auto& c : cands) {
        r -= static_cast<double>(c.val);
        if (r <= 0.0) return c.idx;
    }
    return cands.back().idx;
}

bool initial_in_thinking(const std::vector<std::uint32_t>& prompt_ids, const SamplingParams& s) {
    if (s.reasoning_close_token < 0) return false;
    if (s.reasoning_open_token >= 0) {
        for (std::size_t i = prompt_ids.size(); i-- > 0;) {
            if (prompt_ids[i] == static_cast<std::uint32_t>(s.reasoning_close_token)) return false;
            if (prompt_ids[i] == static_cast<std::uint32_t>(s.reasoning_open_token)) return true;
        }
        return false;
    }
    return s.reasoning_budget_tokens > 0u;
}

std::uint32_t argmax_f32(const float* v, std::size_t n) noexcept {
    std::uint32_t best = 0u;
    float best_val = -INFINITY;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(v[i]) && v[i] > best_val) {
            best_val = v[i];
            best = static_cast<std::uint32_t>(i);
        }
    }
    return best;
}

void compute_filtered_probs(const float* logits, std::size_t vocab, float temperature,
                            float top_p, float min_p, std::uint32_t top_k,
                            std::vector<float>& probs_out) {
    probs_out.assign(vocab, 0.0f);
    std::uint32_t best_idx = 0u;
    float max_logit = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > max_logit) {
            max_logit = v;
            best_idx = static_cast<std::uint32_t>(i);
        }
    }
    if (!std::isfinite(max_logit) || temperature <= 0.0f) {
        probs_out[best_idx] = 1.0f;
        return;
    }
    const float inv_t = 1.0f / temperature;
    struct Cand {
        float val;
        std::uint32_t idx;
    };
    std::vector<Cand> cands;
    if (top_k > 0u && top_k < vocab) {
        cands.resize(vocab);
        for (std::size_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            cands[i] = {std::isfinite(v) ? v : -INFINITY, static_cast<std::uint32_t>(i)};
        }
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(),
                         [](const Cand& a, const Cand& b) {
                             return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                         });
        cands.resize(top_k);
        for (auto& c : cands) {
            c.val = std::isfinite(c.val) ? std::exp((c.val - max_logit) * inv_t) : 0.0f;
        }
        if (min_p > 0.0f) {
            cands.erase(std::remove_if(cands.begin(), cands.end(),
                                       [min_p](const Cand& c) { return c.val < min_p; }),
                        cands.end());
        }
    } else {
        const float min_keep_logit =
            (min_p > 0.0f) ? (max_logit + temperature * std::log(min_p)) : (max_logit - 24.0f * temperature);
        cands.reserve(256u);
        for (std::size_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v) || v < min_keep_logit) continue;
            const float p = std::exp((v - max_logit) * inv_t);
            if (p > 0.0f) cands.push_back({p, static_cast<std::uint32_t>(i)});
        }
    }
    if (cands.empty()) {
        probs_out[best_idx] = 1.0f;
        return;
    }
    if (top_p < 1.0f && cands.size() > 1u) {
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) {
                      return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                  });
        double total = 0.0;
        for (const auto& c : cands) total += static_cast<double>(c.val);
        const double cutoff = static_cast<double>(top_p) * total;
        double acc = 0.0;
        std::size_t keep = 0u;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            acc += static_cast<double>(cands[i].val);
            keep = i + 1u;
            if (acc >= cutoff) break;
        }
        cands.resize(keep);
    }
    double total = 0.0;
    for (const auto& c : cands) total += static_cast<double>(c.val);
    if (!(total > 0.0)) {
        probs_out[best_idx] = 1.0f;
        return;
    }
    const double inv_total = 1.0 / total;
    for (const auto& c : cands) {
        probs_out[c.idx] = static_cast<float>(static_cast<double>(c.val) * inv_total);
    }
}

std::uint32_t sample_from_probs(const std::vector<float>& probs, std::mt19937_64& rng) {
    double total = 0.0;
    for (float p : probs) total += static_cast<double>(p);
    if (!(total > 0.0)) return 0u;
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng);
    for (std::size_t i = 0; i < probs.size(); ++i) {
        r -= static_cast<double>(probs[i]);
        if (r <= 0.0) return static_cast<std::uint32_t>(i);
    }
    return static_cast<std::uint32_t>(probs.size() - 1u);
}

}

void build_filtered_sparse_dist(const float* logits, std::size_t vocab, float temperature,
                                float top_p, float min_p, std::uint32_t top_k,
                                SamplingScratch& scratch, SparseDist& out) {
    out.probs.clear();
    out.sample_idx = 0u;
    out.sample_prob = 0.0f;
    std::uint32_t best_idx = 0u;
    float max_logit = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > max_logit) {
            max_logit = v;
            best_idx = static_cast<std::uint32_t>(i);
        }
    }
    out.best_idx = best_idx;
    if (!std::isfinite(max_logit) || temperature <= 0.0f) {
        out.probs.push_back({best_idx, 1.0f});
        return;
    }
    const float inv_t = 1.0f / temperature;
    auto& cands = scratch.cands;
    cands.clear();
    if (top_k > 0u && top_k < vocab) {
        cands.resize(vocab);
        for (std::size_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            cands[i] = {std::isfinite(v) ? v : -INFINITY, static_cast<std::uint32_t>(i)};
        }
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(),
                         [](const SamplingScratch::Cand& a, const SamplingScratch::Cand& b) {
                             return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                         });
        cands.resize(top_k);
        for (auto& c : cands) {
            c.val = std::isfinite(c.val) ? std::exp((c.val - max_logit) * inv_t) : 0.0f;
        }
        if (min_p > 0.0f) {
            cands.erase(std::remove_if(cands.begin(), cands.end(),
                                       [min_p](const SamplingScratch::Cand& c) { return c.val < min_p; }),
                        cands.end());
        }
    } else {
        const float min_keep_logit =
            (min_p > 0.0f) ? (max_logit + temperature * std::log(min_p)) : (max_logit - 24.0f * temperature);
        if (cands.capacity() < 256u) cands.reserve(256u);
        for (std::size_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v) || v < min_keep_logit) continue;
            const float p = std::exp((v - max_logit) * inv_t);
            if (p > 0.0f) cands.push_back({p, static_cast<std::uint32_t>(i)});
        }
    }
    if (cands.empty()) {
        out.probs.push_back({best_idx, 1.0f});
        return;
    }
    if (top_p < 1.0f && cands.size() > 1u) {
        std::sort(cands.begin(), cands.end(),
                  [](const SamplingScratch::Cand& a, const SamplingScratch::Cand& b) {
                      return a.val > b.val || (a.val == b.val && a.idx < b.idx);
                  });
        double total = 0.0;
        for (const auto& c : cands) total += static_cast<double>(c.val);
        const double cutoff = static_cast<double>(top_p) * total;
        double acc = 0.0;
        std::size_t keep = 0u;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            acc += static_cast<double>(cands[i].val);
            keep = i + 1u;
            if (acc >= cutoff) break;
        }
        cands.resize(keep);
    }
    double total = 0.0;
    for (const auto& c : cands) total += static_cast<double>(c.val);
    if (!(total > 0.0)) {
        out.probs.push_back({best_idx, 1.0f});
        return;
    }
    const double inv_total = 1.0 / total;
    out.probs.reserve(cands.size());
    for (const auto& c : cands) {
        const float pr = static_cast<float>(static_cast<double>(c.val) * inv_total);
        if (pr > 0.0f) out.probs.push_back({c.idx, pr});
    }
    if (out.probs.empty()) {
        out.probs.push_back({best_idx, 1.0f});
        return;
    }
    if (out.probs.size() > 1u) {
        std::sort(out.probs.begin(), out.probs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
}

std::uint32_t sample_from_sparse_probs(const std::vector<std::pair<std::uint32_t, float>>& probs,
                                       std::uint32_t fallback_idx,
                                       std::mt19937_64& rng) {
    double total = 0.0;
    for (const auto& kv : probs) total += static_cast<double>(kv.second);
    if (!(total > 0.0)) return fallback_idx;
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng);
    for (const auto& kv : probs) {
        r -= static_cast<double>(kv.second);
        if (r <= 0.0) return kv.first;
    }
    return probs.back().first;
}

bool build_sparse_residual_dist(const SparseDist& p_dist, const SparseDist& q_dist,
                                SamplingScratch& scratch, double& out_sum) {
    auto& r = scratch.resid;
    r.clear();
    out_sum = 0.0;
    std::size_t ip = 0u;
    std::size_t iq = 0u;
    const std::size_t np = p_dist.probs.size();
    const std::size_t nq = q_dist.probs.size();
    while (ip < np) {
        const std::uint32_t pid = p_dist.probs[ip].first;
        const float pv = p_dist.probs[ip].second;
        while (iq < nq && q_dist.probs[iq].first < pid) ++iq;
        const float qv = (iq < nq && q_dist.probs[iq].first == pid) ? q_dist.probs[iq].second : 0.0f;
        const float rv = pv - qv;
        if (rv > 0.0f) {
            r.push_back({pid, rv});
            out_sum += static_cast<double>(rv);
        }
        ++ip;
    }
    return out_sum > 0.0;
}

namespace {

Status launch_single_gpu_expert_routes(const DevMxfp4Expert& ex, const GpuMoeRoute* routes,
                                       std::size_t count, std::uint32_t hidden_size,
                                       std::uint32_t inter_size, float swiglu_limit,
                                       const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
                                       std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
                                       float* out_f32, hipStream_t stream) {
    if (count == 0u) return Status::make_ok();
    GpuExpertGroupBatch gb{};
    std::uint8_t mid_cur = 0u;
    for (std::size_t i = 0u; i < count;) {
        const std::uint8_t next_cnt = static_cast<std::uint8_t>(
            std::min<std::size_t>(GpuExpertGroup::kMaxTokens, count - i));
        if (gb.group_count == GpuExpertGroupBatch::kMaxGroups ||
            static_cast<std::uint32_t>(mid_cur) + next_cnt > GpuExpertGroupBatch::kMaxRoutes) {
            Status st = launch_mxfp4_experts_grouped(gb, x_fp8, x_scale, mid_fp8, mid_scale,
                                                     out_f32, hidden_size, inter_size,
                                                     swiglu_limit, stream);
            if (!st.ok()) return st;
            gb.group_count = 0u;
            mid_cur = 0u;
        }
        auto& g = gb.groups[gb.group_count++];
        g.w1_codes = ex.w1.codes;
        g.w1_scales = ex.w1.scales;
        g.w2_codes = ex.w2.codes;
        g.w2_scales = ex.w2.scales;
        g.w3_codes = ex.w3.codes;
        g.w3_scales = ex.w3.scales;
        g.mid_base = mid_cur;
        g.tok_cnt = next_cnt;
        for (std::uint8_t k = 0u; k < next_cnt; ++k) {
            g.tok_idx[k] = static_cast<std::uint16_t>(routes[i + k].token);
            g.weights[k] = routes[i + k].weight;
        }
        mid_cur = static_cast<std::uint8_t>(mid_cur + next_cnt);
        i += next_cnt;
    }
    if (gb.group_count > 0u) {
        return launch_mxfp4_experts_grouped(gb, x_fp8, x_scale, mid_fp8, mid_scale,
                                            out_f32, hidden_size, inter_size, swiglu_limit, stream);
    }
    return Status::make_ok();
}

constexpr std::uint32_t kMetaHostSlots = 4u;

Status launch_gpu_moe_routes(const LayerWeights& lw, std::size_t dev_slot,
                             std::vector<GpuMoeRoute>& routes, std::uint32_t tokens,
                             std::uint32_t hidden_size, std::uint32_t inter_size,
                             float swiglu_limit, const std::uint8_t* x_fp8,
                             const std::uint8_t* x_scale, std::uint16_t* gate_bf16,
                             std::uint16_t* up_bf16, std::uint16_t* mid_bf16,
                             std::uint8_t* mid_fp8,
                             std::uint8_t* mid_scale, float* out_f32,
                             std::uint32_t max_wmma_rows,
                             std::uint32_t* d_tok_idx, float* d_weights,
                             GpuMxfp4ExpertDesc* d_experts, GpuMxfp4Job* d_jobs,
                             std::uint32_t* h_tok_idx_ring, float* h_weights_ring,
                             GpuMxfp4ExpertDesc* h_experts_ring, GpuMxfp4Job* h_jobs_ring,
                             std::uint32_t meta_expert_cap, std::uint32_t meta_job_cap,
                             std::uint32_t gpu_moe_small_mode,
                             const std::uint16_t* x_bf16,
                             std::uint32_t gpu_moe_highprec,
                             std::uint32_t gpu_moe_q85_prefill,
                             hipStream_t stream,
                             std::uint64_t* hp_seq_calls = nullptr,
                             std::uint64_t* hp_grp_calls = nullptr,
                             std::uint64_t* hp_q85_calls = nullptr,
                             std::uint64_t* hp_fallback_calls = nullptr,
                             std::uint64_t* fp8_calls = nullptr,
                             std::uint64_t* dev_hp_calls = nullptr,
                             std::uint64_t* q85_wmma_calls = nullptr) {
    if (routes.empty()) return Status::make_ok();
    auto align_up_256 = [](std::size_t v) -> std::size_t { return (v + 255u) & ~static_cast<std::size_t>(255u); };
    auto run_hp_seq = [&](std::uint32_t mode) -> Status {
        if (hp_seq_calls != nullptr) ++(*hp_seq_calls);
        float* mid_f32 = reinterpret_cast<float*>(gate_bf16);
        std::sort(routes.begin(), routes.end(),
                  [](const GpuMoeRoute& a, const GpuMoeRoute& b) {
                      return a.token != b.token ? (a.token < b.token)
                                                : (a.local_expert < b.local_expert);
                  });
        for (const auto& rt : routes) {
            const auto& ex = lw.gpu_experts[dev_slot][rt.local_expert];
            const std::uint16_t* x_b_row =
                (x_bf16 != nullptr) ? (x_bf16 + static_cast<std::size_t>(rt.token) * hidden_size)
                                    : nullptr;
            const std::uint8_t* x_f_row = x_fp8 + static_cast<std::size_t>(rt.token) * hidden_size;
            const std::uint8_t* x_s_row =
                x_scale + static_cast<std::size_t>(rt.token) * (hidden_size >> 5);
            float* out_row = out_f32 + static_cast<std::size_t>(rt.token) * hidden_size;
            Status st = launch_mxfp4_expert_highprec_route(
                ex.w1, ex.w2, ex.w3, x_b_row, x_f_row, x_s_row,
                mid_f32, mid_fp8, mid_scale, out_row,
                hidden_size, inter_size, swiglu_limit, rt.weight,
                mode, stream);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    };
    if (gpu_moe_highprec == 5u && gpu_moe_q85_prefill == 2u &&
        tokens >= 8u && routes.size() >= 8u && max_wmma_rows >= 32u &&
        x_bf16 != nullptr && x_fp8 != nullptr && mid_fp8 != nullptr &&
        gate_bf16 != nullptr && up_bf16 != nullptr && mid_bf16 != nullptr &&
        d_tok_idx != nullptr && d_weights != nullptr &&
        d_experts != nullptr && d_jobs != nullptr &&
        h_tok_idx_ring != nullptr && h_weights_ring != nullptr &&
        h_experts_ring != nullptr && h_jobs_ring != nullptr &&
        meta_expert_cap > 0u && meta_job_cap > 0u &&
        hidden_size >= 128u && (hidden_size & 127u) == 0u &&
        inter_size >= 128u && (inter_size & 127u) == 0u) {
        const std::size_t mid_bf16_bytes =
            static_cast<std::size_t>(max_wmma_rows) * inter_size * sizeof(std::uint16_t);
        const std::size_t x_meta_bytes =
            align_up_256(static_cast<std::size_t>(tokens) * (hidden_size >> 5) * sizeof(float));
        const std::size_t m_meta_bytes =
            align_up_256(static_cast<std::size_t>(max_wmma_rows) * (inter_size >> 5) * sizeof(float));
        if (2u * x_meta_bytes + 2u * m_meta_bytes <= mid_bf16_bytes) {
            std::uint8_t* meta_raw = reinterpret_cast<std::uint8_t*>(mid_bf16);
            std::int8_t* x_q85_p = const_cast<std::int8_t*>(reinterpret_cast<const std::int8_t*>(x_fp8));
            float* x_sc_p = reinterpret_cast<float*>(meta_raw);
            std::int32_t* x_neg_p = reinterpret_cast<std::int32_t*>(meta_raw + x_meta_bytes);
            std::int8_t* mid_q85_p = reinterpret_cast<std::int8_t*>(mid_fp8);
            float* mid_sc_p = reinterpret_cast<float*>(meta_raw + 2u * x_meta_bytes);
            std::int32_t* mid_neg_p = reinterpret_cast<std::int32_t*>(meta_raw + 2u * x_meta_bytes + m_meta_bytes);
            Status qst = launch_act_quant_q85_32(x_bf16, x_q85_p, x_sc_p, x_neg_p,
                                                 tokens, hidden_size, stream);
            if (!qst.ok()) return qst;
            if (q85_wmma_calls != nullptr) ++(*q85_wmma_calls);
            if (hp_q85_calls != nullptr) ++(*hp_q85_calls);
            if (dev_hp_calls != nullptr) ++(*dev_hp_calls);
            std::sort(routes.begin(), routes.end(),
                      [](const GpuMoeRoute& a, const GpuMoeRoute& b) {
                          return a.local_expert != b.local_expert ? (a.local_expert < b.local_expert)
                                                                  : (a.token < b.token);
                      });
            std::size_t idx = 0u;
            std::uint32_t pass_idx = 0u;
            while (idx < routes.size()) {
                const std::uint32_t slot = pass_idx % kMetaHostSlots;
                if (pass_idx >= kMetaHostSlots) {
                    Status sync_st = hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(q85_wmma_meta)",
                                               __FILE__, __LINE__);
                    if (!sync_st.ok()) return sync_st;
                }
                std::uint32_t* h_tok_idx = h_tok_idx_ring + static_cast<std::size_t>(slot) * max_wmma_rows;
                float* h_weights = h_weights_ring + static_cast<std::size_t>(slot) * max_wmma_rows;
                GpuMxfp4ExpertDesc* h_experts =
                    h_experts_ring + static_cast<std::size_t>(slot) * meta_expert_cap;
                GpuMxfp4Job* h_jobs = h_jobs_ring + static_cast<std::size_t>(slot) * meta_job_cap;
                std::uint32_t pass_rows = 0u;
                std::uint32_t exp_cnt = 0u;
                std::uint32_t job_cnt = 0u;
                while (idx < routes.size() && exp_cnt < meta_expert_cap) {
                    std::size_t j = idx + 1u;
                    while (j < routes.size() && routes[j].local_expert == routes[idx].local_expert) ++j;
                    const std::uint32_t full_cnt = static_cast<std::uint32_t>(j - idx);
                    const std::uint32_t take_cnt = std::min(full_cnt, max_wmma_rows - pass_rows);
                    if (take_cnt == 0u) break;
                    const std::uint32_t need_jobs = (take_cnt + 31u) >> 5;
                    if (job_cnt + need_jobs > meta_job_cap && exp_cnt > 0u) break;
                    const std::uint32_t actual_cnt = std::min(take_cnt, (meta_job_cap - job_cnt) << 5);
                    if (actual_cnt == 0u) break;
                    const auto& ex = lw.gpu_experts[dev_slot][routes[idx].local_expert];
                    GpuMxfp4ExpertDesc& desc = h_experts[exp_cnt];
                    desc.w1_codes = ex.w1.codes;
                    desc.w1_scales = ex.w1.scales;
                    desc.w2_codes = ex.w2.codes;
                    desc.w2_scales = ex.w2.scales;
                    desc.w3_codes = ex.w3.codes;
                    desc.w3_scales = ex.w3.scales;
                    desc.row_begin = pass_rows;
                    desc.row_end = pass_rows + actual_cnt;
                    desc._pad0 = 0u;
                    desc._pad1 = 0u;
                    for (std::uint32_t k = 0u; k < actual_cnt; ++k) {
                        h_tok_idx[pass_rows + k] = routes[idx + k].token;
                        h_weights[pass_rows + k] = routes[idx + k].weight;
                    }
                    for (std::uint32_t m_off = 0u; m_off < actual_cnt; m_off += 32u) {
                        h_jobs[job_cnt++] = GpuMxfp4Job{exp_cnt, m_off};
                    }
                    pass_rows += actual_cnt;
                    ++exp_cnt;
                    idx += actual_cnt;
                    if (pass_rows >= max_wmma_rows || job_cnt >= meta_job_cap) break;
                }
                Status st = hip_check(
                    hipMemcpyAsync(d_tok_idx, h_tok_idx,
                                   static_cast<std::size_t>(pass_rows) * sizeof(std::uint32_t),
                                   hipMemcpyHostToDevice, stream),
                    "hipMemcpyAsync(q85_wmma_tok)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    hipMemcpyAsync(d_weights, h_weights,
                                   static_cast<std::size_t>(pass_rows) * sizeof(float),
                                   hipMemcpyHostToDevice, stream),
                    "hipMemcpyAsync(q85_wmma_wt)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    hipMemcpyAsync(d_experts, h_experts,
                                   static_cast<std::size_t>(exp_cnt) * sizeof(GpuMxfp4ExpertDesc),
                                   hipMemcpyHostToDevice, stream),
                    "hipMemcpyAsync(q85_wmma_exp)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    hipMemcpyAsync(d_jobs, h_jobs,
                                   static_cast<std::size_t>(job_cnt) * sizeof(GpuMxfp4Job),
                                   hipMemcpyHostToDevice, stream),
                    "hipMemcpyAsync(q85_wmma_jobs)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = launch_mxfp4_multi_expert_q85_wmma(
                    d_experts, exp_cnt, d_jobs, job_cnt,
                    x_q85_p, x_sc_p, x_neg_p, d_tok_idx, d_weights,
                    gate_bf16, up_bf16, mid_q85_p, mid_sc_p, mid_neg_p,
                    out_f32, pass_rows, hidden_size, inter_size, swiglu_limit, stream);
                if (!st.ok()) return st;
                ++pass_idx;
            }
            return Status::make_ok();
        }
    }
    if ((gpu_moe_highprec == 4u || gpu_moe_highprec == 5u) &&
        tokens <= 65535u && max_wmma_rows >= 2u &&
        gate_bf16 != nullptr && up_bf16 != nullptr && x_bf16 != nullptr) {
        const std::size_t gate_bytes =
            static_cast<std::size_t>(max_wmma_rows) * inter_size * sizeof(std::uint16_t);
        const std::size_t up_bytes =
            static_cast<std::size_t>(max_wmma_rows) * inter_size * sizeof(std::uint16_t);
        const std::size_t tmp_cap_routes =
            up_bytes / (static_cast<std::size_t>(hidden_size) * sizeof(float));
        std::size_t max_batch_routes = 0u;
        std::uint8_t* gate_raw = reinterpret_cast<std::uint8_t*>(gate_bf16);
        std::int8_t* x_q85 = nullptr;
        float* x_q_sc = nullptr;
        std::int32_t* x_q_neg = nullptr;
        std::int8_t* mid_q85 = nullptr;
        float* mid_q_sc = nullptr;
        std::int32_t* mid_q_neg = nullptr;
        float* mid_f32 = reinterpret_cast<float*>(gate_bf16);
        float* tmp_route_out = reinterpret_cast<float*>(up_bf16);
        if (gpu_moe_highprec == 4u) {
            const std::size_t mid_cap_routes =
                gate_bytes / (static_cast<std::size_t>(inter_size) * sizeof(float));
            max_batch_routes = std::min<std::size_t>(
                {GpuExpertGroupBatch::kMaxRoutes, mid_cap_routes, tmp_cap_routes});
        } else if (gpu_moe_q85_prefill == 1u && x_fp8 != nullptr && mid_bf16 != nullptr) {
            const std::size_t mid_bf16_bytes =
                static_cast<std::size_t>(max_wmma_rows) * inter_size * sizeof(std::uint16_t);
            const std::size_t x_meta_bytes =
                align_up_256(static_cast<std::size_t>(tokens) * (hidden_size >> 5) * sizeof(float));
            const std::size_t max_mid_r = GpuExpertGroupBatch::kMaxRoutes;
            const std::size_t m_meta_bytes =
                align_up_256(max_mid_r * (inter_size >> 5) * sizeof(float));
            if (2u * x_meta_bytes + 2u * m_meta_bytes <= mid_bf16_bytes &&
                mid_fp8 != nullptr) {
                std::uint8_t* meta_raw = reinterpret_cast<std::uint8_t*>(mid_bf16);
                x_q85 = const_cast<std::int8_t*>(reinterpret_cast<const std::int8_t*>(x_fp8));
                x_q_sc = reinterpret_cast<float*>(meta_raw);
                x_q_neg = reinterpret_cast<std::int32_t*>(meta_raw + x_meta_bytes);
                mid_q85 = reinterpret_cast<std::int8_t*>(mid_fp8);
                mid_q_sc = reinterpret_cast<float*>(meta_raw + 2u * x_meta_bytes);
                mid_q_neg = reinterpret_cast<std::int32_t*>(meta_raw + 2u * x_meta_bytes + m_meta_bytes);
                max_batch_routes = std::min<std::size_t>(max_mid_r, tmp_cap_routes);
            }
        } else {
            const std::size_t x_q_bytes = align_up_256(static_cast<std::size_t>(tokens) * hidden_size);
            const std::size_t x_meta_bytes =
                align_up_256(static_cast<std::size_t>(tokens) * (hidden_size >> 5) * sizeof(float));
            const std::size_t x_total = x_q_bytes + 2u * x_meta_bytes;
            const std::size_t rem_bytes = (gate_bytes > x_total + 1024u) ? (gate_bytes - x_total - 1024u) : 0u;
            const std::size_t per_rt =
                static_cast<std::size_t>(inter_size) +
                2u * static_cast<std::size_t>(inter_size >> 5) * sizeof(float);
            const std::size_t mid_cap_routes = per_rt > 0u ? (rem_bytes / per_rt) : 0u;
            max_batch_routes = std::min<std::size_t>(
                {GpuExpertGroupBatch::kMaxRoutes, mid_cap_routes, tmp_cap_routes});
            if (max_batch_routes > 0u) {
                x_q85 = reinterpret_cast<std::int8_t*>(gate_raw);
                x_q_sc = reinterpret_cast<float*>(gate_raw + x_q_bytes);
                x_q_neg = reinterpret_cast<std::int32_t*>(gate_raw + x_q_bytes + x_meta_bytes);
                std::size_t m_off = x_total;
                mid_q85 = reinterpret_cast<std::int8_t*>(gate_raw + m_off);
                m_off += align_up_256(max_batch_routes * inter_size);
                mid_q_sc = reinterpret_cast<float*>(gate_raw + m_off);
                m_off += align_up_256(max_batch_routes * (inter_size >> 5) * sizeof(float));
                mid_q_neg = reinterpret_cast<std::int32_t*>(gate_raw + m_off);
            }
        }
        if (max_batch_routes == 0u) {
            if (hp_fallback_calls != nullptr) ++(*hp_fallback_calls);
            return run_hp_seq(1u);
        }
        if (gpu_moe_highprec == 4u && hp_grp_calls != nullptr) ++(*hp_grp_calls);
        if (gpu_moe_highprec == 5u && hp_q85_calls != nullptr) ++(*hp_q85_calls);
        if (dev_hp_calls != nullptr) ++(*dev_hp_calls);
        if (gpu_moe_highprec == 5u) {
            Status qst = launch_act_quant_q85_32(x_bf16, x_q85, x_q_sc, x_q_neg,
                                                 tokens, hidden_size, stream);
            if (!qst.ok()) return qst;
        }
        std::sort(routes.begin(), routes.end(),
                  [](const GpuMoeRoute& a, const GpuMoeRoute& b) {
                      return a.token != b.token ? (a.token < b.token)
                                                : (a.local_expert < b.local_expert);
                  });
        for (std::size_t base_i = 0u; base_i < routes.size(); base_i += max_batch_routes) {
            const std::size_t end_i = std::min(routes.size(), base_i + max_batch_routes);
            const std::uint32_t pass_cnt = static_cast<std::uint32_t>(end_i - base_i);
            struct IndexedRoute {
                GpuMoeRoute rt;
                std::uint32_t orig_pos;
            };
            std::vector<IndexedRoute> pass;
            pass.reserve(pass_cnt);
            for (std::uint32_t p = 0u; p < pass_cnt; ++p) {
                pass.push_back(IndexedRoute{routes[base_i + p], p});
            }
            std::sort(pass.begin(), pass.end(),
                      [](const IndexedRoute& a, const IndexedRoute& b) {
                          if (a.rt.local_expert != b.rt.local_expert) {
                              return a.rt.local_expert < b.rt.local_expert;
                          }
                          return a.rt.token != b.rt.token ? (a.rt.token < b.rt.token)
                                                          : (a.orig_pos < b.orig_pos);
                      });
            std::vector<std::uint16_t> orig_to_slot(pass_cnt, 0u);
            struct BucketRanges {
                std::vector<std::pair<std::size_t, std::size_t>> b1, b2, b4, b8;
            } br;
            std::uint8_t mid_cur = 0u;
            const std::size_t max_grp_tok =
                (gpu_moe_highprec == 4u) ? 4u : GpuExpertGroup::kMaxTokens;
            for (std::size_t i = 0u; i < pass.size();) {
                std::size_t j = i + 1u;
                while (j < pass.size() &&
                       pass[j].rt.local_expert == pass[i].rt.local_expert &&
                       (j - i) < max_grp_tok) {
                    ++j;
                }
                const std::size_t cnt = j - i;
                if (cnt == 1u) br.b1.emplace_back(i, j);
                else if (cnt == 2u) br.b2.emplace_back(i, j);
                else if (cnt <= 4u) br.b4.emplace_back(i, j);
                else br.b8.emplace_back(i, j);
                i = j;
            }
            auto emit_hp = [&](const std::vector<std::pair<std::size_t, std::size_t>>& ranges) -> Status {
                GpuExpertGroupBatch gb{};
                for (const auto& [bi, bj] : ranges) {
                    const std::uint8_t next_cnt = static_cast<std::uint8_t>(bj - bi);
                    if (gb.group_count == GpuExpertGroupBatch::kMaxGroups) {
                        Status st = (gpu_moe_highprec == 4u)
                                        ? launch_mxfp4_experts_highprec_grouped(
                                              gb, x_bf16, mid_f32, tmp_route_out,
                                              hidden_size, inter_size, swiglu_limit, stream)
                                        : launch_mxfp4_experts_q85_grouped(
                                              gb, x_q85, x_q_sc, x_q_neg,
                                              mid_q85, mid_q_sc, mid_q_neg,
                                              tmp_route_out, hidden_size, inter_size,
                                              swiglu_limit, stream);
                        if (!st.ok()) return st;
                        gb.group_count = 0u;
                    }
                    auto& g = gb.groups[gb.group_count++];
                    const auto& ex = lw.gpu_experts[dev_slot][pass[bi].rt.local_expert];
                    g.w1_codes = ex.w1.codes;
                    g.w1_scales = ex.w1.scales;
                    g.w2_codes = ex.w2.codes;
                    g.w2_scales = ex.w2.scales;
                    g.w3_codes = ex.w3.codes;
                    g.w3_scales = ex.w3.scales;
                    g.mid_base = mid_cur;
                    g.tok_cnt = next_cnt;
                    for (std::size_t k = bi; k < bj; ++k) {
                        g.tok_idx[k - bi] = static_cast<std::uint16_t>(pass[k].rt.token);
                        g.weights[k - bi] = pass[k].rt.weight;
                        orig_to_slot[pass[k].orig_pos] = static_cast<std::uint16_t>(mid_cur + (k - bi));
                    }
                    mid_cur = static_cast<std::uint8_t>(mid_cur + next_cnt);
                }
                if (gb.group_count > 0u) {
                    return (gpu_moe_highprec == 4u)
                               ? launch_mxfp4_experts_highprec_grouped(
                                     gb, x_bf16, mid_f32, tmp_route_out,
                                     hidden_size, inter_size, swiglu_limit, stream)
                               : launch_mxfp4_experts_q85_grouped(
                                     gb, x_q85, x_q_sc, x_q_neg,
                                     mid_q85, mid_q_sc, mid_q_neg,
                                     tmp_route_out, hidden_size, inter_size,
                                     swiglu_limit, stream);
                }
                return Status::make_ok();
            };
            Status st = emit_hp(br.b1);
            if (!st.ok()) return st;
            st = emit_hp(br.b2);
            if (!st.ok()) return st;
            st = emit_hp(br.b4);
            if (!st.ok()) return st;
            st = emit_hp(br.b8);
            if (!st.ok()) return st;
            GpuRouteReduceOrder order{};
            order.count = pass_cnt;
            for (std::uint32_t p = 0u; p < pass_cnt; ++p) {
                order.tok[p] = static_cast<std::uint16_t>(routes[base_i + p].token);
                order.slot[p] = orig_to_slot[p];
            }
            st = launch_reduce_route_outs_ordered(order, tmp_route_out, out_f32, hidden_size, stream);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }
    if (gpu_moe_highprec > 0u && max_wmma_rows >= 2u && gate_bf16 != nullptr &&
        (gpu_moe_highprec == 3u || x_bf16 != nullptr)) {
        if (dev_hp_calls != nullptr) ++(*dev_hp_calls);
        return run_hp_seq(gpu_moe_highprec);
    }
    if (fp8_calls != nullptr) ++(*fp8_calls);
    if (tokens == 1u && routes.size() <= GpuExpertBatch::kMaxExperts) {
        GpuExpertBatch batch{};
        batch.count = static_cast<std::uint32_t>(routes.size());
        for (std::uint32_t bi = 0u; bi < batch.count; ++bi) {
            const auto& rt = routes[bi];
            const auto& ex = lw.gpu_experts[dev_slot][rt.local_expert];
            batch.w1_codes[bi] = ex.w1.codes;
            batch.w1_scales[bi] = ex.w1.scales;
            batch.w2_codes[bi] = ex.w2.codes;
            batch.w2_scales[bi] = ex.w2.scales;
            batch.w3_codes[bi] = ex.w3.codes;
            batch.w3_scales[bi] = ex.w3.scales;
            batch.weights[bi] = rt.weight;
        }
        return launch_mxfp4_experts_batched(batch, x_fp8, x_scale, mid_fp8, mid_scale,
                                            out_f32, hidden_size, inter_size, swiglu_limit, stream);
    }
    std::sort(routes.begin(), routes.end(),
              [](const GpuMoeRoute& a, const GpuMoeRoute& b) {
                  return a.local_expert != b.local_expert ? (a.local_expert < b.local_expert)
                                                          : (a.token < b.token);
              });
    const bool wmma_ok =
        (tokens >= 8u && routes.size() >= 8u && max_wmma_rows >= 32u &&
         gate_bf16 != nullptr && up_bf16 != nullptr &&
         d_tok_idx != nullptr && d_weights != nullptr &&
         d_experts != nullptr && d_jobs != nullptr &&
         h_tok_idx_ring != nullptr && h_weights_ring != nullptr &&
         h_experts_ring != nullptr && h_jobs_ring != nullptr &&
         meta_expert_cap > 0u && meta_job_cap > 0u &&
         hidden_size >= 128u && (hidden_size & 127u) == 0u &&
         inter_size >= 128u && (inter_size & 127u) == 0u);
    if (wmma_ok) {
        std::size_t idx = 0u;
        std::uint32_t pass_idx = 0u;
        while (idx < routes.size()) {
            const std::uint32_t slot = pass_idx % kMetaHostSlots;
            if (pass_idx >= kMetaHostSlots) {
                Status sync_st = hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(wmma_meta)",
                                           __FILE__, __LINE__);
                if (!sync_st.ok()) return sync_st;
            }
            std::uint32_t* h_tok_idx = h_tok_idx_ring + static_cast<std::size_t>(slot) * max_wmma_rows;
            float* h_weights = h_weights_ring + static_cast<std::size_t>(slot) * max_wmma_rows;
            GpuMxfp4ExpertDesc* h_experts =
                h_experts_ring + static_cast<std::size_t>(slot) * meta_expert_cap;
            GpuMxfp4Job* h_jobs = h_jobs_ring + static_cast<std::size_t>(slot) * meta_job_cap;

            std::uint32_t pass_rows = 0u;
            std::uint32_t exp_cnt = 0u;
            std::uint32_t job_cnt = 0u;
            while (idx < routes.size() && exp_cnt < meta_expert_cap) {
                std::size_t j = idx + 1u;
                while (j < routes.size() && routes[j].local_expert == routes[idx].local_expert) {
                    ++j;
                }
                const std::uint32_t full_cnt = static_cast<std::uint32_t>(j - idx);
                const std::uint32_t take_cnt = std::min(full_cnt, max_wmma_rows - pass_rows);
                if (take_cnt == 0u) break;
                const std::uint32_t need_jobs = (take_cnt + 31u) >> 5;
                if (job_cnt + need_jobs > meta_job_cap) {
                    if (exp_cnt > 0u) break;
                }
                const std::uint32_t actual_cnt =
                    std::min(take_cnt, (meta_job_cap - job_cnt) << 5);
                if (actual_cnt == 0u) break;
                const auto& ex = lw.gpu_experts[dev_slot][routes[idx].local_expert];
                GpuMxfp4ExpertDesc& desc = h_experts[exp_cnt];
                desc.w1_codes = ex.w1.codes;
                desc.w1_scales = ex.w1.scales;
                desc.w2_codes = ex.w2.codes;
                desc.w2_scales = ex.w2.scales;
                desc.w3_codes = ex.w3.codes;
                desc.w3_scales = ex.w3.scales;
                desc.row_begin = pass_rows;
                desc.row_end = pass_rows + actual_cnt;
                desc._pad0 = 0u;
                desc._pad1 = 0u;
                for (std::uint32_t k = 0u; k < actual_cnt; ++k) {
                    h_tok_idx[pass_rows + k] = routes[idx + k].token;
                    h_weights[pass_rows + k] = routes[idx + k].weight;
                }
                for (std::uint32_t m_off = 0u; m_off < actual_cnt; m_off += 32u) {
                    h_jobs[job_cnt++] = GpuMxfp4Job{exp_cnt, m_off};
                }
                pass_rows += actual_cnt;
                ++exp_cnt;
                idx += actual_cnt;
                if (pass_rows >= max_wmma_rows || job_cnt >= meta_job_cap) break;
            }
            Status st = hip_check(
                hipMemcpyAsync(d_tok_idx, h_tok_idx,
                               static_cast<std::size_t>(pass_rows) * sizeof(std::uint32_t),
                               hipMemcpyHostToDevice, stream),
                "hipMemcpyAsync(wmma_tok)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(
                hipMemcpyAsync(d_weights, h_weights,
                               static_cast<std::size_t>(pass_rows) * sizeof(float),
                               hipMemcpyHostToDevice, stream),
                "hipMemcpyAsync(wmma_wt)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(
                hipMemcpyAsync(d_experts, h_experts,
                               static_cast<std::size_t>(exp_cnt) * sizeof(GpuMxfp4ExpertDesc),
                               hipMemcpyHostToDevice, stream),
                "hipMemcpyAsync(wmma_exp)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(
                hipMemcpyAsync(d_jobs, h_jobs,
                               static_cast<std::size_t>(job_cnt) * sizeof(GpuMxfp4Job),
                               hipMemcpyHostToDevice, stream),
                "hipMemcpyAsync(wmma_jobs)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = launch_mxfp4_multi_expert_wmma(
                d_experts, exp_cnt, d_jobs, job_cnt,
                x_fp8, x_scale, d_tok_idx, d_weights,
                gate_bf16, up_bf16, mid_fp8, mid_scale, out_f32,
                pass_rows, hidden_size, inter_size, swiglu_limit, stream);
            if (!st.ok()) return st;
            ++pass_idx;
        }
        return Status::make_ok();
    }
    if (tokens <= 65535u) {
        auto flush_gb = [&](GpuExpertGroupBatch& gb) -> Status {
            if (gb.group_count == 0u) return Status::make_ok();
            Status st = (gpu_moe_small_mode > 0u)
                            ? launch_mxfp4_experts_grouped_small(
                                  gb, x_fp8, x_scale, mid_fp8, mid_scale,
                                  out_f32, hidden_size, inter_size, swiglu_limit, stream)
                            : launch_mxfp4_experts_grouped(
                                  gb, x_fp8, x_scale, mid_fp8, mid_scale,
                                  out_f32, hidden_size, inter_size, swiglu_limit, stream);
            gb.group_count = 0u;
            return st;
        };
        auto emit_ranges = [&](const std::vector<std::pair<std::size_t, std::size_t>>& ranges) -> Status {
            GpuExpertGroupBatch gb{};
            std::uint8_t mid_cur = 0u;
            for (const auto& [bi, bj] : ranges) {
                const std::uint8_t next_cnt = static_cast<std::uint8_t>(bj - bi);
                if (gb.group_count == GpuExpertGroupBatch::kMaxGroups ||
                    static_cast<std::uint32_t>(mid_cur) + next_cnt > GpuExpertGroupBatch::kMaxRoutes) {
                    Status st = flush_gb(gb);
                    if (!st.ok()) return st;
                    mid_cur = 0u;
                }
                auto& g = gb.groups[gb.group_count++];
                const auto& ex = lw.gpu_experts[dev_slot][routes[bi].local_expert];
                g.w1_codes = ex.w1.codes;
                g.w1_scales = ex.w1.scales;
                g.w2_codes = ex.w2.codes;
                g.w2_scales = ex.w2.scales;
                g.w3_codes = ex.w3.codes;
                g.w3_scales = ex.w3.scales;
                g.mid_base = mid_cur;
                g.tok_cnt = next_cnt;
                for (std::size_t k = bi; k < bj; ++k) {
                    g.tok_idx[k - bi] = static_cast<std::uint16_t>(routes[k].token);
                    g.weights[k - bi] = routes[k].weight;
                }
                mid_cur = static_cast<std::uint8_t>(mid_cur + next_cnt);
            }
            return flush_gb(gb);
        };
        if (gpu_moe_small_mode == 2u) {
            std::vector<std::pair<std::size_t, std::size_t>> b1;
            std::vector<std::pair<std::size_t, std::size_t>> b2;
            std::vector<std::pair<std::size_t, std::size_t>> b4;
            std::vector<std::pair<std::size_t, std::size_t>> b8;
            for (std::size_t i = 0; i < routes.size();) {
                std::size_t j = i + 1u;
                while (j < routes.size() &&
                       routes[j].local_expert == routes[i].local_expert &&
                       (j - i) < GpuExpertGroup::kMaxTokens) {
                    ++j;
                }
                const std::size_t cnt = j - i;
                if (cnt == 1u) b1.emplace_back(i, j);
                else if (cnt == 2u) b2.emplace_back(i, j);
                else if (cnt <= 4u) b4.emplace_back(i, j);
                else b8.emplace_back(i, j);
                i = j;
            }
            Status st = emit_ranges(b1);
            if (!st.ok()) return st;
            st = emit_ranges(b2);
            if (!st.ok()) return st;
            st = emit_ranges(b4);
            if (!st.ok()) return st;
            return emit_ranges(b8);
        }
        GpuExpertGroupBatch gb{};
        std::uint8_t mid_cur = 0u;
        for (std::size_t i = 0; i < routes.size();) {
            std::size_t j = i + 1u;
            while (j < routes.size() &&
                   routes[j].local_expert == routes[i].local_expert &&
                   (j - i) < GpuExpertGroup::kMaxTokens) {
                ++j;
            }
            const std::uint8_t next_cnt = static_cast<std::uint8_t>(j - i);
            if (gb.group_count == GpuExpertGroupBatch::kMaxGroups ||
                static_cast<std::uint32_t>(mid_cur) + next_cnt > GpuExpertGroupBatch::kMaxRoutes) {
                Status st = flush_gb(gb);
                if (!st.ok()) return st;
                mid_cur = 0u;
            }
            auto& g = gb.groups[gb.group_count++];
            const auto& ex = lw.gpu_experts[dev_slot][routes[i].local_expert];
            g.w1_codes = ex.w1.codes;
            g.w1_scales = ex.w1.scales;
            g.w2_codes = ex.w2.codes;
            g.w2_scales = ex.w2.scales;
            g.w3_codes = ex.w3.codes;
            g.w3_scales = ex.w3.scales;
            g.mid_base = mid_cur;
            g.tok_cnt = next_cnt;
            for (std::size_t k = i; k < j; ++k) {
                g.tok_idx[k - i] = static_cast<std::uint16_t>(routes[k].token);
                g.weights[k - i] = routes[k].weight;
            }
            mid_cur = static_cast<std::uint8_t>(mid_cur + next_cnt);
            i = j;
        }
        return flush_gb(gb);
    }
    for (const auto& rt : routes) {
        const auto& ex = lw.gpu_experts[dev_slot][rt.local_expert];
        const std::uint8_t* x_fp8_t = x_fp8 + static_cast<std::size_t>(rt.token) * hidden_size;
        const std::uint8_t* x_sc_t = x_scale + static_cast<std::size_t>(rt.token) * (hidden_size >> 5);
        Status st = launch_mxfp4_gate_up_swiglu_quant(ex.w1, ex.w3, x_fp8_t, x_sc_t, mid_fp8,
                                                      mid_scale, 1u, swiglu_limit, rt.weight,
                                                      stream);
        if (!st.ok()) return st;
        st = launch_mxfp4_linear(ex.w2, mid_fp8, mid_scale, nullptr,
                                 out_f32 + static_cast<std::size_t>(rt.token) * hidden_size, 1u, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}

struct Executor::DynCacheState {
    static constexpr std::uint32_t kEmptySlot = 0xFFFFFFFFu;
    struct XferChannel {
        int device_id = 0;
        hipStream_t stream = nullptr;
        hipEvent_t done_ev = nullptr;
        std::uint8_t* staging = nullptr;
        std::atomic<int> state{0};
        std::uint32_t layer = 0;
        std::uint32_t slot_idx = 0;
        std::uint32_t new_expert = 0;
        std::uint32_t victim_expert = 0;
        double xfer_us = 0.0;
        std::uint8_t* dst_gpu_base = nullptr;
        HostMxfp4Expert host_src{};
    };

    ExpertSlotLayout layout{};
    CachePolicyState tracker{};
    std::FILE* trace_fp = nullptr;
    std::mutex trace_mu;
    std::vector<std::uint32_t> trace_routes_buf;

    std::vector<std::unique_ptr<XferChannel>> channels;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::thread worker;

    void start_worker() {
        worker = std::thread([this]() { worker_loop(); });
    }

    void worker_loop() {
        for (;;) {
            XferChannel* ch = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    if (stop) return true;
                    for (auto& c : channels) {
                        if (c->state.load(std::memory_order_acquire) == 1) return true;
                    }
                    return false;
                });
                if (stop) return;
                for (auto& c : channels) {
                    if (c->state.load(std::memory_order_acquire) == 1) {
                        ch = c.get();
                        break;
                    }
                }
            }
            if (ch == nullptr) continue;

            const auto tx0 = std::chrono::steady_clock::now();
            std::memcpy(ch->staging + layout.w1_codes_off, ch->host_src.w1.codes, layout.w1_codes_bytes);
            std::memcpy(ch->staging + layout.w1_scales_off, ch->host_src.w1.scales, layout.w1_scales_bytes);
            std::memcpy(ch->staging + layout.w2_codes_off, ch->host_src.w2.codes, layout.w2_codes_bytes);
            std::memcpy(ch->staging + layout.w2_scales_off, ch->host_src.w2.scales, layout.w2_scales_bytes);
            std::memcpy(ch->staging + layout.w3_codes_off, ch->host_src.w3.codes, layout.w3_codes_bytes);
            std::memcpy(ch->staging + layout.w3_scales_off, ch->host_src.w3.scales, layout.w3_scales_bytes);

            bool ok = true;
            if (hipSetDevice(ch->device_id) != hipSuccess) ok = false;
            if (ok && hipMemcpyAsync(ch->dst_gpu_base, ch->staging, layout.total_bytes,
                                     hipMemcpyHostToDevice, ch->stream) != hipSuccess) {
                ok = false;
            }
            if (ok && hipEventRecord(ch->done_ev, ch->stream) != hipSuccess) {
                ok = false;
            }
            ch->xfer_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - tx0)
                              .count();
            ch->state.store(ok ? 2 : 3, std::memory_order_release);
        }
    }

    Status shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        Status first_err = Status::make_ok();
        auto record = [&](hipError_t err, const char* expr) {
            if (err != hipSuccess && first_err.ok()) {
                first_err = hip_check(err, expr, __FILE__, __LINE__);
            }
        };
        for (auto& ch : channels) {
            if (!ch) continue;
            record(hipSetDevice(ch->device_id), "hipSetDevice(xfer)");
            if (ch->stream != nullptr) {
                record(hipStreamSynchronize(ch->stream), "hipStreamSynchronize(xfer)");
            }
            if (ch->done_ev != nullptr) {
                record(hipEventDestroy(ch->done_ev), "hipEventDestroy(xfer)");
                ch->done_ev = nullptr;
            }
            if (ch->stream != nullptr) {
                record(hipStreamDestroy(ch->stream), "hipStreamDestroy(xfer)");
                ch->stream = nullptr;
            }
            if (ch->staging != nullptr) {
                record(hipHostFree(ch->staging), "hipHostFree(xfer)");
                ch->staging = nullptr;
            }
        }
        channels.clear();
        {
            std::lock_guard<std::mutex> lk(trace_mu);
            if (trace_fp != nullptr) {
                std::fclose(trace_fp);
                trace_fp = nullptr;
            }
        }
        return first_err;
    }
};

struct Executor::StreamPrefillState {
    static constexpr int kStreamSlots = 4;
    struct Channel {
        int device_id = 0;
        hipStream_t copy_stream = nullptr;
        hipStream_t comp_stream = nullptr;
        std::uint8_t* h_stage[kStreamSlots]{};
        std::uint8_t* d_stage[kStreamSlots]{};
        hipEvent_t copy_done[kStreamSlots]{};
        hipEvent_t comp_done[kStreamSlots]{};

        const HostMxfp4Expert* host_experts = nullptr;
        const std::uint32_t* group_experts = nullptr;
        const std::uint32_t* group_offsets = nullptr;
        const GpuMoeRoute* routes = nullptr;
        std::size_t group_count = 0;
        std::uint32_t hidden_size = 0;
        std::uint32_t inter_size = 0;
        float swiglu_limit = 0.0f;
        const std::uint8_t* x_fp8 = nullptr;
        const std::uint8_t* x_scale = nullptr;
        std::uint16_t* gate_bf16 = nullptr;
        std::uint16_t* up_bf16 = nullptr;
        std::uint8_t* mid_fp8 = nullptr;
        std::uint8_t* mid_scale = nullptr;
        float* out_f32 = nullptr;
        float* peer_host_out_f32 = nullptr;
        std::size_t peer_out_elems = 0;
        double elapsed_ms = 0.0;
        Status status = Status::make_ok();

        std::mutex mu;
        std::condition_variable cv;
        std::condition_variable done_cv;
        bool busy = false;
        bool stop = false;
        std::thread worker;
    };

    ExpertSlotLayout layout{};
    std::size_t w1_codes_off = 0;
    std::size_t w2_codes_off = 0;
    std::size_t w3_codes_off = 0;
    std::size_t all_codes_bytes = 0;
    std::size_t w1_scales_off = 0;
    std::size_t w2_scales_off = 0;
    std::size_t w3_scales_off = 0;
    std::size_t all_scales_bytes = 0;
    std::size_t tok_idx_off = 0;
    std::size_t weights_off = 0;
    std::size_t stage_total_bytes = 0;
    std::uint32_t max_stage_tokens = 0;
    int primary_device_id = 0;
    std::vector<std::uint32_t> worker_cpus;
    std::vector<std::unique_ptr<Channel>> channels;

    void start_workers() {
        cpu_set_t avail;
        CPU_ZERO(&avail);
        const bool have_mask = (pthread_getaffinity_np(pthread_self(), sizeof(avail), &avail) == 0);
        const std::uint32_t hw = std::thread::hardware_concurrency();
        for (std::size_t d = 0; d < channels.size(); ++d) {
            Channel* ch = channels[d].get();
            const std::uint32_t cpu_id =
                (d < worker_cpus.size())
                    ? worker_cpus[d]
                    : ((hw >= 64u) ? (63u - static_cast<std::uint32_t>(d)) : (32u + static_cast<std::uint32_t>(d)));
            ch->worker = std::thread([this, ch, have_mask, avail, cpu_id]() {
                if (have_mask && cpu_id < CPU_SETSIZE && CPU_ISSET(cpu_id, &avail)) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpu_id, &set);
                    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                }
                worker_loop(*ch);
            });
        }
    }

    void worker_loop(Channel& ch) {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(ch.mu);
                ch.cv.wait(lk, [&]() { return ch.stop || ch.busy; });
                if (ch.stop) return;
            }
            const auto t0 = std::chrono::steady_clock::now();
            Status st = hip_check(hipSetDevice(ch.device_id), "hipSetDevice(stream_prefill)", __FILE__, __LINE__);
            const bool wmma_shape_ok =
                (ch.hidden_size >= 128u && (ch.hidden_size & 127u) == 0u &&
                 ch.inter_size >= 128u && (ch.inter_size & 127u) == 0u);
            const std::size_t gcnt = ch.group_count;
            for (std::size_t gi = 0u; gi < gcnt && st.ok(); ++gi) {
                const std::size_t slot = gi % kStreamSlots;
                if (gi >= static_cast<std::size_t>(kStreamSlots)) {
                    st = hip_check(hipEventSynchronize(ch.comp_done[slot]),
                                   "hipEventSynchronize(stream_comp)", __FILE__, __LINE__);
                    if (!st.ok()) break;
                }
                const auto& src = ch.host_experts[ch.group_experts[gi]];
                std::uint8_t* hs = ch.h_stage[slot];
                std::uint8_t* db = ch.d_stage[slot];

                const bool codes_contig =
                    (src.w2.codes == src.w1.codes + layout.w1_codes_bytes) &&
                    (src.w3.codes == src.w2.codes + layout.w2_codes_bytes);
                if (codes_contig) {
                    std::memcpy(hs + w1_codes_off, src.w1.codes, all_codes_bytes);
                } else {
                    std::memcpy(hs + w1_codes_off, src.w1.codes, layout.w1_codes_bytes);
                    std::memcpy(hs + w2_codes_off, src.w2.codes, layout.w2_codes_bytes);
                    std::memcpy(hs + w3_codes_off, src.w3.codes, layout.w3_codes_bytes);
                }

                const bool scales_contig =
                    (src.w2.scales == src.w1.scales + layout.w1_scales_bytes) &&
                    (src.w3.scales == src.w2.scales + layout.w2_scales_bytes);
                if (scales_contig) {
                    std::memcpy(hs + w1_scales_off, src.w1.scales, all_scales_bytes);
                } else {
                    std::memcpy(hs + w1_scales_off, src.w1.scales, layout.w1_scales_bytes);
                    std::memcpy(hs + w2_scales_off, src.w2.scales, layout.w2_scales_bytes);
                    std::memcpy(hs + w3_scales_off, src.w3.scales, layout.w3_scales_bytes);
                }

                const std::uint32_t off0 = ch.group_offsets[gi];
                const std::uint32_t off1 = ch.group_offsets[gi + 1u];
                const std::uint32_t rcnt = off1 - off0;
                const bool use_wmma =
                    (wmma_shape_ok && rcnt >= 8u && rcnt <= max_stage_tokens &&
                     ch.gate_bf16 != nullptr && ch.up_bf16 != nullptr);
                std::size_t h2d_bytes = w1_scales_off + all_scales_bytes;
                if (use_wmma) {
                    auto* h_tok = reinterpret_cast<std::uint32_t*>(hs + tok_idx_off);
                    auto* h_wt = reinterpret_cast<float*>(hs + weights_off);
                    for (std::uint32_t k = 0u; k < rcnt; ++k) {
                        h_tok[k] = ch.routes[off0 + k].token;
                        h_wt[k] = ch.routes[off0 + k].weight;
                    }
                    h2d_bytes = weights_off + static_cast<std::size_t>(rcnt) * sizeof(float);
                }

                st = hip_check(hipMemcpyAsync(db, hs, h2d_bytes, hipMemcpyHostToDevice, ch.copy_stream),
                               "hipMemcpyAsync(stream_h2d)", __FILE__, __LINE__);
                if (!st.ok()) break;

                st = hip_check(hipEventRecord(ch.copy_done[slot], ch.copy_stream),
                               "hipEventRecord(stream_copy)", __FILE__, __LINE__);
                if (!st.ok()) break;
                st = hip_check(hipStreamWaitEvent(ch.comp_stream, ch.copy_done[slot], 0),
                               "hipStreamWaitEvent(stream_comp)", __FILE__, __LINE__);
                if (!st.ok()) break;

                DevMxfp4Expert ex{};
                ex.slot_base = db;
                ex.w1 = DevMxfp4Matrix{db + w1_codes_off, db + w1_scales_off,
                                       ch.inter_size, ch.hidden_size};
                ex.w2 = DevMxfp4Matrix{db + w2_codes_off, db + w2_scales_off,
                                       ch.hidden_size, ch.inter_size};
                ex.w3 = DevMxfp4Matrix{db + w3_codes_off, db + w3_scales_off,
                                       ch.inter_size, ch.hidden_size};
                if (use_wmma) {
                    const auto* d_tok = reinterpret_cast<const std::uint32_t*>(db + tok_idx_off);
                    const auto* d_wt = reinterpret_cast<const float*>(db + weights_off);
                    st = launch_mxfp4_single_expert_wmma(
                        ex.w1, ex.w2, ex.w3, ch.x_fp8, ch.x_scale, d_tok, d_wt,
                        ch.gate_bf16, ch.up_bf16, ch.mid_fp8, ch.mid_scale, ch.out_f32,
                        rcnt, ch.hidden_size, ch.inter_size, ch.swiglu_limit, ch.comp_stream);
                } else {
                    st = launch_single_gpu_expert_routes(
                        ex, ch.routes + off0, rcnt, ch.hidden_size, ch.inter_size,
                        ch.swiglu_limit, ch.x_fp8, ch.x_scale, ch.mid_fp8, ch.mid_scale,
                        ch.out_f32, ch.comp_stream);
                }
                if (!st.ok()) break;
                st = hip_check(hipEventRecord(ch.comp_done[slot], ch.comp_stream),
                               "hipEventRecord(stream_comp)", __FILE__, __LINE__);
            }
            if (st.ok() && ch.peer_host_out_f32 != nullptr && ch.peer_out_elems > 0u) {
                st = hip_check(hipMemcpyAsync(ch.peer_host_out_f32, ch.out_f32,
                                              ch.peer_out_elems * sizeof(float),
                                              hipMemcpyDeviceToHost, ch.comp_stream),
                               "hipMemcpyAsync(stream_peer_d2h)", __FILE__, __LINE__);
            }
            if (st.ok() && gcnt > 0u) {
                st = hip_check(hipEventSynchronize(ch.comp_done[(gcnt - 1u) % kStreamSlots]),
                               "hipEventSynchronize(stream_tail)", __FILE__, __LINE__);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(ch.mu);
                ch.elapsed_ms = ms;
                ch.status = std::move(st);
                ch.busy = false;
            }
            ch.done_cv.notify_one();
        }
    }

    Status shutdown() noexcept {
        for (auto& ch : channels) {
            if (!ch) continue;
            {
                std::lock_guard<std::mutex> lk(ch->mu);
                ch->stop = true;
            }
            ch->cv.notify_one();
        }
        for (auto& ch : channels) {
            if (ch && ch->worker.joinable()) ch->worker.join();
        }
        Status first_err = Status::make_ok();
        auto record = [&](hipError_t err, const char* expr) {
            if (err != hipSuccess && first_err.ok()) {
                first_err = hip_check(err, expr, __FILE__, __LINE__);
            }
        };
        for (auto& ch : channels) {
            if (!ch) continue;
            record(hipSetDevice(ch->device_id), "hipSetDevice(stream_shutdown)");
            if (ch->copy_stream != nullptr) {
                record(hipStreamSynchronize(ch->copy_stream), "hipStreamSynchronize(stream_copy)");
            }
            for (int s = 0; s < kStreamSlots; ++s) {
                if (ch->comp_done[s] != nullptr) {
                    record(hipEventDestroy(ch->comp_done[s]), "hipEventDestroy(stream_comp)");
                    ch->comp_done[s] = nullptr;
                }
                if (ch->copy_done[s] != nullptr) {
                    record(hipEventDestroy(ch->copy_done[s]), "hipEventDestroy(stream_copy)");
                    ch->copy_done[s] = nullptr;
                }
                if (ch->d_stage[s] != nullptr) {
                    record(hipFree(ch->d_stage[s]), "hipFree(stream_d_stage)");
                    ch->d_stage[s] = nullptr;
                }
                if (ch->h_stage[s] != nullptr) {
                    record(hipHostFree(ch->h_stage[s]), "hipHostFree(stream_h_stage)");
                    ch->h_stage[s] = nullptr;
                }
            }
            if (ch->copy_stream != nullptr) {
                record(hipStreamDestroy(ch->copy_stream), "hipStreamDestroy(stream_copy)");
                ch->copy_stream = nullptr;
            }
            ch->comp_stream = nullptr;
        }
        channels.clear();
        record(hipSetDevice(primary_device_id), "hipSetDevice(stream_restore)");
        return first_err;
    }
};

Executor::~Executor() noexcept {
    (void)shutdown();
}

Executor::Executor(Executor&& other) noexcept
    : ckpt_(other.ckpt_),
      opt_(other.opt_),
      cpu_moe_(std::move(other.cpu_moe_)),
      dyn_cache_(std::move(other.dyn_cache_)),
      stream_prefill_(std::move(other.stream_prefill_)),
      stream0_(other.stream0_),
      d2h_stream_(other.d2h_stream_),
      router_done_ev_(other.router_done_ev_),
      x_ready_ev_(other.x_ready_ev_),
      x_d2h_done_ev_(other.x_d2h_done_ev_),
      ws_base_(other.ws_base_),
      ws_cap_(other.ws_cap_),
      kv_base_(other.kv_base_),
      kv_cap_(other.kv_cap_),
      pinned_host_base_(other.pinned_host_base_),
      pinned_host_cap_(other.pinned_host_cap_),
      peers_(std::move(other.peers_)),
      d_tokens_(other.d_tokens_),
      d_decode_pos_(other.d_decode_pos_),
      d_h_(other.d_h_),
      d_h_alt_(other.d_h_alt_),
      d_pre_(other.d_pre_),
      d_next_pre_(other.d_next_pre_),
      d_post_(other.d_post_),
      d_comb_(other.d_comb_),
      d_mhc_scratch_(other.d_mhc_scratch_),
      d_x_(other.d_x_),
      d_sub_out_(other.d_sub_out_),
      d_qr_(other.d_qr_),
      d_q_(other.d_q_),
      d_kv_(other.d_kv_),
      d_kv_packed_(other.d_kv_packed_),
      d_o_(other.d_o_),
      d_oa_(other.d_oa_),
      d_comp_kv_f32_(other.d_comp_kv_f32_),
      d_comp_sc_f32_(other.d_comp_sc_f32_),
      d_latent_(other.d_latent_),
      d_iq_(other.d_iq_),
      d_iw_(other.d_iw_),
      d_ik_(other.d_ik_),
      d_idx_scores_(other.d_idx_scores_),
      d_cand_mask_(other.d_cand_mask_),
      d_topk_idxs_(other.d_topk_idxs_),
      d_sa_split_out_(other.d_sa_split_out_),
      d_sa_split_ml_(other.d_sa_split_ml_),
      d_engram_emb_(other.d_engram_emb_),
      d_engram_kv_(other.d_engram_kv_),
      d_route_ids_(other.d_route_ids_),
      d_route_weights_(other.d_route_weights_),
      d_router_scores_(other.d_router_scores_),
      d_sh_gate_(other.d_sh_gate_),
      d_sh_up_(other.d_sh_up_),
      d_sh_mid_(other.d_sh_mid_),
      d_sh_out_(other.d_sh_out_),
      d_moe_out_f32_(other.d_moe_out_f32_),
      d_moe_peer_f32_(other.d_moe_peer_f32_),
      d_ex_gate_(other.d_ex_gate_),
      d_ex_up_(other.d_ex_up_),
      d_ex_mid_(other.d_ex_mid_),
      d_ex_tok_idx_(other.d_ex_tok_idx_),
      d_ex_weights_(other.d_ex_weights_),
      d_ex_meta_experts_(other.d_ex_meta_experts_),
      d_ex_meta_jobs_(other.d_ex_meta_jobs_),
      ex_meta_expert_cap_(other.ex_meta_expert_cap_),
      ex_meta_job_cap_(other.ex_meta_job_cap_),
      ws_token_cap_(other.ws_token_cap_),
      d_scratch_fp8_(other.d_scratch_fp8_),
      d_scratch_scale_(other.d_scratch_scale_),
      d_logits_(other.d_logits_),
      d_win_kv_(std::move(other.d_win_kv_)),
      d_comp_kv_cache_(std::move(other.d_comp_kv_cache_)),
      d_idx_k_cache_(std::move(other.d_idx_k_cache_)),
      d_comp_kv_state_(std::move(other.d_comp_kv_state_)),
      d_comp_sc_state_(std::move(other.d_comp_sc_state_)),
      dspark_buf_base_(other.dspark_buf_base_),
      dspark_buf_cap_(other.dspark_buf_cap_),
      d_win_kv_staging_(std::move(other.d_win_kv_staging_)),
      d_comp_kv_staging_(std::move(other.d_comp_kv_staging_)),
      d_comp_sc_staging_(std::move(other.d_comp_sc_staging_)),
      d_verify_logits_(other.d_verify_logits_),
      d_verify_ids_(other.d_verify_ids_),
      d_main_hidden_(other.d_main_hidden_),
      d_main_x_(other.d_main_x_),
      d_dspark_win_kv_(std::move(other.d_dspark_win_kv_)),
      d_dspark_logits_(other.d_dspark_logits_),
      d_dspark_ids_(other.d_dspark_ids_),
      d_dspark_markov_emb_(other.d_dspark_markov_emb_),
      d_dspark_conf_(other.d_dspark_conf_),
      verify_enabled_(other.verify_enabled_),
      dspark_enabled_(other.dspark_enabled_),
      dspark_draft_tokens_(other.dspark_draft_tokens_),
      max_verify_tokens_(other.max_verify_tokens_),
      main_hidden_cap_(other.main_hidden_cap_),
      kv_v41_(other.kv_v41_),
      win_row_bytes_(other.win_row_bytes_),
      comp_row_bytes_(other.comp_row_bytes_),
      idx_k_row_bytes_(other.idx_k_row_bytes_),
      idx_score_batch_(other.idx_score_batch_),
      cand_words_stride_(other.cand_words_stride_),
      prefix_cache_(std::move(other.prefix_cache_)),
      ngram_(std::move(other.ngram_)),
      h_engram_hashes_(std::move(other.h_engram_hashes_)),
      h_engram_slots_(std::move(other.h_engram_slots_)),
      h_route_ids_(other.h_route_ids_),
      h_route_weights_(other.h_route_weights_),
      h_moe_in_bf16_(other.h_moe_in_bf16_),
      h_embed_staging_(other.h_embed_staging_),
      h_moe_cpu_f32_(other.h_moe_cpu_f32_),
      h_decode_tok_(other.h_decode_tok_),
      h_decode_pos_(other.h_decode_pos_),
      h_verify_ids_(other.h_verify_ids_),
      h_dspark_ids_(other.h_dspark_ids_),
      h_dspark_conf_(other.h_dspark_conf_),
      h_ex_tok_idx_(other.h_ex_tok_idx_),
      h_ex_weights_(other.h_ex_weights_),
      h_ex_meta_experts_(other.h_ex_meta_experts_),
      h_ex_meta_jobs_(other.h_ex_meta_jobs_),
      dev_routes_(std::move(other.dev_routes_)),
      cpu_routes_(std::move(other.cpu_routes_)),
      decode_pre_moe_graphs_(std::move(other.decode_pre_moe_graphs_)),
      decode_shared_graphs_(std::move(other.decode_shared_graphs_)),
      decode_graphs_captured_(other.decode_graphs_captured_),
      dspark_pre_moe_graphs_(std::move(other.dspark_pre_moe_graphs_)),
      dspark_shared_graphs_(std::move(other.dspark_shared_graphs_)),
      dspark_graphs_captured_(other.dspark_graphs_captured_),
      dspark_graphs_failed_(other.dspark_graphs_failed_),
      stat_graph_captures_(other.stat_graph_captures_),
      stat_graph_launches_(other.stat_graph_launches_),
      stat_graph_fallbacks_(other.stat_graph_fallbacks_),
      stat_graph_build_ms_(other.stat_graph_build_ms_),
      pos_(other.pos_),
      gpu_tokens_(std::move(other.gpu_tokens_)),
      gpu_kv_valid_len_(other.gpu_kv_valid_len_),
      gpu_kv_clean_(other.gpu_kv_clean_),
      gpu_kv_gen_(other.gpu_kv_gen_),
      stat_prefix_save_hint_ms_(other.stat_prefix_save_hint_ms_),
      stat_prefix_save_prompt_ms_(other.stat_prefix_save_prompt_ms_),
      stat_prefix_save_final_ms_(other.stat_prefix_save_final_ms_),
      stat_prefix_d2h_bytes_(other.stat_prefix_d2h_bytes_),
      stat_prefix_h2d_bytes_(other.stat_prefix_h2d_bytes_),
      stat_prefix_reused_rows_(other.stat_prefix_reused_rows_),
      stat_prefix_saved_rows_(other.stat_prefix_saved_rows_),
      stat_prefix_gpu_reused_rows_(other.stat_prefix_gpu_reused_rows_),
      stat_prefix_save_count_(other.stat_prefix_save_count_),
      stat_gpu_routes_(other.stat_gpu_routes_),
      stat_gpu_dev_routes_(std::move(other.stat_gpu_dev_routes_)),
      stat_cpu_routes_(other.stat_cpu_routes_),
      stat_stream_routes_(other.stat_stream_routes_),
      stat_cache_promotes_(other.stat_cache_promotes_),
      stream_dev_cost_ratio_(std::move(other.stream_dev_cost_ratio_)),
      stat_engram_ms_(other.stat_engram_ms_),
      prof_engram_gpu_ms_(other.prof_engram_gpu_ms_),
      prof_mhc_ms_(other.prof_mhc_ms_),
      prof_attn_ms_(other.prof_attn_ms_),
      prof_router_shared_ms_(other.prof_router_shared_ms_),
      prof_moe_gpu_ms_(other.prof_moe_gpu_ms_),
      prof_moe_cpu_ms_(other.prof_moe_cpu_ms_),
      prof_head_ms_(other.prof_head_ms_),
      prof_dspark_ms_(other.prof_dspark_ms_),
      prof_verify_ms_(other.prof_verify_ms_),
      prof_commit_ms_(other.prof_commit_ms_),
      stat_moe_calls_batched_(other.stat_moe_calls_batched_),
      stat_moe_calls_grouped_(other.stat_moe_calls_grouped_),
      stat_moe_calls_wmma_(other.stat_moe_calls_wmma_),
      stat_moe_unique_experts_sum_(other.stat_moe_unique_experts_sum_),
      stat_moe_gpu_calls_(other.stat_moe_gpu_calls_),
      stat_wait_router_ms_(other.stat_wait_router_ms_),
      stat_wait_router_busy_(other.stat_wait_router_busy_),
      stat_wait_xd2h_ms_(other.stat_wait_xd2h_ms_),
      stat_wait_xd2h_busy_(other.stat_wait_xd2h_busy_),
      stat_wait_peer_ms_(other.stat_wait_peer_ms_),
      stat_wait_peer_busy_(other.stat_wait_peer_busy_),
      stat_host_merge_ms_(other.stat_host_merge_ms_),
      stat_h2d_merge_ms_(other.stat_h2d_merge_ms_),
      stat_wait_verify_id_ms_(other.stat_wait_verify_id_ms_),
      stat_wait_verify_id_busy_(other.stat_wait_verify_id_busy_),
      stat_peer_prelaunch_calls_(other.stat_peer_prelaunch_calls_),
      stat_peer_done_ev_records_(other.stat_peer_done_ev_records_),
      stat_peer_pipeline_merges_(other.stat_peer_pipeline_merges_),
      stat_hp_seq_calls_(other.stat_hp_seq_calls_),
      stat_hp_grp_calls_(other.stat_hp_grp_calls_),
      stat_hp_q85_calls_(other.stat_hp_q85_calls_),
      prof_verify_mhc_ms_(other.prof_verify_mhc_ms_),
      prof_verify_attn_ms_(other.prof_verify_attn_ms_),
      prof_verify_router_ms_(other.prof_verify_router_ms_),
      prof_verify_moe_cpu_ms_(other.prof_verify_moe_cpu_ms_),
      prof_verify_moe_gpu_ms_(other.prof_verify_moe_gpu_ms_),
      prof_verify_head_ms_(other.prof_verify_head_ms_),
      stat_spec_rounds_(other.stat_spec_rounds_),
      stat_spec_proposed_(other.stat_spec_proposed_),
      stat_spec_accepted_(other.stat_spec_accepted_),
      stat_dspark_proposed_(other.stat_dspark_proposed_),
      stat_dspark_accepted_(other.stat_dspark_accepted_),
      stat_dspark_conf_stops_(other.stat_dspark_conf_stops_),
      stat_dspark_rem_limited_(other.stat_dspark_rem_limited_),
      stat_dspark_draft_calls_(other.stat_dspark_draft_calls_),
      stat_dspark_adaptive_switches_(other.stat_dspark_adaptive_switches_),
      stat_dspark_adaptive_k_sum_(other.stat_dspark_adaptive_k_sum_),
      stat_dspark_gpu_routes_(other.stat_dspark_gpu_routes_),
      stat_dspark_cpu_routes_(other.stat_dspark_cpu_routes_),
      stat_verify_rows_(other.stat_verify_rows_),
      stat_committed_tokens_(other.stat_committed_tokens_),
      stat_logits_d2h_bytes_(other.stat_logits_d2h_bytes_),
      stat_logits_d2h_syncs_(other.stat_logits_d2h_syncs_),
      stat_ngram_direct_hits_(other.stat_ngram_direct_hits_),
      stat_ngram_tail_hits_(other.stat_ngram_tail_hits_),
      stat_ngram_dspark_skipped_(other.stat_ngram_dspark_skipped_),
      stat_ngram_proposed_(other.stat_ngram_proposed_),
      stat_ngram_accepted_(other.stat_ngram_accepted_),
      prefill_route_counts_(std::move(other.prefill_route_counts_)),
      decode_route_counts_(std::move(other.decode_route_counts_)),
      decode_only_route_counts_(std::move(other.decode_only_route_counts_)),
      verify_route_counts_(std::move(other.verify_route_counts_)),
      recorded_prefill_tokens_(other.recorded_prefill_tokens_),
      recorded_decode_tokens_(other.recorded_decode_tokens_),
      recorded_decode_only_tokens_(other.recorded_decode_only_tokens_),
      recorded_verify_tokens_(other.recorded_verify_tokens_),
      dspark_route_counts_(std::move(other.dspark_route_counts_)),
      dspark_recorded_rows_(std::move(other.dspark_recorded_rows_)) {
    std::memcpy(stat_verify_w_rounds_, other.stat_verify_w_rounds_, sizeof(stat_verify_w_rounds_));
    for (std::size_t w = 0u; w < 9u; ++w) {
        verify_shared_graphs_[w] = std::move(other.verify_shared_graphs_[w]);
        verify_shared_failed_[w] = other.verify_shared_failed_[w];
        other.verify_shared_graphs_[w].clear();
        other.verify_shared_failed_[w] = false;
    }
    std::memcpy(stat_verify_w_rows_, other.stat_verify_w_rows_, sizeof(stat_verify_w_rows_));
    std::memcpy(stat_verify_w_accepted_, other.stat_verify_w_accepted_, sizeof(stat_verify_w_accepted_));
    std::memcpy(stat_verify_w_committed_, other.stat_verify_w_committed_, sizeof(stat_verify_w_committed_));
    std::memcpy(stat_verify_w_ms_, other.stat_verify_w_ms_, sizeof(stat_verify_w_ms_));
    std::memcpy(stat_moe_group_tok_hist_, other.stat_moe_group_tok_hist_, sizeof(stat_moe_group_tok_hist_));
    std::memcpy(stat_moe_phase_fp8_calls_, other.stat_moe_phase_fp8_calls_, sizeof(stat_moe_phase_fp8_calls_));
    std::memcpy(stat_moe_phase_hp4_calls_, other.stat_moe_phase_hp4_calls_, sizeof(stat_moe_phase_hp4_calls_));
    std::memcpy(stat_moe_phase_hp5_calls_, other.stat_moe_phase_hp5_calls_, sizeof(stat_moe_phase_hp5_calls_));
    std::memcpy(stat_moe_phase_hp_fallback_, other.stat_moe_phase_hp_fallback_, sizeof(stat_moe_phase_hp_fallback_));
    std::memcpy(stat_moe_phase_q85_wmma_calls_, other.stat_moe_phase_q85_wmma_calls_, sizeof(stat_moe_phase_q85_wmma_calls_));
    std::memcpy(stat_moe_dev_hp_calls_, other.stat_moe_dev_hp_calls_, sizeof(stat_moe_dev_hp_calls_));
    std::memcpy(stat_dspark_len_hist_, other.stat_dspark_len_hist_, sizeof(stat_dspark_len_hist_));
    std::memcpy(stat_dspark_conf_stop_hist_, other.stat_dspark_conf_stop_hist_, sizeof(stat_dspark_conf_stop_hist_));
    std::memcpy(stat_dspark_pos_proposed_, other.stat_dspark_pos_proposed_, sizeof(stat_dspark_pos_proposed_));
    std::memcpy(stat_dspark_pos_verified_, other.stat_dspark_pos_verified_, sizeof(stat_dspark_pos_verified_));
    std::memcpy(stat_dspark_pos_accepted_, other.stat_dspark_pos_accepted_, sizeof(stat_dspark_pos_accepted_));
    std::memcpy(stat_dspark_pos_rejected_, other.stat_dspark_pos_rejected_, sizeof(stat_dspark_pos_rejected_));
    other.ckpt_ = nullptr;
    other.stream0_ = nullptr;
    other.d2h_stream_ = nullptr;
    other.router_done_ev_ = nullptr;
    other.x_ready_ev_ = nullptr;
    other.x_d2h_done_ev_ = nullptr;
    other.ws_base_ = nullptr;
    other.kv_base_ = nullptr;
    other.dspark_buf_base_ = nullptr;
    other.dspark_buf_cap_ = 0;
    other.d_kv_packed_ = nullptr;
    other.verify_enabled_ = false;
    other.dspark_enabled_ = false;
    other.pinned_host_base_ = nullptr;
    other.h_route_ids_ = nullptr;
    other.h_route_weights_ = nullptr;
    other.h_moe_in_bf16_ = nullptr;
    other.h_embed_staging_ = nullptr;
    other.h_moe_cpu_f32_ = nullptr;
    other.h_decode_tok_ = nullptr;
    other.h_decode_pos_ = nullptr;
    other.h_verify_ids_ = nullptr;
    other.h_dspark_ids_ = nullptr;
    other.h_dspark_conf_ = nullptr;
    other.d_verify_ids_ = nullptr;
    other.d_dspark_ids_ = nullptr;
    other.h_ex_tok_idx_ = nullptr;
    other.h_ex_weights_ = nullptr;
    other.h_ex_meta_experts_ = nullptr;
    other.h_ex_meta_jobs_ = nullptr;
    other.d_ex_tok_idx_ = nullptr;
    other.d_ex_weights_ = nullptr;
    other.d_ex_meta_experts_ = nullptr;
    other.d_ex_meta_jobs_ = nullptr;
    other.ex_meta_expert_cap_ = 0u;
    other.ex_meta_job_cap_ = 0u;
    other.ws_token_cap_ = 1u;
    other.decode_pre_moe_graphs_.clear();
    other.decode_shared_graphs_.clear();
    other.decode_graphs_captured_ = false;
    other.dspark_pre_moe_graphs_.clear();
    other.dspark_shared_graphs_.clear();
    other.dspark_graphs_captured_ = false;
    other.dspark_graphs_failed_ = false;
    other.peers_.clear();
}

Executor& Executor::operator=(Executor&& other) noexcept {
    if (this != &other) {
        (void)shutdown();
        new (this) Executor(std::move(other));
    }
    return *this;
}

Status Executor::shutdown() noexcept {
    Status first_err = Status::make_ok();
    if (ckpt_ != nullptr) {
        (void)ckpt_->engram().wait_prefetch();
    }
    if (dyn_cache_) {
        Status dst = dyn_cache_->shutdown();
        if (!dst.ok() && first_err.ok()) first_err = dst;
        dyn_cache_.reset();
    }
    if (stream_prefill_) {
        Status spt = stream_prefill_->shutdown();
        if (!spt.ok() && first_err.ok()) first_err = spt;
        stream_prefill_.reset();
    }
    auto record = [&](hipError_t err, const char* expr) {
        if (err != hipSuccess && first_err.ok()) {
            first_err = hip_check(err, expr, __FILE__, __LINE__);
        }
    };
    if (ckpt_ != nullptr && !ckpt_->devices().empty()) {
        record(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice");
    }
    for (auto& g : decode_pre_moe_graphs_) {
        if (g != nullptr) {
            record(hipGraphExecDestroy(g), "hipGraphExecDestroy(pre_moe)");
            g = nullptr;
        }
    }
    for (auto& g : decode_shared_graphs_) {
        if (g != nullptr) {
            record(hipGraphExecDestroy(g), "hipGraphExecDestroy(shared)");
            g = nullptr;
        }
    }
    decode_pre_moe_graphs_.clear();
    decode_shared_graphs_.clear();
    decode_graphs_captured_ = false;
    for (std::size_t w = 0u; w < 9u; ++w) {
        for (auto& g : verify_shared_graphs_[w]) {
            if (g != nullptr) {
                record(hipGraphExecDestroy(g), "hipGraphExecDestroy(verify_shared)");
                g = nullptr;
            }
        }
        verify_shared_graphs_[w].clear();
        verify_shared_failed_[w] = false;
    }
    for (auto& g : dspark_pre_moe_graphs_) {
        if (g != nullptr) {
            record(hipGraphExecDestroy(g), "hipGraphExecDestroy(ds_pre)");
            g = nullptr;
        }
    }
    for (auto& g : dspark_shared_graphs_) {
        if (g != nullptr) {
            record(hipGraphExecDestroy(g), "hipGraphExecDestroy(ds_sh)");
            g = nullptr;
        }
    }
    dspark_pre_moe_graphs_.clear();
    dspark_shared_graphs_.clear();
    dspark_graphs_captured_ = false;
    dspark_graphs_failed_ = false;
    if (ws_base_ != nullptr) {
        record(hipFree(ws_base_), "hipFree(ws)");
        ws_base_ = nullptr;
        ws_cap_ = 0;
    }
    if (kv_base_ != nullptr) {
        record(hipFree(kv_base_), "hipFree(kv)");
        kv_base_ = nullptr;
        kv_cap_ = 0;
    }
    if (dspark_buf_base_ != nullptr) {
        record(hipFree(dspark_buf_base_), "hipFree(dspark)");
        dspark_buf_base_ = nullptr;
        dspark_buf_cap_ = 0;
        verify_enabled_ = false;
        dspark_enabled_ = false;
    }
    if (pinned_host_base_ != nullptr) {
        record(hipHostFree(pinned_host_base_), "hipHostFree(pinned_host)");
        pinned_host_base_ = nullptr;
        pinned_host_cap_ = 0;
        h_route_ids_ = nullptr;
        h_route_weights_ = nullptr;
        h_moe_in_bf16_ = nullptr;
        h_embed_staging_ = nullptr;
        h_moe_cpu_f32_ = nullptr;
        h_decode_tok_ = nullptr;
        h_decode_pos_ = nullptr;
        h_verify_ids_ = nullptr;
        h_dspark_ids_ = nullptr;
        h_dspark_conf_ = nullptr;
        h_ex_tok_idx_ = nullptr;
        h_ex_weights_ = nullptr;
        h_ex_meta_experts_ = nullptr;
        h_ex_meta_jobs_ = nullptr;
    }
    if (x_d2h_done_ev_ != nullptr) {
        record(hipEventDestroy(x_d2h_done_ev_), "hipEventDestroy(x_d2h_done)");
        x_d2h_done_ev_ = nullptr;
    }
    if (x_ready_ev_ != nullptr) {
        record(hipEventDestroy(x_ready_ev_), "hipEventDestroy(x_ready)");
        x_ready_ev_ = nullptr;
    }
    if (d2h_stream_ != nullptr) {
        record(hipStreamDestroy(d2h_stream_), "hipStreamDestroy(d2h)");
        d2h_stream_ = nullptr;
    }
    if (router_done_ev_ != nullptr) {
        record(hipEventDestroy(router_done_ev_), "hipEventDestroy(router)");
        router_done_ev_ = nullptr;
    }
    if (stream0_ != nullptr) {
        record(hipStreamDestroy(stream0_), "hipStreamDestroy");
        stream0_ = nullptr;
    }
    for (auto& ps : peers_) {
        record(hipSetDevice(ps.device_id), "hipSetDevice(peer)");
        if (ps.pool != nullptr) {
            record(hipFree(ps.pool), "hipFree(peer)");
            ps.pool = nullptr;
        }
        if (ps.done_ev != nullptr) {
            record(hipEventDestroy(ps.done_ev), "hipEventDestroy(peer_done)");
            ps.done_ev = nullptr;
        }
        if (ps.stream != nullptr) {
            record(hipStreamDestroy(ps.stream), "hipStreamDestroy(peer)");
            ps.stream = nullptr;
        }
    }
    peers_.clear();
    ckpt_ = nullptr;
    return first_err;
}

std::size_t Executor::estimate_primary_vram_bytes(const Config& cfg,
                                                  std::uint32_t active_layers,
                                                  bool has_dspark,
                                                  bool has_engram,
                                                  std::uint32_t engram_hash_cols,
                                                  const ExecutorOptions& options) noexcept {
    const ExecLayoutDims d = compute_exec_layout(
        cfg, active_layers, has_dspark, has_engram, engram_hash_cols, options);
    const std::size_t h = cfg.hidden_size;
    const std::size_t inter = cfg.moe_intermediate_size;
    const std::size_t one_exp =
        align_up(inter * (h >> 1)) + align_up(inter * (h >> 5)) +
        align_up(h * (inter >> 1)) + align_up(h * (inter >> 5)) +
        align_up(inter * (h >> 1)) + align_up(inter * (h >> 5));
    const std::size_t slot_bytes =
        align_up(one_exp) +
        align_up(static_cast<std::size_t>(d.T) * sizeof(std::uint32_t)) +
        align_up(static_cast<std::size_t>(d.T) * sizeof(float));
    const std::size_t stream_bytes = options.enable_stream_prefill ? (4u * slot_bytes) : 0u;
    const std::size_t safety_margin = std::size_t{256} << 20;
    return d.kv_bytes + d.ws_bytes + d.dspark_bytes + stream_bytes + safety_margin;
}

std::size_t Executor::estimate_peer_vram_bytes(const Config& cfg,
                                               const ExecutorOptions& options) noexcept {
    const std::uint32_t S = std::max<std::uint32_t>(1u, options.max_seq_len);
    const std::uint32_t eff_prefill = std::min(std::max<std::uint32_t>(1u, options.max_prefill_tokens), S);
    const std::uint32_t ng_drafts = std::clamp(options.ngram_max_drafts, 1u, 7u);
    const bool want_verify = options.enable_dspark || options.enable_ngram;
    const std::uint32_t max_v = want_verify
                                    ? std::min(8u, std::max(options.enable_dspark ? (cfg.dspark_block_size + 1u) : 1u,
                                                            options.enable_ngram ? (ng_drafts + 1u) : 1u))
                                    : 0u;
    const std::uint32_t T = std::max(eff_prefill, want_verify ? max_v : 1u);
    const std::size_t H = cfg.hidden_size;
    const std::size_t I = cfg.moe_intermediate_size;
    const std::size_t p_mid_slots =
        std::max<std::size_t>({static_cast<std::size_t>(T), GpuExpertBatch::kMaxExperts, GpuExpertGroupBatch::kMaxRoutes});
    const std::size_t meta_exp_cap = std::max<std::size_t>(1u, cfg.n_routed_experts);
    const std::size_t meta_job_cap = std::max<std::size_t>(1u, static_cast<std::size_t>(T) + meta_exp_cap);

    std::size_t pbytes = 0u;
    auto preq = [&](std::size_t cnt, std::size_t es) { pbytes += align_up(cnt * es); };
    preq(static_cast<std::size_t>(T) * H, 2u);
    preq(static_cast<std::size_t>(T) * H, 1u);
    preq(static_cast<std::size_t>(T) * (H / 32u + 1u), 1u);
    preq(static_cast<std::size_t>(T) * I, 2u);
    preq(static_cast<std::size_t>(T) * I, 2u);
    preq(static_cast<std::size_t>(T) * I, 2u);
    preq(p_mid_slots * I, 1u);
    preq(p_mid_slots * (I / 32u + 1u), 1u);
    preq(static_cast<std::size_t>(T) * H, 4u);
    preq(T, sizeof(std::uint32_t));
    preq(T, sizeof(float));
    preq(meta_exp_cap, sizeof(GpuMxfp4ExpertDesc));
    preq(meta_job_cap, sizeof(GpuMxfp4Job));
    pbytes += align_up(4096u);

    const std::size_t one_exp =
        align_up(I * (H >> 1)) + align_up(I * (H >> 5)) +
        align_up(H * (I >> 1)) + align_up(H * (I >> 5)) +
        align_up(I * (H >> 1)) + align_up(I * (H >> 5));
    const std::size_t slot_bytes =
        align_up(one_exp) +
        align_up(static_cast<std::size_t>(T) * sizeof(std::uint32_t)) +
        align_up(static_cast<std::size_t>(T) * sizeof(float));
    const std::size_t stream_bytes = options.enable_stream_prefill ? (4u * slot_bytes) : 0u;
    const std::size_t safety_margin = std::size_t{256} << 20;
    return pbytes + stream_bytes + safety_margin;
}

Result<Executor> Executor::create(Checkpoint& checkpoint, const ExecutorOptions& options) {
    Executor ex;
    ex.ckpt_ = &checkpoint;
    ex.opt_ = options;
    if (ex.opt_.max_prefill_tokens > ex.opt_.max_seq_len) {
        ex.opt_.max_prefill_tokens = ex.opt_.max_seq_len;
    }
    const auto& c = checkpoint.config();
    if (ex.opt_.kv_cache_v41 &&
        ((c.head_dim % 32u) != 0u || (c.index_head_dim % 32u) != 0u)) {
        return Status::unsupported("deepseek41: v41 kv requires head_dim and index_head_dim divisible by 32",
                                   __FILE__, __LINE__);
    }
    ex.kv_v41_ = ex.opt_.kv_cache_v41;

    ex.prefix_cache_.configure(options.enable_prefix_cache, options.prefix_cache_max_checkpoints,
                               options.prefix_cache_max_bytes);
    const std::uint32_t ng_drafts = std::clamp(options.ngram_max_drafts, 1u, 7u);
    OnlineNgramConfig ng_cfg{};
    ng_cfg.enabled = options.enable_ngram;
    ng_cfg.max_drafts = ng_drafts;
    ng_cfg.min_match = options.ngram_min_match;
    ex.ngram_.configure(ng_cfg);

    const bool want_dspark = checkpoint.has_dspark() && options.enable_dspark;
    const bool want_verify = want_dspark || options.enable_ngram;
    const std::uint32_t n_layers = checkpoint.active_layers();
    const ExecLayoutDims ld = compute_exec_layout(
        c, n_layers, want_dspark, checkpoint.engram().enabled(), checkpoint.engram().hash_cols(),
        ex.opt_);
    const std::uint32_t max_v = ld.max_v;
    const std::uint32_t T = ld.T;
    const std::uint32_t S = ld.S;
    ex.win_row_bytes_ = ld.win_rb;
    ex.comp_row_bytes_ = ld.comp_rb;
    ex.idx_k_row_bytes_ = ld.idx_k_rb;
    ex.idx_score_batch_ = ld.idx_score_batch;
    ex.cand_words_stride_ = ld.cand_words_stride;

    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HC = c.hc_mult;
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t NH = c.num_attention_heads;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::uint32_t o_total = c.o_groups * c.o_lora_rank;
    const std::uint32_t ih = c.index_n_heads;
    const std::uint32_t idim = c.index_head_dim;
    const std::uint32_t eng_in = checkpoint.engram().enabled()
                                     ? (checkpoint.engram().hash_cols() * c.engram_head_dim)
                                     : 0u;

    Status st = hip_check(hipSetDevice(checkpoint.devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipStreamCreateWithFlags(&ex.stream0_, hipStreamNonBlocking), "hipStreamCreate",
                   __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipStreamCreateWithFlags(&ex.d2h_stream_, hipStreamNonBlocking),
                   "hipStreamCreate(d2h)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipEventCreateWithFlags(&ex.router_done_ev_, hipEventDisableTiming),
                   "hipEventCreate(router)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipEventCreateWithFlags(&ex.x_ready_ev_, hipEventDisableTiming),
                   "hipEventCreate(x_ready)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipEventCreateWithFlags(&ex.x_d2h_done_ev_, hipEventDisableTiming),
                   "hipEventCreate(x_d2h_done)", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::size_t kv_bytes = ld.kv_bytes;

    void* kv_raw = nullptr;
    st = hip_check(hipMalloc(&kv_raw, kv_bytes), "hipMalloc(kv)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    ex.kv_base_ = static_cast<std::uint8_t*>(kv_raw);
    ex.kv_cap_ = kv_bytes;

    std::size_t kv_off = 0;
    ex.d_win_kv_.assign(n_layers, nullptr);
    ex.d_comp_kv_cache_.assign(n_layers, nullptr);
    ex.d_idx_k_cache_.assign(n_layers, nullptr);
    ex.d_comp_kv_state_.assign(n_layers, nullptr);
    ex.d_comp_sc_state_.assign(n_layers, nullptr);

    for (std::uint32_t l = 0; l < n_layers; ++l) {
        ex.d_win_kv_[l] = bump_alloc<std::uint8_t>(
            ex.kv_base_, kv_off, ex.kv_cap_, static_cast<std::size_t>(c.sliding_window) * ex.win_row_bytes_);
        if (c.is_kv_source(l)) {
            const std::uint32_t r = c.compress_ratios[l];
            const std::size_t clen = std::max<std::size_t>(1u, S / r);
            ex.d_comp_kv_cache_[l] = bump_alloc<std::uint8_t>(
                ex.kv_base_, kv_off, ex.kv_cap_, clen * ex.comp_row_bytes_);
            ex.d_idx_k_cache_[l] = bump_alloc<std::uint8_t>(
                ex.kv_base_, kv_off, ex.kv_cap_, clen * ex.idx_k_row_bytes_);
            if (r > 1u) {
                ex.d_comp_kv_state_[l] = bump_alloc<float>(ex.kv_base_, kv_off, ex.kv_cap_, HD);
                ex.d_comp_sc_state_[l] = bump_alloc<float>(ex.kv_base_, kv_off, ex.kv_cap_, HD);
            }
        }
    }

    const std::size_t dspark_main_in =
        checkpoint.has_dspark()
            ? (static_cast<std::size_t>(H) * c.dspark_target_layer_ids.size())
            : 0u;
    const std::size_t max_in_dim = std::max<std::size_t>(
        {static_cast<std::size_t>(H) + static_cast<std::size_t>(I), static_cast<std::size_t>(NH) * HD,
         static_cast<std::size_t>(o_total), static_cast<std::size_t>(eng_in), dspark_main_in});
    const std::size_t max_mid_slots =
        std::max<std::size_t>({GpuExpertBatch::kMaxExperts, GpuExpertGroupBatch::kMaxRoutes,
                               static_cast<std::size_t>(T)});
    const std::uint32_t meta_expert_cap = std::max<std::uint32_t>(1u, c.n_routed_experts);
    const std::uint32_t meta_job_cap = std::max<std::uint32_t>(1u, T + c.n_routed_experts);
    ex.ws_token_cap_ = T;
    ex.ex_meta_expert_cap_ = meta_expert_cap;
    ex.ex_meta_job_cap_ = meta_job_cap;
    const std::size_t ws_bytes = ld.ws_bytes;

    void* ws_raw = nullptr;
    st = hip_check(hipMalloc(&ws_raw, ws_bytes), "hipMalloc(ws)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    ex.ws_base_ = static_cast<std::uint8_t*>(ws_raw);
    ex.ws_cap_ = ws_bytes;

    const std::size_t mhc_partials_per_tok = static_cast<std::size_t>((2u + HC) * HC + 1u) * 4u;
    std::size_t off = 0;
    ex.d_tokens_ = bump_alloc<std::uint32_t>(ex.ws_base_, off, ex.ws_cap_, T);
    ex.d_decode_pos_ = bump_alloc<std::uint32_t>(ex.ws_base_, off, ex.ws_cap_, 1u);
    ex.d_h_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HC * H);
    ex.d_h_alt_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HC * H);
    ex.d_pre_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HC);
    ex.d_next_pre_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HC);
    ex.d_post_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HC);
    ex.d_comb_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HC * HC);
    ex.d_mhc_scratch_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_,
                                          static_cast<std::size_t>(T) * mhc_partials_per_tok);
    ex.d_x_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * H);
    ex.d_sub_out_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * H);
    ex.d_qr_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * c.q_lora_rank);
    ex.d_q_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * NH * HD);
    ex.d_kv_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HD);
    if (ex.kv_v41_) {
        ex.d_kv_packed_ = bump_alloc<std::uint8_t>(ex.ws_base_, off, ex.ws_cap_,
                                                   static_cast<std::size_t>(T) * ex.win_row_bytes_);
    }
    ex.d_o_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * NH * HD);
    ex.d_oa_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * o_total);
    ex.d_comp_kv_f32_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HD);
    ex.d_comp_sc_f32_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HD);
    ex.d_latent_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * HD);
    ex.d_iq_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * ih * idim);
    ex.d_iw_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * ih);
    ex.d_ik_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * idim);
    ex.d_idx_scores_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_,
                                         static_cast<std::size_t>(ex.idx_score_batch_) * S);
    ex.d_cand_mask_ = bump_alloc<std::uint32_t>(ex.ws_base_, off, ex.ws_cap_,
                                                static_cast<std::size_t>(T) * ex.cand_words_stride_);
    ex.d_topk_idxs_ = bump_alloc<std::int32_t>(ex.ws_base_, off, ex.ws_cap_,
                                               static_cast<std::size_t>(T) * std::max<std::uint32_t>(1u, c.index_topk));
    ex.d_engram_emb_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_,
                                                 static_cast<std::size_t>(T) * std::max<std::uint32_t>(1u, eng_in));
    ex.d_engram_kv_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_,
                                                static_cast<std::size_t>(T) * (HC + 1u) * H);
    ex.d_route_ids_ = bump_alloc<std::int32_t>(ex.ws_base_, off, ex.ws_cap_,
                                               static_cast<std::size_t>(T) * c.num_experts_per_tok);
    ex.d_route_weights_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_,
                                            static_cast<std::size_t>(T) * c.num_experts_per_tok);
    ex.d_router_scores_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_,
                                            static_cast<std::size_t>(T) * c.n_routed_experts * 2u);
    ex.d_sh_gate_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * I);
    ex.d_sh_up_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * I);
    ex.d_sh_mid_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * I);
    ex.d_sh_out_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * H);
    ex.d_moe_out_f32_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * H);
    if (options.attn_kv_share != 0u &&
        static_cast<std::size_t>(T) * H >= static_cast<std::size_t>(16u) * NH * (HD + 2u)) {
        ex.d_sa_split_out_ = ex.d_moe_out_f32_;
        ex.d_sa_split_ml_ = ex.d_moe_out_f32_ + static_cast<std::size_t>(16u) * NH * HD;
    }
    ex.d_moe_peer_f32_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * H);
    ex.d_ex_gate_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * I);
    ex.d_ex_up_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * I);
    ex.d_ex_mid_ = bump_alloc<std::uint16_t>(ex.ws_base_, off, ex.ws_cap_, static_cast<std::size_t>(T) * I);
    ex.d_scratch_fp8_ = bump_alloc<std::uint8_t>(
        ex.ws_base_, off, ex.ws_cap_,
        static_cast<std::size_t>(T) * max_in_dim + max_mid_slots * I);
    ex.d_scratch_scale_ = bump_alloc<std::uint8_t>(
        ex.ws_base_, off, ex.ws_cap_,
        static_cast<std::size_t>(T) * (max_in_dim / 32u + 1u) +
            max_mid_slots * (I / 32u + 1u));
    ex.d_ex_tok_idx_ = bump_alloc<std::uint32_t>(ex.ws_base_, off, ex.ws_cap_, T);
    ex.d_ex_weights_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, T);
    ex.d_ex_meta_experts_ = bump_alloc<GpuMxfp4ExpertDesc>(ex.ws_base_, off, ex.ws_cap_, meta_expert_cap);
    ex.d_ex_meta_jobs_ = bump_alloc<GpuMxfp4Job>(ex.ws_base_, off, ex.ws_cap_, meta_job_cap);
    ex.d_logits_ = bump_alloc<float>(ex.ws_base_, off, ex.ws_cap_, c.vocab_size);

    const std::size_t n_peers = checkpoint.devices().size() > 1u ? checkpoint.devices().size() - 1u : 0u;
    std::size_t host_bytes = 0;
    auto hreq = [&](std::size_t cnt, std::size_t es) { host_bytes += align_up(cnt * es); };
    hreq(static_cast<std::size_t>(T) * c.num_experts_per_tok, sizeof(std::int32_t));
    hreq(static_cast<std::size_t>(T) * c.num_experts_per_tok, sizeof(float));
    hreq(static_cast<std::size_t>(T) * H, sizeof(std::uint16_t));
    hreq(static_cast<std::size_t>(T) * H, sizeof(std::uint16_t));
    hreq(static_cast<std::size_t>(T) * H, sizeof(float));
    hreq(1u, sizeof(std::uint32_t));
    hreq(1u, sizeof(std::uint32_t));
    if (want_verify) {
        hreq(static_cast<std::size_t>(max_v), sizeof(std::uint32_t));
        if (want_dspark) {
            hreq(static_cast<std::size_t>(c.dspark_block_size) + 1u, sizeof(std::uint32_t));
            hreq(static_cast<std::size_t>(c.dspark_block_size), sizeof(float));
        }
    }
    hreq(static_cast<std::size_t>(kMetaHostSlots) * T, sizeof(std::uint32_t));
    hreq(static_cast<std::size_t>(kMetaHostSlots) * T, sizeof(float));
    hreq(static_cast<std::size_t>(kMetaHostSlots) * meta_expert_cap, sizeof(GpuMxfp4ExpertDesc));
    hreq(static_cast<std::size_t>(kMetaHostSlots) * meta_job_cap, sizeof(GpuMxfp4Job));
    for (std::size_t p = 0; p < n_peers; ++p) {
        hreq(static_cast<std::size_t>(T) * H, sizeof(float));
        hreq(static_cast<std::size_t>(kMetaHostSlots) * T, sizeof(std::uint32_t));
        hreq(static_cast<std::size_t>(kMetaHostSlots) * T, sizeof(float));
        hreq(static_cast<std::size_t>(kMetaHostSlots) * meta_expert_cap, sizeof(GpuMxfp4ExpertDesc));
        hreq(static_cast<std::size_t>(kMetaHostSlots) * meta_job_cap, sizeof(GpuMxfp4Job));
    }
    host_bytes += align_up(4096u);

    void* hraw = nullptr;
    st = hip_check(hipHostMalloc(&hraw, host_bytes, hipHostMallocDefault), "hipHostMalloc", __FILE__, __LINE__);
    if (!st.ok()) return st;
    ex.pinned_host_base_ = static_cast<std::uint8_t*>(hraw);
    ex.pinned_host_cap_ = host_bytes;
    std::size_t hoff = 0;
    ex.h_route_ids_ = bump_alloc<std::int32_t>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                               static_cast<std::size_t>(T) * c.num_experts_per_tok);
    ex.h_route_weights_ = bump_alloc<float>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                            static_cast<std::size_t>(T) * c.num_experts_per_tok);
    ex.h_moe_in_bf16_ = bump_alloc<std::uint16_t>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                                  static_cast<std::size_t>(T) * H);
    ex.h_embed_staging_ = bump_alloc<std::uint16_t>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                                    static_cast<std::size_t>(T) * H);
    ex.h_moe_cpu_f32_ = bump_alloc<float>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                          static_cast<std::size_t>(T) * H);
    ex.h_decode_tok_ = bump_alloc<std::uint32_t>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_, 1u);
    ex.h_decode_pos_ = bump_alloc<std::uint32_t>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_, 1u);
    if (want_verify) {
        ex.h_verify_ids_ = bump_alloc<std::uint32_t>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                                     static_cast<std::size_t>(max_v));
        if (want_dspark) {
            ex.h_dspark_ids_ = bump_alloc<std::uint32_t>(
                ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                static_cast<std::size_t>(c.dspark_block_size) + 1u);
            ex.h_dspark_conf_ = bump_alloc<float>(
                ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                static_cast<std::size_t>(c.dspark_block_size));
        }
    }
    ex.h_ex_tok_idx_ = bump_alloc<std::uint32_t>(
        ex.pinned_host_base_, hoff, ex.pinned_host_cap_, static_cast<std::size_t>(kMetaHostSlots) * T);
    ex.h_ex_weights_ = bump_alloc<float>(
        ex.pinned_host_base_, hoff, ex.pinned_host_cap_, static_cast<std::size_t>(kMetaHostSlots) * T);
    ex.h_ex_meta_experts_ = bump_alloc<GpuMxfp4ExpertDesc>(
        ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
        static_cast<std::size_t>(kMetaHostSlots) * meta_expert_cap);
    ex.h_ex_meta_jobs_ = bump_alloc<GpuMxfp4Job>(
        ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
        static_cast<std::size_t>(kMetaHostSlots) * meta_job_cap);
    ex.dev_routes_.resize(checkpoint.devices().size());
    ex.stat_gpu_dev_routes_.assign(checkpoint.devices().size(), 0u);
    ex.cpu_routes_.reserve(static_cast<std::size_t>(T) * c.num_experts_per_tok);
    ex.decode_pre_moe_graphs_.assign(n_layers, nullptr);
    ex.decode_shared_graphs_.assign(n_layers, nullptr);
    for (std::size_t w = 0u; w < 9u; ++w) {
        ex.verify_shared_graphs_[w].assign(n_layers, nullptr);
        ex.verify_shared_failed_[w] = false;
    }
    if (checkpoint.has_dspark()) {
        ex.dspark_pre_moe_graphs_.assign(checkpoint.dspark().num_layers, nullptr);
        ex.dspark_shared_graphs_.assign(checkpoint.dspark().num_layers, nullptr);
    }
    ex.h_engram_slots_.resize(std::max<std::size_t>(1u, checkpoint.engram().num_layers()));
    if (want_verify) {
        const std::uint32_t B = c.dspark_block_size;
        const std::uint32_t mh_cap = std::max(c.sliding_window, max_v);
        const std::uint32_t n_targets = static_cast<std::uint32_t>(c.dspark_target_layer_ids.size());
        const std::uint32_t mr = std::max(1u, c.dspark_markov_rank);
        const std::size_t db = ld.dspark_bytes;

        void* draw = nullptr;
        st = hip_check(hipMalloc(&draw, db), "hipMalloc(dspark)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        ex.dspark_buf_base_ = static_cast<std::uint8_t*>(draw);
        ex.dspark_buf_cap_ = db;
        std::size_t doff = 0;
        ex.d_win_kv_staging_.assign(n_layers, nullptr);
        ex.d_comp_kv_staging_.assign(n_layers, nullptr);
        ex.d_comp_sc_staging_.assign(n_layers, nullptr);
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            ex.d_win_kv_staging_[l] = bump_alloc<std::uint8_t>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(max_v) * ex.win_row_bytes_);
            if (c.is_kv_source(l) && c.compress_ratios[l] > 1u) {
                ex.d_comp_kv_staging_[l] = bump_alloc<float>(
                    ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(max_v) * HD);
                ex.d_comp_sc_staging_[l] = bump_alloc<float>(
                    ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(max_v) * HD);
            }
        }
        ex.d_verify_logits_ = bump_alloc<float>(
            ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(max_v) * c.vocab_size);
        ex.d_verify_ids_ = bump_alloc<std::uint32_t>(
            ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(max_v));
        ex.verify_enabled_ = true;
        ex.max_verify_tokens_ = max_v;
        if (want_dspark) {
            const auto& ds = checkpoint.dspark();
            ex.d_main_hidden_ = bump_alloc<std::uint16_t>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(mh_cap) * n_targets * H);
            ex.d_main_x_ = bump_alloc<std::uint16_t>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(mh_cap) * H);
            ex.d_dspark_win_kv_.assign(ds.num_layers, nullptr);
            for (std::uint32_t ml = 0; ml < ds.num_layers; ++ml) {
                ex.d_dspark_win_kv_[ml] = bump_alloc<std::uint16_t>(
                    ex.dspark_buf_base_, doff, ex.dspark_buf_cap_,
                    static_cast<std::size_t>(c.sliding_window) * HD);
            }
            ex.d_dspark_logits_ = bump_alloc<float>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(B) * c.vocab_size);
            ex.d_dspark_ids_ = bump_alloc<std::uint32_t>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(B) + 1u);
            ex.d_dspark_markov_emb_ = bump_alloc<std::uint16_t>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(B) * mr);
            ex.d_dspark_conf_ = bump_alloc<float>(
                ex.dspark_buf_base_, doff, ex.dspark_buf_cap_, static_cast<std::size_t>(B));
            ex.dspark_enabled_ = true;
            ex.main_hidden_cap_ = mh_cap;
            ex.dspark_draft_tokens_ = (options.dspark_draft_tokens > 0u && options.dspark_draft_tokens <= B)
                                          ? options.dspark_draft_tokens
                                          : B;
        }
    }
    if (options.record_expert_profile) {
        ex.prefill_route_counts_.assign(n_layers, std::vector<std::uint64_t>(c.n_routed_experts, 0u));
        ex.decode_route_counts_.assign(n_layers, std::vector<std::uint64_t>(c.n_routed_experts, 0u));
        ex.decode_only_route_counts_.assign(n_layers, std::vector<std::uint64_t>(c.n_routed_experts, 0u));
        ex.verify_route_counts_.assign(n_layers, std::vector<std::uint64_t>(c.n_routed_experts, 0u));
    }
    if (options.record_dspark_profile && checkpoint.has_dspark()) {
        const auto& ds = checkpoint.dspark();
        ex.dspark_route_counts_.assign(ds.num_layers,
                                       std::vector<std::uint64_t>(c.dspark_n_routed_experts, 0u));
        ex.dspark_recorded_rows_.assign(ds.num_layers, 0u);
    }

    std::size_t total_gpu_slots = 0u;
    for (std::size_t d = 0; d < checkpoint.devices().size(); ++d) {
        total_gpu_slots += checkpoint.device_expert_count(d);
    }
    const bool has_split_experts =
        total_gpu_slots > 0u && total_gpu_slots < static_cast<std::size_t>(n_layers) * c.n_routed_experts;

    cpu_set_t proc_avail;
    CPU_ZERO(&proc_avail);
    const bool have_proc_mask =
        (pthread_getaffinity_np(pthread_self(), sizeof(proc_avail), &proc_avail) == 0);
    const std::vector<std::uint32_t> phys_cpus =
        have_proc_mask ? detect_physical_cpus(proc_avail) : std::vector<std::uint32_t>{};
    const std::size_t n_devs_init = checkpoint.devices().size();
    const bool will_stream = (options.enable_stream_prefill && has_split_experts);
    std::uint32_t moe_threads = options.cpu_threads;
    if (will_stream && phys_cpus.size() > n_devs_init + 2u) {
        moe_threads = std::min(moe_threads, static_cast<std::uint32_t>(phys_cpus.size() - n_devs_init));
    }
    ex.cpu_moe_ = std::make_unique<CpuMxfp4Moe>(moe_threads, options.cpu_moe_pin,
                                                options.cpu_moe_thp != 0u);

    if (options.enable_dynamic_cache && has_split_experts) {
        auto dc = std::make_unique<DynCacheState>();
        dc->layout = checkpoint.expert_slot_layout();
        const std::size_t n_devs = checkpoint.devices().size();
        std::vector<std::vector<ExpertLocation>> init_loc(n_layers);
        std::vector<std::vector<std::size_t>> dev_slot_counts(n_layers, std::vector<std::size_t>(n_devs, 0u));
        std::vector<std::vector<std::size_t>> prot_counts(n_layers, std::vector<std::size_t>(n_devs, 0u));
        std::vector<std::vector<float>> init_priors(n_layers);
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            const auto& lw = checkpoint.layer(l);
            init_loc[l] = lw.expert_loc;
            init_priors[l] = lw.expert_prior;
            for (std::size_t d = 0; d < n_devs; ++d) {
                dev_slot_counts[l][d] = lw.gpu_experts[d].size();
                prot_counts[l][d] = checkpoint.gpu_protect_count(lw.gpu_experts[d].size());
            }
        }
        dc->tracker.init(n_layers, c.n_routed_experts, n_devs, init_loc, dev_slot_counts, prot_counts,
                         init_priors);
        dc->tracker.configure_policy(options.expert_cache_policy);
        if (const char* tpath = std::getenv("SHELF_DS41_CACHE_TRACE"); tpath != nullptr && tpath[0] != '\0') {
            dc->trace_fp = std::fopen(tpath, "w");
            if (dc->trace_fp != nullptr) {
                nlohmann::json meta = {
                    {"n_layers", n_layers},
                    {"n_experts", c.n_routed_experts},
                    {"n_devs", n_devs},
                    {"xfer_bytes", dc->layout.total_bytes},
                    {"dev_slots", dev_slot_counts},
                    {"protect", prot_counts},
                    {"init_loc", nlohmann::json::array()},
                    {"init_prior", init_priors},
                };
                for (std::uint32_t l = 0; l < n_layers; ++l) {
                    nlohmann::json larr = nlohmann::json::array();
                    for (std::uint32_t e = 0; e < c.n_routed_experts; ++e) {
                        larr.push_back({init_loc[l][e].device_slot, init_loc[l][e].expert_index});
                    }
                    meta["init_loc"].push_back(std::move(larr));
                }
                const std::string line = meta.dump() + "\n";
                std::fwrite(line.data(), 1u, line.size(), dc->trace_fp);
            }
        }
        for (std::size_t d = 0; d < n_devs; ++d) {
                auto ch = std::make_unique<DynCacheState::XferChannel>();
                ch->device_id = checkpoint.devices()[d];
                st = hip_check(hipSetDevice(ch->device_id), "hipSetDevice(xfer_init)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipStreamCreateWithFlags(&ch->stream, hipStreamNonBlocking),
                               "hipStreamCreate(xfer)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipEventCreateWithFlags(&ch->done_ev, hipEventDisableTiming),
                               "hipEventCreate(xfer)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                void* sraw = nullptr;
                st = hip_check(hipHostMalloc(&sraw, dc->layout.total_bytes, hipHostMallocDefault),
                               "hipHostMalloc(xfer)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                ch->staging = static_cast<std::uint8_t*>(sraw);
                dc->channels.push_back(std::move(ch));
            }
            st = hip_check(hipSetDevice(checkpoint.devices()[0]), "hipSetDevice(0_xfer)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            dc->start_worker();
            ex.dyn_cache_ = std::move(dc);
    }

    for (std::size_t d = 1; d < checkpoint.devices().size(); ++d) {
        PeerScratch ps{};
        ps.device_id = checkpoint.devices()[d];
        st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(peer)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipStreamCreateWithFlags(&ps.stream, hipStreamNonBlocking),
                       "hipStreamCreate(peer)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipEventCreateWithFlags(&ps.done_ev, hipEventDisableTiming),
                       "hipEventCreate(peer_done)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        std::size_t pbytes = 0;
        auto preq = [&](std::size_t cnt, std::size_t es) { pbytes += align_up(cnt * es); };
        preq(static_cast<std::size_t>(T) * H, 2u);
        preq(static_cast<std::size_t>(T) * H, 1u);
        preq(static_cast<std::size_t>(T) * (H / 32u + 1u), 1u);
        preq(static_cast<std::size_t>(T) * I, 2u);
        preq(static_cast<std::size_t>(T) * I, 2u);
        preq(static_cast<std::size_t>(T) * I, 2u);
        const std::size_t p_mid_slots = std::max<std::size_t>(T, max_mid_slots);
        preq(p_mid_slots * I, 1u);
        preq(p_mid_slots * (I / 32u + 1u), 1u);
        preq(static_cast<std::size_t>(T) * H, 4u);
        preq(T, sizeof(std::uint32_t));
        preq(T, sizeof(float));
        preq(meta_expert_cap, sizeof(GpuMxfp4ExpertDesc));
        preq(meta_job_cap, sizeof(GpuMxfp4Job));
        pbytes += align_up(4096u);
        void* praw = nullptr;
        st = hip_check(hipMalloc(&praw, pbytes), "hipMalloc(peer)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        ps.pool = static_cast<std::uint8_t*>(praw);
        ps.capacity = pbytes;
        std::size_t poff = 0;
        ps.x_bf16 = bump_alloc<std::uint16_t>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * H);
        ps.x_fp8 = bump_alloc<std::uint8_t>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * H);
        ps.x_scale = bump_alloc<std::uint8_t>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * (H / 32u + 1u));
        ps.gate_bf16 = bump_alloc<std::uint16_t>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * I);
        ps.up_bf16 = bump_alloc<std::uint16_t>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * I);
        ps.mid_bf16 = bump_alloc<std::uint16_t>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * I);
        ps.mid_fp8 = bump_alloc<std::uint8_t>(ps.pool, poff, ps.capacity, p_mid_slots * I);
        ps.mid_scale = bump_alloc<std::uint8_t>(ps.pool, poff, ps.capacity, p_mid_slots * (I / 32u + 1u));
        ps.out_f32 = bump_alloc<float>(ps.pool, poff, ps.capacity, static_cast<std::size_t>(T) * H);
        ps.tok_idx = bump_alloc<std::uint32_t>(ps.pool, poff, ps.capacity, T);
        ps.weights = bump_alloc<float>(ps.pool, poff, ps.capacity, T);
        ps.meta_experts = bump_alloc<GpuMxfp4ExpertDesc>(ps.pool, poff, ps.capacity, meta_expert_cap);
        ps.meta_jobs = bump_alloc<GpuMxfp4Job>(ps.pool, poff, ps.capacity, meta_job_cap);
        ps.meta_expert_cap = meta_expert_cap;
        ps.meta_job_cap = meta_job_cap;
        ps.host_out_f32 = bump_alloc<float>(ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
                                            static_cast<std::size_t>(T) * H);
        ps.h_tok_idx = bump_alloc<std::uint32_t>(
            ex.pinned_host_base_, hoff, ex.pinned_host_cap_, static_cast<std::size_t>(kMetaHostSlots) * T);
        ps.h_weights = bump_alloc<float>(
            ex.pinned_host_base_, hoff, ex.pinned_host_cap_, static_cast<std::size_t>(kMetaHostSlots) * T);
        ps.h_meta_experts = bump_alloc<GpuMxfp4ExpertDesc>(
            ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
            static_cast<std::size_t>(kMetaHostSlots) * meta_expert_cap);
        ps.h_meta_jobs = bump_alloc<GpuMxfp4Job>(
            ex.pinned_host_base_, hoff, ex.pinned_host_cap_,
            static_cast<std::size_t>(kMetaHostSlots) * meta_job_cap);
        ex.peers_.push_back(ps);
    }

    if (options.enable_stream_prefill && has_split_experts) {
        auto sp = std::make_unique<StreamPrefillState>();
        sp->layout = checkpoint.expert_slot_layout();
        sp->w1_codes_off = 0u;
        sp->w2_codes_off = sp->layout.w1_codes_bytes;
        sp->w3_codes_off = sp->w2_codes_off + sp->layout.w2_codes_bytes;
        sp->all_codes_bytes = sp->w3_codes_off + sp->layout.w3_codes_bytes;
        sp->w1_scales_off = align_up(sp->all_codes_bytes);
        sp->w2_scales_off = sp->w1_scales_off + sp->layout.w1_scales_bytes;
        sp->w3_scales_off = sp->w2_scales_off + sp->layout.w2_scales_bytes;
        sp->all_scales_bytes = (sp->w3_scales_off - sp->w1_scales_off) + sp->layout.w3_scales_bytes;
        sp->tok_idx_off = align_up(sp->w1_scales_off + sp->all_scales_bytes);
        sp->weights_off = sp->tok_idx_off + align_up(static_cast<std::size_t>(T) * sizeof(std::uint32_t));
        sp->stage_total_bytes = sp->weights_off + align_up(static_cast<std::size_t>(T) * sizeof(float));
        sp->max_stage_tokens = T;
        sp->primary_device_id = checkpoint.devices()[0];
        const std::size_t n_devs = checkpoint.devices().size();
        if (!phys_cpus.empty()) {
            sp->worker_cpus.reserve(n_devs);
            for (std::size_t d = 0; d < n_devs; ++d) {
                sp->worker_cpus.push_back(phys_cpus[phys_cpus.size() - 1u - (d % phys_cpus.size())]);
            }
        }
        for (std::size_t d = 0; d < n_devs; ++d) {
            auto ch = std::make_unique<StreamPrefillState::Channel>();
            ch->device_id = checkpoint.devices()[d];
            ch->comp_stream = (d == 0u) ? ex.stream0_ : ex.peers_[d - 1u].stream;
            st = hip_check(hipSetDevice(ch->device_id), "hipSetDevice(stream_init)", __FILE__, __LINE__);
            if (!st.ok()) {
                (void)sp->shutdown();
                return st;
            }
            st = hip_check(hipStreamCreateWithFlags(&ch->copy_stream, hipStreamNonBlocking),
                           "hipStreamCreate(stream_copy)", __FILE__, __LINE__);
            if (!st.ok()) {
                sp->channels.push_back(std::move(ch));
                (void)sp->shutdown();
                return st;
            }
            for (int s = 0; s < StreamPrefillState::kStreamSlots; ++s) {
                void* hraw_s = nullptr;
                hipError_t herr = hipHostMalloc(&hraw_s, sp->stage_total_bytes, hipHostMallocWriteCombined);
                if (herr != hipSuccess) {
                    herr = hipHostMalloc(&hraw_s, sp->stage_total_bytes, hipHostMallocDefault);
                }
                st = hip_check(herr, "hipHostMalloc(stream_stage)", __FILE__, __LINE__);
                if (!st.ok()) {
                    sp->channels.push_back(std::move(ch));
                    (void)sp->shutdown();
                    return st;
                }
                ch->h_stage[s] = static_cast<std::uint8_t*>(hraw_s);
                void* draw_s = nullptr;
                st = hip_check(hipMalloc(&draw_s, sp->stage_total_bytes),
                               "hipMalloc(stream_stage)", __FILE__, __LINE__);
                if (!st.ok()) {
                    sp->channels.push_back(std::move(ch));
                    (void)sp->shutdown();
                    return st;
                }
                ch->d_stage[s] = static_cast<std::uint8_t*>(draw_s);
                st = hip_check(hipEventCreateWithFlags(&ch->copy_done[s], hipEventDisableTiming),
                               "hipEventCreate(stream_copy)", __FILE__, __LINE__);
                if (!st.ok()) {
                    sp->channels.push_back(std::move(ch));
                    (void)sp->shutdown();
                    return st;
                }
                st = hip_check(hipEventCreateWithFlags(&ch->comp_done[s], hipEventDisableTiming),
                               "hipEventCreate(stream_comp)", __FILE__, __LINE__);
                if (!st.ok()) {
                    sp->channels.push_back(std::move(ch));
                    (void)sp->shutdown();
                    return st;
                }
            }
            sp->channels.push_back(std::move(ch));
        }
        st = hip_check(hipSetDevice(checkpoint.devices()[0]), "hipSetDevice(0_stream_init)", __FILE__, __LINE__);
        if (!st.ok()) {
            (void)sp->shutdown();
            return st;
        }
        sp->start_workers();
        ex.stream_prefill_ = std::move(sp);
    }
    const double init_stream_ratio = (n_devs_init >= 3u) ? 160.0 : 56.0;
    ex.stream_dev_cost_ratio_.assign(std::max<std::size_t>(1u, n_devs_init), init_stream_ratio);

    st = ex.reset();
    if (!st.ok()) return st;
    return ex;
}

Status Executor::reset() {
    if (ckpt_ != nullptr) {
        (void)ckpt_->engram().wait_prefetch();
    }
    drain_dynamic_cache();
    pos_ = 0u;
    gpu_tokens_.clear();
    gpu_kv_valid_len_ = 0u;
    gpu_kv_clean_ = true;
    ++gpu_kv_gen_;
    stat_prefix_save_hint_ms_ = 0.0;
    stat_prefix_save_prompt_ms_ = 0.0;
    stat_prefix_save_final_ms_ = 0.0;
    stat_prefix_d2h_bytes_ = 0u;
    stat_prefix_h2d_bytes_ = 0u;
    stat_prefix_reused_rows_ = 0u;
    stat_prefix_saved_rows_ = 0u;
    stat_prefix_gpu_reused_rows_ = 0u;
    stat_prefix_save_count_ = 0u;
    stat_gpu_routes_ = 0u;
    std::fill(stat_gpu_dev_routes_.begin(), stat_gpu_dev_routes_.end(), 0u);
    stat_cpu_routes_ = 0u;
    stat_stream_routes_ = 0u;
    stat_cache_promotes_ = 0u;
    if (dyn_cache_) dyn_cache_->tracker.reset_stats();
    stat_engram_ms_ = 0.0;
    prof_engram_gpu_ms_ = 0.0;
    prof_mhc_ms_ = 0.0;
    prof_attn_ms_ = 0.0;
    prof_router_shared_ms_ = 0.0;
    prof_moe_gpu_ms_ = 0.0;
    prof_moe_cpu_ms_ = 0.0;
    prof_head_ms_ = 0.0;
    prof_dspark_ms_ = 0.0;
    prof_verify_ms_ = 0.0;
    prof_commit_ms_ = 0.0;
    std::memset(stat_verify_w_rounds_, 0, sizeof(stat_verify_w_rounds_));
    stat_graph_captures_ = 0u;
    stat_graph_launches_ = 0u;
    stat_graph_fallbacks_ = 0u;
    stat_graph_build_ms_ = 0.0;
    std::memset(stat_verify_w_rows_, 0, sizeof(stat_verify_w_rows_));
    std::memset(stat_verify_w_accepted_, 0, sizeof(stat_verify_w_accepted_));
    std::memset(stat_verify_w_committed_, 0, sizeof(stat_verify_w_committed_));
    std::memset(stat_verify_w_ms_, 0, sizeof(stat_verify_w_ms_));
    stat_moe_calls_batched_ = 0;
    stat_moe_calls_grouped_ = 0;
    stat_moe_calls_wmma_ = 0;
    std::memset(stat_moe_group_tok_hist_, 0, sizeof(stat_moe_group_tok_hist_));
    stat_moe_unique_experts_sum_ = 0;
    stat_moe_gpu_calls_ = 0;
    stat_wait_router_ms_ = 0.0;
    stat_wait_router_busy_ = 0;
    stat_wait_xd2h_ms_ = 0.0;
    stat_wait_xd2h_busy_ = 0;
    stat_wait_peer_ms_ = 0.0;
    stat_wait_peer_busy_ = 0;
    stat_host_merge_ms_ = 0.0;
    stat_h2d_merge_ms_ = 0.0;
    stat_wait_verify_id_ms_ = 0.0;
    stat_wait_verify_id_busy_ = 0;
    stat_peer_prelaunch_calls_ = 0;
    stat_peer_done_ev_records_ = 0;
    stat_peer_pipeline_merges_ = 0;
    stat_hp_seq_calls_ = 0;
    stat_hp_grp_calls_ = 0;
    stat_hp_q85_calls_ = 0;
    std::memset(stat_moe_phase_fp8_calls_, 0, sizeof(stat_moe_phase_fp8_calls_));
    std::memset(stat_moe_phase_hp4_calls_, 0, sizeof(stat_moe_phase_hp4_calls_));
    std::memset(stat_moe_phase_hp5_calls_, 0, sizeof(stat_moe_phase_hp5_calls_));
    std::memset(stat_moe_phase_hp_fallback_, 0, sizeof(stat_moe_phase_hp_fallback_));
    std::memset(stat_moe_phase_q85_wmma_calls_, 0, sizeof(stat_moe_phase_q85_wmma_calls_));
    std::memset(stat_moe_dev_hp_calls_, 0, sizeof(stat_moe_dev_hp_calls_));
    prof_verify_mhc_ms_ = 0.0;
    prof_verify_attn_ms_ = 0.0;
    prof_verify_router_ms_ = 0.0;
    prof_verify_moe_cpu_ms_ = 0.0;
    prof_verify_moe_gpu_ms_ = 0.0;
    prof_verify_head_ms_ = 0.0;
    prof_idx_score_ms_ = 0.0;
    prof_idx_cand_ms_ = 0.0;
    prof_idx_topk_ms_ = 0.0;
    prof_sparse_attn_ms_ = 0.0;
    prof_idx_score_calls_ = 0u;
    prof_idx_topk_calls_ = 0u;
    prof_idx_topk_large_ = 0u;
    prof_idx_comp_len_sum_ = 0u;
    std::memset(prof_idx_tile_hist_, 0, sizeof(prof_idx_tile_hist_));
    stat_spec_rounds_ = 0;
    stat_spec_proposed_ = 0;
    stat_spec_accepted_ = 0;
    stat_dspark_proposed_ = 0;
    stat_dspark_accepted_ = 0;
    stat_dspark_conf_stops_ = 0;
    stat_dspark_rem_limited_ = 0;
    stat_dspark_draft_calls_ = 0;
    std::memset(stat_dspark_len_hist_, 0, sizeof(stat_dspark_len_hist_));
    std::memset(stat_dspark_conf_stop_hist_, 0, sizeof(stat_dspark_conf_stop_hist_));
    std::memset(stat_dspark_pos_proposed_, 0, sizeof(stat_dspark_pos_proposed_));
    std::memset(stat_dspark_pos_verified_, 0, sizeof(stat_dspark_pos_verified_));
    std::memset(stat_dspark_pos_accepted_, 0, sizeof(stat_dspark_pos_accepted_));
    std::memset(stat_dspark_pos_rejected_, 0, sizeof(stat_dspark_pos_rejected_));
    stat_dspark_adaptive_switches_ = 0;
    stat_dspark_adaptive_k_sum_ = 0;
    stat_dspark_gpu_routes_ = 0;
    stat_dspark_cpu_routes_ = 0;
    stat_verify_rows_ = 0;
    stat_committed_tokens_ = 0;
    stat_logits_d2h_bytes_ = 0;
    stat_logits_d2h_syncs_ = 0;
    stat_ngram_direct_hits_ = 0;
    stat_ngram_tail_hits_ = 0;
    stat_ngram_dspark_skipped_ = 0;
    stat_ngram_proposed_ = 0;
    stat_ngram_accepted_ = 0;
    ckpt_->engram().reset_sequence();
    ckpt_->engram().reset_io_stats();
    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (dspark_buf_base_ != nullptr) {
        st = hip_check(hipMemsetAsync(dspark_buf_base_, 0, dspark_buf_cap_, stream0_),
                       "hipMemsetAsync(dspark)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    return hip_check(hipMemsetAsync(kv_base_, 0, kv_cap_, stream0_), "hipMemsetAsync(kv)", __FILE__, __LINE__);
}

void Executor::poll_dynamic_cache() {
    if (!dyn_cache_) return;
    auto& dc = *dyn_cache_;
    for (std::size_t d = 0; d < dc.channels.size(); ++d) {
        auto& ch = *dc.channels[d];
        const int st = ch.state.load(std::memory_order_acquire);
        if (st == 2) {
            if (hipEventQuery(ch.done_ev) == hipSuccess) {
                dc.tracker.complete_promote(d, ch.layer, ch.slot_idx, ch.new_expert,
                                            dc.layout.total_bytes, ch.xfer_us);
                ch.state.store(0, std::memory_order_release);
                ++stat_cache_promotes_;
            }
        } else if (st == 3) {
            dc.tracker.fail_promote(d, ch.layer, ch.slot_idx, ch.new_expert, ch.victim_expert);
            ch.state.store(0, std::memory_order_release);
        }
    }
}

void Executor::drain_dynamic_cache() {
    if (!dyn_cache_) return;
    auto& dc = *dyn_cache_;
    for (std::size_t d = 0; d < dc.channels.size(); ++d) {
        auto& ch = *dc.channels[d];
        while (ch.state.load(std::memory_order_acquire) == 1) {
            std::this_thread::yield();
        }
        const int st = ch.state.load(std::memory_order_acquire);
        if (st == 2) {
            (void)hipSetDevice(ch.device_id);
            if (hipEventSynchronize(ch.done_ev) == hipSuccess) {
                dc.tracker.complete_promote(d, ch.layer, ch.slot_idx, ch.new_expert,
                                            dc.layout.total_bytes, ch.xfer_us);
                ++stat_cache_promotes_;
            } else {
                dc.tracker.fail_promote(d, ch.layer, ch.slot_idx, ch.new_expert, ch.victim_expert);
            }
            ch.state.store(0, std::memory_order_release);
        } else if (st == 3) {
            dc.tracker.fail_promote(d, ch.layer, ch.slot_idx, ch.new_expert, ch.victim_expert);
            ch.state.store(0, std::memory_order_release);
        }
    }
    if (ckpt_ != nullptr && !ckpt_->devices().empty()) {
        (void)hipSetDevice(ckpt_->devices()[0]);
    }
}

void Executor::maybe_promote_expert(std::uint32_t layer_idx, bool is_prefill,
                                    std::uint32_t tokens) {
    if (!dyn_cache_ || cpu_routes_.empty()) return;
    auto& dc = *dyn_cache_;
    const auto& lw = ckpt_->layer(layer_idx);
    const std::size_t n_devs = dc.channels.size();

    std::vector<bool> dev_free(n_devs, false);
    bool any_free = false;
    for (std::size_t d = 0u; d < n_devs; ++d) {
        if (!lw.gpu_experts[d].empty() && dc.channels[d]->state.load(std::memory_order_acquire) == 0) {
            dev_free[d] = true;
            any_free = true;
        }
    }
    if (!any_free) return;

    std::vector<std::uint32_t> cands;
    cands.reserve(cpu_routes_.size());
    for (const auto& rt : cpu_routes_) cands.push_back(rt.expert);

    const PromoteDecision dec = dc.tracker.select_promote(
        layer_idx, is_prefill, cands, dev_free, dc.layout.total_bytes,
        dc.tracker.active_policy(), tokens);
    if (!dec.valid) return;

    dc.tracker.reserve_promote(layer_idx, dec, dc.layout.total_bytes);
    auto& ch = *dc.channels[dec.dev];
    ch.layer = layer_idx;
    ch.slot_idx = dec.slot;
    ch.new_expert = dec.new_expert;
    ch.victim_expert = dec.victim_expert;
    ch.xfer_us = 0.0;
    ch.dst_gpu_base = lw.gpu_experts[dec.dev][dec.slot].slot_base;
    ch.host_src = lw.host_experts[dec.new_expert];
    {
        std::lock_guard<std::mutex> lk(dc.mu);
        ch.state.store(1, std::memory_order_release);
    }
    dc.cv.notify_one();
}

Status Executor::emit_shared_expert(std::uint32_t layer_idx, std::uint32_t tokens) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->layer(layer_idx);
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::size_t elem_th = static_cast<std::size_t>(tokens) * H;
    const bool shared_fp8 =
        (lw.shared_w1.dtype == TensorDType::F8_E4M3 && lw.shared_w3.dtype == TensorDType::F8_E4M3);
    std::uint8_t* mid_fp8_buf = d_scratch_fp8_ + elem_th;
    std::uint8_t* mid_sc_buf = d_scratch_scale_ + static_cast<std::size_t>(tokens) * (H >> 5);
    Status st = Status::make_ok();
    if (shared_fp8) {
        st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, tokens, H, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.shared_w1, d_scratch_fp8_, d_scratch_scale_, d_sh_gate_, tokens,
                                    stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.shared_w3, d_scratch_fp8_, d_scratch_scale_, d_sh_up_, tokens,
                                    stream0_);
        if (!st.ok()) return st;
    } else {
        st = launch_linear(lw.shared_w1, d_x_, d_scratch_fp8_, d_scratch_scale_, d_sh_gate_, tokens,
                           stream0_);
        if (!st.ok()) return st;
        st = launch_linear(lw.shared_w3, d_x_, d_scratch_fp8_, d_scratch_scale_, d_sh_up_, tokens,
                           stream0_);
        if (!st.ok()) return st;
    }
    st = launch_swiglu_clamped(d_sh_gate_, d_sh_up_, d_sh_mid_, tokens, I, c.swiglu_limit, 1.0f, stream0_);
    if (!st.ok()) return st;
    st = launch_linear(lw.shared_w2, d_sh_mid_, mid_fp8_buf, mid_sc_buf, d_sh_out_, tokens, stream0_);
    if (!st.ok()) return st;
    return hip_check(hipMemsetAsync(d_moe_out_f32_, 0, elem_th * sizeof(float), stream0_),
                     "hipMemsetAsync(moe_out)", __FILE__, __LINE__);
}

Status Executor::emit_decode_shared(std::uint32_t layer_idx) {
    return emit_shared_expert(layer_idx, 1u);
}

Status Executor::emit_dspark_pre_moe(std::uint32_t ml, std::uint16_t* cur_h, std::uint16_t* alt_h,
                                     float* cur_pre, float* nxt_pre, const std::uint32_t* d_pos) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->dspark().layers[ml];
    const std::uint32_t B = c.dspark_block_size;
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HC = c.hc_mult;
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t NH = c.num_attention_heads;
    const std::uint32_t RD = c.qk_rope_head_dim;
    const std::uint32_t o_group_in = (NH * HD) / c.o_groups;
    RopeParams rp{};
    rp.theta = c.rope_theta;
    rp.yarn_factor = 1.0f;
    rp.yarn_orig_len = 0u;

    Status st = launch_mhc_mix(cur_h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, nxt_pre,
                               d_post_, d_comb_, d_mhc_scratch_, B, HC, H, c.hc_sinkhorn_iters,
                               c.rms_norm_eps, c.hc_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_mhc_pre_norm(cur_h, cur_pre, lw.attn_norm, d_x_, B, HC, H, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;
    if (lw.wq_a.dtype == TensorDType::F8_E4M3 && lw.wkv.dtype == TensorDType::F8_E4M3) {
        st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, B, H, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.wq_a, d_scratch_fp8_, d_scratch_scale_, d_qr_, B, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.wkv, d_scratch_fp8_, d_scratch_scale_, d_kv_, B, stream0_);
        if (!st.ok()) return st;
    } else {
        st = launch_linear(lw.wq_a, d_x_, d_scratch_fp8_, d_scratch_scale_, d_qr_, B, stream0_);
        if (!st.ok()) return st;
        st = launch_linear(lw.wkv, d_x_, d_scratch_fp8_, d_scratch_scale_, d_kv_, B, stream0_);
        if (!st.ok()) return st;
    }
    st = launch_rmsnorm(d_qr_, lw.q_norm, d_qr_, B, c.q_lora_rank, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_linear(lw.wq_b, d_qr_, d_scratch_fp8_, d_scratch_scale_, d_q_, B, stream0_);
    if (!st.ok()) return st;
    st = launch_rope_tail(d_q_, B, NH, HD, RD, 0u, 1u, false, rp, stream0_, d_pos, 0u);
    if (!st.ok()) return st;
    st = launch_rmsnorm(d_kv_, lw.kv_norm, d_kv_, B, HD, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_rope_tail(d_kv_, B, 1u, HD, RD, 0u, 1u, false, rp, stream0_, d_pos, 0u);
    if (!st.ok()) return st;
    st = launch_act_quant_fp8_32_inplace(d_kv_, B, HD, stream0_);
    if (!st.ok()) return st;
    st = launch_sparse_attn(d_q_, d_dspark_win_kv_[ml], nullptr, lw.attn_sink, nullptr, d_o_,
                            B, 0u, c.sliding_window, c.sliding_window, false, 0u, 0u,
                            NH, HD, stream0_, d_pos, 0u, d_kv_, true);
    if (!st.ok()) return st;
    st = launch_rope_tail(d_o_, B, NH, HD, RD, 0u, 1u, true, rp, stream0_, d_pos, 0u);
    if (!st.ok()) return st;
    if (lw.wo_a.dtype != TensorDType::F8_E4M3) {
        st = launch_act_quant_fp8_32_inplace(d_o_, B, NH * HD, stream0_);
        if (!st.ok()) return st;
    }
    st = launch_grouped_wo_a(lw.wo_a, d_o_, d_scratch_fp8_, d_scratch_scale_, d_oa_, B,
                             c.o_groups, c.o_lora_rank, o_group_in, stream0_);
    if (!st.ok()) return st;
    st = launch_linear(lw.wo_b, d_oa_, d_scratch_fp8_, d_scratch_scale_, d_sub_out_, B, stream0_);
    if (!st.ok()) return st;
    st = launch_mhc_post(d_sub_out_, cur_h, d_post_, d_comb_, alt_h, B, HC, H, stream0_);
    if (!st.ok()) return st;
    st = launch_mhc_mix(alt_h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, cur_pre, d_post_,
                        d_comb_, d_mhc_scratch_, B, HC, H, c.hc_sinkhorn_iters,
                        c.rms_norm_eps, c.hc_eps, stream0_);
    if (!st.ok()) return st;
    return launch_mhc_pre_norm(alt_h, nxt_pre, lw.ffn_norm, d_x_, B, HC, H, c.rms_norm_eps, stream0_);
}

Status Executor::emit_dspark_shared(std::uint32_t ml, std::uint32_t tokens) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->dspark().layers[ml];
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::size_t elem_th = static_cast<std::size_t>(tokens) * H;
    const bool shared_fp8 =
        (lw.shared_w1.dtype == TensorDType::F8_E4M3 && lw.shared_w3.dtype == TensorDType::F8_E4M3);
    std::uint8_t* mid_fp8_buf = d_scratch_fp8_ + elem_th;
    std::uint8_t* mid_sc_buf = d_scratch_scale_ + static_cast<std::size_t>(tokens) * (H >> 5);
    Status st = Status::make_ok();
    if (shared_fp8) {
        st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, tokens, H, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.shared_w1, d_scratch_fp8_, d_scratch_scale_, d_sh_gate_,
                                    tokens, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.shared_w3, d_scratch_fp8_, d_scratch_scale_, d_sh_up_,
                                    tokens, stream0_);
        if (!st.ok()) return st;
    } else {
        st = launch_linear(lw.shared_w1, d_x_, d_scratch_fp8_, d_scratch_scale_, d_sh_gate_,
                           tokens, stream0_);
        if (!st.ok()) return st;
        st = launch_linear(lw.shared_w3, d_x_, d_scratch_fp8_, d_scratch_scale_, d_sh_up_,
                           tokens, stream0_);
        if (!st.ok()) return st;
    }
    st = launch_swiglu_clamped(d_sh_gate_, d_sh_up_, d_sh_mid_, tokens, I, c.swiglu_limit, 1.0f,
                               stream0_);
    if (!st.ok()) return st;
    if (shared_fp8 && lw.shared_w2.dtype == TensorDType::F8_E4M3) {
        st = launch_act_quant_fp8_32(d_sh_mid_, mid_fp8_buf, mid_sc_buf, tokens, I, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.shared_w2, mid_fp8_buf, mid_sc_buf, d_sh_out_,
                                    tokens, stream0_);
        if (!st.ok()) return st;
    } else {
        st = launch_linear(lw.shared_w2, d_sh_mid_, d_scratch_fp8_, d_scratch_scale_, d_sh_out_,
                           tokens, stream0_);
        if (!st.ok()) return st;
        st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, tokens, H, stream0_);
        if (!st.ok()) return st;
    }
    return hip_check(hipMemsetAsync(d_moe_out_f32_, 0, elem_th * sizeof(float), stream0_),
                     "hipMemsetAsync(ds_moe_out)", __FILE__, __LINE__);
}

Status Executor::emit_decode_pre_moe(std::uint32_t l, std::uint8_t*& shared_comp_kv,
                                     std::uint8_t*& shared_idx_k, bool& has_candidates) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->layer(l);
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HC = c.hc_mult;
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t NH = c.num_attention_heads;
    const std::uint32_t RD = c.qk_rope_head_dim;
    const std::uint32_t o_group_in = (NH * HD) / c.o_groups;
    const std::uint32_t ratio = c.compress_ratios[l];
    const std::uint32_t topk = c.num_experts_per_tok;

    Status st = launch_mhc_mix(d_h_, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, d_next_pre_,
                               d_post_, d_comb_, d_mhc_scratch_, 1u, HC, H, c.hc_sinkhorn_iters,
                               c.rms_norm_eps, c.hc_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_mhc_pre_norm(d_h_, d_pre_, lw.attn_norm, d_x_, 1u, HC, H, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;

    RopeParams rp{};
    if (ratio > 0u) {
        rp.theta = c.compress_rope_theta;
        rp.yarn_factor = c.yarn_factor;
        rp.yarn_orig_len = c.yarn_original_max_pos;
        rp.yarn_beta_fast = c.yarn_beta_fast;
        rp.yarn_beta_slow = c.yarn_beta_slow;
    } else {
        rp.theta = c.rope_theta;
        rp.yarn_factor = 1.0f;
        rp.yarn_orig_len = 0u;
    }

    if (lw.wq_a.dtype == TensorDType::F8_E4M3 && lw.wkv.dtype == TensorDType::F8_E4M3) {
        st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, 1u, H, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.wq_a, d_scratch_fp8_, d_scratch_scale_, d_qr_, 1u, stream0_);
        if (!st.ok()) return st;
        st = launch_linear_prequant(lw.wkv, d_scratch_fp8_, d_scratch_scale_, d_kv_, 1u, stream0_);
        if (!st.ok()) return st;
    } else {
        st = launch_linear(lw.wq_a, d_x_, d_scratch_fp8_, d_scratch_scale_, d_qr_, 1u, stream0_);
        if (!st.ok()) return st;
        st = launch_linear(lw.wkv, d_x_, d_scratch_fp8_, d_scratch_scale_, d_kv_, 1u, stream0_);
        if (!st.ok()) return st;
    }
    st = launch_rmsnorm(d_qr_, lw.q_norm, d_qr_, 1u, c.q_lora_rank, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_linear(lw.wq_b, d_qr_, d_scratch_fp8_, d_scratch_scale_, d_q_, 1u, stream0_);
    if (!st.ok()) return st;
    st = launch_rope_tail(d_q_, 1u, NH, HD, RD, 0u, 1u, false, rp, stream0_, d_decode_pos_, 0u);
    if (!st.ok()) return st;

    st = launch_rmsnorm(d_kv_, lw.kv_norm, d_kv_, 1u, HD, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_rope_tail(d_kv_, 1u, 1u, HD, RD, 0u, 1u, false, rp, stream0_, d_decode_pos_, 0u);
    if (!st.ok()) return st;
    if (kv_v41_) {
        st = launch_kv_quant_fp8_32_pack(d_kv_, d_kv_packed_, 1u, HD, win_row_bytes_, stream0_);
        if (!st.ok()) return st;
        st = launch_window_kv_store_bytes(d_kv_packed_, d_win_kv_[l], 1u, 0u, c.sliding_window,
                                          win_row_bytes_, stream0_, d_decode_pos_);
        if (!st.ok()) return st;
    } else {
        st = launch_act_quant_fp8_32_inplace(d_kv_, 1u, HD, stream0_);
        if (!st.ok()) return st;
        st = launch_window_kv_store(d_kv_, reinterpret_cast<std::uint16_t*>(d_win_kv_[l]), 1u, 0u,
                                    c.sliding_window, HD, stream0_, d_decode_pos_);
        if (!st.ok()) return st;
    }

    if (ratio > 0u) {
        const std::uint32_t max_comp_len = std::max<std::uint32_t>(1u, opt_.max_seq_len / ratio);
        if (lw.has_compressor) {
            shared_comp_kv = d_comp_kv_cache_[l];
            if (ratio == 1u) {
                DevLinear wkv_lin{lw.comp_wkv, nullptr, HD, H, TensorDType::BF16};
                st = launch_linear(wkv_lin, d_x_, d_scratch_fp8_, d_scratch_scale_, d_latent_, 1u, stream0_);
                if (!st.ok()) return st;
                st = launch_rmsnorm(d_latent_, lw.comp_norm, d_latent_, 1u, HD, c.rms_norm_eps, stream0_);
                if (!st.ok()) return st;
            } else {
                st = launch_linear_bf16_w_f32_to_f32(d_x_, static_cast<const float*>(lw.comp_wkv),
                                                     d_comp_kv_f32_, 1u, HD, H, stream0_);
                if (!st.ok()) return st;
                st = launch_linear_bf16_w_f32_to_f32(d_x_, lw.comp_wgate, d_comp_sc_f32_, 1u, HD, H, stream0_);
                if (!st.ok()) return st;
                st = launch_compressor_pool_r2(d_comp_kv_f32_, d_comp_sc_f32_, d_comp_kv_state_[l],
                                               d_comp_sc_state_[l], lw.comp_norm, d_latent_, 1u, 0u,
                                               HD, c.rms_norm_eps, stream0_, d_decode_pos_);
                if (!st.ok()) return st;
            }
        }

        if (lw.has_indexer) {
            if (lw.owns_index_k) {
                shared_idx_k = d_idx_k_cache_[l];
                if (lw.has_compressor) {
                    DevLinear wk_lin{lw.idx_wk, nullptr, c.index_head_dim, HD, TensorDType::BF16};
                    st = launch_linear(wk_lin, d_latent_, d_scratch_fp8_, d_scratch_scale_, d_ik_, 1u, stream0_);
                    if (!st.ok()) return st;
                    st = launch_rmsnorm(d_ik_, lw.idx_k_norm, d_ik_, 1u, c.index_head_dim,
                                        c.rms_norm_eps, stream0_);
                    if (!st.ok()) return st;
                    st = launch_rope_tail(d_ik_, 1u, 1u, c.index_head_dim, RD, 0u, ratio, false, rp,
                                          stream0_, d_decode_pos_, ratio);
                    if (!st.ok()) return st;
                    if (kv_v41_) {
                        st = launch_kv_quant_fp4_pack(d_ik_, d_idx_k_cache_[l], 1u, c.index_head_dim,
                                                      idx_k_row_bytes_, 32u, false, stream0_,
                                                      d_decode_pos_, ratio);
                        if (!st.ok()) return st;
                    } else {
                        st = launch_fp4_roundtrip_inplace(d_ik_, 1u, c.index_head_dim, 32u, false, stream0_);
                        if (!st.ok()) return st;
                        st = launch_store_comp_slice_decode(
                            d_ik_, reinterpret_cast<std::uint16_t*>(d_idx_k_cache_[l]), d_decode_pos_,
                            ratio, c.index_head_dim, stream0_);
                        if (!st.ok()) return st;
                    }
                }
            }

            st = launch_linear(lw.idx_wq_b, d_qr_, d_scratch_fp8_, d_scratch_scale_, d_iq_, 1u, stream0_);
            if (!st.ok()) return st;
            st = launch_rope_tail(d_iq_, 1u, c.index_n_heads, c.index_head_dim, RD, 0u, 1u, false,
                                  rp, stream0_, d_decode_pos_, 0u);
            if (!st.ok()) return st;
            st = launch_fp4_roundtrip_inplace(d_iq_, 1u, c.index_n_heads * c.index_head_dim, 32u,
                                              false, stream0_);
            if (!st.ok()) return st;
            DevLinear wp_lin{lw.idx_weights_proj, nullptr, c.index_n_heads, H, TensorDType::BF16};
            st = launch_linear(wp_lin, d_x_, d_scratch_fp8_, d_scratch_scale_, d_iw_, 1u, stream0_);
            if (!st.ok()) return st;

            const bool is_cand_src = (c.candidate_source_layer_id >= 0 &&
                                      static_cast<std::uint32_t>(c.candidate_source_layer_id) == l);
            const bool uses_cand = (c.candidate_source_layer_id >= 0 &&
                                    static_cast<std::uint32_t>(c.candidate_source_layer_id) < l &&
                                    has_candidates);
            const std::uint32_t cand_blk = std::max(1u, c.candidate_block_size);

            const bool use_idx_small = (opt_.index_small_opt != 0u);
            st = launch_index_score(d_iq_, shared_idx_k, kv_v41_, idx_k_row_bytes_, d_iw_,
                                    uses_cand ? d_cand_mask_ : nullptr, cand_blk, cand_words_stride_,
                                    d_idx_scores_, 1u, 0u, ratio, max_comp_len, c.index_n_heads,
                                    c.index_head_dim, stream0_, d_decode_pos_, false, use_idx_small);
            if (!st.ok()) return st;
            if (is_cand_src) {
                st = launch_select_candidate_blocks(d_idx_scores_, d_cand_mask_, cand_words_stride_,
                                                    1u, 0u, ratio, max_comp_len, cand_blk,
                                                    c.candidate_topk_blocks, stream0_, d_decode_pos_);
                if (!st.ok()) return st;
                has_candidates = true;
            }
            st = launch_index_topk(d_idx_scores_, d_topk_idxs_, 1u, 0u, ratio, max_comp_len,
                                   c.index_topk, c.sliding_window, stream0_, d_decode_pos_,
                                   use_idx_small);
            if (!st.ok()) return st;
        }

        if (lw.has_compressor) {
            st = launch_rope_tail(d_latent_, 1u, 1u, HD, RD, 0u, ratio, false, rp, stream0_,
                                  d_decode_pos_, ratio);
            if (!st.ok()) return st;
            if (kv_v41_) {
                st = launch_kv_quant_fp4_pack(d_latent_, d_comp_kv_cache_[l], 1u, HD, comp_row_bytes_,
                                              16u, true, stream0_, d_decode_pos_, ratio);
                if (!st.ok()) return st;
            } else {
                st = launch_fp4_roundtrip_inplace(d_latent_, 1u, HD, 16u, true, stream0_);
                if (!st.ok()) return st;
                st = launch_store_comp_slice_decode(
                    d_latent_, reinterpret_cast<std::uint16_t*>(d_comp_kv_cache_[l]), d_decode_pos_,
                    ratio, HD, stream0_);
                if (!st.ok()) return st;
            }
        }
    }

    if (kv_v41_) {
        st = launch_sparse_attn_v41(d_q_, d_win_kv_[l], win_row_bytes_,
                                    ratio > 0u ? shared_comp_kv : nullptr, comp_row_bytes_,
                                    lw.attn_sink, ratio > 0u ? d_topk_idxs_ : nullptr, d_o_, 1u, 0u,
                                    c.sliding_window, c.sliding_window, false,
                                    ratio > 0u ? c.index_topk : 0u, c.sliding_window, NH, HD,
                                    stream0_, d_decode_pos_, ratio, nullptr, false,
                                    opt_.attn_kv_share != 0u, d_sa_split_out_, d_sa_split_ml_);
    } else {
        st = launch_sparse_attn(d_q_, reinterpret_cast<const std::uint16_t*>(d_win_kv_[l]),
                                ratio > 0u ? reinterpret_cast<const std::uint16_t*>(shared_comp_kv) : nullptr,
                                lw.attn_sink, ratio > 0u ? d_topk_idxs_ : nullptr, d_o_, 1u, 0u,
                                c.sliding_window, c.sliding_window, false,
                                ratio > 0u ? c.index_topk : 0u, c.sliding_window, NH, HD, stream0_,
                                d_decode_pos_, ratio);
    }
    if (!st.ok()) return st;
    st = launch_rope_tail(d_o_, 1u, NH, HD, RD, 0u, 1u, true, rp, stream0_, d_decode_pos_, 0u);
    if (!st.ok()) return st;
    if (lw.wo_a.dtype != TensorDType::F8_E4M3) {
        st = launch_act_quant_fp8_32_inplace(d_o_, 1u, NH * HD, stream0_);
        if (!st.ok()) return st;
    }
    st = launch_grouped_wo_a(lw.wo_a, d_o_, d_scratch_fp8_, d_scratch_scale_, d_oa_, 1u,
                             c.o_groups, c.o_lora_rank, o_group_in, stream0_);
    if (!st.ok()) return st;
    st = launch_linear(lw.wo_b, d_oa_, d_scratch_fp8_, d_scratch_scale_, d_sub_out_, 1u, stream0_);
    if (!st.ok()) return st;

    st = launch_mhc_post(d_sub_out_, d_h_, d_post_, d_comb_, d_h_alt_, 1u, HC, H, stream0_);
    if (!st.ok()) return st;
    st = launch_mhc_mix(d_h_alt_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, d_pre_, d_post_,
                        d_comb_, d_mhc_scratch_, 1u, HC, H, c.hc_sinkhorn_iters, c.rms_norm_eps,
                        c.hc_eps, stream0_);
    if (!st.ok()) return st;
    st = launch_mhc_pre_norm(d_h_alt_, d_next_pre_, lw.ffn_norm, d_x_, 1u, HC, H, c.rms_norm_eps,
                             stream0_);
    if (!st.ok()) return st;

    return launch_moe_router(d_x_, lw.gate_weight, lw.gate_weight_dtype, lw.gate_bias,
                             d_router_scores_, d_route_ids_, d_route_weights_, 1u, H,
                             c.n_routed_experts, topk, c.norm_topk_prob, c.routed_scaling_factor,
                             stream0_);
}

Status Executor::run_layer_moe(std::uint32_t layer_idx, std::uint32_t tokens,
                               const std::uint16_t* cur_h, std::uint16_t* alt_h,
                               MoePhase moe_phase) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->layer(layer_idx);
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::uint32_t topk = c.num_experts_per_tok;

    const auto t_rs0 = std::chrono::steady_clock::now();
    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::size_t total_routes = static_cast<std::size_t>(tokens) * topk;
    const std::size_t elem_th = static_cast<std::size_t>(tokens) * H;
    const bool async_x_d2h =
        ((tokens >= 16u || (opt_.verify_async_d2h && tokens >= 2u)) &&
         d2h_stream_ != nullptr && x_ready_ev_ != nullptr &&
         x_d2h_done_ev_ != nullptr);

    if (async_x_d2h) {
        st = hip_check(hipEventRecord(x_ready_ev_, stream0_), "hipEventRecord(x_ready)",
                       __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipStreamWaitEvent(d2h_stream_, x_ready_ev_, 0),
                       "hipStreamWaitEvent(d2h)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipMemcpyAsync(h_moe_in_bf16_, d_x_,
                                      elem_th * sizeof(std::uint16_t),
                                      hipMemcpyDeviceToHost, d2h_stream_),
                       "hipMemcpyAsync(moe_in_async)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipEventRecord(x_d2h_done_ev_, d2h_stream_),
                       "hipEventRecord(x_d2h_done)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }

    st = launch_moe_router(d_x_, lw.gate_weight, lw.gate_weight_dtype, lw.gate_bias,
                           d_router_scores_, d_route_ids_, d_route_weights_, tokens, H,
                           c.n_routed_experts, topk, c.norm_topk_prob, c.routed_scaling_factor,
                           stream0_);
    if (!st.ok()) return st;

    st = hip_check(hipMemcpyAsync(h_route_ids_, d_route_ids_,
                                  total_routes * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream0_),
                   "hipMemcpyAsync(route_ids)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpyAsync(h_route_weights_, d_route_weights_,
                                  total_routes * sizeof(float), hipMemcpyDeviceToHost, stream0_),
                   "hipMemcpyAsync(route_weights)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (!async_x_d2h) {
        st = hip_check(hipMemcpyAsync(h_moe_in_bf16_, d_x_,
                                      elem_th * sizeof(std::uint16_t),
                                      hipMemcpyDeviceToHost, stream0_),
                       "hipMemcpyAsync(moe_in)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    st = hip_check(hipEventRecord(router_done_ev_, stream0_), "hipEventRecord(router)", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const bool shared_fp8 =
        (lw.shared_w1.dtype == TensorDType::F8_E4M3 && lw.shared_w3.dtype == TensorDType::F8_E4M3);
    const bool use_ver_sh_graph =
        (opt_.hip_graph_ext != 0u && opt_.enable_hip_graph && !opt_.profile &&
         moe_phase == MoePhase::Verify && tokens >= 2u && tokens <= 8u &&
         layer_idx < verify_shared_graphs_[tokens].size() && !verify_shared_failed_[tokens]);
    bool ran_sh = false;
    if (use_ver_sh_graph) {
        hipGraphExec_t& ge = verify_shared_graphs_[tokens][layer_idx];
        if (ge == nullptr) {
            const auto t_gb0 = std::chrono::steady_clock::now();
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream0_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                const Status cap_st = emit_shared_expert(layer_idx, tokens);
                const hipError_t end_err = hipStreamEndCapture(stream0_, &g);
                if (cap_st.ok() && end_err == hipSuccess && g != nullptr &&
                    hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess) {
                    ++stat_graph_captures_;
                    stat_graph_build_ms_ +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_gb0)
                            .count();
                } else {
                    ge = nullptr;
                    verify_shared_failed_[tokens] = true;
                    ++stat_graph_fallbacks_;
                }
                if (g != nullptr) (void)hipGraphDestroy(g);
            } else {
                verify_shared_failed_[tokens] = true;
                ++stat_graph_fallbacks_;
            }
        }
        if (ge != nullptr) {
            st = hip_check(hipGraphLaunch(ge, stream0_), "hipGraphLaunch(verify_sh)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            ++stat_graph_launches_;
            ran_sh = true;
        }
    }
    if (!ran_sh) {
        st = emit_shared_expert(layer_idx, tokens);
        if (!st.ok()) return st;
    }

    return run_layer_moe_body(layer_idx, tokens, shared_fp8, cur_h, alt_h, t_rs0, async_x_d2h,
                              moe_phase);
}

Status Executor::run_layer_moe_body(std::uint32_t layer_idx, std::uint32_t tokens, bool shared_fp8,
                                    const std::uint16_t* cur_h, std::uint16_t* alt_h,
                                    std::chrono::steady_clock::time_point t_rs0,
                                    bool async_x_d2h,
                                    MoePhase moe_phase) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->layer(layer_idx);
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::uint32_t topk = c.num_experts_per_tok;
    const std::size_t elem_th = static_cast<std::size_t>(tokens) * H;
    std::uint8_t* mid_fp8_buf = d_scratch_fp8_ + elem_th;
    std::uint8_t* mid_sc_buf = d_scratch_scale_ + static_cast<std::size_t>(tokens) * (H >> 5);

    Status st = Status::make_ok();
    if (opt_.profile) {
        const bool ready = (hipEventQuery(router_done_ev_) == hipSuccess);
        const auto tw0 = std::chrono::steady_clock::now();
        if (!ready) {
            ++stat_wait_router_busy_;
            st = hip_check(hipEventSynchronize(router_done_ev_), "hipEventSynchronize(router)",
                           __FILE__, __LINE__);
        }
        const double wms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        stat_wait_router_ms_ += wms;
        const double rs_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rs0).count();
        prof_router_shared_ms_ += rs_ms;
        if (moe_phase == MoePhase::Verify) prof_verify_router_ms_ += rs_ms;
    } else {
        st = hip_check(hipEventSynchronize(router_done_ev_), "hipEventSynchronize(router)",
                       __FILE__, __LINE__);
    }
    if (!st.ok()) return st;

    const std::size_t n_devs = ckpt_->devices().size();
    const bool is_prefill_step = (moe_phase == MoePhase::Prefill);
    const bool is_verify_step = (moe_phase == MoePhase::Verify);
    const std::size_t phase_idx = static_cast<std::size_t>(moe_phase) < 3u
                                      ? static_cast<std::size_t>(moe_phase)
                                      : 0u;
    const std::uint32_t eff_moe_mode =
        (moe_phase == MoePhase::Decode && opt_.gpu_moe_decode >= 0)
            ? static_cast<std::uint32_t>(opt_.gpu_moe_decode)
            : ((moe_phase == MoePhase::Verify && opt_.gpu_moe_verify >= 0)
                   ? static_cast<std::uint32_t>(opt_.gpu_moe_verify)
                   : opt_.gpu_moe_highprec);
    const bool eff_verify_prelaunch =
        (opt_.peer_sync_mode == 3u && is_verify_step && tokens >= 2u && tokens <= 8u &&
         n_devs > 1u && !async_x_d2h);
    const std::uint32_t eff_peer_mode =
        (opt_.peer_sync_mode == 3u) ? (eff_verify_prelaunch ? 2u : 0u) : opt_.peer_sync_mode;
    bool peer_prelaunched = false;
    if (eff_peer_mode == 2u && !async_x_d2h && tokens <= 8u && n_devs > 1u) {
        for (std::size_t d = 1; d < n_devs; ++d) {
            auto& ps = peers_[d - 1];
            st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(peer_pre)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpyAsync(ps.x_bf16, h_moe_in_bf16_,
                                          elem_th * sizeof(std::uint16_t),
                                          hipMemcpyHostToDevice, ps.stream),
                           "hipMemcpyAsync(peer_x_pre)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemsetAsync(ps.out_f32, 0, elem_th * sizeof(float), ps.stream),
                           "hipMemsetAsync(peer_out_pre)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = launch_act_quant_fp8_32(ps.x_bf16, ps.x_fp8, ps.x_scale, tokens, H, ps.stream);
            if (!st.ok()) return st;
        }
        peer_prelaunched = true;
        ++stat_peer_prelaunch_calls_;
    }
    poll_dynamic_cache();
    if (dyn_cache_) {
        dyn_cache_->tracker.on_step_start(layer_idx, is_prefill_step, dyn_cache_->tracker.active_policy());
    }
    const auto& cur_loc = dyn_cache_ ? dyn_cache_->tracker.expert_loc[layer_idx] : lw.expert_loc;
    for (auto& dr : dev_routes_) dr.clear();
    cpu_routes_.clear();
    auto* rec_row = opt_.record_expert_profile
                        ? &(is_prefill_step ? prefill_route_counts_[layer_idx]
                                            : decode_route_counts_[layer_idx])
                        : nullptr;
    auto* rec_sub_row = opt_.record_expert_profile && !is_prefill_step
                            ? &(is_verify_step ? verify_route_counts_[layer_idx]
                                               : decode_only_route_counts_[layer_idx])
                            : nullptr;
    if (opt_.record_expert_profile && layer_idx == 0u) {
        if (is_prefill_step) {
            recorded_prefill_tokens_ += tokens;
        } else {
            recorded_decode_tokens_ += tokens;
            if (is_verify_step) recorded_verify_tokens_ += tokens;
            else recorded_decode_only_tokens_ += tokens;
        }
    }
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < topk; ++k) {
            const std::size_t idx = static_cast<std::size_t>(t) * topk + k;
            const std::uint32_t e = static_cast<std::uint32_t>(h_route_ids_[idx]);
            const float w = h_route_weights_[idx];
            if (rec_row != nullptr && e < rec_row->size()) {
                ++(*rec_row)[e];
            }
            if (rec_sub_row != nullptr && e < rec_sub_row->size()) {
                ++(*rec_sub_row)[e];
            }
            if (dyn_cache_) {
                dyn_cache_->tracker.record_route(layer_idx, e, is_prefill_step, is_verify_step,
                                                 tokens, dyn_cache_->tracker.active_policy());
                if (dyn_cache_->trace_fp != nullptr) {
                    dyn_cache_->trace_routes_buf.push_back(e);
                }
            }
            const auto& loc = cur_loc[e];
            if (loc.device_slot >= 0) {
                const std::size_t dslot = static_cast<std::size_t>(loc.device_slot);
                dev_routes_[dslot].push_back(GpuMoeRoute{loc.expert_index, t, w});
                ++stat_gpu_routes_;
                if (dslot < stat_gpu_dev_routes_.size()) {
                    ++stat_gpu_dev_routes_[dslot];
                }
            } else {
                cpu_routes_.push_back(CpuMoeRoute{e, t, w});
                ++stat_cpu_routes_;
            }
        }
    }
    if (dyn_cache_ && dyn_cache_->trace_fp != nullptr) {
        std::lock_guard<std::mutex> lk(dyn_cache_->trace_mu);
        std::fprintf(dyn_cache_->trace_fp, "{\"l\":%u,\"p\":%u,\"t\":%u,\"acc_w\":%.3f,\"r\":[",
                     layer_idx, static_cast<std::uint32_t>(moe_phase), tokens,
                     is_verify_step ? dyn_cache_->tracker.recent_verify_acc : 1.0);
        for (std::size_t i = 0u; i < dyn_cache_->trace_routes_buf.size(); ++i) {
            if (i > 0u) std::fputc(',', dyn_cache_->trace_fp);
            std::fprintf(dyn_cache_->trace_fp, "%u", dyn_cache_->trace_routes_buf[i]);
        }
        std::fputs("]}\n", dyn_cache_->trace_fp);
        dyn_cache_->trace_routes_buf.clear();
    }

    const auto t_mg0 = std::chrono::steady_clock::now();
    const bool use_stream =
        (stream_prefill_ != nullptr && tokens >= opt_.stream_prefill_min_tokens && cpu_routes_.size() >= 64u);
    struct StreamGroup {
        std::uint32_t expert = 0;
        std::size_t begin = 0;
        std::uint32_t count = 0;
    };
    std::vector<CpuMoeRoute> cpu_routes_rem;
    const CpuMoeRoute* cpu_run_ptr = cpu_routes_.data();
    std::uint32_t cpu_run_count = static_cast<std::uint32_t>(cpu_routes_.size());
    std::vector<std::vector<std::uint32_t>> sp_group_experts(n_devs);
    std::vector<std::vector<std::uint32_t>> sp_group_offsets(n_devs);
    std::vector<std::vector<GpuMoeRoute>> sp_routes(n_devs);
    std::vector<bool> dev_has_stream(n_devs, false);
    std::vector<bool> ch_launched(n_devs, false);
    std::uint32_t max_gpu_cnt = 0u;
    double cpu_rem_work = 0.0;

    if (use_stream) {
        constexpr double kCpuExpertFixedWork = 6.0;
        if (stream_dev_cost_ratio_.size() != n_devs) {
            const double init_r = (n_devs >= 3u) ? 160.0 : 56.0;
            stream_dev_cost_ratio_.assign(n_devs, init_r);
        }
        std::sort(cpu_routes_.begin(), cpu_routes_.end(),
                  [](const CpuMoeRoute& a, const CpuMoeRoute& b) {
                      return a.expert != b.expert ? (a.expert < b.expert) : (a.token < b.token);
                  });
        std::vector<StreamGroup> sgroups;
        sgroups.reserve(c.n_routed_experts);
        for (std::size_t i = 0u; i < cpu_routes_.size();) {
            std::size_t j = i + 1u;
            while (j < cpu_routes_.size() && cpu_routes_[j].expert == cpu_routes_[i].expert) ++j;
            const std::uint32_t cnt = static_cast<std::uint32_t>(j - i);
            sgroups.push_back(StreamGroup{cpu_routes_[i].expert, i, cnt});
            cpu_rem_work += kCpuExpertFixedWork + static_cast<double>(cnt);
            i = j;
        }
        std::sort(sgroups.begin(), sgroups.end(),
                  [](const StreamGroup& a, const StreamGroup& b) {
                      return a.count != b.count ? (a.count > b.count) : (a.expert < b.expert);
                  });
        std::vector<std::uint8_t> is_streamed(sgroups.size(), 0u);
        std::vector<std::uint32_t> dev_grp_cnt(n_devs, 0u);
        double max_gpu_load = 0.0;
        std::uint64_t streamed_routes = 0u;
        for (std::size_t gi = 0u; gi < sgroups.size(); ++gi) {
            const auto& sg = sgroups[gi];
            if (sg.count < 4u) break;
            const double work = kCpuExpertFixedWork + static_cast<double>(sg.count);
            std::size_t best_d = 0u;
            double best_after =
                static_cast<double>(dev_grp_cnt[0u] + 1u) * stream_dev_cost_ratio_[0u];
            for (std::size_t d = 1u; d < n_devs; ++d) {
                const double cand =
                    static_cast<double>(dev_grp_cnt[d] + 1u) * stream_dev_cost_ratio_[d];
                if (cand < best_after) {
                    best_after = cand;
                    best_d = d;
                }
            }
            const double max_after_load = std::max(max_gpu_load, best_after);
            if (max_after_load > (cpu_rem_work - work) * 0.96) {
                break;
            }
            is_streamed[gi] = 1u;
            cpu_rem_work -= work;
            ++dev_grp_cnt[best_d];
            if (dev_grp_cnt[best_d] > max_gpu_cnt) max_gpu_cnt = dev_grp_cnt[best_d];
            max_gpu_load = max_after_load;

            if (sp_group_offsets[best_d].empty()) sp_group_offsets[best_d].push_back(0u);
            sp_group_experts[best_d].push_back(sg.expert);
            for (std::uint32_t k = 0u; k < sg.count; ++k) {
                const auto& cr = cpu_routes_[sg.begin + k];
                sp_routes[best_d].push_back(GpuMoeRoute{0u, cr.token, cr.weight});
            }
            sp_group_offsets[best_d].push_back(static_cast<std::uint32_t>(sp_routes[best_d].size()));
            dev_has_stream[best_d] = true;
            streamed_routes += sg.count;
        }
        if (streamed_routes > 0u) {
            stat_stream_routes_ += streamed_routes;
            cpu_routes_rem.reserve(cpu_routes_.size() - static_cast<std::size_t>(streamed_routes));
            for (std::size_t gi = 0u; gi < sgroups.size(); ++gi) {
                if (is_streamed[gi]) continue;
                const auto& sg = sgroups[gi];
                cpu_routes_rem.insert(
                    cpu_routes_rem.end(),
                    cpu_routes_.begin() + static_cast<std::ptrdiff_t>(sg.begin),
                    cpu_routes_.begin() + static_cast<std::ptrdiff_t>(sg.begin + sg.count));
            }
            cpu_run_ptr = cpu_routes_rem.data();
            cpu_run_count = static_cast<std::uint32_t>(cpu_routes_rem.size());
        }
    }

    if (async_x_d2h) {
        if (opt_.profile) {
            const bool ready = (hipEventQuery(x_d2h_done_ev_) == hipSuccess);
            const auto tw0 = std::chrono::steady_clock::now();
            if (!ready) {
                ++stat_wait_xd2h_busy_;
                st = hip_check(hipEventSynchronize(x_d2h_done_ev_), "hipEventSynchronize(x_d2h)",
                               __FILE__, __LINE__);
            }
            stat_wait_xd2h_ms_ +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        } else {
            st = hip_check(hipEventSynchronize(x_d2h_done_ev_), "hipEventSynchronize(x_d2h)",
                           __FILE__, __LINE__);
        }
        if (!st.ok()) return st;
    }

    for (std::size_t d = 1; d < n_devs; ++d) {
        const bool has_res = !dev_routes_[d].empty();
        const bool has_str = dev_has_stream[d];
        auto& ps = peers_[d - 1];
        if (!has_res && !has_str) {
            if (peer_prelaunched) {
                st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(peer_idle)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipStreamSynchronize(ps.stream), "hipStreamSynchronize(peer_idle)", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }
            continue;
        }
        st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(peer)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        if (!peer_prelaunched) {
            st = hip_check(hipMemcpyAsync(ps.x_bf16, h_moe_in_bf16_,
                                          elem_th * sizeof(std::uint16_t),
                                          hipMemcpyHostToDevice, ps.stream),
                           "hipMemcpyAsync(peer_x)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemsetAsync(ps.out_f32, 0, elem_th * sizeof(float), ps.stream),
                           "hipMemsetAsync(peer_out)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = launch_act_quant_fp8_32(ps.x_bf16, ps.x_fp8, ps.x_scale, tokens, H, ps.stream);
            if (!st.ok()) return st;
        }
        if (opt_.profile) {
            ++stat_moe_gpu_calls_;
            if (tokens == 1u && dev_routes_[d].size() <= GpuExpertBatch::kMaxExperts) {
                ++stat_moe_calls_batched_;
                stat_moe_unique_experts_sum_ += dev_routes_[d].size();
                stat_moe_group_tok_hist_[1] += dev_routes_[d].size();
            } else {
                std::vector<GpuMoeRoute> tmp = dev_routes_[d];
                std::sort(tmp.begin(), tmp.end(),
                          [](const GpuMoeRoute& a, const GpuMoeRoute& b) {
                              return a.local_expert < b.local_expert;
                          });
                if (tokens >= 8u && tmp.size() >= 8u && ws_token_cap_ >= 32u) {
                    ++stat_moe_calls_wmma_;
                } else {
                    ++stat_moe_calls_grouped_;
                }
                for (std::size_t i = 0u; i < tmp.size();) {
                    std::size_t j = i + 1u;
                    while (j < tmp.size() && tmp[j].local_expert == tmp[i].local_expert) ++j;
                    ++stat_moe_unique_experts_sum_;
                    const std::size_t cnt = std::min<std::size_t>(j - i, 8u);
                    ++stat_moe_group_tok_hist_[cnt];
                    i = j;
                }
            }
        }
        if (has_res) {
            st = launch_gpu_moe_routes(lw, d, dev_routes_[d], tokens, H, I, c.swiglu_limit,
                                       ps.x_fp8, ps.x_scale, ps.gate_bf16, ps.up_bf16, ps.mid_bf16,
                                       ps.mid_fp8, ps.mid_scale, ps.out_f32, ws_token_cap_,
                                       ps.tok_idx, ps.weights, ps.meta_experts, ps.meta_jobs,
                                       ps.h_tok_idx, ps.h_weights, ps.h_meta_experts, ps.h_meta_jobs,
                                       ps.meta_expert_cap, ps.meta_job_cap,
                                       opt_.gpu_moe_small_mode, ps.x_bf16,
                                       eff_moe_mode, opt_.gpu_moe_q85_prefill, ps.stream,
                                       &stat_hp_seq_calls_,
                                       eff_moe_mode == 4u ? &stat_moe_phase_hp4_calls_[phase_idx]
                                                          : &stat_hp_grp_calls_,
                                       eff_moe_mode == 5u ? &stat_moe_phase_hp5_calls_[phase_idx]
                                                          : &stat_hp_q85_calls_,
                                       &stat_moe_phase_hp_fallback_[phase_idx],
                                       &stat_moe_phase_fp8_calls_[phase_idx],
                                       d < 4u ? &stat_moe_dev_hp_calls_[d] : nullptr,
                                       &stat_moe_phase_q85_wmma_calls_[phase_idx]);
            if (!st.ok()) return st;
        }
        if (!has_str) {
            st = hip_check(hipMemcpyAsync(ps.host_out_f32, ps.out_f32,
                                          elem_th * sizeof(float),
                                          hipMemcpyDeviceToHost, ps.stream),
                           "hipMemcpyAsync(peer_out)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            if (eff_peer_mode > 0u && ps.done_ev != nullptr) {
                st = hip_check(hipEventRecord(ps.done_ev, ps.stream),
                               "hipEventRecord(peer_done)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                ++stat_peer_done_ev_records_;
            }
        }
    }

    st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice(0)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (!dev_routes_[0].empty() || dev_has_stream[0]) {
        if (!shared_fp8) {
            st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, tokens, H, stream0_);
            if (!st.ok()) return st;
        }
        if (!dev_routes_[0].empty()) {
            if (opt_.profile) {
                ++stat_moe_gpu_calls_;
                if (tokens == 1u && dev_routes_[0].size() <= GpuExpertBatch::kMaxExperts) {
                    ++stat_moe_calls_batched_;
                    stat_moe_unique_experts_sum_ += dev_routes_[0].size();
                    stat_moe_group_tok_hist_[1] += dev_routes_[0].size();
                } else {
                    std::vector<GpuMoeRoute> tmp = dev_routes_[0];
                    std::sort(tmp.begin(), tmp.end(),
                              [](const GpuMoeRoute& a, const GpuMoeRoute& b) {
                                  return a.local_expert < b.local_expert;
                              });
                    if (tokens >= 8u && tmp.size() >= 8u && ws_token_cap_ >= 32u) {
                        ++stat_moe_calls_wmma_;
                    } else {
                        ++stat_moe_calls_grouped_;
                    }
                    for (std::size_t i = 0u; i < tmp.size();) {
                        std::size_t j = i + 1u;
                        while (j < tmp.size() && tmp[j].local_expert == tmp[i].local_expert) ++j;
                        ++stat_moe_unique_experts_sum_;
                        const std::size_t cnt = std::min<std::size_t>(j - i, 8u);
                        ++stat_moe_group_tok_hist_[cnt];
                        i = j;
                    }
                }
            }
            st = launch_gpu_moe_routes(lw, 0u, dev_routes_[0], tokens, H, I, c.swiglu_limit,
                                       d_scratch_fp8_, d_scratch_scale_, d_ex_gate_, d_ex_up_, d_ex_mid_,
                                       mid_fp8_buf, mid_sc_buf, d_moe_out_f32_, ws_token_cap_,
                                       d_ex_tok_idx_, d_ex_weights_, d_ex_meta_experts_,
                                       d_ex_meta_jobs_, h_ex_tok_idx_, h_ex_weights_,
                                       h_ex_meta_experts_, h_ex_meta_jobs_,
                                       ex_meta_expert_cap_, ex_meta_job_cap_,
                                       opt_.gpu_moe_small_mode, d_x_,
                                       eff_moe_mode, opt_.gpu_moe_q85_prefill, stream0_,
                                       &stat_hp_seq_calls_,
                                       eff_moe_mode == 4u ? &stat_moe_phase_hp4_calls_[phase_idx]
                                                          : &stat_hp_grp_calls_,
                                       eff_moe_mode == 5u ? &stat_moe_phase_hp5_calls_[phase_idx]
                                                          : &stat_hp_q85_calls_,
                                       &stat_moe_phase_hp_fallback_[phase_idx],
                                       &stat_moe_phase_fp8_calls_[phase_idx],
                                       &stat_moe_dev_hp_calls_[0],
                                       &stat_moe_phase_q85_wmma_calls_[phase_idx]);
            if (!st.ok()) return st;
        }
    }

    if (max_gpu_cnt > 0u) {
        for (std::size_t d = 0u; d < n_devs; ++d) {
            if (!dev_has_stream[d]) continue;
            auto& ch = *stream_prefill_->channels[d];
            std::lock_guard<std::mutex> lk(ch.mu);
            ch.host_experts = lw.host_experts.data();
            ch.group_experts = sp_group_experts[d].data();
            ch.group_offsets = sp_group_offsets[d].data();
            ch.routes = sp_routes[d].data();
            ch.group_count = sp_group_experts[d].size();
            ch.hidden_size = H;
            ch.inter_size = I;
            ch.swiglu_limit = c.swiglu_limit;
            if (d == 0u) {
                ch.x_fp8 = d_scratch_fp8_;
                ch.x_scale = d_scratch_scale_;
                ch.gate_bf16 = d_ex_gate_;
                ch.up_bf16 = d_ex_up_;
                ch.mid_fp8 = mid_fp8_buf;
                ch.mid_scale = mid_sc_buf;
                ch.out_f32 = d_moe_out_f32_;
                ch.peer_host_out_f32 = nullptr;
                ch.peer_out_elems = 0u;
            } else {
                auto& ps = peers_[d - 1u];
                ch.x_fp8 = ps.x_fp8;
                ch.x_scale = ps.x_scale;
                ch.gate_bf16 = ps.gate_bf16;
                ch.up_bf16 = ps.up_bf16;
                ch.mid_fp8 = ps.mid_fp8;
                ch.mid_scale = ps.mid_scale;
                ch.out_f32 = ps.out_f32;
                ch.peer_host_out_f32 = ps.host_out_f32;
                ch.peer_out_elems = elem_th;
            }
            ch.elapsed_ms = 0.0;
            ch.status = Status::make_ok();
            ch.busy = true;
            ch_launched[d] = true;
        }
        for (std::size_t d = 0u; d < n_devs; ++d) {
            if (ch_launched[d]) stream_prefill_->channels[d]->cv.notify_one();
        }
    }

    const auto t_cpu0 = std::chrono::steady_clock::now();
    if (cpu_run_count > 0u) {
        st = cpu_moe_->run(lw.host_experts.data(), c.n_routed_experts, cpu_run_ptr,
                           cpu_run_count, h_moe_in_bf16_, tokens, H, I, c.swiglu_limit,
                           h_moe_cpu_f32_);
    }
    const auto t_cpu1 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();
    if (dyn_cache_ && cpu_run_count > 0u) {
        dyn_cache_->tracker.update_cpu_cost_sample(cpu_ms, cpu_run_count);
    }
    if (opt_.profile) {
        prof_moe_cpu_ms_ += cpu_ms;
        if (moe_phase == MoePhase::Verify) prof_verify_moe_cpu_ms_ += cpu_ms;
    }

    Status stream_st = Status::make_ok();
    if (max_gpu_cnt > 0u) {
        std::vector<double> dev_ms(n_devs, 0.0);
        for (std::size_t d = 0u; d < n_devs; ++d) {
            if (!ch_launched[d]) continue;
            auto& ch = *stream_prefill_->channels[d];
            std::unique_lock<std::mutex> lk(ch.mu);
            ch.done_cv.wait(lk, [&]() { return !ch.busy; });
            if (!ch.status.ok() && stream_st.ok()) stream_st = ch.status;
            dev_ms[d] = ch.elapsed_ms;
        }
        if (st.ok() && !stream_st.ok()) st = stream_st;
        if (st.ok() && cpu_rem_work > 0.0 && cpu_ms > 0.5) {
            const double cpu_ms_per_work = cpu_ms / cpu_rem_work;
            for (std::size_t d = 0u; d < n_devs; ++d) {
                if (!ch_launched[d]) continue;
                const std::size_t gcnt_d = sp_group_experts[d].size();
                const double gms = dev_ms[d];
                if (gcnt_d < 2u || gms <= 0.5) continue;
                const double obs = (gms / static_cast<double>(gcnt_d)) / cpu_ms_per_work;
                const double cur = stream_dev_cost_ratio_[d];
                const double max_cap = (n_devs >= 3u) ? 320.0 : 200.0;
                const double lo = std::max(1.0, cur * 0.5);
                const double hi = std::min(max_cap, cur * (gms > 2.5 * cpu_ms ? 1.5 : 1.8));
                const double clamped = std::clamp(obs, lo, hi);
                stream_dev_cost_ratio_[d] = 0.6 * cur + 0.4 * clamped;
            }
        }
    }
    if (!st.ok()) return st;

    std::vector<const float*> active_peer_outs;
    active_peer_outs.reserve(peers_.size());
    bool merged_in_wait = false;
    double wait_peer_ms_acc = 0.0;
    double host_merge_ms_acc = 0.0;
    const bool use_ev_sync = (eff_peer_mode > 0u);
    const bool pipeline_merge = (eff_peer_mode > 0u && cpu_run_count > 0u);
    for (std::size_t d = 1; d < n_devs; ++d) {
        if (dev_routes_[d].empty() && !dev_has_stream[d]) continue;
        auto& ps = peers_[d - 1];
        const bool ev_ok = (use_ev_sync && !dev_has_stream[d] && ps.done_ev != nullptr);
        st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(peer_sync)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        if (opt_.profile) {
            const bool ready = ev_ok ? (hipEventQuery(ps.done_ev) == hipSuccess)
                                     : (hipStreamQuery(ps.stream) == hipSuccess);
            const auto tw0 = std::chrono::steady_clock::now();
            if (!ready) {
                ++stat_wait_peer_busy_;
                st = ev_ok ? hip_check(hipEventSynchronize(ps.done_ev), "hipEventSynchronize(peer)", __FILE__, __LINE__)
                           : hip_check(hipStreamSynchronize(ps.stream), "hipStreamSynchronize(peer)", __FILE__, __LINE__);
            }
            wait_peer_ms_acc +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        } else {
            st = ev_ok ? hip_check(hipEventSynchronize(ps.done_ev), "hipEventSynchronize(peer)", __FILE__, __LINE__)
                       : hip_check(hipStreamSynchronize(ps.stream), "hipStreamSynchronize(peer)", __FILE__, __LINE__);
        }
        if (!st.ok()) return st;
        if (pipeline_merge) {
            const auto th0 = opt_.profile ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
            st = cpu_moe_->add_f32_inplace(h_moe_cpu_f32_, ps.host_out_f32, elem_th);
            if (!st.ok()) return st;
            ++stat_peer_pipeline_merges_;
            if (opt_.profile) {
                host_merge_ms_acc +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
            }
            merged_in_wait = true;
        } else {
            active_peer_outs.push_back(ps.host_out_f32);
        }
    }
    if (opt_.profile) stat_wait_peer_ms_ += wait_peer_ms_acc;

    const auto t_hm0 = opt_.profile ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    const float* host_h2d_src = (cpu_run_count > 0u) ? h_moe_cpu_f32_ : nullptr;
    if (!merged_in_wait && !active_peer_outs.empty()) {
        std::size_t pi = 0u;
        if (host_h2d_src == nullptr) {
            if (active_peer_outs.size() == 1u) {
                host_h2d_src = active_peer_outs[0u];
                pi = 1u;
            } else {
                st = cpu_moe_->sum2_f32(h_moe_cpu_f32_, active_peer_outs[0u], active_peer_outs[1u],
                                        elem_th);
                if (!st.ok()) return st;
                host_h2d_src = h_moe_cpu_f32_;
                pi = 2u;
            }
        }
        while (pi + 1u < active_peer_outs.size()) {
            st = cpu_moe_->add2_f32_inplace(h_moe_cpu_f32_, active_peer_outs[pi],
                                            active_peer_outs[pi + 1u], elem_th);
            if (!st.ok()) return st;
            pi += 2u;
        }
        if (pi < active_peer_outs.size()) {
            st = cpu_moe_->add_f32_inplace(h_moe_cpu_f32_, active_peer_outs[pi], elem_th);
            if (!st.ok()) return st;
        }
    }

    if (opt_.profile) {
        stat_host_merge_ms_ +=
            host_merge_ms_acc +
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hm0).count();
    }
    st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice(0_merge)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (host_h2d_src != nullptr) {
        const auto t_h2d0 = opt_.profile ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
        st = hip_check(hipMemcpyAsync(d_moe_peer_f32_, host_h2d_src,
                                      elem_th * sizeof(float), hipMemcpyHostToDevice,
                                      stream0_),
                       "hipMemcpyAsync(cpu_to_gpu0)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        if (opt_.profile) {
            stat_h2d_merge_ms_ +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
        }
    }
    if ((H & 7u) == 0u && c.hc_mult <= 8u) {
        st = launch_add_moe_peer_and_mhc_post(
            d_moe_out_f32_,
            host_h2d_src != nullptr ? static_cast<const void*>(d_moe_peer_f32_) : nullptr,
            false, d_sh_out_, cur_h, d_post_, d_comb_, alt_h, tokens, c.hc_mult, H, stream0_);
        if (!st.ok()) return st;
    } else {
        if (host_h2d_src != nullptr) {
            st = launch_add_f32_inplace(d_moe_out_f32_, d_moe_peer_f32_, tokens * H, stream0_);
            if (!st.ok()) return st;
        }
        st = launch_add_bf16_f32_to_bf16(d_moe_out_f32_, d_sh_out_, d_sub_out_, tokens * H, stream0_);
        if (!st.ok()) return st;
        st = launch_mhc_post(d_sub_out_, cur_h, d_post_, d_comb_, alt_h, tokens, c.hc_mult, H, stream0_);
        if (!st.ok()) return st;
    }
    maybe_promote_expert(layer_idx, is_prefill_step, tokens);
    if (opt_.profile) {
        st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(prof_moe)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mg0).count();
        const double cpu_part = std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();
        const double gwait = std::max(0.0, wall - cpu_part);
        prof_moe_gpu_ms_ += gwait;
        if (moe_phase == MoePhase::Verify) prof_verify_moe_gpu_ms_ += gwait;
    }
    return Status::make_ok();
}

Status Executor::forward_chunk(const std::uint32_t* token_ids, std::uint32_t count,
                               std::vector<float>* out_last_logits,
                               bool verify_mode,
                               std::vector<float>* out_all_logits,
                               bool capture_main_hidden,
                               const std::uint32_t* eval_next_targets,
                               std::vector<float>* out_target_logprobs,
                               std::vector<std::uint32_t>* out_all_argmax_ids,
                               MoePhase moe_phase) {
    if (count == 0u) return Status::make_ok();
    if (pos_ + count > opt_.max_seq_len) {
        return Status::out_of_range("deepseek41: sequence exceeds max_seq_len", __FILE__, __LINE__);
    }
    if (!verify_mode && count > opt_.max_prefill_tokens) {
        return Status::invalid_argument("deepseek41: chunk exceeds max_prefill_tokens", __FILE__, __LINE__);
    }
    if (verify_mode && (!verify_enabled_ || count > max_verify_tokens_)) {
        return Status::invalid_argument("deepseek41: invalid verify chunk", __FILE__, __LINE__);
    }

    const auto& c = ckpt_->config();
    const std::uint32_t n_layers = ckpt_->active_layers();
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HC = c.hc_mult;
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t NH = c.num_attention_heads;
    const std::uint32_t RD = c.qk_rope_head_dim;
    const std::uint32_t o_group_in = (NH * HD) / c.o_groups;
    const std::uint32_t start_pos = pos_;
    if (verify_mode) {
        if (gpu_kv_clean_ && gpu_kv_valid_len_ > start_pos) {
            gpu_kv_valid_len_ = start_pos;
            if (gpu_tokens_.size() > start_pos) gpu_tokens_.resize(start_pos);
        }
    }
    const bool prefill_direct = (start_pos == 0u && !verify_mode);
    const bool split_win = verify_mode || (!prefill_direct && count > 1u);
    const std::uint32_t n_targets = static_cast<std::uint32_t>(c.dspark_target_layer_ids.size());

    bool engram_prefetched = false;
    if (ckpt_->engram().enabled()) {
        ckpt_->engram().compute_hashes(token_ids, count, h_engram_hashes_);
        if (ckpt_->engram().num_layers() > 0u) {
            ckpt_->engram().start_prefetch(0u, h_engram_hashes_.data(), count, ckpt_->index(),
                                           h_engram_slots_[0]);
            engram_prefetched = true;
        }
    }

    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const bool use_decode_graph = (count == 1u && start_pos > 0u && !opt_.profile && opt_.enable_hip_graph &&
                                   !verify_mode && !capture_main_hidden);
    if (use_decode_graph) {
        *h_decode_pos_ = start_pos;
        st = hip_check(hipMemcpyAsync(d_decode_pos_, h_decode_pos_, sizeof(std::uint32_t),
                                      hipMemcpyHostToDevice, stream0_),
                       "hipMemcpyAsync(pos_decode)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    st = embed_tokens_to_h(token_ids, count, use_decode_graph);
    if (!st.ok()) return st;

    std::uint16_t* cur_h = d_h_;
    std::uint16_t* alt_h = d_h_alt_;
    float* cur_pre = d_pre_;
    float* nxt_pre = d_next_pre_;

    std::uint8_t* shared_comp_kv = nullptr;
    std::uint8_t* shared_idx_k = nullptr;
    std::int32_t* shared_topk_idxs = nullptr;
    std::uint32_t shared_comp_topk = 0u;
    std::uint32_t shared_comp_offset = 0u;
    bool has_candidates = false;

    if (use_decode_graph) {
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            const auto& lw = ckpt_->layer(l);
            if (lw.engram_slot >= 0 && ckpt_->engram().enabled()) {
                const std::size_t eslot = static_cast<std::size_t>(lw.engram_slot);
                const auto t0 = std::chrono::steady_clock::now();
                if (engram_prefetched) {
                    st = ckpt_->engram().wait_prefetch();
                    engram_prefetched = false;
                } else {
                    st = ckpt_->engram().fetch_layer_bf16(eslot, h_engram_hashes_.data(), 1u,
                                                          ckpt_->index(), h_engram_slots_[eslot]);
                }
                if (!st.ok()) return st;
                const auto t1 = std::chrono::steady_clock::now();
                stat_engram_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (eslot + 1u < ckpt_->engram().num_layers()) {
                    ckpt_->engram().start_prefetch(eslot + 1u, h_engram_hashes_.data(), 1u,
                                                   ckpt_->index(), h_engram_slots_[eslot + 1u]);
                    engram_prefetched = true;
                }
                st = hip_check(hipMemcpyAsync(d_engram_emb_, h_engram_slots_[eslot].data(),
                                              h_engram_slots_[eslot].size() * sizeof(std::uint16_t),
                                              hipMemcpyHostToDevice, stream0_),
                               "hipMemcpyAsync(engram)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = launch_linear(lw.engram_wkv, d_engram_emb_, d_scratch_fp8_, d_scratch_scale_,
                                   d_engram_kv_, 1u, stream0_);
                if (!st.ok()) return st;
                st = launch_engram_gate_add(d_h_, d_engram_kv_, lw.engram_qk_weight, 1u, HC, H,
                                            c.rms_norm_eps, stream0_);
                if (!st.ok()) return st;
            }

            if (!decode_graphs_captured_) {
                const auto t_gb0 = std::chrono::steady_clock::now();
                st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(pre_cap)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                hipGraph_t g_pre = nullptr;
                st = hip_check(hipStreamBeginCapture(stream0_, hipStreamCaptureModeThreadLocal),
                               "hipStreamBeginCapture(pre)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                Status cap_st = emit_decode_pre_moe(l, shared_comp_kv, shared_idx_k, has_candidates);
                hipError_t end_err = hipStreamEndCapture(stream0_, &g_pre);
                if (!cap_st.ok()) {
                    if (g_pre != nullptr) (void)hipGraphDestroy(g_pre);
                    return cap_st;
                }
                st = hip_check(end_err, "hipStreamEndCapture(pre)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipGraphInstantiate(&decode_pre_moe_graphs_[l], g_pre, nullptr, nullptr, 0),
                               "hipGraphInstantiate(pre)", __FILE__, __LINE__);
                (void)hipGraphDestroy(g_pre);
                if (!st.ok()) return st;
                ++stat_graph_captures_;

                hipGraph_t g_sh = nullptr;
                st = hip_check(hipStreamBeginCapture(stream0_, hipStreamCaptureModeThreadLocal),
                               "hipStreamBeginCapture(sh)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                cap_st = emit_decode_shared(l);
                end_err = hipStreamEndCapture(stream0_, &g_sh);
                if (!cap_st.ok()) {
                    if (g_sh != nullptr) (void)hipGraphDestroy(g_sh);
                    return cap_st;
                }
                st = hip_check(end_err, "hipStreamEndCapture(sh)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipGraphInstantiate(&decode_shared_graphs_[l], g_sh, nullptr, nullptr, 0),
                               "hipGraphInstantiate(sh)", __FILE__, __LINE__);
                (void)hipGraphDestroy(g_sh);
                if (!st.ok()) return st;
                ++stat_graph_captures_;
                stat_graph_build_ms_ +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_gb0)
                        .count();
            }

            const auto t_rs0 = std::chrono::steady_clock::now();
            st = hip_check(hipGraphLaunch(decode_pre_moe_graphs_[l], stream0_),
                           "hipGraphLaunch(pre)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            ++stat_graph_launches_;
            st = hip_check(hipMemcpyAsync(h_route_ids_, d_route_ids_,
                                          c.num_experts_per_tok * sizeof(std::int32_t),
                                          hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(route_ids_g)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpyAsync(h_route_weights_, d_route_weights_,
                                          c.num_experts_per_tok * sizeof(float),
                                          hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(route_weights_g)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpyAsync(h_moe_in_bf16_, d_x_,
                                          static_cast<std::size_t>(H) * sizeof(std::uint16_t),
                                          hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(moe_in_g)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipEventRecord(router_done_ev_, stream0_),
                           "hipEventRecord(router_g)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipGraphLaunch(decode_shared_graphs_[l], stream0_),
                           "hipGraphLaunch(sh)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            ++stat_graph_launches_;
            const bool shared_fp8 =
                (lw.shared_w1.dtype == TensorDType::F8_E4M3 && lw.shared_w3.dtype == TensorDType::F8_E4M3);
            st = run_layer_moe_body(l, 1u, shared_fp8, d_h_alt_, d_h_, t_rs0, false, moe_phase);
            if (!st.ok()) return st;
        }
        decode_graphs_captured_ = true;
    } else for (std::uint32_t l = 0; l < n_layers; ++l) {
        const auto& lw = ckpt_->layer(l);

        if (lw.engram_slot >= 0 && ckpt_->engram().enabled()) {
            const std::size_t eslot = static_cast<std::size_t>(lw.engram_slot);
            const auto t0 = std::chrono::steady_clock::now();
            if (engram_prefetched) {
                st = ckpt_->engram().wait_prefetch();
                engram_prefetched = false;
            } else {
                st = ckpt_->engram().fetch_layer_bf16(eslot, h_engram_hashes_.data(), count,
                                                      ckpt_->index(), h_engram_slots_[eslot]);
            }
            if (!st.ok()) return st;
            const auto t1 = std::chrono::steady_clock::now();
            stat_engram_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (eslot + 1u < ckpt_->engram().num_layers()) {
                ckpt_->engram().start_prefetch(eslot + 1u, h_engram_hashes_.data(), count,
                                               ckpt_->index(), h_engram_slots_[eslot + 1u]);
                engram_prefetched = true;
            }

            st = hip_check(hipMemcpyAsync(d_engram_emb_, h_engram_slots_[eslot].data(),
                                          h_engram_slots_[eslot].size() * sizeof(std::uint16_t),
                                          hipMemcpyHostToDevice, stream0_),
                           "hipMemcpyAsync(engram)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = launch_linear(lw.engram_wkv, d_engram_emb_, d_scratch_fp8_, d_scratch_scale_,
                               d_engram_kv_, count, stream0_);
            if (!st.ok()) return st;
            st = launch_engram_gate_add(cur_h, d_engram_kv_, lw.engram_qk_weight, count, HC, H,
                                        c.rms_norm_eps, stream0_);
            if (!st.ok()) return st;
            if (opt_.profile) {
                st = hip_check(hipStreamSynchronize(stream0_), "prof", __FILE__, __LINE__);
                if (!st.ok()) return st;
                prof_engram_gpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            }
        }

        if (capture_main_hidden && dspark_enabled_) {
            const std::int32_t tslot = c.dspark_target_slot(l);
            if (tslot >= 0) {
                const std::uint32_t keep = std::min(count, main_hidden_cap_);
                const std::uint32_t tok_off = count - keep;
                st = launch_h_mean_hc(cur_h + static_cast<std::size_t>(tok_off) * HC * H,
                                      d_main_hidden_, keep, HC, H, n_targets * H,
                                      static_cast<std::uint32_t>(tslot) * H, stream0_);
                if (!st.ok()) return st;
            }
        }

        const auto t_mhc0 = std::chrono::steady_clock::now();
        st = launch_mhc_mix(cur_h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, nxt_pre,
                            d_post_, d_comb_, d_mhc_scratch_, count, HC, H, c.hc_sinkhorn_iters,
                            c.rms_norm_eps, c.hc_eps, stream0_);
        if (!st.ok()) return st;
        st = launch_mhc_pre_norm(cur_h, cur_pre, lw.attn_norm, d_x_, count, HC, H, c.rms_norm_eps,
                                 stream0_);
        if (!st.ok()) return st;
        if (opt_.profile) {
            st = hip_check(hipStreamSynchronize(stream0_), "prof", __FILE__, __LINE__);
            if (!st.ok()) return st;
            const double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mhc0).count();
            prof_mhc_ms_ += dm;
            if (moe_phase == MoePhase::Verify) prof_verify_mhc_ms_ += dm;
        }
        const auto t_attn0 = std::chrono::steady_clock::now();

        const std::uint32_t ratio = c.compress_ratios[l];
        RopeParams rp{};
        if (ratio > 0u) {
            rp.theta = c.compress_rope_theta;
            rp.yarn_factor = c.yarn_factor;
            rp.yarn_orig_len = c.yarn_original_max_pos;
            rp.yarn_beta_fast = c.yarn_beta_fast;
            rp.yarn_beta_slow = c.yarn_beta_slow;
        } else {
            rp.theta = c.rope_theta;
            rp.yarn_factor = 1.0f;
            rp.yarn_orig_len = 0u;
        }

        if (lw.wq_a.dtype == TensorDType::F8_E4M3 && lw.wkv.dtype == TensorDType::F8_E4M3) {
            st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, count, H, stream0_);
            if (!st.ok()) return st;
            st = launch_linear_prequant(lw.wq_a, d_scratch_fp8_, d_scratch_scale_, d_qr_, count, stream0_);
            if (!st.ok()) return st;
            st = launch_linear_prequant(lw.wkv, d_scratch_fp8_, d_scratch_scale_, d_kv_, count, stream0_);
            if (!st.ok()) return st;
        } else {
            st = launch_linear(lw.wq_a, d_x_, d_scratch_fp8_, d_scratch_scale_, d_qr_, count, stream0_);
            if (!st.ok()) return st;
            st = launch_linear(lw.wkv, d_x_, d_scratch_fp8_, d_scratch_scale_, d_kv_, count, stream0_);
            if (!st.ok()) return st;
        }
        st = launch_rmsnorm(d_qr_, lw.q_norm, d_qr_, count, c.q_lora_rank, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        st = launch_linear(lw.wq_b, d_qr_, d_scratch_fp8_, d_scratch_scale_, d_q_, count, stream0_);
        if (!st.ok()) return st;
        st = launch_rope_tail(d_q_, count, NH, HD, RD, start_pos, 1u, false, rp, stream0_);
        if (!st.ok()) return st;

        st = launch_rmsnorm(d_kv_, lw.kv_norm, d_kv_, count, HD, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        st = launch_rope_tail(d_kv_, count, 1u, HD, RD, start_pos, 1u, false, rp, stream0_);
        if (!st.ok()) return st;
        if (kv_v41_) {
            st = launch_kv_quant_fp8_32_pack(d_kv_, d_kv_packed_, count, HD, win_row_bytes_, stream0_);
            if (!st.ok()) return st;
            if (verify_mode) {
                st = hip_check(hipMemcpyAsync(d_win_kv_staging_[l], d_kv_packed_,
                                              static_cast<std::size_t>(count) * win_row_bytes_,
                                              hipMemcpyDeviceToDevice, stream0_),
                               "hipMemcpyAsync(win_kv_stage)", __FILE__, __LINE__);
                if (!st.ok()) return st;
            } else if (!split_win) {
                st = launch_window_kv_store_bytes(d_kv_packed_, d_win_kv_[l], count, start_pos,
                                                  c.sliding_window, win_row_bytes_, stream0_);
                if (!st.ok()) return st;
            }
        } else {
            st = launch_act_quant_fp8_32_inplace(d_kv_, count, HD, stream0_);
            if (!st.ok()) return st;
            if (verify_mode) {
                st = hip_check(hipMemcpyAsync(d_win_kv_staging_[l], d_kv_,
                                              static_cast<std::size_t>(count) * HD * sizeof(std::uint16_t),
                                              hipMemcpyDeviceToDevice, stream0_),
                               "hipMemcpyAsync(win_kv_stage)", __FILE__, __LINE__);
                if (!st.ok()) return st;
            } else if (!split_win) {
                st = launch_window_kv_store(d_kv_, reinterpret_cast<std::uint16_t*>(d_win_kv_[l]),
                                            count, start_pos, c.sliding_window, HD, stream0_);
                if (!st.ok()) return st;
            }
        }

        const std::uint8_t* win_ptr = prefill_direct ? (kv_v41_ ? d_kv_packed_ : reinterpret_cast<const std::uint8_t*>(d_kv_))
                                                     : d_win_kv_[l];
        const std::uint32_t win_len = prefill_direct ? count : c.sliding_window;

        if (ratio > 0u) {
            const std::uint32_t comp_len = (start_pos + count) / ratio;
            const std::uint32_t prev_comp = start_pos / ratio;
            const std::uint32_t new_comp = comp_len - prev_comp;
            std::uint16_t* latent_ptr = nullptr;

            if (lw.has_compressor) {
                shared_comp_kv = d_comp_kv_cache_[l];
                if (ratio == 1u) {
                    DevLinear wkv_lin{lw.comp_wkv, nullptr, HD, H, TensorDType::BF16};
                    st = launch_linear(wkv_lin, d_x_, d_scratch_fp8_, d_scratch_scale_, d_latent_,
                                       count, stream0_);
                    if (!st.ok()) return st;
                    st = launch_rmsnorm(d_latent_, lw.comp_norm, d_latent_, count, HD,
                                        c.rms_norm_eps, stream0_);
                    if (!st.ok()) return st;
                    latent_ptr = d_latent_;
                } else {
                    st = launch_linear_bf16_w_f32_to_f32(d_x_, static_cast<const float*>(lw.comp_wkv),
                                                         d_comp_kv_f32_, count, HD, H, stream0_);
                    if (!st.ok()) return st;
                    st = launch_linear_bf16_w_f32_to_f32(d_x_, lw.comp_wgate, d_comp_sc_f32_, count,
                                                         HD, H, stream0_);
                    if (!st.ok()) return st;
                    if (verify_mode) {
                        st = hip_check(hipMemcpyAsync(d_comp_kv_staging_[l], d_comp_kv_f32_,
                                                      static_cast<std::size_t>(count) * HD * sizeof(float),
                                                      hipMemcpyDeviceToDevice, stream0_),
                                       "hipMemcpyAsync(comp_kv_stage)", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                        st = hip_check(hipMemcpyAsync(d_comp_sc_staging_[l], d_comp_sc_f32_,
                                                      static_cast<std::size_t>(count) * HD * sizeof(float),
                                                      hipMemcpyDeviceToDevice, stream0_),
                                       "hipMemcpyAsync(comp_sc_stage)", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }
                    st = launch_compressor_pool_r2(d_comp_kv_f32_, d_comp_sc_f32_,
                                                   d_comp_kv_state_[l], d_comp_sc_state_[l],
                                                   lw.comp_norm, d_latent_, count, start_pos, HD,
                                                   c.rms_norm_eps, stream0_);
                    if (!st.ok()) return st;
                    if (new_comp > 0u) latent_ptr = d_latent_;
                }
            }

            if (lw.has_indexer) {
                if (lw.owns_index_k) {
                    shared_idx_k = d_idx_k_cache_[l];
                    if (latent_ptr != nullptr && new_comp > 0u) {
                        DevLinear wk_lin{lw.idx_wk, nullptr, c.index_head_dim, HD, TensorDType::BF16};
                        st = launch_linear(wk_lin, latent_ptr, d_scratch_fp8_, d_scratch_scale_,
                                           d_ik_, new_comp, stream0_);
                        if (!st.ok()) return st;
                        st = launch_rmsnorm(d_ik_, lw.idx_k_norm, d_ik_, new_comp, c.index_head_dim,
                                            c.rms_norm_eps, stream0_);
                        if (!st.ok()) return st;
                        st = launch_rope_tail(d_ik_, new_comp, 1u, c.index_head_dim, RD,
                                              prev_comp * ratio, ratio, false, rp, stream0_);
                        if (!st.ok()) return st;
                        if (kv_v41_) {
                            st = launch_kv_quant_fp4_pack(
                                d_ik_,
                                d_idx_k_cache_[l] + static_cast<std::size_t>(prev_comp) * idx_k_row_bytes_,
                                new_comp, c.index_head_dim, idx_k_row_bytes_, 32u, false, stream0_);
                            if (!st.ok()) return st;
                        } else {
                            st = launch_fp4_roundtrip_inplace(d_ik_, new_comp, c.index_head_dim, 32u,
                                                              false, stream0_);
                            if (!st.ok()) return st;
                            st = hip_check(hipMemcpyAsync(
                                               d_idx_k_cache_[l] + static_cast<std::size_t>(prev_comp) * c.index_head_dim * sizeof(std::uint16_t),
                                               d_ik_,
                                               static_cast<std::size_t>(new_comp) * c.index_head_dim * sizeof(std::uint16_t),
                                               hipMemcpyDeviceToDevice, stream0_),
                                           "hipMemcpyAsync(idx_k)", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        }
                    }
                }

                if (comp_len > 0u) {
                    st = launch_linear(lw.idx_wq_b, d_qr_, d_scratch_fp8_, d_scratch_scale_, d_iq_,
                                       count, stream0_);
                    if (!st.ok()) return st;
                    st = launch_rope_tail(d_iq_, count, c.index_n_heads, c.index_head_dim, RD,
                                          start_pos, 1u, false, rp, stream0_);
                    if (!st.ok()) return st;
                    st = launch_fp4_roundtrip_inplace(d_iq_, count, c.index_n_heads * c.index_head_dim,
                                                      32u, false, stream0_);
                    if (!st.ok()) return st;
                    DevLinear wp_lin{lw.idx_weights_proj, nullptr, c.index_n_heads, H, TensorDType::BF16};
                    st = launch_linear(wp_lin, d_x_, d_scratch_fp8_, d_scratch_scale_, d_iw_, count, stream0_);
                    if (!st.ok()) return st;

                    const bool is_cand_src = (c.candidate_source_layer_id >= 0 &&
                                              static_cast<std::uint32_t>(c.candidate_source_layer_id) == l);
                    const bool uses_cand = (c.candidate_source_layer_id >= 0 &&
                                            static_cast<std::uint32_t>(c.candidate_source_layer_id) < l &&
                                            has_candidates);
                    const std::uint32_t cand_blk = std::max(1u, c.candidate_block_size);
                    shared_comp_topk = std::min(c.index_topk, comp_len);
                    shared_comp_offset = win_len;
                    const std::size_t score_cap =
                        static_cast<std::size_t>(std::max(1u, idx_score_batch_)) *
                        std::max<std::uint32_t>(1u, opt_.max_seq_len);
                    const std::uint32_t batch = static_cast<std::uint32_t>(
                        std::min<std::size_t>(count, std::max<std::size_t>(1u, score_cap / comp_len)));
                    for (std::uint32_t tb = 0u; tb < count; tb += batch) {
                        const std::uint32_t b_toks = std::min(batch, count - tb);
                        const std::uint16_t* iq_tile =
                            d_iq_ + static_cast<std::size_t>(tb) * c.index_n_heads * c.index_head_dim;
                        const std::uint16_t* iw_tile = d_iw_ + static_cast<std::size_t>(tb) * c.index_n_heads;
                        const std::uint32_t* cand_in =
                            uses_cand ? (d_cand_mask_ + static_cast<std::size_t>(tb) * cand_words_stride_) : nullptr;
                        hipEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr;
                        if (opt_.profile) {
                            (void)hipEventCreate(&pe0);
                            (void)hipEventCreate(&pe1);
                            (void)hipEventCreate(&pe2);
                            (void)hipEventCreate(&pe3);
                            (void)hipEventRecord(pe0, stream0_);
                        }
                        const bool use_idx_small =
                            (opt_.index_small_opt != 0u && moe_phase != MoePhase::Prefill && b_toks <= 8u);
                        const bool use_idx_pf_all =
                            (opt_.index_prefill_wmma != 0u && moe_phase == MoePhase::Prefill);
                        if (opt_.profile) {
                            const std::size_t hb = (b_toks <= 8u) ? 0u : (b_toks <= 15u) ? 1u : (b_toks <= 31u) ? 2u : 3u;
                            ++prof_idx_tile_hist_[hb];
                        }
                        st = launch_index_score(iq_tile, shared_idx_k, kv_v41_, idx_k_row_bytes_, iw_tile,
                                                cand_in, cand_blk, cand_words_stride_, d_idx_scores_,
                                                b_toks, start_pos + tb, ratio, comp_len,
                                                c.index_n_heads, c.index_head_dim, stream0_, nullptr,
                                                opt_.sparse_opt != 0u, use_idx_small, use_idx_pf_all);
                        if (!st.ok()) return st;
                        if (opt_.profile) (void)hipEventRecord(pe1, stream0_);
                        if (is_cand_src) {
                            std::uint32_t* cand_out =
                                d_cand_mask_ + static_cast<std::size_t>(tb) * cand_words_stride_;
                            st = launch_select_candidate_blocks(d_idx_scores_, cand_out, cand_words_stride_,
                                                                b_toks, start_pos + tb, ratio, comp_len,
                                                                cand_blk, c.candidate_topk_blocks, stream0_);
                            if (!st.ok()) return st;
                        }
                        if (opt_.profile) (void)hipEventRecord(pe2, stream0_);
                        std::int32_t* topk_tile =
                            d_topk_idxs_ + static_cast<std::size_t>(tb) * shared_comp_topk;
                        st = launch_index_topk(d_idx_scores_, topk_tile, b_toks, start_pos + tb, ratio,
                                               comp_len, shared_comp_topk, shared_comp_offset, stream0_, nullptr,
                                               (opt_.sparse_opt != 0u) || use_idx_small);
                        if (!st.ok()) return st;
                        if (opt_.profile) {
                            (void)hipEventRecord(pe3, stream0_);
                            (void)hipEventSynchronize(pe3);
                            float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f;
                            (void)hipEventElapsedTime(&ms0, pe0, pe1);
                            (void)hipEventElapsedTime(&ms1, pe1, pe2);
                            (void)hipEventElapsedTime(&ms2, pe2, pe3);
                            prof_idx_score_ms_ += static_cast<double>(ms0);
                            prof_idx_cand_ms_ += static_cast<double>(ms1);
                            prof_idx_topk_ms_ += static_cast<double>(ms2);
                            ++prof_idx_score_calls_;
                            ++prof_idx_topk_calls_;
                            if (comp_len > 8192u) ++prof_idx_topk_large_;
                            prof_idx_comp_len_sum_ += comp_len;
                            (void)hipEventDestroy(pe0);
                            (void)hipEventDestroy(pe1);
                            (void)hipEventDestroy(pe2);
                            (void)hipEventDestroy(pe3);
                        }
                    }
                    if (is_cand_src) has_candidates = true;
                    shared_topk_idxs = d_topk_idxs_;
                } else {
                    shared_comp_topk = 0u;
                    shared_topk_idxs = nullptr;
                }
            }

            if (latent_ptr != nullptr && new_comp > 0u) {
                st = launch_rope_tail(latent_ptr, new_comp, 1u, HD, RD, prev_comp * ratio, ratio,
                                      false, rp, stream0_);
                if (!st.ok()) return st;
                if (kv_v41_) {
                    st = launch_kv_quant_fp4_pack(
                        latent_ptr,
                        d_comp_kv_cache_[l] + static_cast<std::size_t>(prev_comp) * comp_row_bytes_,
                        new_comp, HD, comp_row_bytes_, 16u, true, stream0_);
                    if (!st.ok()) return st;
                } else {
                    st = launch_fp4_roundtrip_inplace(latent_ptr, new_comp, HD, 16u, true, stream0_);
                    if (!st.ok()) return st;
                    st = hip_check(hipMemcpyAsync(
                                       d_comp_kv_cache_[l] + static_cast<std::size_t>(prev_comp) * HD * sizeof(std::uint16_t),
                                       latent_ptr,
                                       static_cast<std::size_t>(new_comp) * HD * sizeof(std::uint16_t),
                                       hipMemcpyDeviceToDevice, stream0_),
                                   "hipMemcpyAsync(comp_kv)", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            }
        }

        hipEvent_t sa0 = nullptr, sa1 = nullptr;
        if (opt_.profile) {
            (void)hipEventCreate(&sa0);
            (void)hipEventCreate(&sa1);
            (void)hipEventRecord(sa0, stream0_);
        }
        if (kv_v41_) {
            const bool use_kv_share =
                (opt_.attn_kv_share != 0u && moe_phase != MoePhase::Prefill && count <= 8u);
            st = launch_sparse_attn_v41(d_q_, win_ptr, win_row_bytes_,
                                        ratio > 0u ? shared_comp_kv : nullptr, comp_row_bytes_,
                                        lw.attn_sink, ratio > 0u ? shared_topk_idxs : nullptr, d_o_,
                                        count, start_pos, c.sliding_window, win_len, prefill_direct,
                                        ratio > 0u ? shared_comp_topk : 0u,
                                        ratio > 0u ? shared_comp_offset : 0u, NH, HD, stream0_,
                                        nullptr, 0u, split_win ? d_kv_packed_ : nullptr, false,
                                        use_kv_share, d_sa_split_out_, d_sa_split_ml_);
            if (!st.ok()) return st;
            if (opt_.profile) {
                (void)hipEventRecord(sa1, stream0_);
                (void)hipEventSynchronize(sa1);
                float msa = 0.0f;
                (void)hipEventElapsedTime(&msa, sa0, sa1);
                prof_sparse_attn_ms_ += static_cast<double>(msa);
                (void)hipEventDestroy(sa0);
                (void)hipEventDestroy(sa1);
            }
            if (!verify_mode && split_win) {
                st = launch_window_kv_store_bytes(d_kv_packed_, d_win_kv_[l], count, start_pos,
                                                  c.sliding_window, win_row_bytes_, stream0_);
                if (!st.ok()) return st;
            }
        } else {
            st = launch_sparse_attn(d_q_, reinterpret_cast<const std::uint16_t*>(win_ptr),
                                    ratio > 0u ? reinterpret_cast<const std::uint16_t*>(shared_comp_kv) : nullptr,
                                    lw.attn_sink, ratio > 0u ? shared_topk_idxs : nullptr, d_o_, count,
                                    start_pos, c.sliding_window, win_len, prefill_direct,
                                    ratio > 0u ? shared_comp_topk : 0u,
                                    ratio > 0u ? shared_comp_offset : 0u, NH, HD, stream0_,
                                    nullptr, 0u, split_win ? d_kv_ : nullptr, false);
            if (!st.ok()) return st;
            if (opt_.profile) {
                (void)hipEventRecord(sa1, stream0_);
                (void)hipEventSynchronize(sa1);
                float msa = 0.0f;
                (void)hipEventElapsedTime(&msa, sa0, sa1);
                prof_sparse_attn_ms_ += static_cast<double>(msa);
                (void)hipEventDestroy(sa0);
                (void)hipEventDestroy(sa1);
            }
            if (!verify_mode && split_win) {
                st = launch_window_kv_store(d_kv_, reinterpret_cast<std::uint16_t*>(d_win_kv_[l]),
                                            count, start_pos, c.sliding_window, HD, stream0_);
                if (!st.ok()) return st;
            }
        }
        st = launch_rope_tail(d_o_, count, NH, HD, RD, start_pos, 1u, true, rp, stream0_);
        if (!st.ok()) return st;
        if (lw.wo_a.dtype != TensorDType::F8_E4M3) {
            st = launch_act_quant_fp8_32_inplace(d_o_, count, NH * HD, stream0_);
            if (!st.ok()) return st;
        }
        st = launch_grouped_wo_a(lw.wo_a, d_o_, d_scratch_fp8_, d_scratch_scale_, d_oa_, count,
                                 c.o_groups, c.o_lora_rank, o_group_in, stream0_);
        if (!st.ok()) return st;
        st = launch_linear(lw.wo_b, d_oa_, d_scratch_fp8_, d_scratch_scale_, d_sub_out_, count, stream0_);
        if (!st.ok()) return st;
        if (opt_.profile) {
            st = hip_check(hipStreamSynchronize(stream0_), "prof", __FILE__, __LINE__);
            if (!st.ok()) return st;
            const double da = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_attn0).count();
            prof_attn_ms_ += da;
            if (moe_phase == MoePhase::Verify) prof_verify_attn_ms_ += da;
        }

        const auto t_mhc1 = std::chrono::steady_clock::now();
        st = launch_mhc_post(d_sub_out_, cur_h, d_post_, d_comb_, alt_h, count, HC, H, stream0_);
        if (!st.ok()) return st;
        std::swap(cur_h, alt_h);
        std::swap(cur_pre, nxt_pre);

        st = launch_mhc_mix(cur_h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, nxt_pre, d_post_,
                            d_comb_, d_mhc_scratch_, count, HC, H, c.hc_sinkhorn_iters,
                            c.rms_norm_eps, c.hc_eps, stream0_);
        if (!st.ok()) return st;
        st = launch_mhc_pre_norm(cur_h, cur_pre, lw.ffn_norm, d_x_, count, HC, H, c.rms_norm_eps,
                                 stream0_);
        if (!st.ok()) return st;
        if (opt_.profile) {
            st = hip_check(hipStreamSynchronize(stream0_), "prof", __FILE__, __LINE__);
            if (!st.ok()) return st;
            const double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mhc1).count();
            prof_mhc_ms_ += dm;
            if (moe_phase == MoePhase::Verify) prof_verify_mhc_ms_ += dm;
        }

        st = run_layer_moe(l, count, cur_h, alt_h, moe_phase);
        if (!st.ok()) return st;
        std::swap(cur_h, alt_h);
        std::swap(cur_pre, nxt_pre);
    }

    if (engram_prefetched) {
        (void)ckpt_->engram().wait_prefetch();
    }
    if (!verify_mode) {
        if (gpu_kv_clean_ && gpu_kv_valid_len_ == start_pos) {
            gpu_tokens_.insert(gpu_tokens_.end(), token_ids, token_ids + count);
            gpu_kv_valid_len_ = start_pos + count;
        } else {
            gpu_kv_clean_ = false;
        }
        pos_ += count;
    }

    if (eval_next_targets != nullptr && out_target_logprobs != nullptr) {
        const auto t_hd0 = std::chrono::steady_clock::now();
        st = launch_mhc_pre_norm(cur_h, cur_pre, ckpt_->norm_weight(),
                                 d_x_, count, HC, H, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        const std::uint32_t tile_max =
            (verify_enabled_ && max_verify_tokens_ > 0u) ? max_verify_tokens_ : 1u;
        float* logit_dev =
            (verify_enabled_ && max_verify_tokens_ > 0u) ? d_verify_logits_ : d_logits_;
        const std::uint32_t V = c.vocab_size;
        std::vector<float> host_tile(static_cast<std::size_t>(tile_max) * V);
        for (std::uint32_t r = 0u; r < count; r += tile_max) {
            const std::uint32_t cur = std::min(tile_max, count - r);
            st = run_lm_head(d_x_ + static_cast<std::size_t>(r) * H, logit_dev, cur);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpyAsync(host_tile.data(), logit_dev,
                                          static_cast<std::size_t>(cur) * V * sizeof(float),
                                          hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(eval_logits)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(eval_logits)",
                           __FILE__, __LINE__);
            if (!st.ok()) return st;
            for (std::uint32_t i = 0u; i < cur; ++i) {
                const std::uint32_t target = eval_next_targets[r + i];
                if (target == UINT32_MAX || target >= V) continue;
                const float* row = host_tile.data() + static_cast<std::size_t>(i) * V;
                float max_l = row[0];
                for (std::uint32_t v = 1u; v < V; ++v) {
                    if (row[v] > max_l) max_l = row[v];
                }
                double sum_exp = 0.0;
                for (std::uint32_t v = 0u; v < V; ++v) {
                    sum_exp += std::exp(static_cast<double>(row[v] - max_l));
                }
                const double lp = static_cast<double>(row[target] - max_l) - std::log(sum_exp);
                out_target_logprobs->push_back(static_cast<float>(lp));
            }
        }
        if (opt_.profile) {
            prof_head_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hd0).count();
        }
    } else if (out_all_argmax_ids != nullptr) {
        const auto t_hd0 = std::chrono::steady_clock::now();
        st = launch_mhc_pre_norm(cur_h, cur_pre, ckpt_->norm_weight(),
                                 d_x_, count, HC, H, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        st = run_lm_head(d_x_, d_verify_logits_, count);
        if (!st.ok()) return st;
        st = launch_argmax_rows_f32(d_verify_logits_, d_verify_ids_, count, c.vocab_size, stream0_);
        if (!st.ok()) return st;
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(std::uint32_t);
        st = hip_check(hipMemcpyAsync(h_verify_ids_, d_verify_ids_, bytes,
                                      hipMemcpyDeviceToHost, stream0_),
                       "hipMemcpyAsync(verify_ids)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        if (opt_.profile) {
            const bool ready = (hipStreamQuery(stream0_) == hipSuccess);
            const auto tw0 = std::chrono::steady_clock::now();
            if (!ready) {
                ++stat_wait_verify_id_busy_;
                st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(verify_ids)",
                               __FILE__, __LINE__);
            }
            stat_wait_verify_id_ms_ +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        } else {
            st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(verify_ids)",
                           __FILE__, __LINE__);
        }
        if (!st.ok()) return st;
        out_all_argmax_ids->assign(h_verify_ids_, h_verify_ids_ + count);
        stat_logits_d2h_bytes_ += bytes;
        ++stat_logits_d2h_syncs_;
        if (opt_.profile) {
            const double dh = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hd0).count();
            prof_head_ms_ += dh;
            if (moe_phase == MoePhase::Verify) prof_verify_head_ms_ += dh;
        }
    } else if (out_all_logits != nullptr) {
        const auto t_hd0 = std::chrono::steady_clock::now();
        st = launch_mhc_pre_norm(cur_h, cur_pre, ckpt_->norm_weight(),
                                 d_x_, count, HC, H, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        st = run_lm_head(d_x_, d_verify_logits_, count);
        if (!st.ok()) return st;
        out_all_logits->resize(static_cast<std::size_t>(count) * c.vocab_size);
        const std::size_t bytes = out_all_logits->size() * sizeof(float);
        st = hip_check(hipMemcpyAsync(out_all_logits->data(), d_verify_logits_,
                                      bytes,
                                      hipMemcpyDeviceToHost, stream0_),
                       "hipMemcpyAsync(verify_logits)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(verify_logits)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        stat_logits_d2h_bytes_ += bytes;
        ++stat_logits_d2h_syncs_;
        if (opt_.profile) {
            prof_head_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hd0).count();
        }
    } else if (out_last_logits != nullptr) {
        const auto t_hd0 = std::chrono::steady_clock::now();
        const std::size_t last_off_h = static_cast<std::size_t>(count - 1u) * HC * H;
        const std::size_t last_off_pre = static_cast<std::size_t>(count - 1u) * HC;
        st = launch_mhc_pre_norm(cur_h + last_off_h, cur_pre + last_off_pre, ckpt_->norm_weight(),
                                 d_x_, 1u, HC, H, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        st = run_lm_head(d_x_, d_logits_, 1u);
        if (!st.ok()) return st;
        out_last_logits->resize(c.vocab_size);
        const std::size_t bytes = c.vocab_size * sizeof(float);
        st = hip_check(hipMemcpyAsync(out_last_logits->data(), d_logits_,
                                      bytes, hipMemcpyDeviceToHost, stream0_),
                       "hipMemcpyAsync(logits)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(logits)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        stat_logits_d2h_bytes_ += bytes;
        ++stat_logits_d2h_syncs_;
        if (opt_.profile) {
            prof_head_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hd0).count();
        }
    } else {
        st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(end)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }

    return Status::make_ok();
}

Status Executor::embed_tokens_to_h(const std::uint32_t* token_ids, std::uint32_t count,
                                     bool is_single_decode_graph) {
    const auto& c = ckpt_->config();
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HC = c.hc_mult;
    if (ckpt_->embed_is_on_host()) {
        const std::uint16_t* src = ckpt_->host_embed_weight();
        for (std::uint32_t t = 0; t < count; ++t) {
            const std::uint32_t tid = token_ids[t];
            if (tid >= c.vocab_size) {
                return Status::out_of_range("deepseek41: token_id out of vocab range", __FILE__, __LINE__);
            }
            std::memcpy(h_embed_staging_ + static_cast<std::size_t>(t) * H,
                        src + static_cast<std::size_t>(tid) * H,
                        static_cast<std::size_t>(H) * sizeof(std::uint16_t));
        }
        Status st = hip_check(hipMemcpyAsync(d_x_, h_embed_staging_,
                                             static_cast<std::size_t>(count) * H * sizeof(std::uint16_t),
                                             hipMemcpyHostToDevice, stream0_),
                              "hipMemcpyAsync(embed_rows)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        return launch_expand_embedded_rows(d_x_, d_h_, d_pre_, count, HC, H, stream0_);
    }
    Status st = Status::make_ok();
    if (is_single_decode_graph) {
        *h_decode_tok_ = token_ids[0];
        st = hip_check(hipMemcpyAsync(d_tokens_, h_decode_tok_, sizeof(std::uint32_t),
                                      hipMemcpyHostToDevice, stream0_),
                       "hipMemcpyAsync(tok_decode)", __FILE__, __LINE__);
    } else {
        st = hip_check(hipMemcpyAsync(d_tokens_, token_ids, count * sizeof(std::uint32_t),
                                      hipMemcpyHostToDevice, stream0_),
                       "hipMemcpyAsync(tokens)", __FILE__, __LINE__);
    }
    if (!st.ok()) return st;
    return launch_embed_expand(d_tokens_, ckpt_->embed_weight(), d_h_, d_pre_, count, HC, H, stream0_);
}

Status Executor::run_lm_head(const std::uint16_t* x_bf16, float* out_f32, std::uint32_t rows) {
    const auto& c = ckpt_->config();
    if (ckpt_->head_is_int8()) {
        return launch_linear_int8_w32_to_f32(x_bf16, ckpt_->head_codes(), ckpt_->head_scales(),
                                             out_f32, rows, c.vocab_size, c.hidden_size, stream0_);
    }
    return launch_linear_bf16_to_f32(x_bf16, ckpt_->head_weight(), out_f32, rows, c.vocab_size,
                                     c.hidden_size, stream0_);
}

Status Executor::restore_prefix_checkpoint(const PrefixCheckpoint& cp) {
    if (ckpt_ != nullptr) {
        (void)ckpt_->engram().wait_prefetch();
    }
    drain_dynamic_cache();
    stat_gpu_routes_ = 0u;
    std::fill(stat_gpu_dev_routes_.begin(), stat_gpu_dev_routes_.end(), 0u);
    stat_cpu_routes_ = 0u;
    stat_stream_routes_ = 0u;
    stat_cache_promotes_ = 0u;
    if (dyn_cache_) dyn_cache_->tracker.reset_stats();
    stat_engram_ms_ = 0.0;
    prof_engram_gpu_ms_ = 0.0;
    prof_mhc_ms_ = 0.0;
    prof_attn_ms_ = 0.0;
    prof_router_shared_ms_ = 0.0;
    prof_moe_gpu_ms_ = 0.0;
    prof_moe_cpu_ms_ = 0.0;
    prof_head_ms_ = 0.0;
    prof_dspark_ms_ = 0.0;
    prof_verify_ms_ = 0.0;
    prof_commit_ms_ = 0.0;
    std::memset(stat_verify_w_rounds_, 0, sizeof(stat_verify_w_rounds_));
    stat_graph_captures_ = 0u;
    stat_graph_launches_ = 0u;
    stat_graph_fallbacks_ = 0u;
    stat_graph_build_ms_ = 0.0;
    std::memset(stat_verify_w_rows_, 0, sizeof(stat_verify_w_rows_));
    std::memset(stat_verify_w_accepted_, 0, sizeof(stat_verify_w_accepted_));
    std::memset(stat_verify_w_committed_, 0, sizeof(stat_verify_w_committed_));
    std::memset(stat_verify_w_ms_, 0, sizeof(stat_verify_w_ms_));
    stat_moe_calls_batched_ = 0u;
    stat_moe_calls_grouped_ = 0u;
    stat_moe_calls_wmma_ = 0u;
    std::memset(stat_moe_group_tok_hist_, 0, sizeof(stat_moe_group_tok_hist_));
    stat_moe_unique_experts_sum_ = 0u;
    stat_moe_gpu_calls_ = 0u;
    stat_wait_router_ms_ = 0.0;
    stat_wait_router_busy_ = 0u;
    stat_wait_xd2h_ms_ = 0.0;
    stat_wait_xd2h_busy_ = 0u;
    stat_wait_peer_ms_ = 0.0;
    stat_wait_peer_busy_ = 0u;
    stat_host_merge_ms_ = 0.0;
    stat_h2d_merge_ms_ = 0.0;
    stat_wait_verify_id_ms_ = 0.0;
    stat_wait_verify_id_busy_ = 0u;
    stat_peer_prelaunch_calls_ = 0u;
    stat_peer_done_ev_records_ = 0u;
    stat_peer_pipeline_merges_ = 0u;
    stat_hp_seq_calls_ = 0u;
    stat_hp_grp_calls_ = 0u;
    stat_hp_q85_calls_ = 0u;
    std::memset(stat_moe_phase_fp8_calls_, 0, sizeof(stat_moe_phase_fp8_calls_));
    std::memset(stat_moe_phase_hp4_calls_, 0, sizeof(stat_moe_phase_hp4_calls_));
    std::memset(stat_moe_phase_hp5_calls_, 0, sizeof(stat_moe_phase_hp5_calls_));
    std::memset(stat_moe_phase_hp_fallback_, 0, sizeof(stat_moe_phase_hp_fallback_));
    std::memset(stat_moe_phase_q85_wmma_calls_, 0, sizeof(stat_moe_phase_q85_wmma_calls_));
    std::memset(stat_moe_dev_hp_calls_, 0, sizeof(stat_moe_dev_hp_calls_));
    prof_verify_mhc_ms_ = 0.0;
    prof_verify_attn_ms_ = 0.0;
    prof_verify_router_ms_ = 0.0;
    prof_verify_moe_cpu_ms_ = 0.0;
    prof_verify_moe_gpu_ms_ = 0.0;
    prof_verify_head_ms_ = 0.0;
    prof_idx_score_ms_ = 0.0;
    prof_idx_cand_ms_ = 0.0;
    prof_idx_topk_ms_ = 0.0;
    prof_sparse_attn_ms_ = 0.0;
    prof_idx_score_calls_ = 0u;
    prof_idx_topk_calls_ = 0u;
    prof_idx_topk_large_ = 0u;
    prof_idx_comp_len_sum_ = 0u;
    std::memset(prof_idx_tile_hist_, 0, sizeof(prof_idx_tile_hist_));
    stat_spec_rounds_ = 0u;
    stat_spec_proposed_ = 0u;
    stat_spec_accepted_ = 0u;
    stat_dspark_proposed_ = 0u;
    stat_dspark_accepted_ = 0u;
    stat_dspark_conf_stops_ = 0u;
    stat_dspark_rem_limited_ = 0u;
    stat_dspark_draft_calls_ = 0u;
    std::memset(stat_dspark_len_hist_, 0, sizeof(stat_dspark_len_hist_));
    std::memset(stat_dspark_conf_stop_hist_, 0, sizeof(stat_dspark_conf_stop_hist_));
    std::memset(stat_dspark_pos_proposed_, 0, sizeof(stat_dspark_pos_proposed_));
    std::memset(stat_dspark_pos_verified_, 0, sizeof(stat_dspark_pos_verified_));
    std::memset(stat_dspark_pos_accepted_, 0, sizeof(stat_dspark_pos_accepted_));
    std::memset(stat_dspark_pos_rejected_, 0, sizeof(stat_dspark_pos_rejected_));
    stat_dspark_adaptive_switches_ = 0u;
    stat_dspark_adaptive_k_sum_ = 0u;
    stat_dspark_gpu_routes_ = 0u;
    stat_dspark_cpu_routes_ = 0u;
    stat_verify_rows_ = 0u;
    stat_committed_tokens_ = 0u;
    stat_logits_d2h_bytes_ = 0u;
    stat_logits_d2h_syncs_ = 0u;
    stat_ngram_direct_hits_ = 0u;
    stat_ngram_tail_hits_ = 0u;
    stat_ngram_dspark_skipped_ = 0u;
    stat_ngram_proposed_ = 0u;
    stat_ngram_accepted_ = 0u;
    stat_prefix_save_hint_ms_ = 0.0;
    stat_prefix_save_prompt_ms_ = 0.0;
    stat_prefix_save_final_ms_ = 0.0;
    stat_prefix_d2h_bytes_ = 0u;
    stat_prefix_h2d_bytes_ = 0u;
    stat_prefix_reused_rows_ = 0u;
    stat_prefix_saved_rows_ = 0u;
    stat_prefix_gpu_reused_rows_ = 0u;
    stat_prefix_save_count_ = 0u;

    if (cp.kv_packed_v41 != kv_v41_) {
        gpu_kv_clean_ = false;
        return Status::invalid_argument("deepseek41: prefix cache kv packing mismatch", __FILE__, __LINE__);
    }
    const auto& c = ckpt_->config();
    const std::uint32_t len = static_cast<std::uint32_t>(cp.tokens.size());
    const std::uint32_t n_layers = ckpt_->active_layers();
    if (cp.n_layers != n_layers || cp.sliding_window != c.sliding_window ||
        cp.head_dim != c.head_dim || cp.index_head_dim != c.index_head_dim) {
        gpu_kv_clean_ = false;
        return Status::invalid_argument("deepseek41: prefix cache geometry mismatch", __FILE__, __LINE__);
    }
    const std::uint32_t win_rows = std::min(len, c.sliding_window);
    const std::size_t win_bytes_per_l = static_cast<std::size_t>(win_rows) * win_row_bytes_;

    if (ckpt_->engram().enabled()) {
        ckpt_->engram().restore_history(cp.tokens.data(), cp.tokens.size());
        ckpt_->engram().reset_io_stats();
    }

    const bool use_paged = (opt_.prefix_cache_mode == 1u && cp.paged);
    std::uint32_t common_gpu_len = 0u;
    if (use_paged && gpu_kv_clean_) {
        const std::uint32_t lim = std::min({len, gpu_kv_valid_len_, static_cast<std::uint32_t>(gpu_tokens_.size())});
        while (common_gpu_len < lim && gpu_tokens_[common_gpu_len] == cp.tokens[common_gpu_len]) {
            ++common_gpu_len;
        }
    }
    const bool reuse_gpu_kv = (use_paged && common_gpu_len > 0u);

    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) {
        gpu_kv_clean_ = false;
        return st;
    }
    if (dspark_buf_base_ != nullptr) {
        st = hip_check(hipMemsetAsync(dspark_buf_base_, 0, dspark_buf_cap_, stream0_),
                       "hipMemsetAsync(dspark_restore)", __FILE__, __LINE__);
        if (!st.ok()) {
            gpu_kv_clean_ = false;
            return st;
        }
    }
    if (!reuse_gpu_kv) {
        st = hip_check(hipMemsetAsync(kv_base_, 0, kv_cap_, stream0_), "hipMemsetAsync(kv_restore)",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            gpu_kv_clean_ = false;
            return st;
        }
    }

    for (std::uint32_t l = 0; l < n_layers; ++l) {
        if (win_bytes_per_l > 0u) {
            st = hip_check(hipMemcpyAsync(d_win_kv_[l], cp.win_kv.data() + static_cast<std::size_t>(l) * win_bytes_per_l,
                                          win_bytes_per_l, hipMemcpyHostToDevice, stream0_),
                           "hipMemcpyAsync(win_kv_restore)", __FILE__, __LINE__);
            if (!st.ok()) {
                gpu_kv_clean_ = false;
                return st;
            }
            stat_prefix_h2d_bytes_ += win_bytes_per_l;
        }
    }
    auto restore_paged_rows = [&](std::uint8_t* dst_base,
                                  std::uint32_t row_bytes,
                                  std::uint32_t page_rows,
                                  std::uint32_t total_rows,
                                  std::uint32_t skip_rows,
                                  const std::vector<std::shared_ptr<const KvPage>>& pages,
                                  const std::vector<std::uint8_t>& tail) -> Status {
        if (skip_rows >= total_rows) {
            stat_prefix_gpu_reused_rows_ += total_rows;
            return Status::make_ok();
        }
        stat_prefix_gpu_reused_rows_ += skip_rows;
        if (page_rows == 0u || row_bytes == 0u) return Status::make_ok();
        const std::uint32_t full_pages = total_rows / page_rows;
        const std::uint32_t start_page = skip_rows / page_rows;
        for (std::uint32_t pi = start_page; pi < full_pages; ++pi) {
            const std::uint32_t p_begin = pi * page_rows;
            const std::uint32_t row_lo = std::max(skip_rows, p_begin);
            const std::uint32_t off_rows = row_lo - p_begin;
            const std::uint32_t copy_rows = page_rows - off_rows;
            const std::size_t bytes = static_cast<std::size_t>(copy_rows) * row_bytes;
            const std::size_t src_off = static_cast<std::size_t>(off_rows) * row_bytes;
            const std::size_t dst_off = static_cast<std::size_t>(row_lo) * row_bytes;
            if (pi >= pages.size() || pages[pi] == nullptr ||
                pages[pi]->data.size() < src_off + bytes) {
                return Status::invalid_argument("deepseek41: prefix cache page truncated", __FILE__, __LINE__);
            }
            Status pst = hip_check(
                hipMemcpyAsync(dst_base + dst_off, pages[pi]->data.data() + src_off,
                               bytes, hipMemcpyHostToDevice, stream0_),
                "hipMemcpyAsync(paged_kv_restore)", __FILE__, __LINE__);
            if (!pst.ok()) return pst;
            stat_prefix_h2d_bytes_ += bytes;
        }
        const std::uint32_t tail_begin = full_pages * page_rows;
        if (total_rows > tail_begin) {
            const std::uint32_t row_lo = std::max(skip_rows, tail_begin);
            const std::uint32_t off_rows = row_lo - tail_begin;
            const std::uint32_t copy_rows = total_rows - row_lo;
            const std::size_t bytes = static_cast<std::size_t>(copy_rows) * row_bytes;
            const std::size_t src_off = static_cast<std::size_t>(off_rows) * row_bytes;
            const std::size_t dst_off = static_cast<std::size_t>(row_lo) * row_bytes;
            if (tail.size() < src_off + bytes) {
                return Status::invalid_argument("deepseek41: prefix cache tail truncated", __FILE__, __LINE__);
            }
            Status pst = hip_check(
                hipMemcpyAsync(dst_base + dst_off, tail.data() + src_off,
                               bytes, hipMemcpyHostToDevice, stream0_),
                "hipMemcpyAsync(paged_kv_tail_restore)", __FILE__, __LINE__);
            if (!pst.ok()) return pst;
            stat_prefix_h2d_bytes_ += bytes;
        }
        return Status::make_ok();
    };
    for (const auto& src : cp.kv_sources) {
        const std::uint32_t l = src.layer_id;
        if (l >= n_layers) continue;
        if (src.ratio != c.compress_ratios[l]) {
            gpu_kv_clean_ = false;
            return Status::invalid_argument("deepseek41: prefix cache ratio mismatch", __FILE__, __LINE__);
        }
        if (cp.paged) {
            if (src.comp_row_bytes != comp_row_bytes_ ||
                (src.has_idx_k && src.idx_k_row_bytes != idx_k_row_bytes_)) {
                gpu_kv_clean_ = false;
                return Status::invalid_argument("deepseek41: prefix cache row_bytes mismatch", __FILE__, __LINE__);
            }
            const std::uint32_t skip_rows = (reuse_gpu_kv && src.ratio > 0u) ? (common_gpu_len / src.ratio) : 0u;
            if (src.comp_rows > 0u && d_comp_kv_cache_[l] != nullptr) {
                st = restore_paged_rows(d_comp_kv_cache_[l], src.comp_row_bytes, src.page_rows,
                                        src.comp_rows, skip_rows, src.comp_kv_pages, src.comp_kv_tail);
                if (!st.ok()) {
                    gpu_kv_clean_ = false;
                    return st;
                }
            }
            if (src.has_idx_k && src.comp_rows > 0u && d_idx_k_cache_[l] != nullptr) {
                st = restore_paged_rows(d_idx_k_cache_[l], src.idx_k_row_bytes, src.page_rows,
                                        src.comp_rows, skip_rows, src.idx_k_pages, src.idx_k_tail);
                if (!st.ok()) {
                    gpu_kv_clean_ = false;
                    return st;
                }
            }
        } else {
            if (!src.comp_kv.empty() && d_comp_kv_cache_[l] != nullptr) {
                st = hip_check(hipMemcpyAsync(d_comp_kv_cache_[l], src.comp_kv.data(),
                                              src.comp_kv.size(), hipMemcpyHostToDevice, stream0_),
                               "hipMemcpyAsync(comp_kv_cache_restore)", __FILE__, __LINE__);
                if (!st.ok()) {
                    gpu_kv_clean_ = false;
                    return st;
                }
                stat_prefix_h2d_bytes_ += src.comp_kv.size();
            }
            if (!src.idx_k.empty() && d_idx_k_cache_[l] != nullptr) {
                st = hip_check(hipMemcpyAsync(d_idx_k_cache_[l], src.idx_k.data(),
                                              src.idx_k.size(), hipMemcpyHostToDevice, stream0_),
                               "hipMemcpyAsync(idx_k_cache_restore)", __FILE__, __LINE__);
                if (!st.ok()) {
                    gpu_kv_clean_ = false;
                    return st;
                }
                stat_prefix_h2d_bytes_ += src.idx_k.size();
            }
        }
        if (!src.comp_kv_state.empty() && d_comp_kv_state_[l] != nullptr) {
            st = hip_check(hipMemcpyAsync(d_comp_kv_state_[l], src.comp_kv_state.data(),
                                          src.comp_kv_state.size() * sizeof(float),
                                          hipMemcpyHostToDevice, stream0_),
                           "hipMemcpyAsync(comp_kv_state_restore)", __FILE__, __LINE__);
            if (!st.ok()) {
                gpu_kv_clean_ = false;
                return st;
            }
            stat_prefix_h2d_bytes_ += src.comp_kv_state.size() * sizeof(float);
        }
        if (!src.comp_sc_state.empty() && d_comp_sc_state_[l] != nullptr) {
            st = hip_check(hipMemcpyAsync(d_comp_sc_state_[l], src.comp_sc_state.data(),
                                          src.comp_sc_state.size() * sizeof(float),
                                          hipMemcpyHostToDevice, stream0_),
                           "hipMemcpyAsync(comp_sc_state_restore)", __FILE__, __LINE__);
            if (!st.ok()) {
                gpu_kv_clean_ = false;
                return st;
            }
            stat_prefix_h2d_bytes_ += src.comp_sc_state.size() * sizeof(float);
        }
    }
    if (dspark_enabled_ && cp.has_dspark_kv) {
        const std::size_t ds_win_elems = static_cast<std::size_t>(win_rows) * c.head_dim;
        const std::uint32_t ds_layers = ckpt_->dspark().num_layers;
        for (std::uint32_t ml = 0; ml < ds_layers; ++ml) {
            if (ds_win_elems > 0u) {
                st = hip_check(hipMemcpyAsync(d_dspark_win_kv_[ml],
                                              cp.dspark_win_kv.data() + static_cast<std::size_t>(ml) * ds_win_elems,
                                              ds_win_elems * sizeof(std::uint16_t),
                                              hipMemcpyHostToDevice, stream0_),
                               "hipMemcpyAsync(dspark_win_kv_restore)", __FILE__, __LINE__);
                if (!st.ok()) {
                    gpu_kv_clean_ = false;
                    return st;
                }
                stat_prefix_h2d_bytes_ += ds_win_elems * sizeof(std::uint16_t);
            }
        }
    }
    pos_ = len;
    st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(prefix_restore)", __FILE__, __LINE__);
    if (!st.ok()) {
        gpu_kv_clean_ = false;
        return st;
    }
    gpu_tokens_ = cp.tokens;
    gpu_kv_valid_len_ = len;
    gpu_kv_clean_ = true;
    ++gpu_kv_gen_;
    return Status::make_ok();
}

Status Executor::save_prefix_checkpoint(const std::uint32_t* tokens, std::uint32_t len,
                                        bool include_dspark, double* save_ms_bucket) {
    if (!prefix_cache_.enabled() || tokens == nullptr || len == 0u || ckpt_ == nullptr) {
        return Status::make_ok();
    }
    const bool store_dspark = include_dspark && dspark_enabled_;
    if (prefix_cache_.has_exact(tokens, len, store_dspark)) {
        return Status::make_ok();
    }
    const auto t_sv0 = std::chrono::steady_clock::now();
    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(prefix_save)", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const auto& c = ckpt_->config();
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t idim = c.index_head_dim;
    const std::uint32_t n_layers = ckpt_->active_layers();
    const std::uint32_t win_rows = std::min(len, c.sliding_window);
    const std::size_t win_bytes_per_l = static_cast<std::size_t>(win_rows) * win_row_bytes_;
    const bool use_paged = (opt_.prefix_cache_mode == 1u);
    const PrefixCheckpoint* parent =
        use_paged ? prefix_cache_.find_best_prefix_for_save(tokens, len, n_layers, c.sliding_window,
                                                           HD, idim, kv_v41_)
                  : nullptr;
    const std::uint32_t parent_len = (parent != nullptr) ? static_cast<std::uint32_t>(parent->tokens.size()) : 0u;

    PrefixCheckpoint cp{};
    cp.tokens.assign(tokens, tokens + len);
    cp.n_layers = n_layers;
    cp.sliding_window = c.sliding_window;
    cp.head_dim = HD;
    cp.index_head_dim = idim;
    cp.kv_packed_v41 = kv_v41_;
    cp.paged = use_paged;
    cp.win_kv.resize(static_cast<std::size_t>(cp.n_layers) * win_bytes_per_l);

    auto find_parent_src = [&](std::uint32_t lid) -> const KvSourceCheckpoint* {
        if (parent == nullptr) return nullptr;
        for (const auto& ps : parent->kv_sources) {
            if (ps.layer_id == lid) return &ps;
        }
        return nullptr;
    };
    auto save_paged_rows = [&](const std::uint8_t* dev_base,
                               std::uint32_t row_bytes,
                               std::uint32_t clen,
                               const std::vector<std::shared_ptr<const KvPage>>* p_pages,
                               std::uint32_t p_full_pages,
                               std::vector<std::shared_ptr<const KvPage>>& out_pages,
                               std::vector<std::uint8_t>& out_tail) -> Status {
        constexpr std::uint32_t kP = PrefixCache::kDefaultPageRows;
        const std::uint32_t full_pages = clen / kP;
        const std::uint32_t tail_rows = clen % kP;
        const std::uint32_t reuse_pages =
            (p_pages != nullptr) ? std::min({full_pages, p_full_pages, static_cast<std::uint32_t>(p_pages->size())}) : 0u;
        out_pages.reserve(full_pages);
        for (std::uint32_t pi = 0u; pi < reuse_pages; ++pi) {
            out_pages.push_back((*p_pages)[pi]);
        }
        stat_prefix_reused_rows_ += static_cast<std::uint64_t>(reuse_pages) * kP;
        const std::size_t page_bytes = static_cast<std::size_t>(kP) * row_bytes;
        for (std::uint32_t pi = reuse_pages; pi < full_pages; ++pi) {
            auto pg = std::make_shared<KvPage>();
            pg->data.resize(page_bytes);
            const std::size_t off = static_cast<std::size_t>(pi) * page_bytes;
            Status pst = hip_check(hipMemcpy(pg->data.data(), dev_base + off, page_bytes,
                                             hipMemcpyDeviceToHost),
                                   "hipMemcpy(paged_kv_save)", __FILE__, __LINE__);
            if (!pst.ok()) return pst;
            stat_prefix_d2h_bytes_ += page_bytes;
            stat_prefix_saved_rows_ += kP;
            out_pages.push_back(std::move(pg));
        }
        if (tail_rows > 0u) {
            const std::size_t tail_bytes = static_cast<std::size_t>(tail_rows) * row_bytes;
            const std::size_t off = static_cast<std::size_t>(full_pages) * page_bytes;
            out_tail.resize(tail_bytes);
            Status pst = hip_check(hipMemcpy(out_tail.data(), dev_base + off, tail_bytes,
                                             hipMemcpyDeviceToHost),
                                   "hipMemcpy(paged_kv_tail_save)", __FILE__, __LINE__);
            if (!pst.ok()) return pst;
            stat_prefix_d2h_bytes_ += tail_bytes;
            stat_prefix_saved_rows_ += tail_rows;
        }
        return Status::make_ok();
    };

    for (std::uint32_t l = 0; l < cp.n_layers; ++l) {
        if (win_bytes_per_l > 0u) {
            st = hip_check(hipMemcpy(cp.win_kv.data() + static_cast<std::size_t>(l) * win_bytes_per_l,
                                     d_win_kv_[l], win_bytes_per_l, hipMemcpyDeviceToHost),
                           "hipMemcpy(win_kv_save)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            stat_prefix_d2h_bytes_ += win_bytes_per_l;
        }
        if (c.is_kv_source(l)) {
            KvSourceCheckpoint src{};
            src.layer_id = l;
            src.ratio = c.compress_ratios[l];
            const std::uint32_t clen = len / src.ratio;
            if (use_paged) {
                src.page_rows = PrefixCache::kDefaultPageRows;
                src.comp_row_bytes = comp_row_bytes_;
                src.idx_k_row_bytes = idx_k_row_bytes_;
                src.comp_rows = clen;
                src.has_idx_k = (d_idx_k_cache_[l] != nullptr);
                const KvSourceCheckpoint* psrc = find_parent_src(l);
                const bool p_ok = (psrc != nullptr && psrc->ratio == src.ratio &&
                                   psrc->page_rows == src.page_rows &&
                                   psrc->comp_row_bytes == src.comp_row_bytes &&
                                   (!src.has_idx_k || (psrc->has_idx_k && psrc->idx_k_row_bytes == src.idx_k_row_bytes)));
                const std::uint32_t p_full =
                    p_ok ? ((parent_len / src.ratio) / src.page_rows) : 0u;
                if (clen > 0u && d_comp_kv_cache_[l] != nullptr) {
                    st = save_paged_rows(d_comp_kv_cache_[l], src.comp_row_bytes, clen,
                                         p_ok ? &psrc->comp_kv_pages : nullptr, p_full,
                                         src.comp_kv_pages, src.comp_kv_tail);
                    if (!st.ok()) return st;
                    if (src.has_idx_k) {
                        st = save_paged_rows(d_idx_k_cache_[l], src.idx_k_row_bytes, clen,
                                             p_ok ? &psrc->idx_k_pages : nullptr, p_full,
                                             src.idx_k_pages, src.idx_k_tail);
                        if (!st.ok()) return st;
                    }
                }
            } else if (clen > 0u && d_comp_kv_cache_[l] != nullptr) {
                src.comp_kv.resize(static_cast<std::size_t>(clen) * comp_row_bytes_);
                st = hip_check(hipMemcpy(src.comp_kv.data(), d_comp_kv_cache_[l],
                                         src.comp_kv.size(), hipMemcpyDeviceToHost),
                               "hipMemcpy(comp_kv_save)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                stat_prefix_d2h_bytes_ += src.comp_kv.size();
                stat_prefix_saved_rows_ += clen;
                if (d_idx_k_cache_[l] != nullptr) {
                    src.idx_k.resize(static_cast<std::size_t>(clen) * idx_k_row_bytes_);
                    st = hip_check(hipMemcpy(src.idx_k.data(), d_idx_k_cache_[l],
                                             src.idx_k.size(), hipMemcpyDeviceToHost),
                                   "hipMemcpy(idx_k_save)", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    stat_prefix_d2h_bytes_ += src.idx_k.size();
                }
            }
            if (src.ratio > 1u && (len % src.ratio) != 0u &&
                d_comp_kv_state_[l] != nullptr && d_comp_sc_state_[l] != nullptr) {
                src.comp_kv_state.resize(HD);
                src.comp_sc_state.resize(HD);
                st = hip_check(hipMemcpy(src.comp_kv_state.data(), d_comp_kv_state_[l],
                                         static_cast<std::size_t>(HD) * sizeof(float),
                                         hipMemcpyDeviceToHost),
                               "hipMemcpy(comp_kv_state_save)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipMemcpy(src.comp_sc_state.data(), d_comp_sc_state_[l],
                                         static_cast<std::size_t>(HD) * sizeof(float),
                                         hipMemcpyDeviceToHost),
                               "hipMemcpy(comp_sc_state_save)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                stat_prefix_d2h_bytes_ += static_cast<std::size_t>(HD) * sizeof(float) * 2u;
            }
            cp.kv_sources.push_back(std::move(src));
        }
    }
    if (store_dspark) {
        cp.has_dspark_kv = true;
        const std::size_t ds_win_elems = static_cast<std::size_t>(win_rows) * HD;
        const std::uint32_t ds_layers = ckpt_->dspark().num_layers;
        cp.dspark_win_kv.resize(static_cast<std::size_t>(ds_layers) * ds_win_elems);
        for (std::uint32_t ml = 0; ml < ds_layers; ++ml) {
            if (ds_win_elems > 0u) {
                st = hip_check(hipMemcpy(cp.dspark_win_kv.data() + static_cast<std::size_t>(ml) * ds_win_elems,
                                         d_dspark_win_kv_[ml], ds_win_elems * sizeof(std::uint16_t),
                                         hipMemcpyDeviceToHost),
                               "hipMemcpy(dspark_win_kv_save)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                stat_prefix_d2h_bytes_ += ds_win_elems * sizeof(std::uint16_t);
            }
        }
    }
    prefix_cache_.put(std::move(cp));
    ++stat_prefix_save_count_;
    if (save_ms_bucket != nullptr) {
        *save_ms_bucket +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sv0).count();
    }
    return Status::make_ok();
}

Status Executor::commit_verify(std::uint32_t start_pos, std::uint32_t accept_total,
                               std::size_t engram_hist_before) {
    const auto& c = ckpt_->config();
    const std::uint32_t n_layers = ckpt_->active_layers();
    const std::uint32_t HD = c.head_dim;

    pos_ = start_pos + accept_total;
    if (ckpt_->engram().enabled()) {
        ckpt_->engram().truncate_history(engram_hist_before + accept_total);
    }

    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        if (kv_v41_) {
            st = launch_window_kv_store_bytes(d_win_kv_staging_[l], d_win_kv_[l], accept_total,
                                              start_pos, c.sliding_window, win_row_bytes_, stream0_);
        } else {
            st = launch_window_kv_store(reinterpret_cast<const std::uint16_t*>(d_win_kv_staging_[l]),
                                        reinterpret_cast<std::uint16_t*>(d_win_kv_[l]),
                                        accept_total, start_pos, c.sliding_window, HD, stream0_);
        }
        if (!st.ok()) return st;
        if (c.is_kv_source(l) && c.compress_ratios[l] > 1u && (pos_ & 1u) != 0u) {
            const std::size_t idx = static_cast<std::size_t>(accept_total - 1u) * HD;
            st = hip_check(hipMemcpyAsync(d_comp_kv_state_[l], d_comp_kv_staging_[l] + idx,
                                          static_cast<std::size_t>(HD) * sizeof(float),
                                          hipMemcpyDeviceToDevice, stream0_),
                           "hipMemcpyAsync(comp_kv_restore)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpyAsync(d_comp_sc_state_[l], d_comp_sc_staging_[l] + idx,
                                          static_cast<std::size_t>(HD) * sizeof(float),
                                          hipMemcpyDeviceToDevice, stream0_),
                           "hipMemcpyAsync(comp_sc_restore)", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }
    }
    return seed_dspark_kv(start_pos, accept_total);
}

Status Executor::seed_dspark_kv(std::uint32_t start_pos, std::uint32_t count) {
    if (!dspark_enabled_ || count == 0u) return Status::make_ok();
    const auto& c = ckpt_->config();
    const auto& ds = ckpt_->dspark();
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t RD = c.qk_rope_head_dim;

    RopeParams rp{};
    rp.theta = c.rope_theta;
    rp.yarn_factor = 1.0f;
    rp.yarn_orig_len = 0u;

    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;

    st = launch_linear(ds.main_proj, d_main_hidden_, d_scratch_fp8_, d_scratch_scale_, d_main_x_,
                       count, stream0_);
    if (!st.ok()) return st;
    st = launch_rmsnorm(d_main_x_, ds.main_norm, d_main_x_, count, H, c.rms_norm_eps, stream0_);
    if (!st.ok()) return st;

    for (std::uint32_t ml = 0; ml < ds.num_layers; ++ml) {
        const auto& lw = ds.layers[ml];
        st = launch_linear(lw.wkv, d_main_x_, d_scratch_fp8_, d_scratch_scale_, d_kv_, count, stream0_);
        if (!st.ok()) return st;
        st = launch_rmsnorm(d_kv_, lw.kv_norm, d_kv_, count, HD, c.rms_norm_eps, stream0_);
        if (!st.ok()) return st;
        st = launch_rope_tail(d_kv_, count, 1u, HD, RD, start_pos, 1u, false, rp, stream0_);
        if (!st.ok()) return st;
        st = launch_act_quant_fp8_32_inplace(d_kv_, count, HD, stream0_);
        if (!st.ok()) return st;
        st = launch_window_kv_store(d_kv_, d_dspark_win_kv_[ml], count, start_pos,
                                    c.sliding_window, HD, stream0_);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status Executor::run_dspark_layer_moe(std::uint32_t mtp_idx, std::uint32_t tokens,
                                      const std::uint16_t* cur_h, std::uint16_t* alt_h) {
    const auto& c = ckpt_->config();
    const auto& lw = ckpt_->dspark().layers[mtp_idx];
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t I = c.moe_intermediate_size;
    const std::uint32_t n_exp = c.dspark_n_routed_experts;
    const std::uint32_t topk = c.dspark_num_experts_per_tok;

    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;

    st = launch_moe_router(d_x_, lw.gate_weight, lw.gate_weight_dtype, lw.gate_bias,
                           d_router_scores_, d_route_ids_, d_route_weights_, tokens, H,
                           n_exp, topk, c.norm_topk_prob, c.routed_scaling_factor, stream0_);
    if (!st.ok()) return st;

    const std::size_t total_routes = static_cast<std::size_t>(tokens) * topk;
    const std::size_t elem_th = static_cast<std::size_t>(tokens) * H;
    st = hip_check(hipMemcpyAsync(h_route_ids_, d_route_ids_,
                                  total_routes * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream0_),
                   "hipMemcpyAsync(ds_route_ids)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpyAsync(h_route_weights_, d_route_weights_,
                                  total_routes * sizeof(float), hipMemcpyDeviceToHost, stream0_),
                   "hipMemcpyAsync(ds_route_weights)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpyAsync(h_moe_in_bf16_, d_x_,
                                  elem_th * sizeof(std::uint16_t), hipMemcpyDeviceToHost, stream0_),
                   "hipMemcpyAsync(ds_moe_in)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipEventRecord(router_done_ev_, stream0_), "hipEventRecord(ds_router)", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const bool use_ds_sh_graph =
        (opt_.hip_graph_ext != 0u && opt_.enable_hip_graph && !opt_.profile &&
         tokens == c.dspark_block_size && mtp_idx < dspark_shared_graphs_.size() &&
         !dspark_graphs_failed_);
    bool ran_ds_sh = false;
    if (use_ds_sh_graph) {
        hipGraphExec_t& ge = dspark_shared_graphs_[mtp_idx];
        if (ge == nullptr) {
            const auto t_gb0 = std::chrono::steady_clock::now();
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream0_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                const Status cap_st = emit_dspark_shared(mtp_idx, tokens);
                const hipError_t end_err = hipStreamEndCapture(stream0_, &g);
                if (cap_st.ok() && end_err == hipSuccess && g != nullptr &&
                    hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess) {
                    ++stat_graph_captures_;
                    stat_graph_build_ms_ +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_gb0)
                            .count();
                } else {
                    ge = nullptr;
                    dspark_graphs_failed_ = true;
                    ++stat_graph_fallbacks_;
                }
                if (g != nullptr) (void)hipGraphDestroy(g);
            } else {
                dspark_graphs_failed_ = true;
                ++stat_graph_fallbacks_;
            }
        }
        if (ge != nullptr) {
            st = hip_check(hipGraphLaunch(ge, stream0_), "hipGraphLaunch(ds_sh)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            ++stat_graph_launches_;
            ran_ds_sh = true;
        }
    }
    if (!ran_ds_sh) {
        st = emit_dspark_shared(mtp_idx, tokens);
        if (!st.ok()) return st;
    }

    st = hip_check(hipEventSynchronize(router_done_ev_), "hipEventSynchronize(ds_router)", __FILE__, __LINE__);
    if (!st.ok()) return st;

    for (auto& v : dev_routes_) v.clear();
    cpu_routes_.clear();
    const bool rec_ds = opt_.record_dspark_profile && mtp_idx < dspark_route_counts_.size();
    if (rec_ds) {
        dspark_recorded_rows_[mtp_idx] += tokens;
    }
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < topk; ++k) {
            const std::uint32_t e = static_cast<std::uint32_t>(h_route_ids_[t * topk + k]);
            const float w = h_route_weights_[t * topk + k];
            if (rec_ds && e < dspark_route_counts_[mtp_idx].size()) {
                ++dspark_route_counts_[mtp_idx][e];
            }
            const ExpertLocation loc = lw.expert_loc[e];
            if (loc.device_slot >= 0) {
                dev_routes_[static_cast<std::size_t>(loc.device_slot)].push_back(
                    GpuMoeRoute{loc.expert_index, t, w});
                ++stat_dspark_gpu_routes_;
            } else {
                cpu_routes_.push_back(CpuMoeRoute{e, t, w});
                ++stat_dspark_cpu_routes_;
            }
        }
    }

    for (std::size_t pi = 0; pi < peers_.size(); ++pi) {
        const auto& routes = dev_routes_[pi + 1u];
        if (routes.empty()) continue;
        auto& ps = peers_[pi];
        st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(ds_peer)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipMemcpyAsync(ps.x_bf16, h_moe_in_bf16_, elem_th * sizeof(std::uint16_t),
                                      hipMemcpyHostToDevice, ps.stream),
                       "hipMemcpyAsync(ds_peer_x)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = launch_act_quant_fp8_32(ps.x_bf16, ps.x_fp8, ps.x_scale, tokens, H, ps.stream);
        if (!st.ok()) return st;
        st = hip_check(hipMemsetAsync(ps.out_f32, 0, elem_th * sizeof(float), ps.stream),
                       "hipMemsetAsync(ds_peer_out)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        const auto& gex = lw.gpu_experts[pi + 1u];
        for (const auto& rt : routes) {
            const auto& ex = gex[rt.local_expert];
            const std::uint8_t* xf = ps.x_fp8 + static_cast<std::size_t>(rt.token) * H;
            const std::uint8_t* xs = ps.x_scale + static_cast<std::size_t>(rt.token) * (H / 32u);
            st = launch_mxfp4_gate_up_swiglu_quant(ex.w1, ex.w3, xf, xs, ps.mid_fp8, ps.mid_scale,
                                                   1u, c.swiglu_limit, rt.weight, ps.stream);
            if (!st.ok()) return st;
            st = launch_mxfp4_linear(ex.w2, ps.mid_fp8, ps.mid_scale, nullptr,
                                     ps.out_f32 + static_cast<std::size_t>(rt.token) * H, 1u,
                                     ps.stream);
            if (!st.ok()) return st;
        }
        st = hip_check(hipMemcpyAsync(ps.host_out_f32, ps.out_f32, elem_th * sizeof(float),
                                      hipMemcpyDeviceToHost, ps.stream),
                       "hipMemcpyAsync(ds_peer_out)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }

    st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice(ds_0)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (!dev_routes_[0].empty()) {
        std::uint8_t* mid_fp8_buf = d_scratch_fp8_ + elem_th;
        std::uint8_t* mid_sc_buf = d_scratch_scale_ + static_cast<std::size_t>(tokens) * (H >> 5);
        const auto& gex0 = lw.gpu_experts[0];
        for (const auto& rt : dev_routes_[0]) {
            const auto& ex = gex0[rt.local_expert];
            const std::uint8_t* xf = d_scratch_fp8_ + static_cast<std::size_t>(rt.token) * H;
            const std::uint8_t* xs = d_scratch_scale_ + static_cast<std::size_t>(rt.token) * (H / 32u);
            st = launch_mxfp4_gate_up_swiglu_quant(ex.w1, ex.w3, xf, xs, mid_fp8_buf, mid_sc_buf,
                                                   1u, c.swiglu_limit, rt.weight, stream0_);
            if (!st.ok()) return st;
            st = launch_mxfp4_linear(ex.w2, mid_fp8_buf, mid_sc_buf, nullptr,
                                     d_moe_out_f32_ + static_cast<std::size_t>(rt.token) * H, 1u,
                                     stream0_);
            if (!st.ok()) return st;
        }
    }

    if (!cpu_routes_.empty()) {
        st = cpu_moe_->run(lw.host_experts.data(), static_cast<std::uint32_t>(lw.host_experts.size()),
                           cpu_routes_.data(), static_cast<std::uint32_t>(cpu_routes_.size()),
                           h_moe_in_bf16_, tokens, H, I, c.swiglu_limit, h_moe_cpu_f32_);
        if (!st.ok()) return st;
    }

    std::vector<const float*> active_peer_outs;
    active_peer_outs.reserve(peers_.size());
    for (std::size_t pi = 0; pi < peers_.size(); ++pi) {
        if (dev_routes_[pi + 1u].empty()) continue;
        auto& ps = peers_[pi];
        st = hip_check(hipSetDevice(ps.device_id), "hipSetDevice(ds_peer_sync)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipStreamSynchronize(ps.stream), "hipStreamSynchronize(ds_peer)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        active_peer_outs.push_back(ps.host_out_f32);
    }

    const float* host_h2d_src = !cpu_routes_.empty() ? h_moe_cpu_f32_ : nullptr;
    if (!active_peer_outs.empty()) {
        std::size_t pi = 0u;
        if (host_h2d_src == nullptr) {
            if (active_peer_outs.size() == 1u) {
                host_h2d_src = active_peer_outs[0u];
                pi = 1u;
            } else {
                st = cpu_moe_->sum2_f32(h_moe_cpu_f32_, active_peer_outs[0u], active_peer_outs[1u],
                                        elem_th);
                if (!st.ok()) return st;
                host_h2d_src = h_moe_cpu_f32_;
                pi = 2u;
            }
        }
        while (pi + 1u < active_peer_outs.size()) {
            st = cpu_moe_->add2_f32_inplace(h_moe_cpu_f32_, active_peer_outs[pi],
                                            active_peer_outs[pi + 1u], elem_th);
            if (!st.ok()) return st;
            pi += 2u;
        }
        if (pi < active_peer_outs.size()) {
            st = cpu_moe_->add_f32_inplace(h_moe_cpu_f32_, active_peer_outs[pi], elem_th);
            if (!st.ok()) return st;
        }
    }

    const bool host_has_data = (host_h2d_src != nullptr);
    st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice(ds_merge)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (host_has_data) {
        if (dev_routes_[0].empty()) {
            st = hip_check(hipMemcpyAsync(d_moe_out_f32_, host_h2d_src, elem_th * sizeof(float),
                                          hipMemcpyHostToDevice, stream0_),
                           "hipMemcpyAsync(ds_cpu_moe)", __FILE__, __LINE__);
            if (!st.ok()) return st;
        } else {
            st = hip_check(hipMemcpyAsync(d_moe_peer_f32_, host_h2d_src, elem_th * sizeof(float),
                                          hipMemcpyHostToDevice, stream0_),
                           "hipMemcpyAsync(ds_cpu_moe2)", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }
    }

    if ((H & 7u) == 0u && c.hc_mult <= 8u) {
        const void* peer_ptr = (host_has_data && !dev_routes_[0].empty())
                                   ? static_cast<const void*>(d_moe_peer_f32_)
                                   : nullptr;
        return launch_add_moe_peer_and_mhc_post(d_moe_out_f32_, peer_ptr, false, d_sh_out_, cur_h,
                                                d_post_, d_comb_, alt_h, tokens, c.hc_mult, H,
                                                stream0_);
    }
    if (host_has_data && !dev_routes_[0].empty()) {
        st = launch_add_f32_inplace(d_moe_out_f32_, d_moe_peer_f32_,
                                    static_cast<std::uint32_t>(elem_th), stream0_);
        if (!st.ok()) return st;
    }
    st = launch_add_bf16_f32_to_bf16(d_moe_out_f32_, d_sh_out_, d_sub_out_,
                                     static_cast<std::uint32_t>(elem_th), stream0_);
    if (!st.ok()) return st;
    return launch_mhc_post(d_sub_out_, cur_h, d_post_, d_comb_, alt_h, tokens, c.hc_mult, H, stream0_);
}

Status Executor::run_dspark_draft(std::uint32_t cur_pos, std::uint32_t anchor_tok,
                                  std::uint32_t n_drafts, float temperature,
                                  std::uint64_t& rng_state,
                                  std::vector<std::uint32_t>& out_drafts,
                                  std::vector<std::vector<float>>* out_draft_logits,
                                  std::vector<SparseDist>* out_draft_dists,
                                  SamplingScratch* scratch) {
    const auto t_ds0 = std::chrono::steady_clock::now();
    const auto& c = ckpt_->config();
    const auto& ds = ckpt_->dspark();
    const std::uint32_t B = c.dspark_block_size;
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t HC = c.hc_mult;
    const std::uint32_t HD = c.head_dim;
    const std::uint32_t NH = c.num_attention_heads;
    const std::uint32_t RD = c.qk_rope_head_dim;
    const std::uint32_t o_group_in = (NH * HD) / c.o_groups;
    const std::uint32_t V = c.vocab_size;
    const std::uint32_t R = c.dspark_markov_rank;

    RopeParams rp{};
    rp.theta = c.rope_theta;
    rp.yarn_factor = 1.0f;
    rp.yarn_orig_len = 0u;

    Status st = hip_check(hipSetDevice(ckpt_->devices()[0]), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;

    std::vector<std::uint32_t> draft_in(B, c.dspark_noise_token_id);
    draft_in[0] = anchor_tok;
    st = embed_tokens_to_h(draft_in.data(), B, false);
    if (!st.ok()) return st;

    std::uint16_t* cur_h = d_h_;
    std::uint16_t* alt_h = d_h_alt_;
    float* cur_pre = d_pre_;
    float* nxt_pre = d_next_pre_;

    const bool use_ds_graph =
        (opt_.hip_graph_ext != 0u && opt_.enable_hip_graph && !opt_.profile &&
         !dspark_graphs_failed_ && ds.num_layers <= dspark_pre_moe_graphs_.size());
    if (use_ds_graph) {
        *h_decode_pos_ = cur_pos;
        st = hip_check(hipMemcpyAsync(d_decode_pos_, h_decode_pos_, sizeof(std::uint32_t),
                                      hipMemcpyHostToDevice, stream0_),
                       "hipMemcpyAsync(ds_pos)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }

    for (std::uint32_t ml = 0; ml < ds.num_layers; ++ml) {
        bool ran_ds_pre = false;
        if (use_ds_graph) {
            hipGraphExec_t& ge = dspark_pre_moe_graphs_[ml];
            if (ge == nullptr) {
                const auto t_gb0 = std::chrono::steady_clock::now();
                (void)hipStreamSynchronize(stream0_);
                hipGraph_t g = nullptr;
                if (hipStreamBeginCapture(stream0_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    const Status cap_st =
                        emit_dspark_pre_moe(ml, cur_h, alt_h, cur_pre, nxt_pre, d_decode_pos_);
                    const hipError_t end_err = hipStreamEndCapture(stream0_, &g);
                    if (cap_st.ok() && end_err == hipSuccess && g != nullptr &&
                        hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess) {
                        ++stat_graph_captures_;
                        stat_graph_build_ms_ +=
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_gb0)
                                .count();
                    } else {
                        ge = nullptr;
                        dspark_graphs_failed_ = true;
                        ++stat_graph_fallbacks_;
                    }
                    if (g != nullptr) (void)hipGraphDestroy(g);
                } else {
                    dspark_graphs_failed_ = true;
                    ++stat_graph_fallbacks_;
                }
            }
            if (ge != nullptr) {
                st = hip_check(hipGraphLaunch(ge, stream0_), "hipGraphLaunch(ds_pre)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                ++stat_graph_launches_;
                ran_ds_pre = true;
            }
        }
        if (!ran_ds_pre) {
            const auto& lw = ds.layers[ml];
            st = launch_mhc_mix(cur_h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, nxt_pre,
                                d_post_, d_comb_, d_mhc_scratch_, B, HC, H, c.hc_sinkhorn_iters,
                                c.rms_norm_eps, c.hc_eps, stream0_);
            if (!st.ok()) return st;
            st = launch_mhc_pre_norm(cur_h, cur_pre, lw.attn_norm, d_x_, B, HC, H, c.rms_norm_eps,
                                     stream0_);
            if (!st.ok()) return st;

            if (lw.wq_a.dtype == TensorDType::F8_E4M3 && lw.wkv.dtype == TensorDType::F8_E4M3) {
                st = launch_act_quant_fp8_32(d_x_, d_scratch_fp8_, d_scratch_scale_, B, H, stream0_);
                if (!st.ok()) return st;
                st = launch_linear_prequant(lw.wq_a, d_scratch_fp8_, d_scratch_scale_, d_qr_, B, stream0_);
                if (!st.ok()) return st;
                st = launch_linear_prequant(lw.wkv, d_scratch_fp8_, d_scratch_scale_, d_kv_, B, stream0_);
                if (!st.ok()) return st;
            } else {
                st = launch_linear(lw.wq_a, d_x_, d_scratch_fp8_, d_scratch_scale_, d_qr_, B, stream0_);
                if (!st.ok()) return st;
                st = launch_linear(lw.wkv, d_x_, d_scratch_fp8_, d_scratch_scale_, d_kv_, B, stream0_);
                if (!st.ok()) return st;
            }
            st = launch_rmsnorm(d_qr_, lw.q_norm, d_qr_, B, c.q_lora_rank, c.rms_norm_eps, stream0_);
            if (!st.ok()) return st;
            st = launch_linear(lw.wq_b, d_qr_, d_scratch_fp8_, d_scratch_scale_, d_q_, B, stream0_);
            if (!st.ok()) return st;
            st = launch_rope_tail(d_q_, B, NH, HD, RD, cur_pos, 1u, false, rp, stream0_);
            if (!st.ok()) return st;

            st = launch_rmsnorm(d_kv_, lw.kv_norm, d_kv_, B, HD, c.rms_norm_eps, stream0_);
            if (!st.ok()) return st;
            st = launch_rope_tail(d_kv_, B, 1u, HD, RD, cur_pos, 1u, false, rp, stream0_);
            if (!st.ok()) return st;
            st = launch_act_quant_fp8_32_inplace(d_kv_, B, HD, stream0_);
            if (!st.ok()) return st;

            st = launch_sparse_attn(d_q_, d_dspark_win_kv_[ml], nullptr, lw.attn_sink, nullptr, d_o_,
                                    B, cur_pos, c.sliding_window, c.sliding_window, false, 0u, 0u,
                                    NH, HD, stream0_, nullptr, 0u, d_kv_, true);
            if (!st.ok()) return st;
            st = launch_rope_tail(d_o_, B, NH, HD, RD, cur_pos, 1u, true, rp, stream0_);
            if (!st.ok()) return st;
            if (lw.wo_a.dtype != TensorDType::F8_E4M3) {
                st = launch_act_quant_fp8_32_inplace(d_o_, B, NH * HD, stream0_);
                if (!st.ok()) return st;
            }
            st = launch_grouped_wo_a(lw.wo_a, d_o_, d_scratch_fp8_, d_scratch_scale_, d_oa_, B,
                                     c.o_groups, c.o_lora_rank, o_group_in, stream0_);
            if (!st.ok()) return st;
            st = launch_linear(lw.wo_b, d_oa_, d_scratch_fp8_, d_scratch_scale_, d_sub_out_, B, stream0_);
            if (!st.ok()) return st;

            st = launch_mhc_post(d_sub_out_, cur_h, d_post_, d_comb_, alt_h, B, HC, H, stream0_);
            if (!st.ok()) return st;
            st = launch_mhc_mix(alt_h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, cur_pre, d_post_,
                                d_comb_, d_mhc_scratch_, B, HC, H, c.hc_sinkhorn_iters,
                                c.rms_norm_eps, c.hc_eps, stream0_);
            if (!st.ok()) return st;
            st = launch_mhc_pre_norm(alt_h, nxt_pre, lw.ffn_norm, d_x_, B, HC, H, c.rms_norm_eps,
                                     stream0_);
            if (!st.ok()) return st;
        }
        std::swap(cur_h, alt_h);
        std::swap(cur_pre, nxt_pre);

        st = run_dspark_layer_moe(ml, B, cur_h, alt_h);
        if (!st.ok()) return st;
        std::swap(cur_h, alt_h);
        std::swap(cur_pre, nxt_pre);
    }

    const bool use_conf = (ds.confidence_proj != nullptr && opt_.dspark_conf_threshold > 0.0f && R > 0u);
    const std::uint32_t k_steps = std::min(n_drafts, B);
    st = launch_mhc_pre_norm(cur_h, cur_pre, ds.norm, d_x_, B, HC, H, c.rms_norm_eps, stream0_,
                             use_conf ? d_sub_out_ : nullptr);
    if (!st.ok()) return st;
    const std::uint32_t head_rows = opt_.dspark_head_trim ? k_steps : B;
    st = run_lm_head(d_x_, d_dspark_logits_, head_rows);
    if (!st.ok()) return st;

    out_drafts.clear();
    out_drafts.reserve(k_steps);
    if (out_draft_logits != nullptr) {
        out_draft_logits->clear();
        out_draft_logits->reserve(k_steps);
    }
    if (out_draft_dists != nullptr) {
        out_draft_dists->clear();
        out_draft_dists->reserve(k_steps);
    }

    const bool use_gpu_argmax = (temperature <= 0.0f && out_draft_logits == nullptr &&
                                 out_draft_dists == nullptr &&
                                 opt_.gpu_argmax_mode > 0u && d_dspark_ids_ != nullptr &&
                                 h_dspark_ids_ != nullptr && h_dspark_conf_ != nullptr);
    const bool use_markov = (ds.markov_embed != nullptr && ds.markov_head != nullptr && R > 0u);
    if (use_gpu_argmax && opt_.gpu_argmax_mode >= 2u) {
        h_dspark_ids_[0] = anchor_tok;
        st = hip_check(hipMemcpyAsync(d_dspark_ids_, h_dspark_ids_, sizeof(std::uint32_t),
                                      hipMemcpyHostToDevice, stream0_),
                       "hipMemcpyAsync(ds_anchor_id)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        for (std::uint32_t i = 0; i < k_steps; ++i) {
            float* row_dev = d_dspark_logits_ + static_cast<std::size_t>(i) * V;
            std::uint16_t* emb_dev = d_dspark_markov_emb_ + static_cast<std::size_t>(i) * R;
            if (use_markov) {
                st = launch_gather_bf16_row_from_ptr(ds.markov_embed, d_dspark_ids_ + i,
                                                     emb_dev, R, stream0_);
                if (!st.ok()) return st;
                st = launch_add_bf16_matvec_to_f32(emb_dev, ds.markov_head, row_dev, V, R, stream0_);
                if (!st.ok()) return st;
            }
            if (use_conf) {
                st = launch_dspark_confidence(d_sub_out_ + static_cast<std::size_t>(i) * H, emb_dev,
                                              ds.confidence_proj, d_dspark_conf_ + i, 1u, H, R,
                                              stream0_);
                if (!st.ok()) return st;
            }
            st = launch_argmax_rows_f32(row_dev, d_dspark_ids_ + i + 1u, 1u, V, stream0_);
            if (!st.ok()) return st;
        }
        const std::size_t id_bytes = static_cast<std::size_t>(k_steps) * sizeof(std::uint32_t);
        const std::size_t conf_bytes = use_conf ? (static_cast<std::size_t>(k_steps) * sizeof(float)) : 0u;
        if (use_conf) {
            st = hip_check(hipMemcpyAsync(h_dspark_conf_, d_dspark_conf_, conf_bytes,
                                          hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(ds_conf_batch)", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }
        st = hip_check(hipMemcpyAsync(h_dspark_ids_ + 1u, d_dspark_ids_ + 1u, id_bytes,
                                      hipMemcpyDeviceToHost, stream0_),
                       "hipMemcpyAsync(ds_ids_batch)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(ds_batch)",
                       __FILE__, __LINE__);
        if (!st.ok()) return st;
        stat_logits_d2h_bytes_ += id_bytes + conf_bytes;
        ++stat_logits_d2h_syncs_;
        float cum_prob = 1.0f;
        for (std::uint32_t i = 0; i < k_steps; ++i) {
            if (use_conf) {
                const float prob = 1.0f / (1.0f + std::exp(-h_dspark_conf_[i]));
                cum_prob *= prob;
                if (cum_prob < opt_.dspark_conf_threshold) {
                    ++stat_dspark_conf_stops_;
                    if (i < 9u) ++stat_dspark_conf_stop_hist_[i];
                    break;
                }
            }
            out_drafts.push_back(h_dspark_ids_[i + 1u]);
        }
    } else if (use_gpu_argmax) {
        std::uint32_t prev_tok = anchor_tok;
        float cum_prob = 1.0f;
        for (std::uint32_t i = 0; i < k_steps; ++i) {
            float* row_dev = d_dspark_logits_ + static_cast<std::size_t>(i) * V;
            std::uint16_t* emb_dev = d_dspark_markov_emb_ + static_cast<std::size_t>(i) * R;
            if (use_markov) {
                st = launch_gather_bf16_row(ds.markov_embed, prev_tok, emb_dev, R, stream0_);
                if (!st.ok()) return st;
                st = launch_add_bf16_matvec_to_f32(emb_dev, ds.markov_head, row_dev, V, R, stream0_);
                if (!st.ok()) return st;
            }
            if (use_conf) {
                st = launch_dspark_confidence(d_sub_out_ + static_cast<std::size_t>(i) * H, emb_dev,
                                              ds.confidence_proj, d_dspark_conf_ + i, 1u, H, R,
                                              stream0_);
                if (!st.ok()) return st;
                st = hip_check(hipMemcpyAsync(h_dspark_conf_ + i, d_dspark_conf_ + i, sizeof(float),
                                              hipMemcpyDeviceToHost, stream0_),
                               "hipMemcpyAsync(ds_conf_id)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                stat_logits_d2h_bytes_ += sizeof(float);
            }
            st = launch_argmax_rows_f32(row_dev, d_dspark_ids_ + i + 1u, 1u, V, stream0_);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpyAsync(h_dspark_ids_ + i + 1u, d_dspark_ids_ + i + 1u,
                                          sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(ds_id)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(ds_id)",
                           __FILE__, __LINE__);
            if (!st.ok()) return st;
            stat_logits_d2h_bytes_ += sizeof(std::uint32_t);
            ++stat_logits_d2h_syncs_;
            if (use_conf) {
                const float prob = 1.0f / (1.0f + std::exp(-h_dspark_conf_[i]));
                cum_prob *= prob;
                if (cum_prob < opt_.dspark_conf_threshold) {
                    ++stat_dspark_conf_stops_;
                    if (i < 9u) ++stat_dspark_conf_stop_hist_[i];
                    break;
                }
            }
            prev_tok = h_dspark_ids_[i + 1u];
            out_drafts.push_back(prev_tok);
        }
    } else {
        std::vector<float> row_logits(V);
        std::vector<std::uint8_t> no_seen;
        std::mt19937_64 local_rng(rng_state);
        std::uint32_t prev_tok = anchor_tok;
        float cum_prob = 1.0f;
        for (std::uint32_t i = 0; i < k_steps; ++i) {
            float* row_dev = d_dspark_logits_ + static_cast<std::size_t>(i) * V;
            std::uint16_t* emb_dev = d_dspark_markov_emb_ + static_cast<std::size_t>(i) * R;
            if (use_markov) {
                st = launch_gather_bf16_row(ds.markov_embed, prev_tok, emb_dev, R, stream0_);
                if (!st.ok()) return st;
                st = launch_add_bf16_matvec_to_f32(emb_dev, ds.markov_head, row_dev, V, R, stream0_);
                if (!st.ok()) return st;
            }
            float conf_val = 0.0f;
            if (use_conf) {
                st = launch_dspark_confidence(d_sub_out_ + static_cast<std::size_t>(i) * H, emb_dev,
                                              ds.confidence_proj, d_dspark_conf_ + i, 1u, H, R, stream0_);
                if (!st.ok()) return st;
                st = hip_check(hipMemcpyAsync(&conf_val, d_dspark_conf_ + i, sizeof(float),
                                              hipMemcpyDeviceToHost, stream0_),
                               "hipMemcpyAsync(ds_conf)", __FILE__, __LINE__);
                if (!st.ok()) return st;
                stat_logits_d2h_bytes_ += sizeof(float);
            }
            const std::size_t row_bytes = V * sizeof(float);
            st = hip_check(hipMemcpyAsync(row_logits.data(), row_dev, row_bytes,
                                          hipMemcpyDeviceToHost, stream0_),
                           "hipMemcpyAsync(ds_logits)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipStreamSynchronize(stream0_), "hipStreamSynchronize(ds_logits)", __FILE__, __LINE__);
            if (!st.ok()) return st;
            stat_logits_d2h_bytes_ += row_bytes;
            ++stat_logits_d2h_syncs_;
            if (use_conf) {
                const float prob = 1.0f / (1.0f + std::exp(-conf_val));
                cum_prob *= prob;
                if (cum_prob < opt_.dspark_conf_threshold) {
                    ++stat_dspark_conf_stops_;
                    if (i < 9u) ++stat_dspark_conf_stop_hist_[i];
                    break;
                }
            }
            if (out_draft_logits != nullptr) {
                out_draft_logits->push_back(row_logits);
            }
            if (temperature <= 0.0f) {
                prev_tok = argmax_f32(row_logits.data(), V);
            } else if (out_draft_dists != nullptr && scratch != nullptr) {
                SparseDist qd{};
                build_filtered_sparse_dist(row_logits.data(), V, temperature, 1.0f, 0.0f, 0u,
                                           *scratch, qd);
                prev_tok = sample_from_sparse_probs(qd.probs, qd.best_idx, local_rng);
                qd.sample_idx = prev_tok;
                qd.sample_prob = 0.0f;
                for (const auto& kv : qd.probs) {
                    if (kv.first == prev_tok) {
                        qd.sample_prob = kv.second;
                        break;
                    }
                }
                out_draft_dists->push_back(std::move(qd));
            } else {
                prev_tok = sample_logits(row_logits, no_seen, temperature, 1.0f, 0.0f, 0u, 0.0f, local_rng);
            }
            out_drafts.push_back(prev_tok);
        }
        rng_state = local_rng();
    }

    ++stat_dspark_draft_calls_;
    const std::size_t dl = std::min<std::size_t>(out_drafts.size(), 8u);
    ++stat_dspark_len_hist_[dl];
    prof_dspark_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
    return Status::make_ok();
}

Status Executor::save_expert_profile(const std::string& path) const {
    if (!opt_.record_expert_profile || ckpt_ == nullptr) {
        return Status::invalid_state("deepseek41: expert profile recording was not enabled", __FILE__, __LINE__);
    }
    using Json = nlohmann::json;
    const std::uint32_t n_layers = ckpt_->active_layers();
    const std::uint32_t n_experts = ckpt_->config().n_routed_experts;
    Json root;
    root["format"] = "shelf-expert-stats/1";
    root["model"] = "deepseek41";
    root["n_layers"] = n_layers;
    root["n_experts"] = n_experts;
    root["tokens"] = {
        {"prefill", recorded_prefill_tokens_},
        {"decode", recorded_decode_tokens_},
        {"decode_only", recorded_decode_only_tokens_},
        {"verify", recorded_verify_tokens_},
    };
    root["counts"] = {
        {"prefill", prefill_route_counts_},
        {"decode", decode_route_counts_},
        {"decode_only", decode_only_route_counts_},
        {"verify", verify_route_counts_},
    };

    std::ofstream out(path);
    if (!out.is_open()) {
        return Status::invalid_argument("deepseek41: cannot write expert profile", __FILE__, __LINE__).with_context(path);
    }
    out << root.dump() << "\n";
    if (!out.good()) {
        return Status::invalid_state("deepseek41: failed writing expert profile", __FILE__, __LINE__).with_context(path);
    }
    return Status::make_ok();
}

Status Executor::save_dspark_expert_profile(const std::string& path) const {
    if (!opt_.record_dspark_profile || ckpt_ == nullptr || !ckpt_->has_dspark()) {
        return Status::invalid_state("deepseek41: dspark profile recording was not enabled",
                                     __FILE__, __LINE__);
    }
    using Json = nlohmann::json;
    const auto& ds = ckpt_->dspark();
    const auto& c = ckpt_->config();
    Json root;
    root["format"] = "shelf-dspark-expert-stats/1";
    root["model"] = "deepseek41";
    root["n_layers"] = ds.num_layers;
    root["n_experts"] = c.dspark_n_routed_experts;
    root["top_k"] = c.dspark_num_experts_per_tok;
    root["rows"] = dspark_recorded_rows_;
    root["counts"] = dspark_route_counts_;
    std::ofstream out(path);
    if (!out.is_open()) {
        return Status::invalid_argument("deepseek41: cannot write dspark expert profile",
                                        __FILE__, __LINE__)
            .with_context(path);
    }
    out << root.dump() << "\n";
    if (!out.good()) {
        return Status::invalid_state("deepseek41: failed writing dspark expert profile",
                                     __FILE__, __LINE__)
            .with_context(path);
    }
    return Status::make_ok();
}

Status Executor::forward(const std::uint32_t* token_ids, std::uint32_t count,
                         std::vector<float>& out_last_logits) {
    if (count == 0u) return Status::invalid_argument("deepseek41: empty token sequence", __FILE__, __LINE__);
    std::uint32_t off = 0u;
    while (off < count) {
        const std::uint32_t chunk = std::min(count - off, opt_.max_prefill_tokens);
        const bool is_last = (off + chunk == count);
        Status st = forward_chunk(token_ids + off, chunk, is_last ? &out_last_logits : nullptr);
        if (!st.ok()) return st;
        off += chunk;
    }
    return Status::make_ok();
}

Result<std::vector<float>> Executor::eval_logprobs(const std::vector<std::uint32_t>& token_ids) {
    const auto& c = ckpt_->config();
    if (token_ids.size() < 2u) {
        return Status::invalid_argument("deepseek41: eval_logprobs requires at least 2 tokens", __FILE__, __LINE__);
    }
    if (token_ids.size() > opt_.max_seq_len) {
        return Status::out_of_range("deepseek41: eval_logprobs exceeds max_seq_len", __FILE__, __LINE__);
    }
    for (std::uint32_t tid : token_ids) {
        if (tid >= c.vocab_size) {
            return Status::out_of_range("deepseek41: token_id out of vocab range", __FILE__, __LINE__);
        }
    }
    Status st = reset();
    if (!st.ok()) return st;
    if (ckpt_->engram().enabled()) {
        ckpt_->engram().reset_sequence();
    ckpt_->engram().reset_io_stats();
    }

    const std::size_t n = token_ids.size();
    std::vector<float> logprobs;
    logprobs.reserve(n - 1u);
    std::vector<std::uint32_t> targets;

    std::size_t off = 0u;
    while (off < n) {
        const std::uint32_t chunk = static_cast<std::uint32_t>(
            std::min<std::size_t>(n - off, opt_.max_prefill_tokens));
        targets.resize(chunk);
        for (std::uint32_t j = 0u; j < chunk; ++j) {
            const std::size_t abs = off + j;
            targets[j] = (abs + 1u < n) ? token_ids[abs + 1u] : UINT32_MAX;
        }
        st = forward_chunk(token_ids.data() + off, chunk, nullptr, false, nullptr, false,
                           targets.data(), &logprobs);
        if (!st.ok()) return st;
        off += chunk;
    }
    return logprobs;
}

Result<std::vector<float>> Executor::eval_logprobs_phased(
    const std::vector<std::uint32_t>& token_ids,
    std::uint32_t prefix_tokens,
    std::uint32_t tail_phase_mode,
    std::uint32_t tail_verify_width) {
    if (tail_phase_mode == 0u || prefix_tokens == 0u || prefix_tokens >= token_ids.size()) {
        return eval_logprobs(token_ids);
    }
    const auto& c = ckpt_->config();
    if (token_ids.size() < 2u || token_ids.size() > opt_.max_seq_len) {
        return Status::out_of_range("deepseek41: eval_logprobs_phased length out of range", __FILE__, __LINE__);
    }
    for (std::uint32_t tid : token_ids) {
        if (tid >= c.vocab_size) {
            return Status::out_of_range("deepseek41: token_id out of vocab range", __FILE__, __LINE__);
        }
    }
    Status st = reset();
    if (!st.ok()) return st;
    if (ckpt_->engram().enabled()) {
        ckpt_->engram().reset_sequence();
        ckpt_->engram().reset_io_stats();
    }
    const std::size_t n = token_ids.size();
    std::vector<float> logprobs;
    logprobs.reserve(n - 1u);
    std::vector<std::uint32_t> targets;
    std::size_t off = 0u;
    while (off < prefix_tokens) {
        const std::uint32_t chunk = static_cast<std::uint32_t>(
            std::min<std::size_t>(prefix_tokens - off, opt_.max_prefill_tokens));
        targets.resize(chunk);
        for (std::uint32_t j = 0u; j < chunk; ++j) {
            const std::size_t abs = off + j;
            targets[j] = (abs + 1u < n) ? token_ids[abs + 1u] : UINT32_MAX;
        }
        st = forward_chunk(token_ids.data() + off, chunk, nullptr, false, nullptr, false,
                           targets.data(), &logprobs, nullptr, MoePhase::Prefill);
        if (!st.ok()) return st;
        off += chunk;
    }
    const std::uint32_t step = (tail_phase_mode == 1u)
                                   ? 1u
                                   : std::clamp<std::uint32_t>(tail_verify_width, 2u, 8u);
    const MoePhase ph = (tail_phase_mode == 1u) ? MoePhase::Decode : MoePhase::Verify;
    while (off < n) {
        const std::uint32_t chunk = static_cast<std::uint32_t>(
            std::min<std::size_t>(n - off, step));
        targets.resize(chunk);
        for (std::uint32_t j = 0u; j < chunk; ++j) {
            const std::size_t abs = off + j;
            targets[j] = (abs + 1u < n) ? token_ids[abs + 1u] : UINT32_MAX;
        }
        st = forward_chunk(token_ids.data() + off, chunk, nullptr, false, nullptr, false,
                           targets.data(), &logprobs, nullptr, ph);
        if (!st.ok()) return st;
        off += chunk;
    }
    return logprobs;
}

Result<GenerationResult> Executor::generate(
    const std::vector<std::uint32_t>& prompt_ids, std::uint32_t max_new_tokens,
    const SamplingParams& sampling,
    const std::function<bool(std::uint32_t)>& on_token,
    const std::function<bool()>& should_cancel,
    std::vector<float>* prefill_logits,
    std::uint32_t prefix_cache_save_hint) {
    if (prompt_ids.empty()) {
        return Status::invalid_argument("deepseek41: prompt must not be empty", __FILE__, __LINE__);
    }
    if (max_new_tokens == 0u) {
        return Status::invalid_argument("deepseek41: max_new_tokens must be > 0", __FILE__, __LINE__);
    }
    if (prompt_ids.size() + max_new_tokens > opt_.max_seq_len) {
        return Status::out_of_range("deepseek41: prompt + max_new_tokens exceeds max_seq_len", __FILE__, __LINE__);
    }

    GenerationResult out{};
    out.tokens.reserve(max_new_tokens);
    out.finish_reason = "length";

    if (should_cancel && should_cancel()) {
        out.finish_reason = "cancelled";
        return out;
    }

    const auto& c = ckpt_->config();
    const std::uint32_t vocab_size = c.vocab_size;
    const std::uint32_t eos = c.eos_token_id;
    const bool use_spec =
        verify_enabled_ && max_new_tokens > 1u && sampling.presence_penalty == 0.0f &&
        !sampling.has_post_thinking && sampling.reasoning_budget_tokens == 0u;

    const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt_ids.size());
    std::uint32_t restored_tokens = 0u;
    std::uint32_t saved_checkpoint_tokens = 0u;
    double prefix_restore_ms = 0.0;
    double prefix_search_ms = 0.0;
    Status st = Status::make_ok();

    const auto t_sr0 = std::chrono::steady_clock::now();
    const PrefixCheckpoint* hit_cp =
        prefix_cache_.enabled()
            ? prefix_cache_.find_best_strict_prefix(prompt_ids.data(), prompt_len, dspark_enabled_)
            : nullptr;
    prefix_search_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sr0).count();
    if (hit_cp != nullptr) {
        const auto t_res0 = std::chrono::steady_clock::now();
        restored_tokens = static_cast<std::uint32_t>(hit_cp->tokens.size());
        st = restore_prefix_checkpoint(*hit_cp);
        if (!st.ok()) return st;
        prefix_restore_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_res0).count();
    } else {
        st = reset();
        if (!st.ok()) return st;
    }

    bool cache_policy_switched = false;
    if (dyn_cache_) {
        const std::uint64_t prev_sw = dyn_cache_->tracker.auto_stats.switches;
        dyn_cache_->tracker.begin_request(prompt_len - restored_tokens);
        cache_policy_switched = (dyn_cache_->tracker.auto_stats.switches != prev_sw);
    }

    std::vector<float> logits;
    const auto t_pre0 = std::chrono::steady_clock::now();
    while (pos_ < prompt_len) {
        if (should_cancel && should_cancel()) {
            out.finish_reason = "cancelled";
            return out;
        }
        std::uint32_t next_end = std::min(prompt_len, pos_ + opt_.max_prefill_tokens);
        if (prefix_cache_.enabled() && prefix_cache_save_hint > pos_ && prefix_cache_save_hint < next_end) {
            next_end = prefix_cache_save_hint;
        }
        const std::uint32_t chunk_len = next_end - pos_;
        const std::uint32_t chunk_start = pos_;
        const bool want_logits = (next_end == prompt_len);
        st = forward_chunk(prompt_ids.data() + chunk_start, chunk_len,
                           want_logits ? &logits : nullptr, false, nullptr, dspark_enabled_,
                           nullptr, nullptr, nullptr, MoePhase::Prefill);
        if (!st.ok()) return st;
        if (dspark_enabled_) {
            const std::uint32_t keep = std::min(chunk_len, main_hidden_cap_);
            st = seed_dspark_kv(chunk_start + chunk_len - keep, keep);
            if (!st.ok()) return st;
        }
        if (prefix_cache_.enabled() && next_end == prefix_cache_save_hint && next_end < prompt_len) {
            st = save_prefix_checkpoint(prompt_ids.data(), next_end, dspark_enabled_,
                                        &stat_prefix_save_hint_ms_);
            if (!st.ok()) return st;
            saved_checkpoint_tokens = next_end;
        }
    }
    const auto t_pre1 = std::chrono::steady_clock::now();

    if (prefix_cache_.enabled() && prompt_len >= 16u && prompt_len > restored_tokens) {
        st = save_prefix_checkpoint(prompt_ids.data(), prompt_len, dspark_enabled_,
                                    &stat_prefix_save_prompt_ms_);
        if (!st.ok()) return st;
        saved_checkpoint_tokens = prompt_len;
    }

    if (prefill_logits != nullptr) {
        *prefill_logits = logits;
    }

    std::vector<std::uint8_t> seen(vocab_size, 0u);
    std::mt19937_64 rng(sampling.seed ? sampling.seed : 0x9E3779B97F4A7C15ull);
    bool in_thinking = initial_in_thinking(prompt_ids, sampling);
    std::uint32_t thinking_tokens = 0u;
    std::vector<std::uint32_t> forced_queue;
    std::size_t forced_pos = 0u;

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (use_spec) {
        if (opt_.enable_ngram) {
            ngram_.reset();
            ngram_.ingest_span(prompt_ids.data(), prompt_ids.size());
        }
        std::uint32_t first_tok = sample_logits(logits, seen, sampling.temperature, sampling.top_p,
                                                sampling.min_p, sampling.top_k, 0.0f, rng);
        out.tokens.push_back(first_tok);
        bool done_gen = false;
        if (on_token && !on_token(first_tok)) {
            out.finish_reason = "cancelled";
            done_gen = true;
        } else if (!sampling.ignore_eos && first_tok == eos) {
            out.finish_reason = "stop";
            done_gen = true;
        } else if (out.tokens.size() >= max_new_tokens) {
            out.finish_reason = "length";
            done_gen = true;
        } else if (opt_.enable_ngram) {
            ngram_.ingest(first_tok);
        }

        std::uint32_t anchor = first_tok;
        std::uint64_t draft_rng_state = rng();
        std::vector<std::uint32_t> drafts;
        std::vector<std::uint8_t> draft_is_ngram;
        std::vector<std::vector<float>> draft_logits;
        std::vector<SparseDist> draft_dists;
        SamplingScratch samp_scratch;
        SparseDist p_sparse{};
        std::vector<std::uint32_t> verify_in;
        std::vector<float> verify_logits;
        std::vector<std::uint32_t> verify_ids;
        std::vector<float> p_probs;
        std::vector<float> q_probs;
        std::vector<float> resid_probs;
        const bool use_samp_opt = (opt_.sampling_opt != 0u);
        double sampling_cpu_ms = 0.0;
        std::uint64_t sampling_q_reused = 0u;
        std::uint64_t sampling_draft_saved_bytes = 0u;
        std::uint64_t sampling_reject_ops = 0u;
        std::uint64_t sampling_rejects = 0u;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const bool use_ds_adaptive =
            dspark_enabled_ && opt_.dspark_adaptive && (sampling.temperature <= 0.0f) &&
            (dspark_draft_tokens_ >= 2u);
        std::uint32_t adapt_k = dspark_draft_tokens_;
        std::uint32_t adapt_win_rounds = 0u;
        std::uint64_t adapt_win_commit = 0u;
        double adapt_win_ms = 0.0;
        std::uint32_t adapt_pos_ver[8]{};
        std::uint32_t adapt_pos_acc[8]{};
        std::uint32_t adapt_prev_k = dspark_draft_tokens_;
        double adapt_prev_rate = 0.0;
        bool adapt_has_probe = false;
        std::uint32_t adapt_windows_since_grow = 0u;
        SpecPolicyState sp_state{};
        const SpecPolicy eff_sp_policy =
            (sampling.temperature > 0.0f && opt_.spec_policy == SpecPolicy::Auto)
                ? SpecPolicy::Fixed
                : opt_.spec_policy;
        sp_state.init(eff_sp_policy, dspark_enabled_, opt_.enable_ngram);
        if (cache_policy_switched && opt_.policy_coordination != 0u &&
            opt_.expert_cache_policy == ExpertCachePolicy::Auto &&
            eff_sp_policy == SpecPolicy::Auto && sampling.temperature <= 0.0f &&
            dyn_cache_) {
            sp_state.on_cache_policy_changed(dyn_cache_->tracker.auto_stats.last_reason);
        }

        while (!done_gen && out.tokens.size() < max_new_tokens) {
            if (should_cancel && should_cancel()) {
                out.finish_reason = "cancelled";
                break;
            }
            const std::uint32_t rem = max_new_tokens - static_cast<std::uint32_t>(out.tokens.size());
            const std::uint32_t room = (opt_.max_seq_len > pos_) ? (opt_.max_seq_len - pos_) : 0u;
            if (room == 0u) {
                out.finish_reason = "length";
                break;
            }
            const std::uint32_t spec_max =
                std::min(max_verify_tokens_ - 1u, std::min(rem - 1u, room - 1u));
            const std::uint32_t ng_cap =
                opt_.enable_ngram ? std::min(ngram_.config().max_drafts, spec_max) : 0u;
            const std::uint32_t ds_target_k = use_ds_adaptive ? adapt_k : dspark_draft_tokens_;
            const std::uint32_t ds_cap =
                dspark_enabled_ ? std::min(ds_target_k, spec_max) : 0u;
            if (dspark_enabled_ && ds_target_k > spec_max && spec_max > 0u) {
                ++stat_dspark_rem_limited_;
            }
            if (spec_max == 0u || (ng_cap == 0u && ds_cap == 0u)) {
                st = forward_chunk(&anchor, 1u, &logits, false, nullptr, dspark_enabled_,
                                   nullptr, nullptr, nullptr, MoePhase::Decode);
                if (!st.ok()) return st;
                if (dspark_enabled_) {
                    st = seed_dspark_kv(pos_ - 1u, 1u);
                    if (!st.ok()) return st;
                }
                const std::uint32_t last_tok = sample_logits(
                    logits, seen, sampling.temperature, sampling.top_p, sampling.min_p, sampling.top_k,
                    0.0f, rng);
                out.tokens.push_back(last_tok);
                if (on_token && !on_token(last_tok)) {
                    out.finish_reason = "cancelled";
                } else if (!sampling.ignore_eos && last_tok == eos) {
                    out.finish_reason = "stop";
                } else {
                    out.finish_reason = "length";
                }
                break;
            }

            const std::size_t prev_out_len = out.tokens.size();
            const SpecMode round_mode = sp_state.mode;
            const bool round_use_ds = sp_state.use_dspark();
            const bool round_use_ng = sp_state.use_ngram();
            const auto t_sp_rnd0 = std::chrono::steady_clock::now();
            const std::uint64_t prev_g_cap = stat_graph_captures_;
            OnlineNgramPrep ng_prep{};
            if (round_use_ng && ng_cap > 0u) {
                ng_prep = ngram_.prepare_direct(ng_cap, sampling.temperature > 0.0f, round_use_ds);
            }
            drafts.clear();
            draft_is_ngram.clear();
            draft_logits.clear();
            draft_dists.clear();
            const auto t_rnd_start = use_ds_adaptive ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
            bool ran_dspark_this_round = false;
            bool ng_direct_rnd = false;
            bool ng_tail_rnd = false;
            if (ng_prep.skip_drafter) {
                ng_direct_rnd = true;
                ++stat_ngram_direct_hits_;
                if (round_use_ds) ++stat_ngram_dspark_skipped_;
                drafts = std::move(ng_prep.tokens);
                if (drafts.size() > ng_cap) drafts.resize(ng_cap);
                draft_is_ngram.assign(drafts.size(), 1u);
            } else {
                if (round_use_ds && ds_cap > 0u) {
                    ran_dspark_this_round = true;
                    stat_dspark_adaptive_k_sum_ += ds_cap;
                    st = run_dspark_draft(pos_, anchor, ds_cap, sampling.temperature, draft_rng_state,
                                          drafts,
                                          (sampling.temperature > 0.0f && !use_samp_opt) ? &draft_logits : nullptr,
                                          (sampling.temperature > 0.0f && use_samp_opt) ? &draft_dists : nullptr,
                                          use_samp_opt ? &samp_scratch : nullptr);
                    if (!st.ok()) return st;
                    if (sampling.temperature > 0.0f && use_samp_opt) {
                        sampling_draft_saved_bytes +=
                            static_cast<std::uint64_t>(draft_dists.size()) * vocab_size * sizeof(float);
                    }
                    draft_is_ngram.assign(drafts.size(), 0u);
                }
                if (round_use_ng && ng_cap > 0u) {
                    if (ngram_.extend_drafts(ng_prep, drafts, draft_is_ngram, ng_cap,
                                             sampling.temperature > 0.0f, round_use_ds)) {
                        if (!drafts.empty() && draft_is_ngram[0] != 0u) {
                            ng_direct_rnd = true;
                            ++stat_ngram_direct_hits_;
                        } else {
                            ng_tail_rnd = true;
                            ++stat_ngram_tail_hits_;
                        }
                    }
                }
            }

            if (drafts.empty()) {
                const std::uint32_t prev_pos = pos_;
                st = forward_chunk(&anchor, 1u, &logits, false, nullptr, dspark_enabled_,
                                   nullptr, nullptr, nullptr, MoePhase::Decode);
                if (!st.ok()) return st;
                if (dspark_enabled_) {
                    st = seed_dspark_kv(pos_ - 1u, 1u);
                    if (!st.ok()) return st;
                }
                if (gpu_kv_clean_ && gpu_kv_valid_len_ == prev_pos) {
                    gpu_tokens_.push_back(anchor);
                    gpu_kv_valid_len_ = pos_;
                } else {
                    gpu_kv_clean_ = false;
                }
                const std::uint32_t tok = sample_logits(
                    logits, seen, sampling.temperature, sampling.top_p, sampling.min_p, sampling.top_k,
                    0.0f, rng);
                out.tokens.push_back(tok);
                ++stat_spec_rounds_;
                const double rnd_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sp_rnd0).count();
                SpecRoundObs sro{};
                sro.mode = round_mode;
                sro.elapsed_ms = rnd_ms;
                sro.committed = 1u;
                sp_state.on_round_done(sro, stat_graph_captures_ != prev_g_cap);
                if (on_token && !on_token(tok)) {
                    out.finish_reason = "cancelled";
                    done_gen = true;
                } else if (!sampling.ignore_eos && tok == eos) {
                    out.finish_reason = "stop";
                    done_gen = true;
                } else if (out.tokens.size() >= max_new_tokens) {
                    out.finish_reason = "length";
                    done_gen = true;
                } else {
                    anchor = tok;
                    if (opt_.enable_ngram) ngram_.ingest(tok);
                }
                continue;
            }

            const std::uint32_t cur_drafts = static_cast<std::uint32_t>(drafts.size());
            const std::uint32_t verify_count = cur_drafts + 1u;
            verify_in.resize(verify_count);
            verify_in[0] = anchor;
            for (std::uint32_t i = 0; i < cur_drafts; ++i) verify_in[i + 1u] = drafts[i];

            const std::uint32_t verify_start = pos_;
            const std::size_t engram_before = ckpt_->engram().history_size();
            const bool greedy_gpu_argmax =
                (sampling.temperature <= 0.0f && opt_.gpu_argmax_mode > 0u && d_verify_ids_ != nullptr);
            const auto t_ver0 = std::chrono::steady_clock::now();
            st = forward_chunk(verify_in.data(), verify_count, nullptr, true,
                               greedy_gpu_argmax ? nullptr : &verify_logits,
                               dspark_enabled_, nullptr, nullptr,
                               greedy_gpu_argmax ? &verify_ids : nullptr,
                               MoePhase::Verify);
            if (!st.ok()) return st;
            const double ver_elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ver0).count();
            if (opt_.profile) {
                prof_verify_ms_ += ver_elapsed_ms;
            }

            std::uint32_t accepted = 0u;
            std::uint32_t commit_count = 0u;
            std::uint32_t next_anchor = 0u;
            std::uint32_t ngram_prop_rnd = 0u;
            std::uint32_t ngram_acc_rnd = 0u;
            std::uint32_t dspark_prop_rnd = 0u;
            std::uint32_t dspark_acc_rnd = 0u;
            for (std::uint32_t i = 0; i < cur_drafts; ++i) {
                if (i < draft_is_ngram.size() && draft_is_ngram[i] != 0u) {
                    ++ngram_prop_rnd;
                } else {
                    if (dspark_prop_rnd < 8u) ++stat_dspark_pos_proposed_[dspark_prop_rnd];
                    ++dspark_prop_rnd;
                }
            }

            if (sampling.temperature <= 0.0f) {
                for (std::uint32_t i = 0; i < verify_count; ++i) {
                    const std::uint32_t tok =
                        greedy_gpu_argmax
                            ? verify_ids[i]
                            : argmax_f32(verify_logits.data() + static_cast<std::size_t>(i) * vocab_size,
                                         vocab_size);
                    const bool matched = (i < cur_drafts && tok == drafts[i]);
                    const bool is_ds_pos =
                        (i < cur_drafts && (i >= draft_is_ngram.size() || draft_is_ngram[i] == 0u));
                    if (is_ds_pos && i < 8u) {
                        ++stat_dspark_pos_verified_[i];
                        if (use_ds_adaptive) ++adapt_pos_ver[i];
                    }
                    if (matched) {
                        ++accepted;
                        if (i < draft_is_ngram.size() && draft_is_ngram[i] != 0u) {
                            ++ngram_acc_rnd;
                        } else {
                            ++dspark_acc_rnd;
                            if (i < 8u) {
                                ++stat_dspark_pos_accepted_[i];
                                if (use_ds_adaptive) ++adapt_pos_acc[i];
                            }
                        }
                    } else if (is_ds_pos && i < 8u) {
                        ++stat_dspark_pos_rejected_[i];
                    }
                    out.tokens.push_back(tok);
                    if (on_token && !on_token(tok)) {
                        out.finish_reason = "cancelled";
                        done_gen = true;
                        commit_count = i + 1u;
                        break;
                    }
                    if (!sampling.ignore_eos && tok == eos) {
                        out.finish_reason = "stop";
                        done_gen = true;
                        commit_count = i + 1u;
                        break;
                    }
                    if (out.tokens.size() >= max_new_tokens) {
                        out.finish_reason = "length";
                        done_gen = true;
                        commit_count = i + 1u;
                        break;
                    }
                    if (!matched) {
                        next_anchor = tok;
                        commit_count = i + 1u;
                        break;
                    }
                }
            } else {
                const auto t_sp0 = std::chrono::steady_clock::now();
                bool all_accepted = true;
                for (std::uint32_t i = 0; i < cur_drafts; ++i) {
                    const float* vrow = verify_logits.data() + static_cast<std::size_t>(i) * vocab_size;
                    const std::uint32_t dtok = drafts[i];
                    const bool is_ng = (i < draft_is_ngram.size() && draft_is_ngram[i] != 0u);
                    float pd = 0.0f;
                    float qd = 0.0f;
                    if (use_samp_opt) {
                        build_filtered_sparse_dist(vrow, vocab_size, sampling.temperature, sampling.top_p,
                                                   sampling.min_p, sampling.top_k, samp_scratch, p_sparse);
                        for (const auto& kv : p_sparse.probs) {
                            if (kv.first == dtok) {
                                pd = kv.second;
                                break;
                            }
                            if (kv.first > dtok) break;
                        }
                        if (!is_ng) {
                            qd = draft_dists[i].sample_prob;
                            ++sampling_q_reused;
                        }
                    } else {
                        compute_filtered_probs(vrow, vocab_size, sampling.temperature, sampling.top_p,
                                               sampling.min_p, sampling.top_k, p_probs);
                        pd = p_probs[dtok];
                        if (!is_ng) {
                            compute_filtered_probs(draft_logits[i].data(), vocab_size, sampling.temperature,
                                                   1.0f, 0.0f, 0u, q_probs);
                            qd = q_probs[dtok];
                        }
                    }
                    const double u = u01(rng);
                    const bool accept_i =
                        is_ng ? (u <= static_cast<double>(pd))
                              : (qd > 0.0f && u * static_cast<double>(qd) <= static_cast<double>(pd));
                    if (accept_i) {
                        ++accepted;
                        if (is_ng) ++ngram_acc_rnd;
                        else ++dspark_acc_rnd;
                        out.tokens.push_back(dtok);
                        if (on_token && !on_token(dtok)) {
                            out.finish_reason = "cancelled";
                            done_gen = true;
                            commit_count = i + 1u;
                            all_accepted = false;
                            break;
                        }
                        if (!sampling.ignore_eos && dtok == eos) {
                            out.finish_reason = "stop";
                            done_gen = true;
                            commit_count = i + 1u;
                            all_accepted = false;
                            break;
                        }
                        if (out.tokens.size() >= max_new_tokens) {
                            out.finish_reason = "length";
                            done_gen = true;
                            commit_count = i + 1u;
                            all_accepted = false;
                            break;
                        }
                    } else {
                        ++sampling_rejects;
                        std::uint32_t tok = dtok;
                        if (use_samp_opt) {
                            if (is_ng) {
                                sampling_reject_ops += p_sparse.probs.size();
                                for (auto& kv : p_sparse.probs) {
                                    if (kv.first == dtok) {
                                        kv.second = 0.0f;
                                        break;
                                    }
                                    if (kv.first > dtok) break;
                                }
                                double psum = 0.0;
                                for (const auto& kv : p_sparse.probs) psum += static_cast<double>(kv.second);
                                if (psum > 0.0) {
                                    tok = sample_from_sparse_probs(p_sparse.probs, p_sparse.best_idx, rng);
                                }
                            } else {
                                sampling_reject_ops += p_sparse.probs.size() + draft_dists[i].probs.size();
                                double rsum = 0.0;
                                if (build_sparse_residual_dist(p_sparse, draft_dists[i], samp_scratch, rsum)) {
                                    tok = sample_from_sparse_probs(samp_scratch.resid, p_sparse.best_idx, rng);
                                } else {
                                    tok = sample_from_sparse_probs(p_sparse.probs, p_sparse.best_idx, rng);
                                }
                            }
                        } else if (is_ng) {
                            sampling_reject_ops += vocab_size;
                            p_probs[dtok] = 0.0f;
                            double psum = 0.0;
                            for (float pv : p_probs) psum += static_cast<double>(pv);
                            if (psum > 0.0) {
                                tok = sample_from_probs(p_probs, rng);
                            }
                        } else {
                            sampling_reject_ops += vocab_size;
                            resid_probs.resize(vocab_size);
                            double rsum = 0.0;
                            for (std::size_t v = 0; v < vocab_size; ++v) {
                                const float rv = p_probs[v] - q_probs[v];
                                resid_probs[v] = rv > 0.0f ? rv : 0.0f;
                                rsum += static_cast<double>(resid_probs[v]);
                            }
                            tok = (rsum > 0.0) ? sample_from_probs(resid_probs, rng)
                                               : sample_from_probs(p_probs, rng);
                        }
                        out.tokens.push_back(tok);
                        if (on_token && !on_token(tok)) {
                            out.finish_reason = "cancelled";
                            done_gen = true;
                        } else if (!sampling.ignore_eos && tok == eos) {
                            out.finish_reason = "stop";
                            done_gen = true;
                        } else if (out.tokens.size() >= max_new_tokens) {
                            out.finish_reason = "length";
                            done_gen = true;
                        }
                        next_anchor = tok;
                        commit_count = i + 1u;
                        all_accepted = false;
                        break;
                    }
                }
                if (all_accepted && !done_gen) {
                    const float* vrow =
                        verify_logits.data() + static_cast<std::size_t>(cur_drafts) * vocab_size;
                    std::uint32_t bonus_tok = 0u;
                    if (use_samp_opt) {
                        build_filtered_sparse_dist(vrow, vocab_size, sampling.temperature, sampling.top_p,
                                                   sampling.min_p, sampling.top_k, samp_scratch, p_sparse);
                        bonus_tok = sample_from_sparse_probs(p_sparse.probs, p_sparse.best_idx, rng);
                    } else {
                        compute_filtered_probs(vrow, vocab_size, sampling.temperature, sampling.top_p,
                                               sampling.min_p, sampling.top_k, p_probs);
                        bonus_tok = sample_from_probs(p_probs, rng);
                    }
                    out.tokens.push_back(bonus_tok);
                    if (on_token && !on_token(bonus_tok)) {
                        out.finish_reason = "cancelled";
                        done_gen = true;
                    } else if (!sampling.ignore_eos && bonus_tok == eos) {
                        out.finish_reason = "stop";
                        done_gen = true;
                    } else if (out.tokens.size() >= max_new_tokens) {
                        out.finish_reason = "length";
                        done_gen = true;
                    }
                    next_anchor = bonus_tok;
                    commit_count = verify_count;
                }
                sampling_cpu_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sp0).count();
            }
            out.stats.sampling_cpu_ms = sampling_cpu_ms;
            out.stats.sampling_q_reused = sampling_q_reused;
            out.stats.sampling_draft_logits_saved_bytes = sampling_draft_saved_bytes;
            out.stats.sampling_reject_ops = sampling_reject_ops;
            out.stats.sampling_rejects = sampling_rejects;

            ++stat_spec_rounds_;
            stat_spec_proposed_ += cur_drafts;
            stat_spec_accepted_ += accepted;
            if (dyn_cache_ && cur_drafts > 0u) {
                dyn_cache_->tracker.update_verify_acc(
                    static_cast<double>(accepted) / static_cast<double>(cur_drafts));
            }
            const std::size_t vw = std::min<std::size_t>(verify_count, 8u);
            ++stat_verify_w_rounds_[vw];
            stat_verify_w_rows_[vw] += verify_count;
            stat_verify_w_accepted_[vw] += accepted;
            stat_verify_w_committed_[vw] += commit_count;
            stat_verify_w_ms_[vw] += ver_elapsed_ms;
            stat_dspark_proposed_ += dspark_prop_rnd;
            stat_dspark_accepted_ += dspark_acc_rnd;
            stat_verify_rows_ += verify_count;
            stat_committed_tokens_ += commit_count;
            stat_ngram_proposed_ += ngram_prop_rnd;
            stat_ngram_accepted_ += ngram_acc_rnd;
            if (opt_.enable_ngram && ngram_prop_rnd > 0u) {
                ngram_.record_ngram_outcome(ngram_acc_rnd);
            }
            {
                const double sp_rnd_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sp_rnd0).count();
                SpecRoundObs sro{};
                sro.mode = round_mode;
                sro.elapsed_ms = sp_rnd_ms;
                sro.committed = commit_count;
                sro.ng_direct = ng_direct_rnd;
                sro.ng_tail = ng_tail_rnd;
                sro.ng_proposed = ngram_prop_rnd;
                sro.ng_accepted = ngram_acc_rnd;
                sro.ds_proposed = dspark_prop_rnd;
                sro.ds_accepted = dspark_acc_rnd;
                sp_state.on_round_done(sro, stat_graph_captures_ != prev_g_cap);
            }

            if (done_gen) {
                if (prefix_cache_.enabled() && out.finish_reason != "cancelled" && commit_count > 0u) {
                    const auto t_cm0 = opt_.profile ? std::chrono::steady_clock::now()
                                                    : std::chrono::steady_clock::time_point{};
                    st = commit_verify(verify_start, commit_count, engram_before);
                    if (!st.ok()) return st;
                    if (opt_.profile) {
                        prof_commit_ms_ +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cm0).count();
                    }
                }
                break;
            }
            const auto t_cm0 = opt_.profile ? std::chrono::steady_clock::now()
                                            : std::chrono::steady_clock::time_point{};
            st = commit_verify(verify_start, commit_count, engram_before);
            if (!st.ok()) return st;
            if (gpu_kv_clean_ && gpu_kv_valid_len_ == verify_start) {
                if (prev_out_len >= 1u && prev_out_len - 1u + commit_count <= out.tokens.size()) {
                    for (std::uint32_t ci = 0u; ci < commit_count; ++ci) {
                        gpu_tokens_.push_back(out.tokens[prev_out_len - 1u + ci]);
                    }
                    gpu_kv_valid_len_ = pos_;
                } else {
                    gpu_kv_clean_ = false;
                }
            } else {
                gpu_kv_clean_ = false;
            }
            if (opt_.profile) {
                prof_commit_ms_ +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cm0).count();
            }
            if (use_ds_adaptive && ran_dspark_this_round) {
                const double rnd_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_rnd_start).count();
                ++adapt_win_rounds;
                adapt_win_commit += commit_count;
                adapt_win_ms += rnd_ms;
                if (adapt_win_rounds >= 16u && adapt_win_ms > 0.0) {
                    const double cur_rate = static_cast<double>(adapt_win_commit) / adapt_win_ms;
                    std::uint32_t next_k = adapt_k;
                    if (adapt_has_probe) {
                        if (cur_rate < adapt_prev_rate * 0.995) {
                            next_k = adapt_prev_k;
                        }
                        adapt_has_probe = false;
                        adapt_windows_since_grow = 0u;
                    } else {
                        const std::uint32_t tail_idx = adapt_k - 1u;
                        const std::uint32_t tv = (tail_idx < 8u) ? adapt_pos_ver[tail_idx] : 0u;
                        const std::uint32_t ta = (tail_idx < 8u) ? adapt_pos_acc[tail_idx] : 0u;
                        const double tail_acc = (tv > 0u) ? (static_cast<double>(ta) / static_cast<double>(tv)) : 1.0;
                        ++adapt_windows_since_grow;
                        if (adapt_k > 1u && (tv == 0u || tail_acc < 0.35)) {
                            adapt_prev_k = adapt_k;
                            adapt_prev_rate = cur_rate;
                            next_k = adapt_k - 1u;
                            adapt_has_probe = true;
                        } else if (adapt_k < dspark_draft_tokens_ &&
                                   (tail_acc >= 0.55 || adapt_windows_since_grow >= 2u)) {
                            adapt_prev_k = adapt_k;
                            adapt_prev_rate = cur_rate;
                            next_k = adapt_k + 1u;
                            adapt_has_probe = true;
                        }
                    }
                    if (next_k != adapt_k) {
                        adapt_k = std::clamp(next_k, 1u, dspark_draft_tokens_);
                        ++stat_dspark_adaptive_switches_;
                    }
                    adapt_win_rounds = 0u;
                    adapt_win_commit = 0u;
                    adapt_win_ms = 0.0;
                    std::memset(adapt_pos_ver, 0, sizeof(adapt_pos_ver));
                    std::memset(adapt_pos_acc, 0, sizeof(adapt_pos_acc));
                }
            }
            if (opt_.enable_ngram && out.tokens.size() > prev_out_len) {
                ngram_.ingest_span(out.tokens.data() + prev_out_len, out.tokens.size() - prev_out_len);
            }
            anchor = next_anchor;
        }
        out.stats.spec_policy_stats = sp_state.stats;
        out.stats.spec_policy_final_mode = sp_state.mode;
    } else for (std::uint32_t step = 0u; step < max_new_tokens; ++step) {
        if (should_cancel && should_cancel()) {
            out.finish_reason = "cancelled";
            break;
        }

        if (forced_pos >= forced_queue.size() && in_thinking && sampling.reasoning_budget_tokens > 0u &&
            thinking_tokens >= sampling.reasoning_budget_tokens) {
            forced_queue.clear();
            forced_pos = 0u;
            if (!sampling.reasoning_soft_close_tokens.empty()) {
                forced_queue = sampling.reasoning_soft_close_tokens;
            } else if (sampling.reasoning_close_token >= 0) {
                forced_queue.push_back(static_cast<std::uint32_t>(sampling.reasoning_close_token));
            }
        }

        std::uint32_t next_tok = 0u;
        if (forced_pos < forced_queue.size()) {
            next_tok = forced_queue[forced_pos++];
        } else {
            const bool use_post = (!in_thinking && sampling.has_post_thinking);
            const float cur_temp = use_post ? sampling.post_temperature : sampling.temperature;
            const float cur_top_p = use_post ? sampling.post_top_p : sampling.top_p;
            const float cur_min_p = use_post ? sampling.post_min_p : sampling.min_p;
            const std::uint32_t cur_top_k = use_post ? sampling.post_top_k : sampling.top_k;
            const float cur_pp = use_post ? sampling.post_presence_penalty : sampling.presence_penalty;
            next_tok = sample_logits(logits, seen, cur_temp, cur_top_p, cur_min_p, cur_top_k, cur_pp, rng);
        }

        if (next_tok < vocab_size) {
            seen[next_tok] = 1u;
        }
        if (in_thinking) {
            if (sampling.reasoning_close_token >= 0 &&
                next_tok == static_cast<std::uint32_t>(sampling.reasoning_close_token)) {
                in_thinking = false;
            } else {
                ++thinking_tokens;
            }
        }

        out.tokens.push_back(next_tok);
        if (on_token && !on_token(next_tok)) {
            out.finish_reason = "cancelled";
            break;
        }
        if (!sampling.ignore_eos && next_tok == eos) {
            out.finish_reason = "stop";
            break;
        }
        if (step + 1u == max_new_tokens) {
            out.finish_reason = "length";
            break;
        }
        st = forward_chunk(&next_tok, 1u, &logits, false, nullptr, false, nullptr, nullptr,
                           nullptr, MoePhase::Decode);
        if (!st.ok()) return st;
    }
    const auto t_dec1 = std::chrono::steady_clock::now();

    if (prefix_cache_.enabled() && out.finish_reason != "cancelled" && pos_ > prompt_len &&
        pos_ >= 16u) {
        std::vector<std::uint32_t> full_tokens;
        full_tokens.reserve(pos_);
        full_tokens.insert(full_tokens.end(), prompt_ids.begin(), prompt_ids.end());
        const std::size_t gen_in_kv = pos_ - prompt_len;
        if (gen_in_kv <= out.tokens.size()) {
            full_tokens.insert(full_tokens.end(), out.tokens.begin(), out.tokens.begin() + gen_in_kv);
            st = save_prefix_checkpoint(full_tokens.data(), pos_, use_spec && dspark_enabled_,
                                        &stat_prefix_save_final_ms_);
            if (!st.ok()) return st;
            saved_checkpoint_tokens = pos_;
        }
    }

    out.stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    out.stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    out.stats.prompt_tokens = prompt_len;
    out.stats.generated_tokens = static_cast<std::uint32_t>(out.tokens.size());
    out.stats.restored_tokens = restored_tokens;
    out.stats.prefill_tokens = prompt_len - restored_tokens;
    out.stats.saved_checkpoint_tokens = saved_checkpoint_tokens;
    out.stats.gpu_expert_routes = stat_gpu_routes_;
    out.stats.gpu_dev_routes = stat_gpu_dev_routes_;
    out.stats.cpu_expert_routes = stat_cpu_routes_;
    out.stats.stream_expert_routes = stat_stream_routes_;
    out.stats.cache_promotes = stat_cache_promotes_;
    if (dyn_cache_) {
        out.stats.cache_stats = dyn_cache_->tracker.stats;
        if (out.finish_reason != "cancelled") {
            dyn_cache_->tracker.end_request(stat_gpu_routes_, stat_cpu_routes_,
                                            prompt_len - restored_tokens);
        }
        out.stats.cache_policy_auto = dyn_cache_->tracker.auto_stats;
    }
    out.stats.graph_captures = stat_graph_captures_;
    out.stats.graph_launches = stat_graph_launches_;
    out.stats.graph_fallbacks = stat_graph_fallbacks_;
    out.stats.graph_build_ms = stat_graph_build_ms_;
    out.stats.cpu_moe_threads = cpu_moe_ ? cpu_moe_->threads() : 0u;
    out.stats.spec_rounds = stat_spec_rounds_;
    out.stats.spec_proposed = stat_spec_proposed_;
    out.stats.spec_accepted = stat_spec_accepted_;
    out.stats.dspark_proposed = stat_dspark_proposed_;
    out.stats.dspark_accepted = stat_dspark_accepted_;
    out.stats.dspark_conf_stops = stat_dspark_conf_stops_;
    out.stats.dspark_rem_limited = stat_dspark_rem_limited_;
    out.stats.dspark_draft_calls = stat_dspark_draft_calls_;
    std::memcpy(out.stats.dspark_len_hist, stat_dspark_len_hist_, sizeof(stat_dspark_len_hist_));
    std::memcpy(out.stats.dspark_conf_stop_hist, stat_dspark_conf_stop_hist_, sizeof(stat_dspark_conf_stop_hist_));
    std::memcpy(out.stats.dspark_pos_proposed, stat_dspark_pos_proposed_, sizeof(stat_dspark_pos_proposed_));
    std::memcpy(out.stats.dspark_pos_verified, stat_dspark_pos_verified_, sizeof(stat_dspark_pos_verified_));
    std::memcpy(out.stats.dspark_pos_accepted, stat_dspark_pos_accepted_, sizeof(stat_dspark_pos_accepted_));
    std::memcpy(out.stats.dspark_pos_rejected, stat_dspark_pos_rejected_, sizeof(stat_dspark_pos_rejected_));
    out.stats.dspark_adaptive_switches = stat_dspark_adaptive_switches_;
    out.stats.dspark_adaptive_k_sum = stat_dspark_adaptive_k_sum_;
    out.stats.dspark_limit_k = dspark_draft_tokens_;
    out.stats.dspark_gpu_routes = stat_dspark_gpu_routes_;
    out.stats.dspark_cpu_routes = stat_dspark_cpu_routes_;
    out.stats.verify_rows = stat_verify_rows_;
    out.stats.committed_tokens = stat_committed_tokens_;
    out.stats.logits_d2h_bytes = stat_logits_d2h_bytes_;
    out.stats.logits_d2h_syncs = stat_logits_d2h_syncs_;
    out.stats.ngram_direct_hits = stat_ngram_direct_hits_;
    out.stats.ngram_tail_hits = stat_ngram_tail_hits_;
    out.stats.ngram_dspark_skipped = stat_ngram_dspark_skipped_;
    out.stats.ngram_proposed = stat_ngram_proposed_;
    out.stats.ngram_accepted = stat_ngram_accepted_;
    out.stats.prefix_restore_ms = prefix_restore_ms;
    out.stats.prefix_search_ms = prefix_search_ms;
    out.stats.prefix_save_hint_ms = stat_prefix_save_hint_ms_;
    out.stats.prefix_save_prompt_ms = stat_prefix_save_prompt_ms_;
    out.stats.prefix_save_final_ms = stat_prefix_save_final_ms_;
    out.stats.prefix_d2h_bytes = stat_prefix_d2h_bytes_;
    out.stats.prefix_h2d_bytes = stat_prefix_h2d_bytes_;
    out.stats.prefix_reused_rows = stat_prefix_reused_rows_;
    out.stats.prefix_saved_rows = stat_prefix_saved_rows_;
    out.stats.prefix_gpu_reused_rows = stat_prefix_gpu_reused_rows_;
    out.stats.prefix_save_count = stat_prefix_save_count_;
    out.stats.prefix_used_bytes = prefix_cache_.used_bytes();
    out.stats.prefix_logical_bytes = prefix_cache_.logical_bytes();
    out.stats.prefix_evictions = prefix_cache_.evictions();
    out.stats.prefix_entries = prefix_cache_.size();
    out.stats.prefix_pages = prefix_cache_.page_count();
    out.stats.engram_io_ms = stat_engram_ms_;
    out.stats.prof_engram_gpu_ms = prof_engram_gpu_ms_;
    out.stats.prof_mhc_ms = prof_mhc_ms_;
    out.stats.prof_attn_ms = prof_attn_ms_;
    out.stats.prof_router_shared_ms = prof_router_shared_ms_;
    out.stats.prof_moe_gpu_ms = prof_moe_gpu_ms_;
    out.stats.prof_moe_cpu_ms = prof_moe_cpu_ms_;
    out.stats.prof_head_ms = prof_head_ms_;
    out.stats.prof_dspark_ms = prof_dspark_ms_;
    out.stats.prof_verify_ms = prof_verify_ms_;
    out.stats.prof_commit_ms = prof_commit_ms_;
    std::memcpy(out.stats.verify_w_rounds, stat_verify_w_rounds_, sizeof(stat_verify_w_rounds_));
    std::memcpy(out.stats.verify_w_rows, stat_verify_w_rows_, sizeof(stat_verify_w_rows_));
    std::memcpy(out.stats.verify_w_accepted, stat_verify_w_accepted_, sizeof(stat_verify_w_accepted_));
    std::memcpy(out.stats.verify_w_committed, stat_verify_w_committed_, sizeof(stat_verify_w_committed_));
    std::memcpy(out.stats.verify_w_ms, stat_verify_w_ms_, sizeof(stat_verify_w_ms_));
    out.stats.moe_calls_batched = stat_moe_calls_batched_;
    out.stats.moe_calls_grouped = stat_moe_calls_grouped_;
    out.stats.moe_calls_wmma = stat_moe_calls_wmma_;
    std::memcpy(out.stats.moe_group_tok_hist, stat_moe_group_tok_hist_, sizeof(stat_moe_group_tok_hist_));
    out.stats.moe_unique_experts_sum = stat_moe_unique_experts_sum_;
    out.stats.moe_gpu_calls = stat_moe_gpu_calls_;
    out.stats.wait_router_ms = stat_wait_router_ms_;
    out.stats.wait_router_busy = stat_wait_router_busy_;
    out.stats.wait_xd2h_ms = stat_wait_xd2h_ms_;
    out.stats.wait_xd2h_busy = stat_wait_xd2h_busy_;
    out.stats.wait_peer_ms = stat_wait_peer_ms_;
    out.stats.wait_peer_busy = stat_wait_peer_busy_;
    out.stats.host_merge_ms = stat_host_merge_ms_;
    out.stats.h2d_merge_ms = stat_h2d_merge_ms_;
    out.stats.wait_verify_id_ms = stat_wait_verify_id_ms_;
    out.stats.wait_verify_id_busy = stat_wait_verify_id_busy_;
    out.stats.peer_prelaunch_calls = stat_peer_prelaunch_calls_;
    out.stats.peer_done_ev_records = stat_peer_done_ev_records_;
    out.stats.peer_pipeline_merges = stat_peer_pipeline_merges_;
    out.stats.hp_seq_calls = stat_hp_seq_calls_;
    out.stats.hp_grp_calls = stat_hp_grp_calls_;
    out.stats.hp_q85_calls = stat_hp_q85_calls_;
    std::memcpy(out.stats.moe_phase_fp8_calls, stat_moe_phase_fp8_calls_, sizeof(stat_moe_phase_fp8_calls_));
    std::memcpy(out.stats.moe_phase_hp4_calls, stat_moe_phase_hp4_calls_, sizeof(stat_moe_phase_hp4_calls_));
    std::memcpy(out.stats.moe_phase_hp5_calls, stat_moe_phase_hp5_calls_, sizeof(stat_moe_phase_hp5_calls_));
    std::memcpy(out.stats.moe_phase_hp_fallback, stat_moe_phase_hp_fallback_, sizeof(stat_moe_phase_hp_fallback_));
    std::memcpy(out.stats.moe_phase_q85_wmma_calls, stat_moe_phase_q85_wmma_calls_, sizeof(stat_moe_phase_q85_wmma_calls_));
    std::memcpy(out.stats.moe_dev_hp_calls, stat_moe_dev_hp_calls_, sizeof(stat_moe_dev_hp_calls_));
    out.stats.prof_verify_mhc_ms = prof_verify_mhc_ms_;
    out.stats.prof_verify_attn_ms = prof_verify_attn_ms_;
    out.stats.prof_verify_router_ms = prof_verify_router_ms_;
    out.stats.prof_verify_moe_cpu_ms = prof_verify_moe_cpu_ms_;
    out.stats.prof_verify_moe_gpu_ms = prof_verify_moe_gpu_ms_;
    out.stats.prof_verify_head_ms = prof_verify_head_ms_;
    out.stats.prof_idx_score_ms = prof_idx_score_ms_;
    out.stats.prof_idx_cand_ms = prof_idx_cand_ms_;
    out.stats.prof_idx_topk_ms = prof_idx_topk_ms_;
    out.stats.prof_sparse_attn_ms = prof_sparse_attn_ms_;
    out.stats.prof_idx_score_calls = prof_idx_score_calls_;
    out.stats.prof_idx_topk_calls = prof_idx_topk_calls_;
    out.stats.prof_idx_topk_large = prof_idx_topk_large_;
    out.stats.prof_idx_comp_len_sum = prof_idx_comp_len_sum_;
    std::memcpy(out.stats.prof_idx_tile_hist, prof_idx_tile_hist_, sizeof(prof_idx_tile_hist_));
    if (ckpt_ != nullptr && ckpt_->engram().enabled()) {
        out.stats.engram_io_stats = ckpt_->engram().io_stats();
    }

    return out;
}

Result<std::vector<std::uint32_t>> Executor::generate_greedy(
    const std::vector<std::uint32_t>& prompt_ids, std::uint32_t max_new_tokens,
    GenerationStats* stats, std::vector<float>* prefill_logits) {
    SamplingParams sampling{};
    auto res = generate(prompt_ids, max_new_tokens, sampling, {}, {}, prefill_logits);
    if (!res.ok()) return res.status();
    if (stats != nullptr) {
        *stats = res.value().stats;
    }
    return std::move(res.value().tokens);
}

}
