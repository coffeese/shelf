#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <shelf/models/deepseek41/checkpoint.h>

namespace shelf::deepseek41 {

enum class ExpertCachePolicy : std::uint8_t {
    Legacy = 0,
    Phase = 1,
    Cost = 2,
    Auto = 3,
};

inline const char* expert_cache_policy_name(ExpertCachePolicy p) noexcept {
    switch (p) {
        case ExpertCachePolicy::Phase: return "phase";
        case ExpertCachePolicy::Cost: return "cost";
        case ExpertCachePolicy::Auto: return "auto";
        case ExpertCachePolicy::Legacy:
        default: return "legacy";
    }
}

struct CachePolicyAutoStats {
    ExpertCachePolicy requested = ExpertCachePolicy::Legacy;
    ExpertCachePolicy effective = ExpertCachePolicy::Legacy;
    std::uint64_t switches = 0u;
    std::uint64_t dwell_reqs = 0u;
    const char* last_reason = "init";
    double obs_cpu_ratio = 0.0;
    double obs_unused_rate = 0.0;
    double obs_repromo_rate = 0.0;
    std::uint32_t obs_prefill_tokens = 0u;
    std::uint64_t obs_promotes_done = 0u;
};

struct DynamicCacheStats {
    std::uint64_t promotes_req = 0u;
    std::uint64_t promotes_done = 0u;
    std::uint64_t promotes_fail = 0u;
    std::uint64_t promotes_used = 0u;
    std::uint64_t unused_evictions = 0u;
    std::uint64_t re_promotions = 0u;
    std::uint64_t xfer_bytes = 0u;
    double xfer_ms = 0.0;
    std::uint64_t dist_to_use_sum = 0u;
    std::uint64_t dist_to_use_cnt = 0u;
};

struct PromoteDecision {
    bool valid = false;
    std::size_t dev = 0u;
    std::uint32_t slot = 0u;
    std::uint32_t victim_expert = 0u;
    std::uint32_t new_expert = 0u;
    double net_gain_us = 0.0;
};

struct CachePolicyState {
    static constexpr std::uint32_t kEmptySlot = 0xFFFFFFFFu;

    std::uint32_t n_layers = 0u;
    std::uint32_t n_experts = 0u;
    std::size_t n_devs = 0u;
    std::vector<std::vector<ExpertLocation>> expert_loc;
    std::vector<std::vector<std::vector<std::uint32_t>>> slot_expert;
    std::vector<std::vector<std::vector<std::uint64_t>>> slot_resident_since;
    std::vector<std::vector<std::vector<std::uint64_t>>> slot_used_count;
    std::vector<std::vector<std::size_t>> protect_counts;
    std::vector<std::vector<std::uint32_t>> init_protected_experts;
    std::vector<std::vector<float>> expert_score;
    std::vector<std::vector<float>> score_pf;
    std::vector<std::vector<float>> score_gen;
    std::vector<std::vector<std::uint64_t>> expert_last_step;
    std::vector<std::vector<std::uint8_t>> expert_promoting;
    std::vector<std::vector<std::uint8_t>> expert_ever_evicted;
    std::vector<std::vector<std::uint8_t>> expert_is_promoted;
    std::vector<std::vector<std::uint64_t>> expert_promoted_at_step;
    std::vector<std::uint64_t> layer_last_promote_step;
    std::vector<double> dev_load_ema;
    std::uint64_t step_clock = 0u;
    std::uint64_t pf_clock = 0u;
    std::uint64_t gen_clock = 0u;
    double est_cpu_save_us = 180.0;
    double est_xfer_us = 1200.0;
    double recent_verify_acc = 0.5;
    std::uint64_t xfer_bytes_window = 0u;
    std::uint64_t xfer_window_start_step = 0u;
    DynamicCacheStats stats{};
    ExpertCachePolicy configured_policy = ExpertCachePolicy::Legacy;
    ExpertCachePolicy effective_policy = ExpertCachePolicy::Legacy;
    bool track_both = false;
    std::uint64_t requests_observed = 0u;
    std::uint64_t reqs_in_mode = 0u;
    double last_cpu_ratio = 0.0;
    double last_unused_rate = 0.0;
    double last_repromo_rate = 0.0;
    std::uint64_t last_promotes_done = 0u;
    CachePolicyAutoStats auto_stats{};

    void configure_policy(ExpertCachePolicy pol) noexcept {
        configured_policy = pol;
        if (pol == ExpertCachePolicy::Auto) {
            effective_policy = ExpertCachePolicy::Legacy;
            track_both = true;
        } else {
            effective_policy = pol;
            track_both = false;
        }
        requests_observed = 0u;
        reqs_in_mode = 0u;
        last_cpu_ratio = 0.0;
        last_unused_rate = 0.0;
        last_repromo_rate = 0.0;
        last_promotes_done = 0u;
        auto_stats = CachePolicyAutoStats{};
        auto_stats.requested = pol;
        auto_stats.effective = effective_policy;
        auto_stats.last_reason = (pol == ExpertCachePolicy::Auto) ? "init_legacy" : "fixed";
    }

    ExpertCachePolicy active_policy() const noexcept {
        return effective_policy;
    }

    void begin_request(std::uint32_t prefill_tokens) noexcept {
        if (configured_policy != ExpertCachePolicy::Auto) return;
        auto_stats.obs_prefill_tokens = prefill_tokens;
        auto_stats.obs_cpu_ratio = last_cpu_ratio;
        auto_stats.obs_unused_rate = last_unused_rate;
        auto_stats.obs_repromo_rate = last_repromo_rate;
        auto_stats.obs_promotes_done = last_promotes_done;

        ExpertCachePolicy next = effective_policy;
        const char* reason = auto_stats.last_reason;
        if (prefill_tokens >= 16384u) {
            if (effective_policy != ExpertCachePolicy::Legacy) {
                next = ExpertCachePolicy::Legacy;
                reason = "long_prefill";
            }
        } else if (requests_observed >= 1u) {
            if (effective_policy == ExpertCachePolicy::Legacy && reqs_in_mode >= 1u) {
                if (last_unused_rate >= 0.12 || last_repromo_rate >= 0.25 ||
                    (last_cpu_ratio >= 0.25 && last_promotes_done >= 300u)) {
                    next = ExpertCachePolicy::Cost;
                    reason = "churn";
                }
            } else if (effective_policy == ExpertCachePolicy::Cost && reqs_in_mode >= 2u) {
                if (last_unused_rate <= 0.05 && last_repromo_rate <= 0.20 &&
                    last_cpu_ratio >= 0.22 && last_promotes_done >= 200u) {
                    next = ExpertCachePolicy::Legacy;
                    reason = "low_churn_high_cpu";
                }
            }
        }
        if (next != effective_policy) {
            effective_policy = next;
            ++auto_stats.switches;
            reqs_in_mode = 0u;
            auto_stats.last_reason = reason;
        }
        auto_stats.effective = effective_policy;
        auto_stats.dwell_reqs = reqs_in_mode;
    }

    void end_request(std::uint64_t gpu_routes, std::uint64_t cpu_routes,
                     std::uint32_t prefill_tokens) noexcept {
        if (configured_policy != ExpertCachePolicy::Auto) return;
        const std::uint64_t total_routes = gpu_routes + cpu_routes;
        last_cpu_ratio = (total_routes > 0u)
                             ? (static_cast<double>(cpu_routes) / static_cast<double>(total_routes))
                             : 0.0;
        last_promotes_done = stats.promotes_done;
        const double denom = static_cast<double>(std::max<std::uint64_t>(1u, stats.promotes_done));
        last_unused_rate = static_cast<double>(stats.unused_evictions) / denom;
        last_repromo_rate = static_cast<double>(stats.re_promotions) / denom;
        ++requests_observed;
        ++reqs_in_mode;
        auto_stats.obs_cpu_ratio = last_cpu_ratio;
        auto_stats.obs_unused_rate = last_unused_rate;
        auto_stats.obs_repromo_rate = last_repromo_rate;
        auto_stats.obs_prefill_tokens = prefill_tokens;
        auto_stats.obs_promotes_done = last_promotes_done;
        auto_stats.dwell_reqs = reqs_in_mode;
        auto_stats.effective = effective_policy;
    }

    void init(std::uint32_t layers, std::uint32_t experts, std::size_t devs,
              const std::vector<std::vector<ExpertLocation>>& init_loc,
              const std::vector<std::vector<std::size_t>>& dev_slot_counts,
              const std::vector<std::vector<std::size_t>>& prot_counts,
              const std::vector<std::vector<float>>& init_priors) {
        n_layers = layers;
        n_experts = experts;
        n_devs = devs;
        expert_loc = init_loc;
        protect_counts = prot_counts;
        slot_expert.assign(n_layers, std::vector<std::vector<std::uint32_t>>(n_devs));
        slot_resident_since.assign(n_layers, std::vector<std::vector<std::uint64_t>>(n_devs));
        slot_used_count.assign(n_layers, std::vector<std::vector<std::uint64_t>>(n_devs));
        init_protected_experts.assign(n_layers, {});
        expert_score.assign(n_layers, std::vector<float>(n_experts, 0.0f));
        score_pf.assign(n_layers, std::vector<float>(n_experts, 0.0f));
        score_gen.assign(n_layers, std::vector<float>(n_experts, 0.0f));
        expert_last_step.assign(n_layers, std::vector<std::uint64_t>(n_experts, 0u));
        expert_promoting.assign(n_layers, std::vector<std::uint8_t>(n_experts, 0u));
        expert_ever_evicted.assign(n_layers, std::vector<std::uint8_t>(n_experts, 0u));
        expert_is_promoted.assign(n_layers, std::vector<std::uint8_t>(n_experts, 0u));
        expert_promoted_at_step.assign(n_layers, std::vector<std::uint64_t>(n_experts, 0u));
        layer_last_promote_step.assign(n_layers, 0u);
        dev_load_ema.assign(n_devs, 0.0);
        step_clock = 0u;
        pf_clock = 0u;
        gen_clock = 0u;
        est_cpu_save_us = 180.0;
        est_xfer_us = 1200.0;
        recent_verify_acc = 0.5;
        xfer_bytes_window = 0u;
        xfer_window_start_step = 0u;
        stats = DynamicCacheStats{};

        for (std::uint32_t l = 0u; l < n_layers; ++l) {
            for (std::size_t d = 0u; d < n_devs; ++d) {
                const std::size_t cap = dev_slot_counts[l][d];
                slot_expert[l][d].assign(cap, kEmptySlot);
                slot_resident_since[l][d].assign(cap, 0u);
                slot_used_count[l][d].assign(cap, 0u);
            }
            for (std::uint32_t e = 0u; e < n_experts; ++e) {
                const auto& loc = expert_loc[l][e];
                if (loc.device_slot >= 0) {
                    const std::size_t d = static_cast<std::size_t>(loc.device_slot);
                    if (d < n_devs && loc.expert_index < slot_expert[l][d].size()) {
                        slot_expert[l][d][loc.expert_index] = e;
                        slot_used_count[l][d][loc.expert_index] = 1u;
                        const float pr = (l < init_priors.size() && e < init_priors[l].size())
                                             ? init_priors[l][e]
                                             : 0.0f;
                        expert_score[l][e] = 1.0f + 400.0f * pr;
                        score_pf[l][e] = 1.0f + 200.0f * pr;
                        score_gen[l][e] = 1.0f + 200.0f * pr;
                        if (loc.expert_index < protect_counts[l][d]) {
                            init_protected_experts[l].push_back(e);
                        }
                    }
                }
            }
        }
    }

    void reset_stats() noexcept {
        stats = DynamicCacheStats{};
    }

    void on_step_start(std::uint32_t layer_idx, bool is_prefill, ExpertCachePolicy policy) {
        if (layer_idx != 0u) return;
        ++step_clock;
        const bool upd_legacy = track_both || (policy == ExpertCachePolicy::Legacy);
        const bool upd_phase = track_both || (policy != ExpertCachePolicy::Legacy);
        if (upd_legacy) {
            if ((step_clock & 63u) == 0u) {
                for (auto& row : expert_score) {
                    for (float& s : row) s *= 0.90f;
                }
            }
        }
        if (upd_phase) {
            if (is_prefill) {
                ++pf_clock;
                if ((pf_clock & 7u) == 0u) {
                    for (auto& row : score_pf) {
                        for (float& s : row) s *= 0.85f;
                    }
                }
            } else {
                ++gen_clock;
                if ((gen_clock & 31u) == 0u) {
                    for (auto& row : score_gen) {
                        for (float& s : row) s *= 0.92f;
                    }
                }
            }
            for (double& ld : dev_load_ema) ld *= 0.95;
            if (step_clock >= xfer_window_start_step + 64u) {
                xfer_window_start_step = step_clock;
                xfer_bytes_window = 0u;
            }
        }
    }

    void record_route(std::uint32_t layer_idx, std::uint32_t e, bool is_prefill,
                      bool is_verify, std::uint32_t tokens, ExpertCachePolicy policy) {
        if (layer_idx >= n_layers || e >= n_experts) return;
        expert_last_step[layer_idx][e] = step_clock;
        if (track_both || policy == ExpertCachePolicy::Legacy) {
            expert_score[layer_idx][e] += 1.0f;
        }
        if (track_both || policy != ExpertCachePolicy::Legacy) {
            const float inv_t = 1.0f / static_cast<float>(std::max(1u, tokens));
            if (is_prefill) {
                score_pf[layer_idx][e] += inv_t;
            } else {
                const float w = is_verify
                                    ? (inv_t * static_cast<float>(std::clamp(recent_verify_acc, 0.25, 1.0)))
                                    : inv_t;
                score_gen[layer_idx][e] += w;
            }
        }
        const auto& loc = expert_loc[layer_idx][e];
        if (loc.device_slot >= 0) {
            const std::size_t d = static_cast<std::size_t>(loc.device_slot);
            if (d < n_devs) {
                dev_load_ema[d] += 1.0;
                if (loc.expert_index < slot_used_count[layer_idx][d].size()) {
                    if (expert_is_promoted[layer_idx][e] != 0u &&
                        slot_used_count[layer_idx][d][loc.expert_index] == 0u) {
                        ++stats.promotes_used;
                        const std::uint64_t done_at = expert_promoted_at_step[layer_idx][e];
                        stats.dist_to_use_sum += (step_clock >= done_at) ? (step_clock - done_at) : 0u;
                        ++stats.dist_to_use_cnt;
                    }
                    ++slot_used_count[layer_idx][d][loc.expert_index];
                }
            }
        }
    }

    void update_cpu_cost_sample(double cpu_ms, std::size_t cpu_routes) noexcept {
        if (cpu_routes == 0u || cpu_ms <= 0.0) return;
        const double us_per_route = (cpu_ms * 1000.0) / static_cast<double>(cpu_routes);
        const double sample = std::clamp(us_per_route, 40.0, 1200.0);
        est_cpu_save_us = 0.90 * est_cpu_save_us + 0.10 * sample;
    }

    void update_xfer_sample(double xfer_us) noexcept {
        if (xfer_us <= 0.0) return;
        const double sample = std::clamp(xfer_us, 200.0, 20000.0);
        est_xfer_us = 0.85 * est_xfer_us + 0.15 * sample;
    }

    void update_verify_acc(double acc_frac) noexcept {
        recent_verify_acc = 0.80 * recent_verify_acc + 0.20 * std::clamp(acc_frac, 0.0, 1.0);
    }

    float effective_score(std::uint32_t layer_idx, std::uint32_t e,
                          bool is_prefill, ExpertCachePolicy policy) const noexcept {
        if (policy == ExpertCachePolicy::Legacy) {
            return expert_score[layer_idx][e];
        }
        if (is_prefill) {
            return score_pf[layer_idx][e] + 0.05f * score_gen[layer_idx][e];
        }
        return score_gen[layer_idx][e] + 0.50f * score_pf[layer_idx][e];
    }

    PromoteDecision select_promote(std::uint32_t layer_idx, bool is_prefill,
                                   const std::vector<std::uint32_t>& cpu_cands,
                                   const std::vector<bool>& dev_free,
                                   std::uint64_t xfer_bytes_each,
                                   ExpertCachePolicy policy,
                                   std::uint32_t tokens = 1u) const {
        PromoteDecision out{};
        if (cpu_cands.empty() || layer_idx >= n_layers) return out;

        if (policy == ExpertCachePolicy::Legacy || policy == ExpertCachePolicy::Phase) {
            std::size_t free_dev = n_devs;
            for (std::size_t d = n_devs; d-- > 0u;) {
                if (d < dev_free.size() && dev_free[d] && !slot_expert[layer_idx][d].empty()) {
                    free_dev = d;
                    break;
                }
            }
            if (free_dev >= n_devs) return out;

            const float thresh = (policy == ExpertCachePolicy::Legacy)
                                     ? 1.99f
                                     : (is_prefill ? 0.02f : 0.99f);
            const float margin = (policy == ExpertCachePolicy::Legacy)
                                     ? 0.25f
                                     : (is_prefill ? 0.008f : 0.15f);
            const std::uint64_t min_res = (policy == ExpertCachePolicy::Legacy) ? 0u : 2u;

            std::uint32_t best_cand = kEmptySlot;
            float best_cand_score = thresh;
            for (const std::uint32_t e : cpu_cands) {
                if (e >= n_experts) continue;
                if (expert_loc[layer_idx][e].device_slot >= 0 || expert_promoting[layer_idx][e] != 0u) {
                    continue;
                }
                const float sc = effective_score(layer_idx, e, is_prefill, policy);
                if (sc > best_cand_score) {
                    best_cand_score = sc;
                    best_cand = e;
                }
            }
            if (best_cand == kEmptySlot) return out;

            const auto& slots = slot_expert[layer_idx][free_dev];
            const std::size_t n_slots = slots.size();
            const std::size_t protect_lo = protect_counts[layer_idx][free_dev];
            std::uint32_t victim_slot = kEmptySlot;
            float victim_score = best_cand_score - margin;
            std::uint64_t victim_step = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t s = protect_lo; s < n_slots; ++s) {
                const std::uint32_t ve = slots[s];
                if (ve == kEmptySlot) continue;
                if (expert_last_step[layer_idx][ve] >= step_clock) continue;
                if (min_res > 0u && step_clock < slot_resident_since[layer_idx][free_dev][s] + min_res) {
                    continue;
                }
                const float vsc = effective_score(layer_idx, ve, is_prefill, policy);
                const std::uint64_t vst = expert_last_step[layer_idx][ve];
                if (vsc < victim_score || (vsc == victim_score && vst < victim_step)) {
                    victim_score = vsc;
                    victim_step = vst;
                    victim_slot = static_cast<std::uint32_t>(s);
                }
            }
            if (victim_slot == kEmptySlot) return out;
            out.valid = true;
            out.dev = free_dev;
            out.slot = victim_slot;
            out.victim_expert = slots[victim_slot];
            out.new_expert = best_cand;
            return out;
        }

        const std::uint64_t window_cap = std::max<std::uint64_t>(xfer_bytes_each * 1024u, 16ULL << 30);
        if (xfer_bytes_window + xfer_bytes_each > window_cap) return out;

        std::uint32_t best_cand = kEmptySlot;
        float best_cand_score = is_prefill ? 0.015f : 0.75f;
        for (const std::uint32_t e : cpu_cands) {
            if (e >= n_experts) continue;
            if (expert_loc[layer_idx][e].device_slot >= 0 || expert_promoting[layer_idx][e] != 0u) {
                continue;
            }
            const float sc = effective_score(layer_idx, e, is_prefill, policy);
            if (sc > best_cand_score) {
                best_cand_score = sc;
                best_cand = e;
            }
        }
        if (best_cand == kEmptySlot) return out;

        const double horizon_toks = is_prefill
                                        ? (static_cast<double>(std::max(1u, tokens)) * 2.0)
                                        : 16.0;
        const double cpu_save_us = static_cast<double>(best_cand_score) * horizon_toks * est_cpu_save_us;
        const double async_xfer_us = est_xfer_us * 0.20;
        constexpr double kMinGainUs = 80.0;
        if (cpu_save_us <= async_xfer_us + kMinGainUs) return out;

        double avg_load = 0.0;
        std::size_t active_devs = 0u;
        for (std::size_t d = 0u; d < n_devs; ++d) {
            if (!slot_expert[layer_idx][d].empty()) {
                avg_load += dev_load_ema[d];
                ++active_devs;
            }
        }
        if (active_devs > 0u) avg_load /= static_cast<double>(active_devs);

        constexpr std::uint64_t kMinResidency = 2u;
        constexpr double kLoadPenUs = 0.05;
        double best_gain = kMinGainUs;
        for (std::size_t d = 0u; d < n_devs; ++d) {
            if (d >= dev_free.size() || !dev_free[d] || slot_expert[layer_idx][d].empty()) continue;
            const auto& slots = slot_expert[layer_idx][d];
            const std::size_t protect_lo = protect_counts[layer_idx][d];
            const double load_pen = std::max(0.0, dev_load_ema[d] - avg_load) * kLoadPenUs;
            for (std::size_t s = protect_lo; s < slots.size(); ++s) {
                const std::uint32_t ve = slots[s];
                if (ve == kEmptySlot) continue;
                if (expert_last_step[layer_idx][ve] >= step_clock) continue;
                if (step_clock < slot_resident_since[layer_idx][d][s] + kMinResidency) continue;
                const float vsc = effective_score(layer_idx, ve, is_prefill, policy);
                const double victim_loss_us =
                    static_cast<double>(vsc) * horizon_toks * est_cpu_save_us;
                const double gain = cpu_save_us - async_xfer_us - victim_loss_us - load_pen;
                if (gain > best_gain) {
                    best_gain = gain;
                    out.valid = true;
                    out.dev = d;
                    out.slot = static_cast<std::uint32_t>(s);
                    out.victim_expert = ve;
                    out.new_expert = best_cand;
                    out.net_gain_us = gain;
                }
            }
        }
        return out;
    }

    void reserve_promote(std::uint32_t layer_idx, const PromoteDecision& dec,
                         std::uint64_t xfer_bytes_each) {
        if (!dec.valid) return;
        if (expert_is_promoted[layer_idx][dec.victim_expert] != 0u &&
            slot_used_count[layer_idx][dec.dev][dec.slot] == 0u) {
            ++stats.unused_evictions;
        }
        if (expert_ever_evicted[layer_idx][dec.new_expert] != 0u) {
            ++stats.re_promotions;
        }
        expert_ever_evicted[layer_idx][dec.victim_expert] = 1u;
        expert_is_promoted[layer_idx][dec.victim_expert] = 0u;
        expert_loc[layer_idx][dec.victim_expert] = ExpertLocation{-1, dec.victim_expert};
        slot_expert[layer_idx][dec.dev][dec.slot] = kEmptySlot;
        slot_used_count[layer_idx][dec.dev][dec.slot] = 0u;
        expert_promoting[layer_idx][dec.new_expert] = 1u;
        layer_last_promote_step[layer_idx] = step_clock;
        xfer_bytes_window += xfer_bytes_each;
        ++stats.promotes_req;
    }

    void complete_promote(std::size_t dev, std::uint32_t layer_idx, std::uint32_t slot,
                          std::uint32_t new_expert, std::uint64_t xfer_bytes_each,
                          double xfer_us) {
        expert_loc[layer_idx][new_expert] =
            ExpertLocation{static_cast<std::int32_t>(dev), slot};
        slot_expert[layer_idx][dev][slot] = new_expert;
        slot_resident_since[layer_idx][dev][slot] = step_clock;
        slot_used_count[layer_idx][dev][slot] = 0u;
        expert_promoting[layer_idx][new_expert] = 0u;
        expert_is_promoted[layer_idx][new_expert] = 1u;
        expert_promoted_at_step[layer_idx][new_expert] = step_clock;
        update_xfer_sample(xfer_us);
        ++stats.promotes_done;
        stats.xfer_bytes += xfer_bytes_each;
        stats.xfer_ms += xfer_us * 0.001;
    }

    void fail_promote(std::size_t dev, std::uint32_t layer_idx, std::uint32_t slot,
                      std::uint32_t new_expert, std::uint32_t victim_expert) {
        expert_promoting[layer_idx][new_expert] = 0u;
        if (slot_expert[layer_idx][dev][slot] == kEmptySlot &&
            expert_loc[layer_idx][victim_expert].device_slot < 0 &&
            expert_promoting[layer_idx][victim_expert] == 0u) {
            expert_loc[layer_idx][victim_expert] =
                ExpertLocation{static_cast<std::int32_t>(dev), slot};
            slot_expert[layer_idx][dev][slot] = victim_expert;
            slot_used_count[layer_idx][dev][slot] = 1u;
        }
        ++stats.promotes_fail;
    }

    bool check_invariants() const noexcept {
        for (std::uint32_t l = 0u; l < n_layers; ++l) {
            for (std::uint32_t e : init_protected_experts[l]) {
                const auto& loc = expert_loc[l][e];
                if (loc.device_slot < 0) return false;
                const std::size_t d = static_cast<std::size_t>(loc.device_slot);
                if (d >= n_devs || loc.expert_index >= protect_counts[l][d]) return false;
                if (slot_expert[l][d][loc.expert_index] != e) return false;
            }
            for (std::uint32_t e = 0u; e < n_experts; ++e) {
                const auto& loc = expert_loc[l][e];
                if (loc.device_slot >= 0) {
                    const std::size_t d = static_cast<std::size_t>(loc.device_slot);
                    if (d >= n_devs || loc.expert_index >= slot_expert[l][d].size()) return false;
                    if (slot_expert[l][d][loc.expert_index] != e) return false;
                    if (expert_promoting[l][e] != 0u) return false;
                }
            }
            for (std::size_t d = 0u; d < n_devs; ++d) {
                for (std::size_t s = 0u; s < slot_expert[l][d].size(); ++s) {
                    const std::uint32_t e = slot_expert[l][d][s];
                    if (e == kEmptySlot) continue;
                    if (e >= n_experts) return false;
                    const auto& loc = expert_loc[l][e];
                    if (loc.device_slot != static_cast<std::int32_t>(d) ||
                        loc.expert_index != static_cast<std::uint32_t>(s)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

}
