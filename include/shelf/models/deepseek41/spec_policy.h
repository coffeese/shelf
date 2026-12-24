#pragma once

#include <algorithm>
#include <cstdint>

namespace shelf::deepseek41 {

enum class SpecPolicy : std::uint8_t {
    Fixed = 0u,
    Auto = 1u,
    Single = 2u,
};

enum class SpecMode : std::uint8_t {
    DsparkNgram = 0u,
    DsparkOnly = 1u,
    NgramOnly = 2u,
    PauseSingle = 3u,
};

inline const char* spec_policy_name(SpecPolicy p) noexcept {
    switch (p) {
        case SpecPolicy::Auto: return "auto";
        case SpecPolicy::Single: return "single";
        case SpecPolicy::Fixed:
        default: return "fixed";
    }
}

inline const char* spec_mode_name(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::DsparkNgram: return "dspark+ngram";
        case SpecMode::DsparkOnly: return "dspark";
        case SpecMode::NgramOnly: return "ngram";
        case SpecMode::PauseSingle:
        default: return "pause";
    }
}

struct SpecRoundObs {
    SpecMode mode = SpecMode::DsparkNgram;
    double elapsed_ms = 0.0;
    std::uint32_t committed = 0u;
    bool ng_direct = false;
    bool ng_tail = false;
    std::uint32_t ng_proposed = 0u;
    std::uint32_t ng_accepted = 0u;
    std::uint32_t ds_proposed = 0u;
    std::uint32_t ds_accepted = 0u;
};

struct SpecPolicyStats {
    std::uint64_t switches = 0u;
    std::uint64_t rounds_ds_ng = 0u;
    std::uint64_t rounds_ds_only = 0u;
    std::uint64_t rounds_ng_only = 0u;
    std::uint64_t rounds_pause = 0u;
    std::uint64_t pause_commits = 0u;
    double pause_ms = 0.0;
    std::uint64_t spec_commits = 0u;
    double spec_ms = 0.0;
    std::uint64_t ng_probes = 0u;
    std::uint64_t ds_probes = 0u;
    std::uint64_t coord_resets = 0u;
    std::uint64_t graph_excluded_rounds = 0u;
    const char* last_reason = "init";
};

struct SpecPolicyState {
    SpecPolicy policy = SpecPolicy::Fixed;
    bool allow_dspark = false;
    bool allow_ngram = false;
    SpecMode mode = SpecMode::PauseSingle;

    std::uint32_t min_warmup_rounds = 8u;
    std::uint32_t window_rounds = 12u;
    std::uint32_t min_dwell_rounds = 12u;
    std::uint32_t ng_reprobe_interval = 32u;
    std::uint32_t pause_reprobe_interval = 16u;

    std::uint64_t total_rounds = 0u;
    std::uint64_t rounds_in_mode = 0u;
    std::uint64_t rounds_since_ng_probe = 0u;

    std::uint32_t win_rounds = 0u;
    double win_ms = 0.0;
    std::uint64_t win_commits = 0u;
    std::uint64_t win_ng_hits = 0u;
    std::uint64_t win_ng_acc = 0u;
    std::uint64_t win_ds_prop = 0u;
    std::uint64_t win_ds_acc = 0u;

    bool has_spec_sample = false;
    bool has_pause_sample = false;
    double last_spec_ms_per_tok = 0.0;
    double last_pause_ms_per_tok = 0.0;

    SpecPolicyStats stats{};

    void reset_window() noexcept {
        win_rounds = 0u;
        win_ms = 0.0;
        win_commits = 0u;
        win_ng_hits = 0u;
        win_ng_acc = 0u;
        win_ds_prop = 0u;
        win_ds_acc = 0u;
    }

    void init(SpecPolicy pol, bool dspark_ok, bool ngram_ok) noexcept {
        policy = pol;
        allow_dspark = dspark_ok;
        allow_ngram = ngram_ok;
        total_rounds = 0u;
        rounds_in_mode = 0u;
        rounds_since_ng_probe = 0u;
        has_spec_sample = false;
        has_pause_sample = false;
        last_spec_ms_per_tok = 0.0;
        last_pause_ms_per_tok = 0.0;
        stats = SpecPolicyStats{};
        reset_window();
        if (policy == SpecPolicy::Single) {
            mode = SpecMode::PauseSingle;
            stats.last_reason = "single_fixed";
        } else if (allow_dspark && allow_ngram) {
            mode = SpecMode::DsparkNgram;
            stats.last_reason = "init_ds_ng";
        } else if (allow_dspark) {
            mode = SpecMode::DsparkOnly;
            stats.last_reason = "init_ds";
        } else if (allow_ngram) {
            mode = SpecMode::NgramOnly;
            stats.last_reason = "init_ng";
        } else {
            mode = SpecMode::PauseSingle;
            stats.last_reason = "init_none";
        }
    }

    bool use_dspark() const noexcept {
        return allow_dspark && (mode == SpecMode::DsparkNgram || mode == SpecMode::DsparkOnly);
    }

    bool use_ngram() const noexcept {
        return allow_ngram && (mode == SpecMode::DsparkNgram || mode == SpecMode::NgramOnly);
    }

    bool is_paused() const noexcept {
        return mode == SpecMode::PauseSingle;
    }

    void switch_to(SpecMode next, const char* reason) noexcept {
        if (next == SpecMode::DsparkNgram && !(allow_dspark && allow_ngram)) {
            next = allow_dspark ? SpecMode::DsparkOnly : (allow_ngram ? SpecMode::NgramOnly : SpecMode::PauseSingle);
        } else if (next == SpecMode::DsparkOnly && !allow_dspark) {
            next = allow_ngram ? SpecMode::NgramOnly : SpecMode::PauseSingle;
        } else if (next == SpecMode::NgramOnly && !allow_ngram) {
            next = allow_dspark ? SpecMode::DsparkOnly : SpecMode::PauseSingle;
        }
        if (next != mode) {
            mode = next;
            ++stats.switches;
            rounds_in_mode = 0u;
            stats.last_reason = reason;
            reset_window();
        }
    }

    void on_cache_policy_changed(const char* reason) noexcept {
        if (policy != SpecPolicy::Auto) return;
        has_spec_sample = false;
        has_pause_sample = false;
        last_spec_ms_per_tok *= 0.5;
        last_pause_ms_per_tok *= 0.5;
        rounds_in_mode = 0u;
        reset_window();
        ++stats.coord_resets;
        stats.last_reason = (reason != nullptr) ? reason : "coord_reset";
    }

    void on_round_done(const SpecRoundObs& obs, bool exclude_timing = false) noexcept {
        ++total_rounds;
        ++rounds_in_mode;
        switch (obs.mode) {
            case SpecMode::DsparkNgram:
                ++stats.rounds_ds_ng;
                stats.spec_commits += obs.committed;
                stats.spec_ms += obs.elapsed_ms;
                rounds_since_ng_probe = 0u;
                break;
            case SpecMode::DsparkOnly:
                ++stats.rounds_ds_only;
                stats.spec_commits += obs.committed;
                stats.spec_ms += obs.elapsed_ms;
                ++rounds_since_ng_probe;
                break;
            case SpecMode::NgramOnly:
                ++stats.rounds_ng_only;
                stats.spec_commits += obs.committed;
                stats.spec_ms += obs.elapsed_ms;
                rounds_since_ng_probe = 0u;
                break;
            case SpecMode::PauseSingle:
                ++stats.rounds_pause;
                stats.pause_commits += obs.committed;
                stats.pause_ms += obs.elapsed_ms;
                ++rounds_since_ng_probe;
                break;
        }

        if (policy != SpecPolicy::Auto) return;
        if (exclude_timing) {
            ++stats.graph_excluded_rounds;
            return;
        }

        ++win_rounds;
        win_ms += obs.elapsed_ms;
        win_commits += obs.committed;
        if (obs.ng_direct || obs.ng_tail) ++win_ng_hits;
        win_ng_acc += obs.ng_accepted;
        win_ds_prop += obs.ds_proposed;
        win_ds_acc += obs.ds_accepted;

        if (mode == SpecMode::PauseSingle) {
            if (rounds_in_mode >= pause_reprobe_interval) {
                if (win_commits > 0u && win_ms > 0.0) {
                    last_pause_ms_per_tok = win_ms / static_cast<double>(win_commits);
                    has_pause_sample = true;
                }
                if (allow_dspark || allow_ngram) {
                    ++stats.ds_probes;
                    const SpecMode target =
                        allow_dspark ? (allow_ngram ? SpecMode::DsparkNgram : SpecMode::DsparkOnly)
                                     : SpecMode::NgramOnly;
                    switch_to(target, "pause_reprobe");
                } else {
                    reset_window();
                }
            }
            return;
        }

        if (total_rounds < min_warmup_rounds) return;
        if (rounds_in_mode < min_dwell_rounds || win_rounds < window_rounds) return;

        const double cur_ms_per_tok =
            (win_commits > 0u && win_ms > 0.0) ? (win_ms / static_cast<double>(win_commits)) : 0.0;
        if (cur_ms_per_tok > 0.0) {
            last_spec_ms_per_tok = cur_ms_per_tok;
            has_spec_sample = true;
        }

        if (mode == SpecMode::DsparkNgram) {
            if (allow_dspark && win_ng_hits == 0u && win_ng_acc == 0u) {
                switch_to(SpecMode::DsparkOnly, "ng_idle");
                return;
            }
            if (win_ds_prop >= 8u && win_ds_acc == 0u && win_ng_acc == 0u) {
                switch_to(SpecMode::PauseSingle, "spec_zero_acc");
                return;
            }
            reset_window();
            return;
        }

        if (mode == SpecMode::DsparkOnly) {
            if (win_ds_prop >= 8u && win_ds_acc == 0u) {
                switch_to(SpecMode::PauseSingle, "ds_zero_acc");
                return;
            }
            if (has_pause_sample && has_spec_sample &&
                last_pause_ms_per_tok < last_spec_ms_per_tok * 0.96 &&
                win_ds_acc * 2u < win_rounds) {
                switch_to(SpecMode::PauseSingle, "pause_faster");
                return;
            }
            if (allow_ngram && rounds_since_ng_probe >= ng_reprobe_interval) {
                ++stats.ng_probes;
                rounds_since_ng_probe = 0u;
                switch_to(SpecMode::DsparkNgram, "ng_reprobe");
                return;
            }
            reset_window();
            return;
        }

        if (mode == SpecMode::NgramOnly) {
            if (win_ng_hits == 0u && win_ng_acc == 0u) {
                switch_to(SpecMode::PauseSingle, "ng_only_idle");
                return;
            }
            reset_window();
        }
    }
};

}
