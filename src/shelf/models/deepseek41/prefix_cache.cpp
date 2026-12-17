#include <shelf/models/deepseek41/prefix_cache.h>

#include <algorithm>
#include <utility>

namespace shelf::deepseek41 {
namespace {

std::size_t compute_checkpoint_bytes(const PrefixCheckpoint& cp) noexcept {
    std::size_t total = cp.tokens.size() * sizeof(std::uint32_t) +
                        cp.win_kv.size() +
                        cp.dspark_win_kv.size() * sizeof(std::uint16_t);
    for (const auto& s : cp.kv_sources) {
        total += s.comp_kv.size() +
                 s.idx_k.size() +
                 (s.comp_kv_state.size() + s.comp_sc_state.size()) * sizeof(float);
    }
    return total;
}

}

void PrefixCache::configure(bool enabled, std::uint32_t max_checkpoints, std::size_t max_bytes) {
    enabled_ = enabled && max_checkpoints > 0u && max_bytes > 0u;
    max_checkpoints_ = max_checkpoints;
    max_bytes_ = max_bytes;
    if (!enabled_) {
        clear();
    }
}

void PrefixCache::clear() noexcept {
    entries_.clear();
    total_bytes_ = 0u;
}

const PrefixCheckpoint* PrefixCache::find_best_strict_prefix(const std::uint32_t* tokens,
                                                             std::size_t len,
                                                             bool require_dspark_kv) {
    if (!enabled_ || tokens == nullptr || len <= 1u) {
        return nullptr;
    }
    PrefixCheckpoint* best = nullptr;
    std::size_t best_len = 0u;
    for (auto& cp : entries_) {
        if (require_dspark_kv && !cp.has_dspark_kv) continue;
        const std::size_t clen = cp.tokens.size();
        if (clen == 0u || clen >= len || clen <= best_len) continue;
        if (std::equal(cp.tokens.begin(), cp.tokens.end(), tokens)) {
            best = &cp;
            best_len = clen;
        }
    }
    if (best != nullptr) {
        best->last_used_tick = ++tick_;
    }
    return best;
}

bool PrefixCache::has_exact(const std::uint32_t* tokens, std::size_t len, bool require_dspark_kv) {
    if (!enabled_ || tokens == nullptr || len == 0u) {
        return false;
    }
    for (auto& cp : entries_) {
        if (require_dspark_kv && !cp.has_dspark_kv) continue;
        if (cp.tokens.size() == len && std::equal(cp.tokens.begin(), cp.tokens.end(), tokens)) {
            cp.last_used_tick = ++tick_;
            return true;
        }
    }
    return false;
}

void PrefixCache::put(PrefixCheckpoint cp) {
    if (!enabled_ || max_checkpoints_ == 0u || max_bytes_ == 0u || cp.tokens.empty()) {
        return;
    }
    cp.host_bytes = compute_checkpoint_bytes(cp);
    if (cp.host_bytes > max_bytes_) {
        return;
    }
    const std::size_t n = cp.tokens.size();
    bool updated = false;
    for (auto& existing : entries_) {
        if (existing.tokens.size() == n &&
            std::equal(existing.tokens.begin(), existing.tokens.end(), cp.tokens.begin())) {
            if (cp.has_dspark_kv || !existing.has_dspark_kv) {
                total_bytes_ -= existing.host_bytes;
                cp.last_used_tick = ++tick_;
                total_bytes_ += cp.host_bytes;
                existing = std::move(cp);
            } else {
                existing.last_used_tick = ++tick_;
            }
            updated = true;
            break;
        }
    }
    if (!updated) {
        cp.last_used_tick = ++tick_;
        total_bytes_ += cp.host_bytes;
        entries_.push_back(std::move(cp));
    }
    while ((entries_.size() > max_checkpoints_ || total_bytes_ > max_bytes_) && entries_.size() > 1u) {
        auto victim = std::min_element(
            entries_.begin(), entries_.end(),
            [](const PrefixCheckpoint& a, const PrefixCheckpoint& b) {
                return a.last_used_tick < b.last_used_tick;
            });
        total_bytes_ -= victim->host_bytes;
        entries_.erase(victim);
    }
}

}
