#include <shelf/models/deepseek41/prefix_cache.h>

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace shelf::deepseek41 {

std::size_t PrefixCache::own_bytes(const PrefixCheckpoint& cp) const noexcept {
    std::size_t total = cp.tokens.size() * sizeof(std::uint32_t) +
                        cp.win_kv.size() +
                        cp.dspark_win_kv.size() * sizeof(std::uint16_t);
    for (const auto& s : cp.kv_sources) {
        total += s.comp_kv.size() +
                 s.idx_k.size() +
                 s.comp_kv_tail.size() +
                 s.idx_k_tail.size() +
                 (s.comp_kv_state.size() + s.comp_sc_state.size()) * sizeof(float);
    }
    return total;
}

std::size_t PrefixCache::logical_checkpoint_bytes(const PrefixCheckpoint& cp) const noexcept {
    std::size_t total = own_bytes(cp);
    for (const auto& s : cp.kv_sources) {
        for (const auto& p : s.comp_kv_pages) {
            if (p != nullptr) total += p->data.size();
        }
        for (const auto& p : s.idx_k_pages) {
            if (p != nullptr) total += p->data.size();
        }
    }
    return total;
}

void PrefixCache::add_entry_refs(const PrefixCheckpoint& cp) {
    total_bytes_ += cp.host_bytes;
    logical_bytes_ += cp.logical_bytes;
    for (const auto& s : cp.kv_sources) {
        for (const auto& p : s.comp_kv_pages) {
            if (p == nullptr) continue;
            auto it = page_refs_.find(p.get());
            if (it == page_refs_.end()) {
                page_refs_.emplace(p.get(), 1u);
                total_bytes_ += p->data.size();
            } else {
                ++it->second;
            }
        }
        for (const auto& p : s.idx_k_pages) {
            if (p == nullptr) continue;
            auto it = page_refs_.find(p.get());
            if (it == page_refs_.end()) {
                page_refs_.emplace(p.get(), 1u);
                total_bytes_ += p->data.size();
            } else {
                ++it->second;
            }
        }
    }
}

void PrefixCache::remove_entry_refs(const PrefixCheckpoint& cp) noexcept {
    total_bytes_ -= cp.host_bytes;
    logical_bytes_ -= cp.logical_bytes;
    for (const auto& s : cp.kv_sources) {
        for (const auto& p : s.comp_kv_pages) {
            if (p == nullptr) continue;
            auto it = page_refs_.find(p.get());
            if (it != page_refs_.end()) {
                if (--it->second == 0u) {
                    total_bytes_ -= p->data.size();
                    page_refs_.erase(it);
                }
            }
        }
        for (const auto& p : s.idx_k_pages) {
            if (p == nullptr) continue;
            auto it = page_refs_.find(p.get());
            if (it != page_refs_.end()) {
                if (--it->second == 0u) {
                    total_bytes_ -= p->data.size();
                    page_refs_.erase(it);
                }
            }
        }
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
    page_refs_.clear();
    total_bytes_ = 0u;
    logical_bytes_ = 0u;
}

const PrefixCheckpoint* PrefixCache::find_best_strict_prefix(const std::uint32_t* tokens,
                                                             std::size_t len,
                                                             bool require_dspark_kv) {
    if (!enabled_ || tokens == nullptr || len <= 1u) {
        return nullptr;
    }
    PrefixCheckpoint* best = nullptr;
    std::size_t best_len = 0u;
    for (auto& sp : entries_) {
        if (sp == nullptr) continue;
        if (require_dspark_kv && !sp->has_dspark_kv) continue;
        const std::size_t clen = sp->tokens.size();
        if (clen == 0u || clen >= len || clen <= best_len) continue;
        if (std::equal(sp->tokens.begin(), sp->tokens.end(), tokens)) {
            best = sp.get();
            best_len = clen;
        }
    }
    if (best != nullptr) {
        best->last_used_tick = ++tick_;
    }
    return best;
}

const PrefixCheckpoint* PrefixCache::find_best_prefix_for_save(const std::uint32_t* tokens,
                                                               std::size_t len,
                                                               std::uint32_t n_layers,
                                                               std::uint32_t sliding_window,
                                                               std::uint32_t head_dim,
                                                               std::uint32_t index_head_dim,
                                                               bool kv_packed_v41) const {
    if (!enabled_ || tokens == nullptr || len == 0u) {
        return nullptr;
    }
    const PrefixCheckpoint* best = nullptr;
    std::size_t best_len = 0u;
    for (const auto& sp : entries_) {
        if (sp == nullptr || !sp->paged) continue;
        if (sp->n_layers != n_layers || sp->sliding_window != sliding_window ||
            sp->head_dim != head_dim || sp->index_head_dim != index_head_dim ||
            sp->kv_packed_v41 != kv_packed_v41) {
            continue;
        }
        const std::size_t clen = sp->tokens.size();
        if (clen == 0u || clen > len || clen <= best_len) continue;
        if (std::equal(sp->tokens.begin(), sp->tokens.end(), tokens)) {
            best = sp.get();
            best_len = clen;
        }
    }
    return best;
}

bool PrefixCache::has_exact(const std::uint32_t* tokens, std::size_t len, bool require_dspark_kv) {
    if (!enabled_ || tokens == nullptr || len == 0u) {
        return false;
    }
    for (auto& sp : entries_) {
        if (sp == nullptr) continue;
        if (require_dspark_kv && !sp->has_dspark_kv) continue;
        if (sp->tokens.size() == len && std::equal(sp->tokens.begin(), sp->tokens.end(), tokens)) {
            sp->last_used_tick = ++tick_;
            return true;
        }
    }
    return false;
}

void PrefixCache::put(PrefixCheckpoint cp) {
    if (!enabled_ || max_checkpoints_ == 0u || max_bytes_ == 0u || cp.tokens.empty()) {
        return;
    }
    cp.host_bytes = own_bytes(cp);
    cp.logical_bytes = logical_checkpoint_bytes(cp);
    std::size_t cp_unique_total = cp.host_bytes;
    {
        std::unordered_set<const KvPage*> seen;
        for (const auto& s : cp.kv_sources) {
            for (const auto& p : s.comp_kv_pages) {
                if (p != nullptr && seen.insert(p.get()).second) {
                    cp_unique_total += p->data.size();
                }
            }
            for (const auto& p : s.idx_k_pages) {
                if (p != nullptr && seen.insert(p.get()).second) {
                    cp_unique_total += p->data.size();
                }
            }
        }
    }
    if (cp_unique_total > max_bytes_) {
        return;
    }
    cp.generation = next_gen_++;
    const std::size_t n = cp.tokens.size();
    bool updated = false;
    for (auto& existing : entries_) {
        if (existing == nullptr) continue;
        if (existing->tokens.size() == n &&
            std::equal(existing->tokens.begin(), existing->tokens.end(), cp.tokens.begin())) {
            if (cp.has_dspark_kv || !existing->has_dspark_kv) {
                remove_entry_refs(*existing);
                cp.last_used_tick = ++tick_;
                existing = std::make_shared<PrefixCheckpoint>(std::move(cp));
                add_entry_refs(*existing);
            } else {
                existing->last_used_tick = ++tick_;
            }
            updated = true;
            break;
        }
    }
    if (!updated) {
        cp.last_used_tick = ++tick_;
        auto node = std::make_shared<PrefixCheckpoint>(std::move(cp));
        add_entry_refs(*node);
        entries_.push_back(std::move(node));
    }
    while ((entries_.size() > max_checkpoints_ || total_bytes_ > max_bytes_) && entries_.size() > 1u) {
        auto victim = std::min_element(
            entries_.begin(), entries_.end(),
            [](const std::shared_ptr<PrefixCheckpoint>& a,
               const std::shared_ptr<PrefixCheckpoint>& b) {
                return a->last_used_tick < b->last_used_tick;
            });
        remove_entry_refs(**victim);
        entries_.erase(victim);
        ++evictions_;
    }
}

}
