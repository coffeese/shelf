#include <shelf/models/deepseek41/engram.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <new>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace shelf::deepseek41 {
namespace {

constexpr std::uint32_t kEngramMapMagic = 0x4D475344u;
constexpr std::uint32_t kEngramMapVersion = 1u;
constexpr std::size_t kCacheSlotsPerLayer = std::size_t{1} << 18;
constexpr std::uint64_t kEmptyKey = UINT64_MAX;
constexpr std::uint32_t kIoThreads = 16u;
constexpr std::uint32_t kPrefillIoThreads = 32u;
constexpr std::size_t kPrefillIoMinJobs = 128u;
constexpr std::size_t kDirectBounceBytes = 65536u;

bool is_prime_u64(std::uint64_t n) {
    if (n < 2) return false;
    if ((n & 1u) == 0u) return n == 2;
    for (std::uint64_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

struct Fp8Tables {
    float e8m0[256];
    float e4m3[256];
    Fp8Tables() noexcept {
        for (int e = 0; e < 256; ++e) {
            if (e == 255) {
                e8m0[e] = NAN;
            } else if (e == 0) {
                std::uint32_t bits = 0x00400000u;
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(v));
                e8m0[e] = v;
            } else {
                std::uint32_t bits = static_cast<std::uint32_t>(e) << 23;
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(v));
                e8m0[e] = v;
            }
        }
        for (int b = 0; b < 256; ++b) {
            const std::uint32_t sign = (static_cast<std::uint32_t>(b) >> 7) & 1u;
            const std::uint32_t exp = (static_cast<std::uint32_t>(b) >> 3) & 0xFu;
            const std::uint32_t man = static_cast<std::uint32_t>(b) & 0x7u;
            if (exp == 15u && man == 7u) {
                e4m3[b] = NAN;
            } else {
                float val = (exp == 0u)
                                ? std::ldexp(static_cast<float>(man), -9)
                                : std::ldexp(1.0f + static_cast<float>(man) * 0.125f,
                                             static_cast<int>(exp) - 7);
                e4m3[b] = sign ? -val : val;
            }
        }
    }
};

const Fp8Tables kFp8Lut{};

inline std::uint16_t f32_to_bf16_rne(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (u & 0x007FFFFFu) != 0u ? static_cast<std::uint16_t>(0x7FC0u)
                                       : static_cast<std::uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

inline std::size_t hash_slot(std::uint64_t row_id) noexcept {
    return static_cast<std::size_t>((row_id * 0x9E3779B97F4A7C15ULL) >> (64 - 18));
}

struct MissRef {
    std::uint64_t row_id = 0;
    std::size_t out_offset = 0;
    std::size_t cache_idx = 0;
};

struct MissJob {
    std::uint64_t row_id = 0;
    std::size_t out_offset = 0;
    std::size_t cache_idx = 0;
    std::size_t ref_begin = 0;
    std::size_t ref_end = 0;
};

struct LayerDirectFds {
    int weight_fd = -1;
    int scale_fd = -1;
};

struct DirectBounceBuffer {
    std::uint8_t* ptr = nullptr;
    DirectBounceBuffer() noexcept {
        void* raw = nullptr;
        if (::posix_memalign(&raw, 4096u, kDirectBounceBytes) == 0) {
            ptr = static_cast<std::uint8_t*>(raw);
        }
    }
    ~DirectBounceBuffer() noexcept {
        std::free(ptr);
        ptr = nullptr;
    }
    DirectBounceBuffer(const DirectBounceBuffer&) = delete;
    DirectBounceBuffer& operator=(const DirectBounceBuffer&) = delete;
};

struct WorkerIoStats {
    std::uint64_t jobs = 0;
    std::uint64_t weight_reqs = 0;
    std::uint64_t weight_bytes = 0;
    std::uint64_t scale_reqs = 0;
    std::uint64_t scale_bytes = 0;
    std::uint64_t direct_reqs = 0;
    std::uint64_t fallback_reqs = 0;
    void add(const WorkerIoStats& o) noexcept {
        jobs += o.jobs;
        weight_reqs += o.weight_reqs;
        weight_bytes += o.weight_bytes;
        scale_reqs += o.scale_reqs;
        scale_bytes += o.scale_bytes;
        direct_reqs += o.direct_reqs;
        fallback_reqs += o.fallback_reqs;
    }
};

std::uint64_t read_u64_file(const char* path, bool& ok) noexcept {
    ok = false;
    std::ifstream f(path);
    if (!f.is_open()) return 0u;
    std::string tok;
    if (!(f >> tok) || tok == "max") return 0u;
    std::uint64_t v = 0u;
    for (char ch : tok) {
        if (ch < '0' || ch > '9') return 0u;
        const std::uint64_t d = static_cast<std::uint64_t>(ch - '0');
        if (v > (UINT64_MAX - d) / 10u) return 0u;
        v = v * 10u + d;
    }
    ok = true;
    return v;
}

std::uint64_t detect_available_host_ram_bytes() noexcept {
    std::uint64_t best = UINT64_MAX;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        std::uint64_t kb = 0u;
        std::string unit;
        while (f >> key >> kb >> unit) {
            if (key == "MemAvailable:") {
                if (kb <= UINT64_MAX / 1024u) best = std::min(best, kb * 1024u);
                break;
            }
        }
    }
    {
        bool ok_lim = false;
        bool ok_cur = false;
        const std::uint64_t lim = read_u64_file("/sys/fs/cgroup/memory.max", ok_lim);
        const std::uint64_t cur = read_u64_file("/sys/fs/cgroup/memory.current", ok_cur);
        if (ok_lim && ok_cur) {
            best = std::min(best, lim > cur ? (lim - cur) : 0u);
        }
    }
    {
        bool ok_lim = false;
        bool ok_cur = false;
        const std::uint64_t lim = read_u64_file("/sys/fs/cgroup/memory/memory.limit_in_bytes", ok_lim);
        const std::uint64_t cur = read_u64_file("/sys/fs/cgroup/memory/memory.usage_in_bytes", ok_cur);
        if (ok_lim && ok_cur && lim < (std::uint64_t{1} << 60)) {
            best = std::min(best, lim > cur ? (lim - cur) : 0u);
        }
    }
    return best == UINT64_MAX ? 0u : best;
}

void read_proc_rss_hwm_bytes(std::uint64_t& rss_bytes, std::uint64_t& hwm_bytes) noexcept {
    rss_bytes = 0u;
    hwm_bytes = 0u;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        std::uint64_t kb = 0u;
        if (std::sscanf(line.c_str(), "VmRSS: %llu kB", reinterpret_cast<unsigned long long*>(&kb)) == 1) {
            rss_bytes = kb * 1024u;
        } else if (std::sscanf(line.c_str(), "VmHWM: %llu kB", reinterpret_cast<unsigned long long*>(&kb)) == 1) {
            hwm_bytes = kb * 1024u;
        }
    }
}

Status read_direct_or_fallback(int direct_fd, const SafetensorsIndex& index,
                                const TensorEntry& entry, std::uint64_t rel_off,
                                void* dst, std::size_t bytes, bool advise,
                                std::uint8_t* aligned_bounce, std::size_t bounce_cap,
                                bool& used_direct) {
    used_direct = false;
    if (direct_fd >= 0 && aligned_bounce != nullptr && rel_off + bytes <= entry.byte_length) {
        const std::uint64_t abs_off = entry.file_offset + rel_off;
        const std::uint64_t base = abs_off & ~std::uint64_t{4095u};
        const std::size_t delta = static_cast<std::size_t>(abs_off - base);
        const std::size_t req = static_cast<std::size_t>((delta + bytes + 4095u) & ~std::uint64_t{4095u});
        if (req <= bounce_cap) {
            ssize_t got = -1;
            do {
                got = ::pread(direct_fd, aligned_bounce, req, static_cast<off_t>(base));
            } while (got < 0 && errno == EINTR);
            if (got >= 0 && static_cast<std::size_t>(got) >= delta + bytes) {
                std::memcpy(dst, aligned_bounce + delta, bytes);
                used_direct = true;
                return Status::make_ok();
            }
        }
    }
    return index.read_slice(entry, rel_off, dst, bytes, advise);
}

}

struct NvmeEngram::RuntimeState {
    struct LayerCache {
        std::vector<std::uint64_t> keys;
        std::vector<std::uint16_t> values;
    };

    std::vector<LayerCache> caches;
    std::vector<LayerDirectFds> layer_fds;
    std::vector<std::unique_ptr<std::uint8_t[]>> scale_ram;
    std::uint64_t scale_ram_bytes = 0;
    double scale_load_s = 0.0;
    std::uint32_t head_dim = 0;

    mutable std::mutex stats_mu;
    WorkerIoStats agg_stats{};
    std::atomic<std::uint64_t> cache_hits{0};
    std::atomic<std::uint64_t> prefetch_wait_ns{0};

    std::mutex io_mu;
    std::condition_variable io_cv;
    std::condition_variable io_done_cv;
    std::vector<std::thread> io_workers;
    bool io_stop = false;
    std::uint64_t io_epoch = 0;
    std::uint32_t io_active = 0;
    std::atomic<std::size_t> io_next{0};
    std::size_t io_slot = 0;
    const SafetensorsIndex* io_index = nullptr;
    const EngramLayerTable* io_table = nullptr;
    const MissJob* io_jobs = nullptr;
    std::size_t io_job_count = 0;
    std::uint16_t* io_out = nullptr;
    std::uint32_t io_fp8_block = 32;
    bool io_advise = true;
    std::mutex io_err_mu;
    Status io_err = Status::make_ok();

    std::mutex pf_mu;
    std::condition_variable pf_cv;
    std::condition_variable pf_done_cv;
    std::thread pf_thread;
    bool pf_stop = false;
    bool pf_busy = false;
    const NvmeEngram* pf_owner = nullptr;
    std::size_t pf_slot = 0;
    const std::uint64_t* pf_hashes = nullptr;
    std::size_t pf_count = 0;
    const SafetensorsIndex* pf_index = nullptr;
    std::vector<std::uint16_t>* pf_out = nullptr;
    Status pf_status = Status::make_ok();

    RuntimeState(std::size_t n_layers, std::uint32_t hdim,
                 std::vector<std::unique_ptr<std::uint8_t[]>> preloaded_scales = {},
                 std::uint64_t preloaded_bytes = 0, double load_seconds = 0.0)
        : scale_ram(std::move(preloaded_scales)),
          scale_ram_bytes(preloaded_bytes),
          scale_load_s(load_seconds),
          head_dim(hdim) {
        caches.resize(n_layers);
        layer_fds.resize(n_layers);
        for (auto& lc : caches) {
            lc.keys.assign(kCacheSlotsPerLayer, kEmptyKey);
            lc.values.resize(kCacheSlotsPerLayer * head_dim);
        }
        io_workers.reserve(kIoThreads);
        for (std::uint32_t i = 0; i < kIoThreads; ++i) {
            io_workers.emplace_back([this]() { io_worker_loop(); });
        }
        pf_thread = std::thread([this]() { pf_worker_loop(); });
    }

    ~RuntimeState() noexcept {
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_stop = true;
        }
        pf_cv.notify_all();
        if (pf_thread.joinable()) pf_thread.join();

        {
            std::lock_guard<std::mutex> lk(io_mu);
            io_stop = true;
        }
        io_cv.notify_all();
        for (auto& t : io_workers) {
            if (t.joinable()) t.join();
        }
        for (auto& lf : layer_fds) {
            if (lf.scale_fd >= 0 && lf.scale_fd != lf.weight_fd) {
                ::close(lf.scale_fd);
            }
            if (lf.weight_fd >= 0) {
                ::close(lf.weight_fd);
            }
            lf.weight_fd = -1;
            lf.scale_fd = -1;
        }
    }

    void process_io_queue(DirectBounceBuffer& bounce, std::vector<std::uint8_t>& w_buf,
                          std::vector<std::uint8_t>& s_buf) {
        const std::size_t scale_cols = head_dim / io_fp8_block;
        if (w_buf.size() < head_dim) w_buf.resize(head_dim);
        if (s_buf.size() < scale_cols) s_buf.resize(scale_cols);
        const int w_fd = (io_slot < layer_fds.size()) ? layer_fds[io_slot].weight_fd : -1;
        const int s_fd = (io_slot < layer_fds.size()) ? layer_fds[io_slot].scale_fd : -1;
        const std::uint8_t* s_ram =
            (io_slot < scale_ram.size() && scale_ram[io_slot]) ? scale_ram[io_slot].get() : nullptr;
        WorkerIoStats local{};
        for (;;) {
            const std::size_t idx = io_next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= io_job_count) break;
            const auto& job = io_jobs[idx];
            bool used_direct = false;
            Status st = read_direct_or_fallback(w_fd, *io_index, io_table->weight_entry,
                                                job.row_id * head_dim, w_buf.data(), head_dim,
                                                io_advise, bounce.ptr, kDirectBounceBytes,
                                                used_direct);
            ++local.jobs;
            ++local.weight_reqs;
            local.weight_bytes += head_dim;
            if (used_direct) ++local.direct_reqs;
            else ++local.fallback_reqs;
            const std::uint8_t* s_ptr = nullptr;
            if (st.ok()) {
                if (s_ram != nullptr) {
                    s_ptr = s_ram + job.row_id * scale_cols;
                } else {
                    bool s_direct = false;
                    st = read_direct_or_fallback(s_fd, *io_index, io_table->scale_entry,
                                                 job.row_id * scale_cols, s_buf.data(), scale_cols,
                                                 io_advise, bounce.ptr, kDirectBounceBytes,
                                                 s_direct);
                    ++local.scale_reqs;
                    local.scale_bytes += scale_cols;
                    if (s_direct) ++local.direct_reqs;
                    else ++local.fallback_reqs;
                    s_ptr = s_buf.data();
                }
            }
            if (!st.ok()) {
                std::lock_guard<std::mutex> elk(io_err_mu);
                if (io_err.ok()) io_err = st;
                continue;
            }
            std::uint16_t* dst = io_out + job.out_offset;
            for (std::size_t g = 0; g < scale_cols; ++g) {
                const float sc = kFp8Lut.e8m0[s_ptr[g]];
                const std::size_t base = g * io_fp8_block;
                for (std::uint32_t j = 0; j < io_fp8_block; ++j) {
                    dst[base + j] = f32_to_bf16_rne(kFp8Lut.e4m3[w_buf[base + j]] * sc);
                }
            }
        }
        if (local.jobs > 0u) {
            std::lock_guard<std::mutex> slk(stats_mu);
            agg_stats.add(local);
        }
    }

    void io_worker_loop() {
        std::uint64_t seen = 0;
        DirectBounceBuffer bounce;
        std::vector<std::uint8_t> w_buf(head_dim);
        std::vector<std::uint8_t> s_buf(std::max<std::uint32_t>(1u, head_dim / 32u));
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(io_mu);
                io_cv.wait(lk, [&]() { return io_stop || io_epoch != seen; });
                if (io_stop) return;
                seen = io_epoch;
            }
            process_io_queue(bounce, w_buf, s_buf);
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (--io_active == 0u) {
                    io_done_cv.notify_one();
                }
            }
        }
    }

    Status run_io_batch(std::size_t slot, const SafetensorsIndex& index,
                        const EngramLayerTable& table, const MissJob* jobs,
                        std::size_t n_jobs, std::uint16_t* out, std::uint32_t fp8_block,
                        bool advise) {
        if (n_jobs == 0u) return Status::make_ok();
        {
            std::lock_guard<std::mutex> lk(io_mu);
            io_slot = slot;
            io_index = &index;
            io_table = &table;
            io_jobs = jobs;
            io_job_count = n_jobs;
            io_out = out;
            io_fp8_block = fp8_block;
            io_advise = advise;
            io_err = Status::make_ok();
            io_next.store(0u, std::memory_order_relaxed);
            io_active = kIoThreads;
            ++io_epoch;
        }
        io_cv.notify_all();
        if (n_jobs >= kPrefillIoMinJobs) {
            const std::size_t extra = std::min<std::size_t>(kPrefillIoThreads - kIoThreads, n_jobs - kIoThreads);
            std::vector<std::thread> helpers;
            helpers.reserve(extra);
            for (std::size_t i = 0u; i < extra; ++i) {
                helpers.emplace_back([this]() {
                    DirectBounceBuffer bounce;
                    std::vector<std::uint8_t> w_buf(head_dim);
                    std::vector<std::uint8_t> s_buf(std::max<std::uint32_t>(1u, head_dim / 32u));
                    process_io_queue(bounce, w_buf, s_buf);
                });
            }
            for (auto& h : helpers) h.join();
        }
        {
            std::unique_lock<std::mutex> lk(io_mu);
            io_done_cv.wait(lk, [&]() { return io_active == 0u; });
        }
        return io_err;
    }

    void pf_worker_loop() {
        for (;;) {
            const NvmeEngram* owner = nullptr;
            std::size_t slot = 0;
            const std::uint64_t* hashes = nullptr;
            std::size_t count = 0;
            const SafetensorsIndex* index = nullptr;
            std::vector<std::uint16_t>* out = nullptr;
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [&]() { return pf_stop || pf_busy; });
                if (pf_stop) return;
                owner = pf_owner;
                slot = pf_slot;
                hashes = pf_hashes;
                count = pf_count;
                index = pf_index;
                out = pf_out;
            }
            Status st = owner->fetch_layer_bf16(slot, hashes, count, *index, *out);
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_status = std::move(st);
                pf_busy = false;
            }
            pf_done_cv.notify_one();
        }
    }
};

NvmeEngram::NvmeEngram() = default;
NvmeEngram::~NvmeEngram() noexcept = default;
NvmeEngram::NvmeEngram(NvmeEngram&& other) noexcept = default;
NvmeEngram& NvmeEngram::operator=(NvmeEngram&& other) noexcept = default;

Result<NvmeEngram> NvmeEngram::create(const Config& cfg, const SafetensorsIndex& index,
                                      const std::string& token_map_path, bool advise_dontneed,
                                      EngramScaleCacheMode scale_cache_mode,
                                      std::uint64_t ram_reserve_bytes) {
    NvmeEngram eng;
    if (cfg.engram_layer_ids.empty()) {
        return eng;
    }
    if (cfg.engram_max_ngram_size < 2u || cfg.engram_n_heads == 0u || cfg.engram_head_dim == 0u ||
        cfg.engram_vocab_size == 0u || cfg.fp8_block_size == 0u ||
        (cfg.engram_head_dim % cfg.fp8_block_size) != 0u) {
        return Status::invalid_argument("deepseek41: invalid engram config", __FILE__, __LINE__);
    }

    eng.max_ngram_ = cfg.engram_max_ngram_size;
    eng.n_heads_ = cfg.engram_n_heads;
    eng.hash_cols_ = (cfg.engram_max_ngram_size - 1u) * cfg.engram_n_heads;
    eng.head_dim_ = cfg.engram_head_dim;
    eng.fp8_block_ = cfg.fp8_block_size;
    eng.advise_dontneed_ = advise_dontneed;

    std::ifstream f(token_map_path, std::ios::binary);
    if (!f.is_open()) {
        return Status::invalid_argument("deepseek41: cannot open engram token map file", __FILE__, __LINE__)
            .with_context(token_map_path);
    }
    std::uint32_t hdr[5]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != kEngramMapMagic || hdr[1] != kEngramMapVersion) {
        return Status::invalid_argument("deepseek41: invalid engram token map header", __FILE__, __LINE__);
    }
    const std::uint32_t file_vocab = hdr[2];
    const std::uint32_t file_comp_vocab = hdr[3];
    const std::uint32_t file_nlayers = hdr[4];
    if (file_vocab != cfg.vocab_size || file_comp_vocab != cfg.engram_compressed_vocab_size ||
        file_nlayers != cfg.engram_layer_ids.size()) {
        return Status::invalid_argument("deepseek41: engram token map metadata mismatch", __FILE__, __LINE__);
    }

    eng.layers_.resize(cfg.engram_layer_ids.size());
    std::unordered_set<std::uint64_t> seen_primes;

    for (std::size_t li = 0; li < cfg.engram_layer_ids.size(); ++li) {
        auto& lt = eng.layers_[li];
        lt.layer_id = cfg.engram_layer_ids[li];

        std::uint32_t lid = 0;
        std::uint32_t n_mult = 0;
        f.read(reinterpret_cast<char*>(&lid), sizeof(lid));
        f.read(reinterpret_cast<char*>(&n_mult), sizeof(n_mult));
        if (!f || lid != lt.layer_id || n_mult != cfg.engram_max_ngram_size) {
            return Status::invalid_argument("deepseek41: engram multiplier header mismatch", __FILE__, __LINE__);
        }
        lt.multipliers.resize(n_mult);
        f.read(reinterpret_cast<char*>(lt.multipliers.data()),
               static_cast<std::streamsize>(n_mult * sizeof(std::int64_t)));
        if (!f) {
            return Status::invalid_argument("deepseek41: truncated engram multipliers", __FILE__, __LINE__);
        }

        lt.primes.reserve(eng.hash_cols_);
        lt.offsets.reserve(eng.hash_cols_);
        std::uint64_t acc_offset = 0;
        for (std::uint32_t ng = 0; ng + 1u < cfg.engram_max_ngram_size; ++ng) {
            std::uint64_t cur = cfg.engram_vocab_size - 1u;
            for (std::uint32_t h = 0; h < cfg.engram_n_heads; ++h) {
                ++cur;
                while (!is_prime_u64(cur) || seen_primes.count(cur) != 0u) {
                    ++cur;
                }
                seen_primes.insert(cur);
                lt.primes.push_back(cur);
                lt.offsets.push_back(acc_offset);
                acc_offset += cur;
            }
        }
        if (acc_offset != cfg.engram_num_embeddings[li]) {
            return Status::invalid_argument("deepseek41: engram prime sum mismatch", __FILE__, __LINE__);
        }

        const std::string prefix = "layers." + std::to_string(lt.layer_id) + ".engram.embed.";
        auto we = index.find(prefix + "weight");
        if (!we.ok()) return we.status();
        auto se = index.find(prefix + "scale");
        if (!se.ok()) return se.status();
        if (we.value().dtype != TensorDType::F8_E4M3 || se.value().dtype != TensorDType::F8_E8M0) {
            return Status::unsupported("deepseek41: engram embed must be F8_E4M3 + F8_E8M0", __FILE__, __LINE__);
        }
        lt.weight_entry = we.value();
        lt.scale_entry = se.value();
    }

    eng.token_map_.resize(cfg.vocab_size);
    f.read(reinterpret_cast<char*>(eng.token_map_.data()),
           static_cast<std::streamsize>(cfg.vocab_size * sizeof(std::int32_t)));
    if (!f) {
        return Status::invalid_argument("deepseek41: truncated engram token_map", __FILE__, __LINE__);
    }
    if (cfg.engram_pad_token_id < 0 ||
        static_cast<std::uint32_t>(cfg.engram_pad_token_id) >= cfg.vocab_size) {
        return Status::invalid_argument("deepseek41: engram_pad_token_id out of range", __FILE__, __LINE__);
    }
    eng.compressed_pad_id_ = eng.token_map_[static_cast<std::size_t>(cfg.engram_pad_token_id)];
    const std::size_t scale_cols = static_cast<std::size_t>(eng.head_dim_ / eng.fp8_block_);
    std::uint64_t total_scale_bytes = 0u;
    for (std::size_t li = 0; li < eng.layers_.size(); ++li) {
        const auto& lt = eng.layers_[li];
        const std::uint64_t rows = cfg.engram_num_embeddings[li];
        if (rows > UINT64_MAX / eng.head_dim_ || rows > UINT64_MAX / scale_cols) {
            return Status::invalid_argument("deepseek41: engram table size overflow",
                                            __FILE__, __LINE__);
        }
        const std::uint64_t exp_w = rows * eng.head_dim_;
        const std::uint64_t exp_s = rows * scale_cols;
        if (lt.weight_entry.byte_length != exp_w || lt.scale_entry.byte_length != exp_s) {
            return Status::invalid_argument("deepseek41: engram tensor byte_length mismatch",
                                            __FILE__, __LINE__);
        }
        if (UINT64_MAX - total_scale_bytes < exp_s) {
            return Status::invalid_argument("deepseek41: engram total scale overflow",
                                            __FILE__, __LINE__);
        }
        total_scale_bytes += exp_s;
    }

    std::vector<std::unique_ptr<std::uint8_t[]>> preloaded_scales;
    std::uint64_t loaded_scale_bytes = 0u;
    double scale_load_s = 0.0;
    if (scale_cache_mode == EngramScaleCacheMode::Ram && total_scale_bytes > 0u) {
        const std::uint64_t avail = detect_available_host_ram_bytes();
        const bool enough_ram =
            (avail == 0u) || (total_scale_bytes <= avail && (avail - total_scale_bytes) >= ram_reserve_bytes);
        if (!enough_ram) {
            std::fprintf(stderr,
                         "deepseek41: engram scale RAM cache fallback to off "
                         "(need=%.2fGiB reserve=%.2fGiB avail=%.2fGiB)\n",
                         static_cast<double>(total_scale_bytes) / (1024.0 * 1024.0 * 1024.0),
                         static_cast<double>(ram_reserve_bytes) / (1024.0 * 1024.0 * 1024.0),
                         static_cast<double>(avail) / (1024.0 * 1024.0 * 1024.0));
        } else {
            const auto t_sl0 = std::chrono::steady_clock::now();
            preloaded_scales.resize(eng.layers_.size());
            bool alloc_ok = true;
            for (std::size_t li = 0; li < eng.layers_.size(); ++li) {
                const std::uint64_t s_bytes = eng.layers_[li].scale_entry.byte_length;
                std::uint8_t* buf = new (std::nothrow) std::uint8_t[static_cast<std::size_t>(s_bytes)];
                if (buf == nullptr) {
                    alloc_ok = false;
                    break;
                }
                preloaded_scales[li].reset(buf);
                constexpr std::size_t kChunk = std::size_t{64} << 20;
                std::uint64_t off = 0u;
                while (off < s_bytes) {
                    const std::size_t cur = static_cast<std::size_t>(
                        std::min<std::uint64_t>(kChunk, s_bytes - off));
                    Status rst = index.read_slice(eng.layers_[li].scale_entry, off,
                                                  buf + off, cur, advise_dontneed);
                    if (!rst.ok()) {
                        preloaded_scales.clear();
                        return rst;
                    }
                    off += cur;
                }
            }
            if (!alloc_ok) {
                preloaded_scales.clear();
                std::fprintf(stderr,
                             "deepseek41: engram scale RAM allocation failed; fallback to off\n");
            } else {
                loaded_scale_bytes = total_scale_bytes;
                scale_load_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sl0).count();
            }
        }
    }

    eng.rt_ = std::make_unique<RuntimeState>(eng.layers_.size(), eng.head_dim_,
                                             std::move(preloaded_scales), loaded_scale_bytes,
                                             scale_load_s);
    for (std::size_t li = 0; li < eng.layers_.size(); ++li) {
        const auto& lt = eng.layers_[li];
        const std::string& wpath = index.shard(lt.weight_entry.shard_index).path;
        const int wfd = ::open(wpath.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        int sfd = -1;
        if (lt.scale_entry.shard_index == lt.weight_entry.shard_index) {
            sfd = wfd;
        } else {
            const std::string& spath = index.shard(lt.scale_entry.shard_index).path;
            sfd = ::open(spath.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        }
        eng.rt_->layer_fds[li] = LayerDirectFds{wfd, sfd};
    }
    return eng;
}

bool NvmeEngram::direct_io_enabled() const noexcept {
    if (!rt_) return false;
    for (const auto& lf : rt_->layer_fds) {
        if (lf.weight_fd >= 0) return true;
    }
    return false;
}

bool NvmeEngram::scale_ram_enabled() const noexcept {
    return rt_ != nullptr && rt_->scale_ram_bytes > 0u;
}

double NvmeEngram::scale_load_seconds() const noexcept {
    return rt_ != nullptr ? rt_->scale_load_s : 0.0;
}

std::uint64_t NvmeEngram::scale_ram_bytes() const noexcept {
    return rt_ != nullptr ? rt_->scale_ram_bytes : 0u;
}

void NvmeEngram::reset_io_stats() const noexcept {
    if (!rt_) return;
    std::lock_guard<std::mutex> slk(rt_->stats_mu);
    rt_->agg_stats = WorkerIoStats{};
    rt_->cache_hits.store(0u, std::memory_order_relaxed);
    rt_->prefetch_wait_ns.store(0u, std::memory_order_relaxed);
}

EngramIoStats NvmeEngram::io_stats() const noexcept {
    EngramIoStats out{};
    if (!rt_) return out;
    WorkerIoStats ws{};
    {
        std::lock_guard<std::mutex> slk(rt_->stats_mu);
        ws = rt_->agg_stats;
    }
    out.jobs = ws.jobs;
    out.weight_reqs = ws.weight_reqs;
    out.weight_bytes = ws.weight_bytes;
    out.scale_reqs = ws.scale_reqs;
    out.scale_bytes = ws.scale_bytes;
    out.direct_reqs = ws.direct_reqs;
    out.fallback_reqs = ws.fallback_reqs;
    out.cache_hits = rt_->cache_hits.load(std::memory_order_relaxed);
    out.prefetch_wait_ms =
        static_cast<double>(rt_->prefetch_wait_ns.load(std::memory_order_relaxed)) / 1e6;
    out.scale_load_s = rt_->scale_load_s;
    out.scale_ram_bytes = rt_->scale_ram_bytes;
    read_proc_rss_hwm_bytes(out.rss_bytes, out.hwm_bytes);
    return out;
}

void NvmeEngram::restore_history(const std::uint32_t* token_ids, std::size_t count) {
    history_.clear();
    history_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t tid = token_ids[i];
        const std::int32_t cid = tid < token_map_.size() ? token_map_[tid] : compressed_pad_id_;
        history_.push_back(cid);
    }
}

void NvmeEngram::compute_hashes(const std::uint32_t* token_ids, std::size_t count,
                                std::vector<std::uint64_t>& out_hashes) {
    const std::size_t start_pos = history_.size();
    history_.reserve(start_pos + count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t tid = token_ids[i];
        const std::int32_t cid = tid < token_map_.size() ? token_map_[tid] : compressed_pad_id_;
        history_.push_back(cid);
    }

    const std::size_t n_layers = layers_.size();
    out_hashes.resize(count * n_layers * hash_cols_);

    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t pos = start_pos + i;
        std::int64_t shifts[8]{};
        for (std::uint32_t s = 0; s < max_ngram_; ++s) {
            shifts[s] = (pos >= s) ? static_cast<std::int64_t>(history_[pos - s])
                                   : static_cast<std::int64_t>(compressed_pad_id_);
        }
        for (std::size_t li = 0; li < n_layers; ++li) {
            const auto& lt = layers_[li];
            std::uint64_t* dst = out_hashes.data() + (i * n_layers + li) * hash_cols_;
            std::int64_t rolling = shifts[0] * lt.multipliers[0];
            for (std::uint32_t ng = 1u; ng < max_ngram_; ++ng) {
                rolling ^= (shifts[ng] * lt.multipliers[ng]);
                for (std::uint32_t h = 0; h < n_heads_; ++h) {
                    const std::uint32_t col = (ng - 1u) * n_heads_ + h;
                    const std::int64_t p = static_cast<std::int64_t>(lt.primes[col]);
                    std::int64_t rem = rolling % p;
                    if (rem < 0) rem += p;
                    dst[col] = static_cast<std::uint64_t>(rem) + lt.offsets[col];
                }
            }
        }
    }
}

Status NvmeEngram::fetch_layer_bf16(std::size_t slot, const std::uint64_t* hashes, std::size_t count,
                                    const SafetensorsIndex& index,
                                    std::vector<std::uint16_t>& out_bf16) const {
    if (slot >= layers_.size()) {
        return Status::out_of_range("deepseek41: invalid engram layer slot", __FILE__, __LINE__);
    }
    const auto& lt = layers_[slot];
    const std::size_t n_layers = layers_.size();
    out_bf16.resize(count * hash_cols_ * head_dim_);

    auto& lc = rt_->caches[slot];
    std::vector<MissRef> misses;
    misses.reserve(count * hash_cols_);

    std::uint64_t hits = 0u;
    for (std::size_t t = 0; t < count; ++t) {
        const std::uint64_t* hrow = hashes + (t * n_layers + slot) * hash_cols_;
        for (std::uint32_t c = 0; c < hash_cols_; ++c) {
            const std::uint64_t row_id = hrow[c];
            const std::size_t out_off = (t * hash_cols_ + c) * head_dim_;
            const std::size_t ci = hash_slot(row_id);
            if (lc.keys[ci] == row_id) {
                std::memcpy(out_bf16.data() + out_off, lc.values.data() + ci * head_dim_,
                            head_dim_ * sizeof(std::uint16_t));
                ++hits;
            } else {
                misses.push_back(MissRef{row_id, out_off, ci});
            }
        }
    }
    if (hits > 0u) {
        rt_->cache_hits.fetch_add(hits, std::memory_order_relaxed);
    }

    if (!misses.empty()) {
        if (misses.size() > 1u) {
            std::sort(misses.begin(), misses.end(),
                      [](const MissRef& a, const MissRef& b) {
                          return a.row_id != b.row_id ? (a.row_id < b.row_id)
                                                      : (a.out_offset < b.out_offset);
                      });
        }
        std::vector<MissJob> jobs;
        jobs.reserve(misses.size());
        for (std::size_t i = 0u; i < misses.size();) {
            std::size_t j = i + 1u;
            while (j < misses.size() && misses[j].row_id == misses[i].row_id) ++j;
            jobs.push_back(MissJob{misses[i].row_id, misses[i].out_offset,
                                   misses[i].cache_idx, i, j});
            i = j;
        }
        Status st = rt_->run_io_batch(slot, index, lt, jobs.data(), jobs.size(), out_bf16.data(),
                                      fp8_block_, advise_dontneed_);
        if (!st.ok()) return st;
        const std::size_t row_bytes = head_dim_ * sizeof(std::uint16_t);
        for (const auto& jb : jobs) {
            lc.keys[jb.cache_idx] = jb.row_id;
            const std::uint16_t* src_row = out_bf16.data() + jb.out_offset;
            std::memcpy(lc.values.data() + jb.cache_idx * head_dim_, src_row, row_bytes);
            for (std::size_t k = jb.ref_begin + 1u; k < jb.ref_end; ++k) {
                std::memcpy(out_bf16.data() + misses[k].out_offset, src_row, row_bytes);
            }
        }
    }
    return Status::make_ok();
}

void NvmeEngram::start_prefetch(std::size_t slot, const std::uint64_t* hashes, std::size_t count,
                                const SafetensorsIndex& index,
                                std::vector<std::uint16_t>& out_bf16) const {
    if (!rt_ || slot >= layers_.size()) return;
    {
        std::unique_lock<std::mutex> lk(rt_->pf_mu);
        rt_->pf_done_cv.wait(lk, [&]() { return !rt_->pf_busy; });
        rt_->pf_owner = this;
        rt_->pf_slot = slot;
        rt_->pf_hashes = hashes;
        rt_->pf_count = count;
        rt_->pf_index = &index;
        rt_->pf_out = &out_bf16;
        rt_->pf_status = Status::make_ok();
        rt_->pf_busy = true;
    }
    rt_->pf_cv.notify_one();
}

Status NvmeEngram::wait_prefetch() const {
    if (!rt_) return Status::make_ok();
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(rt_->pf_mu);
    rt_->pf_done_cv.wait(lk, [&]() { return !rt_->pf_busy; });
    const std::uint64_t ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
    if (ns > 0u) {
        rt_->prefetch_wait_ns.fetch_add(ns, std::memory_order_relaxed);
    }
    return rt_->pf_status;
}

}
