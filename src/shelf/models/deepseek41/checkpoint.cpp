#include <shelf/models/deepseek41/checkpoint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <thread>

namespace shelf::deepseek41 {
namespace {

using Json = nlohmann::json;

constexpr std::size_t kAlign = 256u;

std::size_t align_up(std::size_t v) noexcept {
    return (v + kAlign - 1u) & ~(kAlign - 1u);
}

float bf16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::uint16_t f32_to_fp16_rne(float v) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        return static_cast<std::uint16_t>(sign | ((abs_u > 0x7F800000u) ? 0x7E00u : 0x7C00u));
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t shift = 126u - (abs_u >> 23);
        const std::uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
        const std::uint32_t half = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t mid = 1u << (shift - 1u);
        const std::uint32_t rounded = half + ((rem > mid || (rem == mid && (half & 1u) != 0u)) ? 1u : 0u);
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const std::uint32_t mant = (abs_u & 0x007FFFFFu) >> 13;
    const std::uint32_t rem = abs_u & 0x1FFFu;
    std::uint32_t res = exp | mant;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        ++res;
        if ((res & 0x7FFFu) >= 0x7C00u) {
            res = 0x7BFFu;
        }
    }
    return static_cast<std::uint16_t>(sign | res);
}

float fp16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000u) << 16;
    const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 10) & 0x1Fu;
    const std::uint32_t mant = static_cast<std::uint32_t>(bits) & 0x03FFu;
    std::uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            const float f = std::ldexp(static_cast<float>(mant), -24);
            return (bits & 0x8000u) ? -f : f;
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

Status hip_check(hipError_t err, const char* expr, const char* file, int line) {
    if (err == hipSuccess) return Status::make_ok();
    return Status::hip_error(expr, hipGetErrorString(err), file, line);
}

std::size_t dtype_bytes(TensorDType dt) noexcept {
    switch (dt) {
        case TensorDType::BF16:
        case TensorDType::F16: return 2;
        case TensorDType::F32:
        case TensorDType::I32: return 4;
        case TensorDType::I64: return 8;
        case TensorDType::I8:
        case TensorDType::U8:
        case TensorDType::F8_E4M3:
        case TensorDType::F8_E8M0: return 1;
    }
    return 0;
}

Result<void*> alloc_from_pool(DevicePool& pool, std::size_t bytes) {
    const std::size_t off = align_up(pool.offset);
    if (off + bytes > pool.capacity) {
        return Status::insufficient_memory("deepseek41: device weight pool exhausted", __FILE__, __LINE__);
    }
    pool.offset = off + bytes;
    return pool.base + off;
}

Status upload_head_int8_w32(SafetensorsIndex& index, DevicePool& pool, std::uint32_t vocab_size,
                            std::uint32_t hidden_size, const std::int8_t*& out_codes,
                            const std::uint16_t*& out_scales) {
    if (hidden_size == 0u || (hidden_size & 31u) != 0u) {
        return Status::invalid_argument("deepseek41: hidden_size must be a positive multiple of 32 for int8 head",
                                        __FILE__, __LINE__);
    }
    auto we = index.find("head.weight");
    if (!we.ok()) return we.status();
    if (we.value().dtype != TensorDType::BF16) {
        return Status::unsupported("deepseek41: head.weight must be BF16", __FILE__, __LINE__);
    }
    const std::size_t elems = static_cast<std::size_t>(vocab_size) * hidden_size;
    if (we.value().byte_length != elems * sizeof(std::uint16_t)) {
        return Status::invalid_argument("deepseek41: head.weight size mismatch", __FILE__, __LINE__);
    }

    const std::uint16_t* bf16_src = nullptr;
    std::vector<std::uint8_t> raw_fallback;
    auto mp = index.mmap_ptr(we.value());
    if (mp.ok()) {
        bf16_src = static_cast<const std::uint16_t*>(mp.value());
    } else {
        raw_fallback.resize(we.value().byte_length);
        Status st = index.read_slice(we.value(), 0, raw_fallback.data(), raw_fallback.size(), false);
        if (!st.ok()) return st;
        bf16_src = reinterpret_cast<const std::uint16_t*>(raw_fallback.data());
    }

    const std::uint32_t n_blocks = hidden_size >> 5;
    std::vector<std::int8_t> codes(elems);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(vocab_size) * n_blocks);

    const unsigned n_threads = std::min<unsigned>(16u, std::max(1u, std::thread::hardware_concurrency()));
    auto worker = [&](std::uint32_t row_lo, std::uint32_t row_hi) {
        for (std::uint32_t r = row_lo; r < row_hi; ++r) {
            const std::uint16_t* src_row = bf16_src + static_cast<std::size_t>(r) * hidden_size;
            std::int8_t* dst_codes = codes.data() + static_cast<std::size_t>(r) * hidden_size;
            std::uint16_t* dst_scales = scales.data() + static_cast<std::size_t>(r) * n_blocks;
            for (std::uint32_t b = 0u; b < n_blocks; ++b) {
                const std::uint32_t off = b << 5;
                float vals[32];
                float amax = 0.0f;
                for (std::uint32_t i = 0u; i < 32u; ++i) {
                    const float fv = bf16_to_f32(src_row[off + i]);
                    vals[i] = fv;
                    const float av = std::fabs(fv);
                    if (av > amax) amax = av;
                }
                const float raw_sc = (amax > 0.0f) ? std::max(amax * (1.0f / 127.0f), 0x1p-24f) : 1.0f;
                const std::uint16_t sh = f32_to_fp16_rne(raw_sc);
                const float sf = fp16_to_f32(sh);
                const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                dst_scales[b] = sh;
                for (std::uint32_t i = 0u; i < 32u; ++i) {
                    const long q = std::lrintf(vals[i] * inv);
                    const long qc = std::clamp(q, -127L, 127L);
                    dst_codes[off + i] = static_cast<std::int8_t>(qc);
                }
            }
        }
    };

    if (n_threads <= 1u || vocab_size < 1024u) {
        worker(0u, vocab_size);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        const std::uint32_t chunk = (vocab_size + n_threads - 1u) / n_threads;
        for (unsigned t = 0u; t < n_threads; ++t) {
            const std::uint32_t lo = t * chunk;
            const std::uint32_t hi = std::min(vocab_size, lo + chunk);
            if (lo < hi) {
                threads.emplace_back(worker, lo, hi);
            }
        }
        for (auto& th : threads) th.join();
    }
    (void)index.advise_tensor_dontneed(we.value());

    auto dst_c = alloc_from_pool(pool, codes.size());
    if (!dst_c.ok()) return dst_c.status();
    auto dst_s = alloc_from_pool(pool, scales.size() * sizeof(std::uint16_t));
    if (!dst_s.ok()) return dst_s.status();
    Status st = hip_check(hipSetDevice(pool.device_id), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpy(dst_c.value(), codes.data(), codes.size(), hipMemcpyHostToDevice),
                   "hipMemcpy(head_codes)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpy(dst_s.value(), scales.data(), scales.size() * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice),
                   "hipMemcpy(head_scales)", __FILE__, __LINE__);
    if (!st.ok()) return st;
    out_codes = static_cast<const std::int8_t*>(dst_c.value());
    out_scales = static_cast<const std::uint16_t*>(dst_s.value());
    return Status::make_ok();
}

Result<const void*> upload_tensor(const SafetensorsIndex& index, DevicePool& pool,
                                  const std::string& name, TensorDType expected_dtype,
                                  std::vector<std::uint8_t>& staging) {
    auto te = index.find(name);
    if (!te.ok()) return te.status();
    if (te.value().dtype != expected_dtype) {
        return Status::unsupported("deepseek41: unexpected tensor dtype", __FILE__, __LINE__).with_context(name);
    }
    const std::size_t bytes = static_cast<std::size_t>(te.value().byte_length);
    if (staging.size() < bytes) staging.resize(bytes);
    Status st = index.read_slice(te.value(), 0, staging.data(), bytes, false);
    if (!st.ok()) return st;
    auto dst = alloc_from_pool(pool, bytes);
    if (!dst.ok()) return dst.status();
    st = hip_check(hipSetDevice(pool.device_id), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpy(dst.value(), staging.data(), bytes, hipMemcpyHostToDevice),
                   "hipMemcpy", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (bytes >= 65536u) (void)index.advise_tensor_dontneed(te.value());
    return static_cast<const void*>(dst.value());
}

Result<const float*> upload_tensor_as_f32(const SafetensorsIndex& index, DevicePool& pool,
                                          const std::string& name, std::vector<std::uint8_t>& staging) {
    auto te = index.find(name);
    if (!te.ok()) return te.status();
    const std::size_t bytes = static_cast<std::size_t>(te.value().byte_length);
    if (staging.size() < bytes) staging.resize(bytes);
    Status st = index.read_slice(te.value(), 0, staging.data(), bytes, false);
    if (!st.ok()) return st;

    std::vector<float> f32;
    const void* src_ptr = nullptr;
    std::size_t out_bytes = 0;
    if (te.value().dtype == TensorDType::F32) {
        src_ptr = staging.data();
        out_bytes = bytes;
    } else if (te.value().dtype == TensorDType::BF16) {
        const std::size_t n = bytes / 2u;
        f32.resize(n);
        const auto* b = reinterpret_cast<const std::uint16_t*>(staging.data());
        for (std::size_t i = 0; i < n; ++i) {
            f32[i] = bf16_to_f32(b[i]);
        }
        src_ptr = f32.data();
        out_bytes = n * sizeof(float);
    } else {
        return Status::unsupported("deepseek41: cannot convert tensor to F32", __FILE__, __LINE__).with_context(name);
    }

    auto dst = alloc_from_pool(pool, out_bytes);
    if (!dst.ok()) return dst.status();
    st = hip_check(hipSetDevice(pool.device_id), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpy(dst.value(), src_ptr, out_bytes, hipMemcpyHostToDevice),
                   "hipMemcpy", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (bytes >= 65536u) (void)index.advise_tensor_dontneed(te.value());
    return static_cast<const float*>(dst.value());
}

Result<const float*> upload_gate_bias_masked(const SafetensorsIndex& index, DevicePool& pool,
                                             const std::string& name,
                                             const std::vector<std::uint8_t>& keep_row,
                                             std::vector<std::uint8_t>& staging) {
    auto te = index.find(name);
    if (!te.ok()) return te.status();
    const std::size_t bytes = static_cast<std::size_t>(te.value().byte_length);
    if (staging.size() < bytes) staging.resize(bytes);
    Status st = index.read_slice(te.value(), 0, staging.data(), bytes, false);
    if (!st.ok()) return st;

    std::vector<float> f32;
    if (te.value().dtype == TensorDType::F32) {
        const std::size_t n = bytes / sizeof(float);
        f32.resize(n);
        std::memcpy(f32.data(), staging.data(), n * sizeof(float));
    } else if (te.value().dtype == TensorDType::BF16) {
        const std::size_t n = bytes / 2u;
        f32.resize(n);
        const auto* b = reinterpret_cast<const std::uint16_t*>(staging.data());
        for (std::size_t i = 0; i < n; ++i) {
            f32[i] = bf16_to_f32(b[i]);
        }
    } else {
        return Status::unsupported("deepseek41: cannot convert tensor to F32", __FILE__, __LINE__).with_context(name);
    }

    if (f32.size() != keep_row.size()) {
        return Status::invalid_argument("deepseek41: gate bias size mismatch against keep map", __FILE__, __LINE__)
            .with_context(name);
    }
    for (std::size_t e = 0; e < f32.size(); ++e) {
        if (keep_row[e] == 0u) {
            f32[e] = -std::numeric_limits<float>::infinity();
        }
    }

    const std::size_t out_bytes = f32.size() * sizeof(float);
    auto dst = alloc_from_pool(pool, out_bytes);
    if (!dst.ok()) return dst.status();
    st = hip_check(hipSetDevice(pool.device_id), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpy(dst.value(), f32.data(), out_bytes, hipMemcpyHostToDevice),
                   "hipMemcpy", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (bytes >= 65536u) (void)index.advise_tensor_dontneed(te.value());
    return static_cast<const float*>(dst.value());
}

Result<DevLinear> upload_linear(const SafetensorsIndex& index, DevicePool& pool,
                                const std::string& prefix, std::uint32_t out_dim,
                                std::uint32_t in_dim, std::vector<std::uint8_t>& staging) {
    auto we = index.find(prefix + ".weight");
    if (!we.ok()) return we.status();
    DevLinear lin{};
    lin.out_dim = out_dim;
    lin.in_dim = in_dim;
    lin.dtype = we.value().dtype;

    auto w_ptr = upload_tensor(index, pool, prefix + ".weight", lin.dtype, staging);
    if (!w_ptr.ok()) return w_ptr.status();
    lin.weight = w_ptr.value();

    if (lin.dtype == TensorDType::F8_E4M3) {
        auto s_ptr = upload_tensor(index, pool, prefix + ".scale", TensorDType::F8_E8M0, staging);
        if (!s_ptr.ok()) return s_ptr.status();
        lin.scale = static_cast<const std::uint8_t*>(s_ptr.value());
    } else if (lin.dtype != TensorDType::BF16) {
        return Status::unsupported("deepseek41: unsupported linear weight dtype", __FILE__, __LINE__)
            .with_context(prefix);
    }
    return lin;
}

ExpertSlotLayout compute_expert_slot_layout(const Config& cfg) noexcept {
    ExpertSlotLayout lo{};
    const std::size_t h = cfg.hidden_size;
    const std::size_t inter = cfg.moe_intermediate_size;
    std::size_t off = 0;
    auto place = [&](std::size_t bytes, std::size_t& out_off, std::size_t& out_bytes) {
        off = align_up(off);
        out_off = off;
        out_bytes = bytes;
        off += bytes;
    };
    place(inter * (h / 2u), lo.w1_codes_off, lo.w1_codes_bytes);
    place(inter * (h / 32u), lo.w1_scales_off, lo.w1_scales_bytes);
    place(h * (inter / 2u), lo.w2_codes_off, lo.w2_codes_bytes);
    place(h * (inter / 32u), lo.w2_scales_off, lo.w2_scales_bytes);
    place(inter * (h / 2u), lo.w3_codes_off, lo.w3_codes_bytes);
    place(inter * (h / 32u), lo.w3_scales_off, lo.w3_scales_bytes);
    lo.total_bytes = align_up(off);
    return lo;
}

Result<DevMxfp4Expert> upload_mxfp4_expert_contiguous(const SafetensorsIndex& index, DevicePool& pool,
                                                      const std::string& ep, const Config& cfg,
                                                      const ExpertSlotLayout& lo,
                                                      std::vector<std::uint8_t>& staging,
                                                      bool advise_dontneed) {
    staging.resize(lo.total_bytes);
    auto read_pair = [&](const std::string& name, std::size_t c_off, std::size_t c_bytes,
                         std::size_t s_off, std::size_t s_bytes) -> Status {
        auto we = index.find(name + ".weight");
        if (!we.ok()) return we.status();
        if (we.value().dtype != TensorDType::I8 && we.value().dtype != TensorDType::U8) {
            return Status::unsupported("deepseek41: expert weight must be I8/U8 MXFP4", __FILE__, __LINE__)
                .with_context(name);
        }
        Status st = index.read_tensor(name + ".weight", staging.data() + c_off, c_bytes);
        if (!st.ok()) return st;
        if (advise_dontneed) (void)index.advise_tensor_dontneed(we.value());
        auto se = index.find(name + ".scale");
        if (!se.ok()) return se.status();
        if (se.value().dtype != TensorDType::F8_E8M0) {
            return Status::unsupported("deepseek41: expert scale must be F8_E8M0", __FILE__, __LINE__)
                .with_context(name);
        }
        st = index.read_tensor(name + ".scale", staging.data() + s_off, s_bytes);
        if (!st.ok()) return st;
        if (advise_dontneed && s_bytes >= 65536u) (void)index.advise_tensor_dontneed(se.value());
        return Status::make_ok();
    };

    Status st = read_pair(ep + "w1", lo.w1_codes_off, lo.w1_codes_bytes, lo.w1_scales_off, lo.w1_scales_bytes);
    if (!st.ok()) return st;
    st = read_pair(ep + "w2", lo.w2_codes_off, lo.w2_codes_bytes, lo.w2_scales_off, lo.w2_scales_bytes);
    if (!st.ok()) return st;
    st = read_pair(ep + "w3", lo.w3_codes_off, lo.w3_codes_bytes, lo.w3_scales_off, lo.w3_scales_bytes);
    if (!st.ok()) return st;

    auto dst = alloc_from_pool(pool, lo.total_bytes);
    if (!dst.ok()) return dst.status();
    st = hip_check(hipSetDevice(pool.device_id), "hipSetDevice", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipMemcpy(dst.value(), staging.data(), lo.total_bytes, hipMemcpyHostToDevice),
                   "hipMemcpy(expert)", __FILE__, __LINE__);
    if (!st.ok()) return st;

    auto* base = static_cast<std::uint8_t*>(dst.value());
    DevMxfp4Expert ex{};
    ex.slot_base = base;
    ex.w1 = DevMxfp4Matrix{base + lo.w1_codes_off, base + lo.w1_scales_off, cfg.moe_intermediate_size, cfg.hidden_size};
    ex.w2 = DevMxfp4Matrix{base + lo.w2_codes_off, base + lo.w2_scales_off, cfg.hidden_size, cfg.moe_intermediate_size};
    ex.w3 = DevMxfp4Matrix{base + lo.w3_codes_off, base + lo.w3_scales_off, cfg.moe_intermediate_size, cfg.hidden_size};
    return ex;
}

Result<HostMxfp4Matrix> map_host_mxfp4_matrix(SafetensorsIndex& index, const std::string& prefix,
                                              std::uint32_t out_dim, std::uint32_t in_dim) {
    auto we = index.find(prefix + ".weight");
    if (!we.ok()) return we.status();
    auto se = index.find(prefix + ".scale");
    if (!se.ok()) return se.status();
    if ((we.value().dtype != TensorDType::I8 && we.value().dtype != TensorDType::U8) ||
        se.value().dtype != TensorDType::F8_E8M0) {
        return Status::unsupported("deepseek41: host expert must be I8/U8 + F8_E8M0", __FILE__, __LINE__)
            .with_context(prefix);
    }
    auto wp = index.mmap_ptr(we.value());
    if (!wp.ok()) return wp.status();
    auto sp = index.mmap_ptr(se.value());
    if (!sp.ok()) return sp.status();
    HostMxfp4Matrix m{};
    m.codes = static_cast<const std::uint8_t*>(wp.value());
    m.scales = static_cast<const std::uint8_t*>(sp.value());
    m.out_dim = out_dim;
    m.in_dim = in_dim;
    return m;
}

std::size_t estimate_backbone_bytes(const Config& cfg, const SafetensorsIndex& index,
                                    std::uint32_t active_layers, bool include_dspark,
                                    bool lm_head_int8, bool embed_on_host) {
    auto add_if = [&](const std::string& name, std::size_t& acc, bool to_f32 = false) {
        auto te = index.find(name);
        if (!te.ok()) return;
        std::size_t b = static_cast<std::size_t>(te.value().byte_length);
        if (to_f32 && te.value().dtype == TensorDType::BF16) b *= 2u;
        acc += align_up(b);
    };
    std::size_t total = 0;
    if (!embed_on_host) {
        add_if("embed.weight", total);
    }
    add_if("norm.weight", total);
    if (lm_head_int8 && (cfg.hidden_size % 32u == 0u)) {
        auto he = index.find("head.weight");
        if (he.ok()) {
            const std::size_t elems = static_cast<std::size_t>(he.value().byte_length) / sizeof(std::uint16_t);
            const std::size_t s_bytes = (elems / 32u) * sizeof(std::uint16_t);
            total += align_up(elems) + align_up(s_bytes);
        }
    } else {
        add_if("head.weight", total);
    }
    for (std::uint32_t l = 0; l < active_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_if(p + "hc_attn_fn", total, true);
        add_if(p + "hc_attn_scale", total, true);
        add_if(p + "hc_attn_base", total, true);
        add_if(p + "hc_ffn_fn", total, true);
        add_if(p + "hc_ffn_scale", total, true);
        add_if(p + "hc_ffn_base", total, true);
        add_if(p + "attn_norm.weight", total);
        add_if(p + "attn.q_norm.weight", total);
        add_if(p + "attn.kv_norm.weight", total);
        add_if(p + "ffn_norm.weight", total);
        add_if(p + "attn.attn_sink", total, true);
        for (const char* lin : {"attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
                                "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3"}) {
            add_if(p + lin + ".weight", total);
            add_if(p + lin + ".scale", total);
        }
        add_if(p + "ffn.gate.weight", total);
        add_if(p + "ffn.gate.bias", total, true);
        if (cfg.is_kv_source(l)) {
            const bool rgt1 = cfg.compress_ratios[l] > 1u;
            add_if(p + "attn.compressor.norm.weight", total);
            add_if(p + "attn.compressor.wkv.weight", total, rgt1);
            if (rgt1) add_if(p + "attn.compressor.wgate.weight", total, true);
        }
        if (cfg.is_index_source(l)) {
            add_if(p + "attn.indexer.wq_b.weight", total);
            add_if(p + "attn.indexer.wq_b.scale", total);
            add_if(p + "attn.indexer.weights_proj.weight", total);
            if (cfg.is_kv_source(l)) {
                add_if(p + "attn.indexer.wk.weight", total);
                add_if(p + "attn.indexer.k_norm.weight", total);
            }
        }
        if (cfg.engram_index(l) >= 0) {
            add_if(p + "engram.wkv.weight", total);
            add_if(p + "engram.wkv.scale", total);
            total += align_up(static_cast<std::size_t>(cfg.hc_mult) * cfg.hidden_size * sizeof(float));
        }
    }
    if (include_dspark) {
        add_if("mtp.0.main_proj.weight", total);
        add_if("mtp.0.main_proj.scale", total);
        add_if("mtp.0.main_norm.weight", total);
        const std::uint32_t last = cfg.num_nextn_predict_layers - 1u;
        const std::string lp = "mtp." + std::to_string(last) + ".";
        add_if(lp + "norm.weight", total);
        add_if(lp + "markov_head.embed.weight", total);
        add_if(lp + "markov_head.head.weight", total);
        add_if(lp + "confidence_head.proj.weight", total, true);
        for (std::uint32_t ml = 0; ml < cfg.num_nextn_predict_layers; ++ml) {
            const std::string p = "mtp." + std::to_string(ml) + ".";
            add_if(p + "hc_attn_fn", total, true);
            add_if(p + "hc_attn_scale", total, true);
            add_if(p + "hc_attn_base", total, true);
            add_if(p + "hc_ffn_fn", total, true);
            add_if(p + "hc_ffn_scale", total, true);
            add_if(p + "hc_ffn_base", total, true);
            add_if(p + "attn_norm.weight", total);
            add_if(p + "attn.q_norm.weight", total);
            add_if(p + "attn.kv_norm.weight", total);
            add_if(p + "ffn_norm.weight", total);
            add_if(p + "attn.attn_sink", total, true);
            for (const char* lin : {"attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
                                    "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3"}) {
                add_if(p + lin + ".weight", total);
                add_if(p + lin + ".scale", total);
            }
            add_if(p + "ffn.gate.weight", total);
            add_if(p + "ffn.gate.bias", total, true);
        }
    }
    return total + (std::size_t{64} << 20);
}

}

std::size_t compute_gpu_protect_count(std::size_t n_slots, float ratio) noexcept {
    if (n_slots < 4u || !(ratio > 0.0f)) return 0u;
    if (ratio >= 1.0f) return n_slots;
    const std::size_t cnt =
        static_cast<std::size_t>(static_cast<double>(n_slots) * static_cast<double>(ratio) + 1e-9);
    return std::min(cnt, n_slots);
}

std::size_t Checkpoint::gpu_protect_count(std::size_t n_slots) const noexcept {
    return compute_gpu_protect_count(n_slots, gpu_protect_ratio_);
}

Result<std::vector<std::vector<float>>> load_expert_priors(const Config& cfg,
                                                           std::uint32_t active_layers,
                                                           const std::string& profile_path,
                                                           float decode_weight) {
    if (decode_weight != -1.0f &&
        (!std::isfinite(decode_weight) || decode_weight < 0.0f || decode_weight > 1.0f)) {
        return Status::invalid_argument("deepseek41: expert profile decode weight out of range",
                                        __FILE__, __LINE__);
    }
    const float uni = 1.0f / static_cast<float>(std::max(1u, cfg.n_routed_experts));
    std::vector<std::vector<float>> priors(active_layers, std::vector<float>(cfg.n_routed_experts, uni));
    if (profile_path.empty()) {
        return priors;
    }
    try {
        std::ifstream f(profile_path);
        if (!f.is_open()) {
            return Status::invalid_argument("deepseek41: cannot open expert profile", __FILE__, __LINE__)
                .with_context(profile_path);
        }
        f >> std::ws;
        const int next_ch = f.peek();
        if (next_ch == std::char_traits<char>::eof()) {
            return Status::invalid_argument("deepseek41: empty expert profile", __FILE__, __LINE__)
                .with_context(profile_path);
        }
        f.clear();
        f.seekg(0);
        if (next_ch == '{') {
            const auto root = Json::parse(f);
            if (!root.contains("counts") || !root.at("counts").is_object()) {
                return Status::invalid_argument("deepseek41: invalid expert profile schema", __FILE__, __LINE__);
            }
            const auto& c = root.at("counts");
            const Json* dec = (c.contains("decode") && c.at("decode").is_array()) ? &c.at("decode") : nullptr;
            const Json* pre = (c.contains("prefill") && c.at("prefill").is_array()) ? &c.at("prefill") : nullptr;
            if (dec == nullptr && pre == nullptr) {
                return Status::invalid_argument("deepseek41: expert profile missing decode/prefill counts", __FILE__, __LINE__);
            }
            const bool use_alpha = (decode_weight >= 0.0f);
            for (std::uint32_t l = 0; l < active_layers; ++l) {
                std::vector<double> d_raw(cfg.n_routed_experts, 0.0);
                std::vector<double> p_raw(cfg.n_routed_experts, 0.0);
                double d_sum = 0.0;
                double p_sum = 0.0;
                if (dec != nullptr && l < dec->size()) {
                    const auto& row = (*dec)[l];
                    if (!row.is_array() || row.size() != cfg.n_routed_experts) {
                        return Status::invalid_argument("deepseek41: expert profile expert count mismatch", __FILE__, __LINE__);
                    }
                    for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                        const double v = row[e].get<double>();
                        if (!std::isfinite(v) || v < 0.0) {
                            return Status::invalid_argument("deepseek41: invalid decode count in expert profile", __FILE__, __LINE__);
                        }
                        d_raw[e] = v;
                        d_sum += v;
                    }
                }
                if (pre != nullptr && l < pre->size()) {
                    const auto& row = (*pre)[l];
                    if (row.is_array() && row.size() == cfg.n_routed_experts) {
                        for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                            const double v = row[e].get<double>();
                            if (!std::isfinite(v) || v < 0.0) {
                                return Status::invalid_argument("deepseek41: invalid prefill count in expert profile", __FILE__, __LINE__);
                            }
                            p_raw[e] = v;
                            p_sum += v;
                        }
                    }
                }
                if (use_alpha) {
                    const double alpha = static_cast<double>(decode_weight);
                    if (d_sum > 0.0 && p_sum > 0.0) {
                        for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                            const double val = alpha * (d_raw[e] / d_sum) +
                                               (1.0 - alpha) * (p_raw[e] / p_sum);
                            priors[l][e] = static_cast<float>(val);
                        }
                    } else if (d_sum > 0.0) {
                        for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                            priors[l][e] = static_cast<float>(d_raw[e] / d_sum);
                        }
                    } else if (p_sum > 0.0) {
                        for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                            priors[l][e] = static_cast<float>(p_raw[e] / p_sum);
                        }
                    }
                } else {
                    const double row_sum = d_sum + p_sum;
                    if (row_sum > 0.0) {
                        for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                            priors[l][e] = static_cast<float>((d_raw[e] + p_raw[e]) / row_sum);
                        }
                    }
                }
            }
            return priors;
        }
        std::string line;
        std::size_t valid_lines = 0u;
        while (std::getline(f, line)) {
            std::size_t pos = 0u;
            while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\r')) {
                ++pos;
            }
            if (pos == line.size() || line[pos] == '#') continue;
            std::istringstream iss(line.substr(pos));
            std::uint32_t layer_idx = 0u;
            if (!(iss >> layer_idx)) {
                return Status::invalid_argument("deepseek41: malformed expert profile line", __FILE__, __LINE__);
            }
            std::vector<double> raw(cfg.n_routed_experts, 0.0);
            double row_sum = 0.0;
            for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                double v = 0.0;
                if (!(iss >> v) || !std::isfinite(v) || v < 0.0) {
                    return Status::invalid_argument("deepseek41: invalid count in expert profile", __FILE__, __LINE__);
                }
                raw[e] = v;
                row_sum += v;
            }
            std::string extra;
            if (iss >> extra) {
                return Status::invalid_argument("deepseek41: extra values in expert profile line", __FILE__, __LINE__);
            }
            if (layer_idx < active_layers && row_sum > 0.0) {
                for (std::uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                    priors[layer_idx][e] = static_cast<float>(raw[e] / row_sum);
                }
            }
            ++valid_lines;
        }
        if (valid_lines == 0u) {
            return Status::invalid_argument("deepseek41: no valid rows in expert profile", __FILE__, __LINE__);
        }
        return priors;
    } catch (const std::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__).with_context("expert profile");
    }
}

Result<std::vector<std::vector<std::uint32_t>>> load_dspark_expert_order(
    const Config& cfg, const std::string& profile_path) {
    const std::uint32_t ds_layers = cfg.num_nextn_predict_layers;
    const std::uint32_t ds_experts = cfg.dspark_n_routed_experts;
    std::vector<std::vector<std::uint32_t>> orders(ds_layers);
    for (std::uint32_t ml = 0; ml < ds_layers; ++ml) {
        orders[ml].resize(ds_experts);
        for (std::uint32_t e = 0; e < ds_experts; ++e) orders[ml][e] = e;
    }
    if (profile_path.empty() || ds_layers == 0u || ds_experts == 0u) {
        return orders;
    }
    try {
        std::ifstream f(profile_path);
        if (!f.is_open()) {
            return Status::invalid_argument("deepseek41: cannot open dspark expert profile",
                                            __FILE__, __LINE__)
                .with_context(profile_path);
        }
        const auto root = Json::parse(f);
        if (!root.is_object() ||
            !root.contains("format") || !root.at("format").is_string() ||
            root.at("format").get<std::string>() != "shelf-dspark-expert-stats/1") {
            return Status::invalid_argument("deepseek41: invalid dspark expert profile format",
                                            __FILE__, __LINE__);
        }
        if (!root.contains("model") || !root.at("model").is_string() ||
            root.at("model").get<std::string>() != "deepseek41") {
            return Status::invalid_argument("deepseek41: invalid dspark expert profile model",
                                            __FILE__, __LINE__);
        }
        if (!root.contains("n_layers") || !root.at("n_layers").is_number_unsigned() ||
            root.at("n_layers").get<std::uint32_t>() != ds_layers) {
            return Status::invalid_argument("deepseek41: dspark expert profile layer count mismatch",
                                            __FILE__, __LINE__);
        }
        if (!root.contains("n_experts") || !root.at("n_experts").is_number_unsigned() ||
            root.at("n_experts").get<std::uint32_t>() != ds_experts) {
            return Status::invalid_argument("deepseek41: dspark expert profile expert count mismatch",
                                            __FILE__, __LINE__);
        }
        if (!root.contains("counts") || !root.at("counts").is_array() ||
            root.at("counts").size() != ds_layers) {
            return Status::invalid_argument("deepseek41: dspark expert profile counts shape mismatch",
                                            __FILE__, __LINE__);
        }
        std::uint32_t file_topk = cfg.dspark_num_experts_per_tok;
        if (root.contains("top_k")) {
            if (!root.at("top_k").is_number_unsigned()) {
                return Status::invalid_argument("deepseek41: invalid top_k in dspark profile",
                                                __FILE__, __LINE__);
            }
            file_topk = root.at("top_k").get<std::uint32_t>();
            if (cfg.dspark_num_experts_per_tok > 0u && file_topk != cfg.dspark_num_experts_per_tok) {
                return Status::invalid_argument("deepseek41: dspark profile top_k mismatch",
                                                __FILE__, __LINE__);
            }
        }
        const Json* rows_arr = nullptr;
        if (root.contains("rows")) {
            if (!root.at("rows").is_array() || root.at("rows").size() != ds_layers) {
                return Status::invalid_argument("deepseek41: dspark profile rows shape mismatch",
                                                __FILE__, __LINE__);
            }
            rows_arr = &root.at("rows");
        }
        const auto& counts = root.at("counts");
        for (std::uint32_t ml = 0; ml < ds_layers; ++ml) {
            const auto& row = counts[ml];
            if (!row.is_array() || row.size() != ds_experts) {
                return Status::invalid_argument("deepseek41: dspark profile row size mismatch",
                                                __FILE__, __LINE__);
            }
            std::vector<std::uint64_t> cnt(ds_experts, 0u);
            std::uint64_t row_sum = 0u;
            for (std::uint32_t e = 0; e < ds_experts; ++e) {
                const auto& elem = row[e];
                if (!elem.is_number_integer() && !elem.is_number_unsigned()) {
                    return Status::invalid_argument("deepseek41: invalid count type in dspark profile",
                                                    __FILE__, __LINE__);
                }
                std::uint64_t v = 0u;
                if (elem.is_number_unsigned()) {
                    v = elem.get<std::uint64_t>();
                } else {
                    const std::int64_t sv = elem.get<std::int64_t>();
                    if (sv < 0) {
                        return Status::invalid_argument("deepseek41: negative count in dspark profile",
                                                        __FILE__, __LINE__);
                    }
                    v = static_cast<std::uint64_t>(sv);
                }
                if (UINT64_MAX - row_sum < v) {
                    return Status::invalid_argument("deepseek41: count overflow in dspark profile",
                                                    __FILE__, __LINE__);
                }
                cnt[e] = v;
                row_sum += v;
            }
            if (rows_arr != nullptr) {
                if (!(*rows_arr)[ml].is_number_unsigned()) {
                    return Status::invalid_argument("deepseek41: invalid rows entry in dspark profile",
                                                    __FILE__, __LINE__);
                }
                const std::uint64_t r_cnt = (*rows_arr)[ml].get<std::uint64_t>();
                if (file_topk > 0u && r_cnt > UINT64_MAX / file_topk) {
                    return Status::invalid_argument("deepseek41: rows*top_k overflow in dspark profile",
                                                    __FILE__, __LINE__);
                }
                if (row_sum != r_cnt * file_topk) {
                    return Status::invalid_argument("deepseek41: dspark profile count sum mismatch",
                                                    __FILE__, __LINE__);
                }
            }
            if (row_sum > 0u) {
                std::stable_sort(orders[ml].begin(), orders[ml].end(),
                                 [&](std::uint32_t a, std::uint32_t b) {
                                     if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
                                     return a < b;
                                 });
            }
        }
        return orders;
    } catch (const std::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__)
            .with_context("dspark expert profile");
    }
}

Result<std::vector<std::vector<std::uint8_t>>> load_expert_keep_mask(const Config& cfg,
                                                                     std::uint32_t active_layers,
                                                                     const std::string& keep_map_path) {
    std::vector<std::vector<std::uint8_t>> mask;
    if (keep_map_path.empty()) {
        return mask;
    }
    try {
        std::ifstream f(keep_map_path);
        if (!f.is_open()) {
            return Status::invalid_argument("deepseek41: cannot open expert keep map", __FILE__, __LINE__)
                .with_context(keep_map_path);
        }
        const auto root = Json::parse(f);
        const Json* map_obj = nullptr;
        if (root.is_object() && root.contains("keep") && root.at("keep").is_object()) {
            map_obj = &root.at("keep");
        } else if (root.is_object()) {
            map_obj = &root;
        } else {
            return Status::invalid_argument("deepseek41: invalid expert keep map schema", __FILE__, __LINE__);
        }
        mask.assign(active_layers, std::vector<std::uint8_t>(cfg.n_routed_experts, 0u));
        for (std::uint32_t l = 0; l < active_layers; ++l) {
            const std::string key = std::to_string(l);
            if (!map_obj->contains(key) || !map_obj->at(key).is_array()) {
                return Status::invalid_argument("deepseek41: keep map missing layer array", __FILE__, __LINE__)
                    .with_context(key);
            }
            const auto& arr = map_obj->at(key);
            std::uint32_t kept = 0u;
            for (const auto& item : arr) {
                if (!item.is_number_integer() && !item.is_number_unsigned()) {
                    return Status::invalid_argument("deepseek41: non-integer expert id in keep map", __FILE__, __LINE__);
                }
                const std::int64_t eid = item.get<std::int64_t>();
                if (eid < 0 || static_cast<std::uint64_t>(eid) >= cfg.n_routed_experts) {
                    return Status::invalid_argument("deepseek41: expert id out of range in keep map", __FILE__, __LINE__);
                }
                const auto idx = static_cast<std::size_t>(eid);
                if (mask[l][idx] == 0u) {
                    mask[l][idx] = 1u;
                    ++kept;
                }
            }
            if (kept < cfg.num_experts_per_tok) {
                return Status::invalid_argument("deepseek41: keep map has fewer experts than topk", __FILE__, __LINE__)
                    .with_context(key);
            }
        }
        return mask;
    } catch (const std::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__).with_context("expert keep map");
    }
}

Checkpoint::~Checkpoint() noexcept {
    (void)shutdown();
}

Checkpoint::Checkpoint(Checkpoint&& other) noexcept
    : cfg_(std::move(other.cfg_)),
      index_(std::move(other.index_)),
      engram_(std::move(other.engram_)),
      devices_(std::move(other.devices_)),
      pools_(std::move(other.pools_)),
      active_layers_(other.active_layers_),
      embed_weight_(other.embed_weight_),
      host_embed_weight_(other.host_embed_weight_),
      host_embed_owned_(std::move(other.host_embed_owned_)),
      norm_weight_(other.norm_weight_),
      head_weight_(other.head_weight_),
      head_codes_(other.head_codes_),
      head_scales_(other.head_scales_),
      expert_layout_(other.expert_layout_),
      gpu_protect_ratio_(other.gpu_protect_ratio_),
      masked_expert_count_(other.masked_expert_count_),
      host_advise_experts_(other.host_advise_experts_),
      host_advise_bytes_(other.host_advise_bytes_),
      layers_(std::move(other.layers_)),
      dspark_(std::move(other.dspark_)) {
    other.pools_.clear();
    other.embed_weight_ = nullptr;
    other.host_embed_weight_ = nullptr;
    other.host_embed_owned_.clear();
    other.norm_weight_ = nullptr;
    other.head_weight_ = nullptr;
    other.head_codes_ = nullptr;
    other.head_scales_ = nullptr;
    other.masked_expert_count_ = 0u;
    other.host_advise_experts_ = 0u;
    other.host_advise_bytes_ = 0u;
    other.dspark_ = DSparkWeights{};
}

Checkpoint& Checkpoint::operator=(Checkpoint&& other) noexcept {
    if (this != &other) {
        (void)shutdown();
        cfg_ = std::move(other.cfg_);
        index_ = std::move(other.index_);
        engram_ = std::move(other.engram_);
        devices_ = std::move(other.devices_);
        pools_ = std::move(other.pools_);
        active_layers_ = other.active_layers_;
        embed_weight_ = other.embed_weight_;
        host_embed_weight_ = other.host_embed_weight_;
        host_embed_owned_ = std::move(other.host_embed_owned_);
        norm_weight_ = other.norm_weight_;
        head_weight_ = other.head_weight_;
        head_codes_ = other.head_codes_;
        head_scales_ = other.head_scales_;
        expert_layout_ = other.expert_layout_;
        gpu_protect_ratio_ = other.gpu_protect_ratio_;
        masked_expert_count_ = other.masked_expert_count_;
        host_advise_experts_ = other.host_advise_experts_;
        host_advise_bytes_ = other.host_advise_bytes_;
        layers_ = std::move(other.layers_);
        dspark_ = std::move(other.dspark_);
        other.pools_.clear();
        other.embed_weight_ = nullptr;
        other.host_embed_weight_ = nullptr;
        other.host_embed_owned_.clear();
        other.norm_weight_ = nullptr;
        other.head_weight_ = nullptr;
        other.head_codes_ = nullptr;
        other.head_scales_ = nullptr;
        other.masked_expert_count_ = 0u;
        other.host_advise_experts_ = 0u;
        other.host_advise_bytes_ = 0u;
        other.dspark_ = DSparkWeights{};
    }
    return *this;
}

Status Checkpoint::shutdown() noexcept {
    Status first_err = Status::make_ok();
    for (auto& pool : pools_) {
        if (pool.base != nullptr) {
            hipError_t s_err = hipSetDevice(pool.device_id);
            hipError_t f_err = hipFree(pool.base);
            pool.base = nullptr;
            pool.capacity = 0;
            pool.offset = 0;
            if (first_err.ok()) {
                if (s_err != hipSuccess) {
                    first_err = hip_check(s_err, "hipSetDevice", __FILE__, __LINE__);
                } else if (f_err != hipSuccess) {
                    first_err = hip_check(f_err, "hipFree", __FILE__, __LINE__);
                }
            }
        }
    }
    pools_.clear();
    layers_.clear();
    dspark_ = DSparkWeights{};
    index_.close();
    embed_weight_ = nullptr;
    host_embed_weight_ = nullptr;
    host_embed_owned_.clear();
    norm_weight_ = nullptr;
    head_weight_ = nullptr;
    head_codes_ = nullptr;
    head_scales_ = nullptr;
    return first_err;
}

Result<Checkpoint> Checkpoint::load(const std::string& model_dir, const LoadOptions& options) {
    if (options.devices.empty()) {
        return Status::invalid_argument("deepseek41: devices list must not be empty", __FILE__, __LINE__);
    }
    if (!std::isfinite(options.gpu_protect_ratio) || options.gpu_protect_ratio < 0.0f ||
        options.gpu_protect_ratio > 1.0f) {
        return Status::invalid_argument("deepseek41: gpu_protect_ratio must be in [0, 1]", __FILE__, __LINE__);
    }

    auto cfg_res = load_config(model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    auto idx_res = SafetensorsIndex::open(model_dir);
    if (!idx_res.ok()) return idx_res.status();

    Checkpoint ckpt;
    ckpt.cfg_ = cfg_res.release();
    ckpt.index_ = idx_res.release();
    ckpt.devices_ = options.devices;
    ckpt.gpu_protect_ratio_ = options.gpu_protect_ratio;
    ckpt.active_layers_ = (options.max_layers > 0u && options.max_layers < ckpt.cfg_.num_hidden_layers)
                              ? options.max_layers
                              : ckpt.cfg_.num_hidden_layers;

    if (!options.disable_engram && !ckpt.cfg_.engram_layer_ids.empty()) {
        std::string map_path = options.engram_token_map_path;
        if (map_path.empty()) {
            const std::string candidate = model_dir + "/engram_token_map.bin";
            if (std::filesystem::exists(candidate)) {
                map_path = candidate;
            }
        }
        if (map_path.empty()) {
            return Status::invalid_argument(
                "deepseek41: engram_token_map.bin required (pass --engram-token-map or --no-engram)",
                __FILE__, __LINE__);
        }
        auto eng_res = NvmeEngram::create(ckpt.cfg_, ckpt.index_, map_path,
                                          options.engram_advise_dontneed,
                                          options.engram_scale_cache);
        if (!eng_res.ok()) return eng_res.status();
        ckpt.engram_ = eng_res.release();
    }

    const bool want_dspark =
        !options.disable_dspark && ckpt.cfg_.has_dspark() &&
        ckpt.active_layers_ == ckpt.cfg_.num_hidden_layers &&
        ckpt.index_.find("mtp.0.main_proj.weight").ok();

    const bool use_head_int8 = options.quantize_lm_head_int8 && (ckpt.cfg_.hidden_size % 32u == 0u);
    const std::size_t backbone_bytes =
        estimate_backbone_bytes(ckpt.cfg_, ckpt.index_, ckpt.active_layers_, want_dspark,
                                use_head_int8, options.embed_on_host);
    ckpt.expert_layout_ = compute_expert_slot_layout(ckpt.cfg_);
    const std::size_t one_expert_bytes = ckpt.expert_layout_.total_bytes;
    const std::size_t n_devs = ckpt.devices_.size();

    const std::uint32_t dspark_gpu_per_layer =
        want_dspark ? std::min(options.dspark_gpu_experts_per_layer, ckpt.cfg_.dspark_n_routed_experts) : 0u;
    const std::uint32_t dspark_gpu_total =
        want_dspark ? (dspark_gpu_per_layer * ckpt.cfg_.num_nextn_predict_layers) : 0u;
    const std::size_t dspark_gpu_dev = (n_devs > 1u) ? (n_devs - 1u) : 0u;

    auto priors_res = load_expert_priors(ckpt.cfg_, ckpt.active_layers_, options.expert_profile_path,
                                         options.expert_profile_decode_weight);
    if (!priors_res.ok()) return priors_res.status();
    auto priors = priors_res.release();

    auto keep_res = load_expert_keep_mask(ckpt.cfg_, ckpt.active_layers_, options.expert_keep_map_path);
    if (!keep_res.ok()) return keep_res.status();
    const auto keep_mask = keep_res.release();

    const std::uint32_t L = ckpt.active_layers_;
    const std::uint32_t E = ckpt.cfg_.n_routed_experts;
    auto is_kept = [&](std::uint32_t l, std::uint32_t e) noexcept -> bool {
        return keep_mask.empty() || keep_mask[l][e] != 0u;
    };
    if (!keep_mask.empty()) {
        std::uint32_t masked_cnt = 0u;
        for (std::uint32_t l = 0; l < L; ++l) {
            for (std::uint32_t e = 0; e < E; ++e) {
                if (keep_mask[l][e] == 0u) {
                    priors[l][e] = 0.0f;
                    ++masked_cnt;
                }
            }
        }
        ckpt.masked_expert_count_ = masked_cnt;
    }

    if (options.expert_vram_margin_mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
        return Status::invalid_argument("deepseek41: --expert-vram-margin-mib overflow", __FILE__, __LINE__);
    }
    const std::size_t margin_bytes = static_cast<std::size_t>(options.expert_vram_margin_mib) << 20;
    if (margin_bytes > 0u && !options.gpu_experts_per_layer.empty()) {
        return Status::invalid_argument(
            "deepseek41: --expert-vram-margin-mib cannot be combined with explicit --gpu-experts",
            __FILE__, __LINE__);
    }

    auto checked_add = [](std::size_t a, std::size_t b, std::size_t& out) noexcept -> bool {
        if (b > std::numeric_limits<std::size_t>::max() - a) return false;
        out = a + b;
        return true;
    };

    std::size_t dspark_reserve_bytes = 0u;
    if (dspark_gpu_total > 0u) {
        if (one_expert_bytes > 0u &&
            static_cast<std::size_t>(dspark_gpu_total) >
                std::numeric_limits<std::size_t>::max() / one_expert_bytes) {
            return Status::invalid_argument("deepseek41: dspark reserve size overflow", __FILE__, __LINE__);
        }
        dspark_reserve_bytes = static_cast<std::size_t>(dspark_gpu_total) * one_expert_bytes;
    }

    std::vector<std::uint32_t> dev_cap(n_devs, 0u);
    std::size_t total_auto_cap = 0u;
    for (std::size_t d = 0; d < n_devs; ++d) {
        Status st = hip_check(hipSetDevice(ckpt.devices_[d]), "hipSetDevice", __FILE__, __LINE__);
        if (!st.ok()) return st;
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        st = hip_check(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo", __FILE__, __LINE__);
        if (!st.ok()) return st;

        std::size_t reserve = 0u;
        if (d == 0) {
            if (!checked_add(options.primary_reserve_bytes, backbone_bytes, reserve)) {
                return Status::invalid_argument("deepseek41: primary reserve overflow", __FILE__, __LINE__);
            }
        } else {
            reserve = options.peer_reserve_bytes;
        }
        if (d == dspark_gpu_dev && dspark_reserve_bytes > 0u) {
            if (!checked_add(reserve, dspark_reserve_bytes, reserve)) {
                return Status::invalid_argument("deepseek41: dspark reserve overflow", __FILE__, __LINE__);
            }
        }
        if (margin_bytes > 0u) {
            if (!checked_add(reserve, margin_bytes, reserve)) {
                return Status::invalid_argument("deepseek41: expert vram margin reserve overflow", __FILE__, __LINE__);
            }
            if (reserve >= free_b) {
                return Status::out_of_range(
                           "deepseek41: --expert-vram-margin-mib exceeds available VRAM",
                           __FILE__, __LINE__)
                    .with_context("device=" + std::to_string(ckpt.devices_[d]) +
                                  " reserve=" + std::to_string(reserve >> 20) +
                                  "MiB free=" + std::to_string(free_b >> 20) + "MiB");
            }
        }
        if (free_b > reserve && one_expert_bytes > 0u) {
            dev_cap[d] = static_cast<std::uint32_t>((free_b - reserve) / one_expert_bytes);
            total_auto_cap += dev_cap[d];
        }
    }
    if (margin_bytes > 0u && total_auto_cap == 0u) {
        return Status::out_of_range(
            "deepseek41: --expert-vram-margin-mib leaves zero usable expert slots",
            __FILE__, __LINE__);
    }

    std::vector<std::vector<std::vector<std::uint32_t>>> layer_dev_experts(
        L, std::vector<std::vector<std::uint32_t>>(n_devs));
    std::vector<std::uint32_t> dev_assigned(n_devs, 0u);

    if (!options.gpu_experts_per_layer.empty()) {
        std::vector<std::uint32_t> per_layer_cnt(n_devs, 0u);
        std::uint32_t assigned_per_layer = 0u;
        for (std::size_t d = 0; d < n_devs; ++d) {
            std::uint32_t want = (d < options.gpu_experts_per_layer.size())
                                     ? options.gpu_experts_per_layer[d]
                                     : (dev_cap[d] / std::max(1u, L));
            want = std::min(want, E - assigned_per_layer);
            per_layer_cnt[d] = want;
            assigned_per_layer += want;
        }
        for (std::uint32_t l = 0; l < L; ++l) {
            std::vector<std::uint32_t> ord;
            ord.reserve(E);
            for (std::uint32_t e = 0; e < E; ++e) {
                if (is_kept(l, e)) ord.push_back(e);
            }
            std::stable_sort(ord.begin(), ord.end(),
                             [&](std::uint32_t a, std::uint32_t b) { return priors[l][a] > priors[l][b]; });
            std::uint32_t cur = 0u;
            for (std::size_t d = 0; d < n_devs; ++d) {
                for (std::uint32_t k = 0; k < per_layer_cnt[d] && cur < ord.size(); ++k) {
                    layer_dev_experts[l][d].push_back(ord[cur++]);
                    ++dev_assigned[d];
                }
            }
        }
    } else {
        std::size_t total_cap = 0u;
        for (std::uint32_t c : dev_cap) total_cap += c;
        std::size_t max_possible = 0u;
        for (std::uint32_t l = 0; l < L; ++l) {
            for (std::uint32_t e = 0; e < E; ++e) {
                if (is_kept(l, e)) ++max_possible;
            }
        }
        const std::size_t total_slots = std::min(total_cap, max_possible);

        std::vector<std::vector<std::uint32_t>> selected(L);
        if (!options.expert_profile_path.empty() && total_slots > 0u) {
            std::vector<std::vector<std::uint8_t>> chosen(L, std::vector<std::uint8_t>(E, 0u));
            const std::uint32_t min_per_l =
                static_cast<std::uint32_t>(std::min<std::size_t>(16u, total_slots / std::max(1u, L)));
            std::size_t picked = 0u;
            for (std::uint32_t l = 0; l < L; ++l) {
                std::vector<std::uint32_t> ord;
                ord.reserve(E);
                for (std::uint32_t e = 0; e < E; ++e) {
                    if (is_kept(l, e)) ord.push_back(e);
                }
                std::stable_sort(ord.begin(), ord.end(),
                                 [&](std::uint32_t a, std::uint32_t b) { return priors[l][a] > priors[l][b]; });
                for (std::uint32_t k = 0; k < min_per_l && k < ord.size(); ++k) {
                    chosen[l][ord[k]] = 1u;
                    selected[l].push_back(ord[k]);
                    ++picked;
                }
            }
            struct Cand {
                float p;
                std::uint32_t l;
                std::uint32_t e;
            };
            std::vector<Cand> cands;
            cands.reserve(max_possible - picked);
            for (std::uint32_t l = 0; l < L; ++l) {
                for (std::uint32_t e = 0; e < E; ++e) {
                    if (is_kept(l, e) && !chosen[l][e]) cands.push_back(Cand{priors[l][e], l, e});
                }
            }
            const std::size_t rem = total_slots - picked;
            if (rem < cands.size()) {
                std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(rem), cands.end(),
                                 [](const Cand& a, const Cand& b) {
                                     if (a.p != b.p) return a.p > b.p;
                                     return a.l != b.l ? (a.l < b.l) : (a.e < b.e);
                                 });
                cands.resize(rem);
            }
            for (const auto& cd : cands) {
                selected[cd.l].push_back(cd.e);
            }
            for (std::uint32_t l = 0; l < L; ++l) {
                std::stable_sort(selected[l].begin(), selected[l].end(),
                                 [&](std::uint32_t a, std::uint32_t b) { return priors[l][a] > priors[l][b]; });
            }
        } else {
            const std::uint32_t base_k = static_cast<std::uint32_t>(total_slots / std::max(1u, L));
            std::size_t extra = total_slots % std::max(1u, L);
            std::vector<std::vector<std::uint32_t>> kept_lists(L);
            std::vector<std::size_t> next_pos(L, 0u);
            std::size_t placed = 0u;
            for (std::uint32_t l = 0; l < L; ++l) {
                kept_lists[l].reserve(E);
                for (std::uint32_t e = 0; e < E; ++e) {
                    if (is_kept(l, e)) kept_lists[l].push_back(e);
                }
                const std::size_t want = static_cast<std::size_t>(base_k) + (extra > 0u ? 1u : 0u);
                if (extra > 0u) --extra;
                const std::size_t take = std::min(want, kept_lists[l].size());
                selected[l].insert(selected[l].end(), kept_lists[l].begin(),
                                   kept_lists[l].begin() + static_cast<std::ptrdiff_t>(take));
                next_pos[l] = take;
                placed += take;
            }
            while (placed < total_slots) {
                bool progressed = false;
                for (std::uint32_t l = 0; l < L && placed < total_slots; ++l) {
                    if (next_pos[l] < kept_lists[l].size()) {
                        selected[l].push_back(kept_lists[l][next_pos[l]++]);
                        ++placed;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
        }

        std::vector<std::uint32_t> dev_rem = dev_cap;
        std::vector<double> dev_weight(n_devs, 0.0);
        for (std::size_t d = 0; d < n_devs; ++d) {
            dev_weight[d] = total_cap > 0u ? (static_cast<double>(dev_cap[d]) / static_cast<double>(total_cap)) : 0.0;
        }
        std::vector<double> dev_credit(n_devs, 0.0);
        for (std::uint32_t l = 0; l < L; ++l) {
            for (std::uint32_t e : selected[l]) {
                std::size_t best_d = n_devs;
                double best_score = -1e30;
                for (std::size_t d = 0; d < n_devs; ++d) {
                    if (dev_rem[d] == 0u) continue;
                    dev_credit[d] += dev_weight[d];
                    const double tie_bias = (d > 0u) ? 1e-6 : 0.0;
                    if (dev_credit[d] + tie_bias > best_score) {
                        best_score = dev_credit[d] + tie_bias;
                        best_d = d;
                    }
                }
                if (best_d < n_devs) {
                    dev_credit[best_d] -= 1.0;
                    --dev_rem[best_d];
                    ++dev_assigned[best_d];
                    layer_dev_experts[l][best_d].push_back(e);
                }
            }
        }
    }

    for (std::size_t d = 0; d < n_devs; ++d) {
        Status st = hip_check(hipSetDevice(ckpt.devices_[d]), "hipSetDevice", __FILE__, __LINE__);
        if (!st.ok()) return st;
        const std::size_t extra_dspark_ex =
            (d == dspark_gpu_dev) ? (static_cast<std::size_t>(dspark_gpu_total) * one_expert_bytes) : 0u;
        const std::size_t pool_bytes =
            (d == 0 ? backbone_bytes : (std::size_t{4} << 20)) +
            static_cast<std::size_t>(dev_assigned[d]) * one_expert_bytes +
            extra_dspark_ex +
            (std::size_t{16} << 20);
        DevicePool pool{};
        pool.device_id = ckpt.devices_[d];
        pool.capacity = pool_bytes;
        void* raw = nullptr;
        st = hip_check(hipMalloc(&raw, pool_bytes), "hipMalloc", __FILE__, __LINE__);
        if (!st.ok()) return st;
        pool.base = static_cast<std::uint8_t*>(raw);
        ckpt.pools_.push_back(pool);
    }

    std::vector<std::uint8_t> staging;
    if (options.embed_on_host) {
        auto we = ckpt.index_.find("embed.weight");
        if (!we.ok()) return we.status();
        if (we.value().dtype != TensorDType::BF16) {
            return Status::unsupported("deepseek41: embed.weight must be BF16", __FILE__, __LINE__);
        }
        const std::size_t elems = static_cast<std::size_t>(ckpt.cfg_.vocab_size) * ckpt.cfg_.hidden_size;
        const std::size_t expected_bytes = elems * sizeof(std::uint16_t);
        if (we.value().byte_length != expected_bytes) {
            return Status::invalid_argument("deepseek41: embed.weight size mismatch", __FILE__, __LINE__);
        }
        auto mp = ckpt.index_.mmap_ptr(we.value());
        if (mp.ok()) {
            const auto addr = reinterpret_cast<std::uintptr_t>(mp.value());
            const auto aligned = addr & ~std::uintptr_t{4095u};
            (void)::madvise(reinterpret_cast<void*>(aligned), expected_bytes + (addr - aligned), MADV_WILLNEED);
            ckpt.host_embed_weight_ = static_cast<const std::uint16_t*>(mp.value());
        } else {
            ckpt.host_embed_owned_.resize(elems);
            Status st = ckpt.index_.read_slice(we.value(), 0, ckpt.host_embed_owned_.data(),
                                               expected_bytes, false);
            if (!st.ok()) return st;
            ckpt.host_embed_weight_ = ckpt.host_embed_owned_.data();
        }
    } else {
        auto p = upload_tensor(ckpt.index_, ckpt.pools_[0], "embed.weight", TensorDType::BF16, staging);
        if (!p.ok()) return p.status();
        ckpt.embed_weight_ = static_cast<const std::uint16_t*>(p.value());
    }
    {
        auto p = upload_tensor(ckpt.index_, ckpt.pools_[0], "norm.weight", TensorDType::BF16, staging);
        if (!p.ok()) return p.status();
        ckpt.norm_weight_ = static_cast<const std::uint16_t*>(p.value());
    }
    if (use_head_int8) {
        Status st = upload_head_int8_w32(ckpt.index_, ckpt.pools_[0], ckpt.cfg_.vocab_size,
                                         ckpt.cfg_.hidden_size, ckpt.head_codes_, ckpt.head_scales_);
        if (!st.ok()) return st;
    } else {
        auto p = upload_tensor(ckpt.index_, ckpt.pools_[0], "head.weight", TensorDType::BF16, staging);
        if (!p.ok()) return p.status();
        ckpt.head_weight_ = static_cast<const std::uint16_t*>(p.value());
    }

    const auto& c = ckpt.cfg_;
    const std::uint32_t o_group_in = (c.num_attention_heads * c.head_dim) / c.o_groups;
    const std::uint32_t o_lora_total = c.o_groups * c.o_lora_rank;

    ckpt.layers_.resize(ckpt.active_layers_);
    for (std::uint32_t l = 0; l < ckpt.active_layers_; ++l) {
        auto& lw = ckpt.layers_[l];
        const std::string p = "layers." + std::to_string(l) + ".";

        auto u_f32 = [&](const std::string& key, const float*& out) -> Status {
            auto r = upload_tensor_as_f32(ckpt.index_, ckpt.pools_[0], key, staging);
            if (!r.ok()) return r.status();
            out = r.value();
            return Status::make_ok();
        };
        auto u_bf16 = [&](const std::string& key, const std::uint16_t*& out) -> Status {
            auto r = upload_tensor(ckpt.index_, ckpt.pools_[0], key, TensorDType::BF16, staging);
            if (!r.ok()) return r.status();
            out = static_cast<const std::uint16_t*>(r.value());
            return Status::make_ok();
        };
        auto u_lin = [&](const std::string& key, std::uint32_t out_d, std::uint32_t in_d,
                         DevLinear& out) -> Status {
            auto r = upload_linear(ckpt.index_, ckpt.pools_[0], key, out_d, in_d, staging);
            if (!r.ok()) return r.status();
            out = r.value();
            return Status::make_ok();
        };

        Status st = u_f32(p + "hc_attn_fn", lw.hc_attn_fn);
        if (!st.ok()) return st;
        st = u_f32(p + "hc_attn_scale", lw.hc_attn_scale);
        if (!st.ok()) return st;
        st = u_f32(p + "hc_attn_base", lw.hc_attn_base);
        if (!st.ok()) return st;
        st = u_f32(p + "hc_ffn_fn", lw.hc_ffn_fn);
        if (!st.ok()) return st;
        st = u_f32(p + "hc_ffn_scale", lw.hc_ffn_scale);
        if (!st.ok()) return st;
        st = u_f32(p + "hc_ffn_base", lw.hc_ffn_base);
        if (!st.ok()) return st;

        st = u_bf16(p + "attn_norm.weight", lw.attn_norm);
        if (!st.ok()) return st;
        st = u_bf16(p + "attn.q_norm.weight", lw.q_norm);
        if (!st.ok()) return st;
        st = u_bf16(p + "attn.kv_norm.weight", lw.kv_norm);
        if (!st.ok()) return st;
        st = u_bf16(p + "ffn_norm.weight", lw.ffn_norm);
        if (!st.ok()) return st;
        st = u_f32(p + "attn.attn_sink", lw.attn_sink);
        if (!st.ok()) return st;

        st = u_lin(p + "attn.wq_a", c.q_lora_rank, c.hidden_size, lw.wq_a);
        if (!st.ok()) return st;
        st = u_lin(p + "attn.wq_b", c.num_attention_heads * c.head_dim, c.q_lora_rank, lw.wq_b);
        if (!st.ok()) return st;
        st = u_lin(p + "attn.wkv", c.head_dim, c.hidden_size, lw.wkv);
        if (!st.ok()) return st;
        st = u_lin(p + "attn.wo_a", o_lora_total, o_group_in, lw.wo_a);
        if (!st.ok()) return st;
        st = u_lin(p + "attn.wo_b", c.hidden_size, o_lora_total, lw.wo_b);
        if (!st.ok()) return st;

        if (c.is_kv_source(l)) {
            lw.has_compressor = true;
            st = u_bf16(p + "attn.compressor.norm.weight", lw.comp_norm);
            if (!st.ok()) return st;
            if (c.compress_ratios[l] > 1u) {
                const float* wkv_f32 = nullptr;
                st = u_f32(p + "attn.compressor.wkv.weight", wkv_f32);
                if (!st.ok()) return st;
                lw.comp_wkv = wkv_f32;
                lw.comp_wkv_dtype = TensorDType::F32;
                st = u_f32(p + "attn.compressor.wgate.weight", lw.comp_wgate);
                if (!st.ok()) return st;
            } else {
                const std::uint16_t* wkv_bf = nullptr;
                st = u_bf16(p + "attn.compressor.wkv.weight", wkv_bf);
                if (!st.ok()) return st;
                lw.comp_wkv = wkv_bf;
                lw.comp_wkv_dtype = TensorDType::BF16;
            }
        }

        if (c.is_index_source(l)) {
            lw.has_indexer = true;
            st = u_lin(p + "attn.indexer.wq_b", c.index_n_heads * c.index_head_dim, c.q_lora_rank, lw.idx_wq_b);
            if (!st.ok()) return st;
            st = u_bf16(p + "attn.indexer.weights_proj.weight", lw.idx_weights_proj);
            if (!st.ok()) return st;
            if (c.is_kv_source(l)) {
                lw.owns_index_k = true;
                st = u_bf16(p + "attn.indexer.wk.weight", lw.idx_wk);
                if (!st.ok()) return st;
                st = u_bf16(p + "attn.indexer.k_norm.weight", lw.idx_k_norm);
                if (!st.ok()) return st;
            }
        }

        lw.engram_slot = c.engram_index(l);
        if (lw.engram_slot >= 0 && ckpt.engram_.enabled()) {
            const std::uint32_t e_in = ckpt.engram_.hash_cols() * c.engram_head_dim;
            const std::uint32_t e_out = (c.hc_mult + 1u) * c.hidden_size;
            st = u_lin(p + "engram.wkv", e_out, e_in, lw.engram_wkv);
            if (!st.ok()) return st;

            const std::size_t qk_elems = static_cast<std::size_t>(c.hc_mult) * c.hidden_size;
            std::vector<std::uint16_t> qw(qk_elems);
            std::vector<std::uint16_t> kw(qk_elems);
            st = ckpt.index_.read_tensor(p + "engram.q_weight", qw.data(), qk_elems * 2u);
            if (!st.ok()) return st;
            st = ckpt.index_.read_tensor(p + "engram.k_weight", kw.data(), qk_elems * 2u);
            if (!st.ok()) return st;
            std::vector<float> qk(qk_elems);
            for (std::size_t i = 0; i < qk_elems; ++i) {
                qk[i] = bf16_to_f32(qw[i]) * bf16_to_f32(kw[i]);
            }
            auto dst = alloc_from_pool(ckpt.pools_[0], qk_elems * sizeof(float));
            if (!dst.ok()) return dst.status();
            st = hip_check(hipSetDevice(ckpt.pools_[0].device_id), "hipSetDevice", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(hipMemcpy(dst.value(), qk.data(), qk_elems * sizeof(float), hipMemcpyHostToDevice),
                           "hipMemcpy", __FILE__, __LINE__);
            if (!st.ok()) return st;
            lw.engram_qk_weight = static_cast<const float*>(dst.value());
        }

        {
            auto ge = ckpt.index_.find(p + "ffn.gate.weight");
            if (!ge.ok()) return ge.status();
            lw.gate_weight_dtype = ge.value().dtype;
            auto gp = upload_tensor(ckpt.index_, ckpt.pools_[0], p + "ffn.gate.weight", lw.gate_weight_dtype, staging);
            if (!gp.ok()) return gp.status();
            lw.gate_weight = static_cast<const std::uint16_t*>(gp.value());
        }
        if (!keep_mask.empty()) {
            auto gb = upload_gate_bias_masked(ckpt.index_, ckpt.pools_[0], p + "ffn.gate.bias",
                                              keep_mask[l], staging);
            if (!gb.ok()) return gb.status();
            lw.gate_bias = gb.value();
        } else {
            st = u_f32(p + "ffn.gate.bias", lw.gate_bias);
            if (!st.ok()) return st;
        }

        st = u_lin(p + "ffn.shared_experts.w1", c.moe_intermediate_size, c.hidden_size, lw.shared_w1);
        if (!st.ok()) return st;
        st = u_lin(p + "ffn.shared_experts.w2", c.hidden_size, c.moe_intermediate_size, lw.shared_w2);
        if (!st.ok()) return st;
        st = u_lin(p + "ffn.shared_experts.w3", c.moe_intermediate_size, c.hidden_size, lw.shared_w3);
        if (!st.ok()) return st;

        lw.expert_loc.assign(c.n_routed_experts, ExpertLocation{-1, 0u});
        lw.gpu_experts.resize(n_devs);
        lw.host_experts.resize(c.n_routed_experts);
        lw.expert_prior = priors[l];

        for (std::uint32_t e = 0; e < c.n_routed_experts; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            auto m1 = map_host_mxfp4_matrix(ckpt.index_, ep + "w1", c.moe_intermediate_size, c.hidden_size);
            if (!m1.ok()) return m1.status();
            auto m2 = map_host_mxfp4_matrix(ckpt.index_, ep + "w2", c.hidden_size, c.moe_intermediate_size);
            if (!m2.ok()) return m2.status();
            auto m3 = map_host_mxfp4_matrix(ckpt.index_, ep + "w3", c.moe_intermediate_size, c.hidden_size);
            if (!m3.ok()) return m3.status();
            lw.expert_loc[e] = ExpertLocation{-1, e};
            lw.host_experts[e] = HostMxfp4Expert{m1.value(), m2.value(), m3.value()};
            if (!is_kept(l, e)) {
                for (const char* suf : {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"}) {
                    auto te = ckpt.index_.find(ep + suf);
                    if (te.ok() && te.value().byte_length >= 65536u) {
                        (void)ckpt.index_.advise_tensor_dontneed(te.value());
                    }
                }
            }
        }

        for (std::size_t d = 0; d < n_devs; ++d) {
            const auto& elist = layer_dev_experts[l][d];
            lw.gpu_experts[d].reserve(elist.size());
            const std::size_t protect_lo = ckpt.gpu_protect_count(elist.size());
            for (std::size_t ei = 0u; ei < elist.size(); ++ei) {
                const std::uint32_t e = elist[ei];
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                auto ex_res = upload_mxfp4_expert_contiguous(ckpt.index_, ckpt.pools_[d], ep, c,
                                                             ckpt.expert_layout_, staging, ei < protect_lo);
                if (!ex_res.ok()) return ex_res.status();
                lw.expert_loc[e] = ExpertLocation{static_cast<std::int32_t>(d),
                                                  static_cast<std::uint32_t>(lw.gpu_experts[d].size())};
                lw.gpu_experts[d].push_back(ex_res.value());
            }
        }
    }

    if (options.host_expert_advise != HostExpertAdvise::Off) {
        auto advise_range = [](const void* ptr, std::size_t bytes, int advice) {
            if (ptr == nullptr || bytes == 0u) return;
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
            const std::uintptr_t aligned = addr & ~std::uintptr_t{4095u};
            const std::size_t len = bytes + static_cast<std::size_t>(addr - aligned);
            (void)::madvise(reinterpret_cast<void*>(aligned), len, advice);
        };
        auto advise_expert = [&](const HostMxfp4Expert& ex, int advice) {
            advise_range(ex.w1.codes, static_cast<std::size_t>(ex.w1.out_dim) * (ex.w1.in_dim / 2u), advice);
            advise_range(ex.w1.scales, static_cast<std::size_t>(ex.w1.out_dim) * (ex.w1.in_dim / 32u), advice);
            advise_range(ex.w2.codes, static_cast<std::size_t>(ex.w2.out_dim) * (ex.w2.in_dim / 2u), advice);
            advise_range(ex.w2.scales, static_cast<std::size_t>(ex.w2.out_dim) * (ex.w2.in_dim / 32u), advice);
            advise_range(ex.w3.codes, static_cast<std::size_t>(ex.w3.out_dim) * (ex.w3.in_dim / 2u), advice);
            advise_range(ex.w3.scales, static_cast<std::size_t>(ex.w3.out_dim) * (ex.w3.in_dim / 32u), advice);
        };
        if (options.host_expert_advise == HostExpertAdvise::Sequential) {
            for (std::uint32_t l = 0; l < ckpt.active_layers_; ++l) {
                const auto& lw = ckpt.layers_[l];
                for (std::uint32_t e = 0; e < c.n_routed_experts; ++e) {
                    if (lw.expert_loc[e].device_slot < 0 && is_kept(l, e)) {
                        advise_expert(lw.host_experts[e], MADV_SEQUENTIAL);
                        ++ckpt.host_advise_experts_;
                        ckpt.host_advise_bytes_ += one_expert_bytes;
                    }
                }
            }
        } else if (options.host_expert_advise == HostExpertAdvise::WillNeed) {
            struct HostCand {
                float p;
                std::uint32_t l;
                std::uint32_t e;
            };
            std::vector<HostCand> hcands;
            for (std::uint32_t l = 0; l < ckpt.active_layers_; ++l) {
                const auto& lw = ckpt.layers_[l];
                for (std::uint32_t e = 0; e < c.n_routed_experts; ++e) {
                    if (lw.expert_loc[e].device_slot < 0 && is_kept(l, e)) {
                        hcands.push_back(HostCand{lw.expert_prior[e], l, e});
                    }
                }
            }
            std::stable_sort(hcands.begin(), hcands.end(),
                             [](const HostCand& a, const HostCand& b) { return a.p > b.p; });
            const std::size_t budget = static_cast<std::size_t>(options.host_expert_willneed_mib) << 20;
            std::size_t used = 0u;
            for (const auto& hc : hcands) {
                if (used + one_expert_bytes > budget) break;
                advise_expert(ckpt.layers_[hc.l].host_experts[hc.e], MADV_WILLNEED);
                used += one_expert_bytes;
                ++ckpt.host_advise_experts_;
                ckpt.host_advise_bytes_ += one_expert_bytes;
            }
        }
    }

    if (want_dspark) {
        auto u_f32 = [&](const std::string& key, const float*& out) -> Status {
            auto r = upload_tensor_as_f32(ckpt.index_, ckpt.pools_[0], key, staging);
            if (!r.ok()) return r.status();
            out = r.value();
            return Status::make_ok();
        };
        auto u_bf16 = [&](const std::string& key, const std::uint16_t*& out) -> Status {
            auto r = upload_tensor(ckpt.index_, ckpt.pools_[0], key, TensorDType::BF16, staging);
            if (!r.ok()) return r.status();
            out = static_cast<const std::uint16_t*>(r.value());
            return Status::make_ok();
        };
        auto u_lin = [&](const std::string& key, std::uint32_t out_d, std::uint32_t in_d,
                         DevLinear& out) -> Status {
            auto r = upload_linear(ckpt.index_, ckpt.pools_[0], key, out_d, in_d, staging);
            if (!r.ok()) return r.status();
            out = r.value();
            return Status::make_ok();
        };

        auto& ds = ckpt.dspark_;
        ds.num_layers = c.num_nextn_predict_layers;
        const std::uint32_t main_in = c.hidden_size * static_cast<std::uint32_t>(c.dspark_target_layer_ids.size());
        Status st = u_lin("mtp.0.main_proj", c.hidden_size, main_in, ds.main_proj);
        if (!st.ok()) return st;
        st = u_bf16("mtp.0.main_norm.weight", ds.main_norm);
        if (!st.ok()) return st;

        const std::string lp = "mtp." + std::to_string(ds.num_layers - 1u) + ".";
        st = u_bf16(lp + "norm.weight", ds.norm);
        if (!st.ok()) return st;
        if (c.dspark_markov_rank > 0u) {
            st = u_bf16(lp + "markov_head.embed.weight", ds.markov_embed);
            if (!st.ok()) return st;
            st = u_bf16(lp + "markov_head.head.weight", ds.markov_head);
            if (!st.ok()) return st;
        }
        if (ckpt.index_.find(lp + "confidence_head.proj.weight").ok()) {
            st = u_f32(lp + "confidence_head.proj.weight", ds.confidence_proj);
            if (!st.ok()) return st;
        }

        auto ds_order_res = load_dspark_expert_order(
            c, (dspark_gpu_per_layer > 0u && dspark_gpu_per_layer < c.dspark_n_routed_experts)
                   ? options.dspark_expert_profile_path
                   : std::string{});
        if (!ds_order_res.ok()) return ds_order_res.status();
        const auto ds_orders = ds_order_res.release();

        ds.layers.resize(ds.num_layers);
        for (std::uint32_t ml = 0; ml < ds.num_layers; ++ml) {
            auto& lw = ds.layers[ml];
            const std::string p = "mtp." + std::to_string(ml) + ".";

            st = u_f32(p + "hc_attn_fn", lw.hc_attn_fn);
            if (!st.ok()) return st;
            st = u_f32(p + "hc_attn_scale", lw.hc_attn_scale);
            if (!st.ok()) return st;
            st = u_f32(p + "hc_attn_base", lw.hc_attn_base);
            if (!st.ok()) return st;
            st = u_f32(p + "hc_ffn_fn", lw.hc_ffn_fn);
            if (!st.ok()) return st;
            st = u_f32(p + "hc_ffn_scale", lw.hc_ffn_scale);
            if (!st.ok()) return st;
            st = u_f32(p + "hc_ffn_base", lw.hc_ffn_base);
            if (!st.ok()) return st;

            st = u_bf16(p + "attn_norm.weight", lw.attn_norm);
            if (!st.ok()) return st;
            st = u_bf16(p + "attn.q_norm.weight", lw.q_norm);
            if (!st.ok()) return st;
            st = u_bf16(p + "attn.kv_norm.weight", lw.kv_norm);
            if (!st.ok()) return st;
            st = u_bf16(p + "ffn_norm.weight", lw.ffn_norm);
            if (!st.ok()) return st;
            st = u_f32(p + "attn.attn_sink", lw.attn_sink);
            if (!st.ok()) return st;

            st = u_lin(p + "attn.wq_a", c.q_lora_rank, c.hidden_size, lw.wq_a);
            if (!st.ok()) return st;
            st = u_lin(p + "attn.wq_b", c.num_attention_heads * c.head_dim, c.q_lora_rank, lw.wq_b);
            if (!st.ok()) return st;
            st = u_lin(p + "attn.wkv", c.head_dim, c.hidden_size, lw.wkv);
            if (!st.ok()) return st;
            st = u_lin(p + "attn.wo_a", o_lora_total, o_group_in, lw.wo_a);
            if (!st.ok()) return st;
            st = u_lin(p + "attn.wo_b", c.hidden_size, o_lora_total, lw.wo_b);
            if (!st.ok()) return st;

            {
                auto ge = ckpt.index_.find(p + "ffn.gate.weight");
                if (!ge.ok()) return ge.status();
                lw.gate_weight_dtype = ge.value().dtype;
                auto gp = upload_tensor(ckpt.index_, ckpt.pools_[0], p + "ffn.gate.weight",
                                        lw.gate_weight_dtype, staging);
                if (!gp.ok()) return gp.status();
                lw.gate_weight = static_cast<const std::uint16_t*>(gp.value());
            }
            st = u_f32(p + "ffn.gate.bias", lw.gate_bias);
            if (!st.ok()) return st;

            st = u_lin(p + "ffn.shared_experts.w1", c.moe_intermediate_size, c.hidden_size, lw.shared_w1);
            if (!st.ok()) return st;
            st = u_lin(p + "ffn.shared_experts.w2", c.hidden_size, c.moe_intermediate_size, lw.shared_w2);
            if (!st.ok()) return st;
            st = u_lin(p + "ffn.shared_experts.w3", c.moe_intermediate_size, c.hidden_size, lw.shared_w3);
            if (!st.ok()) return st;

            const std::uint32_t de = c.dspark_n_routed_experts;
            lw.expert_loc.assign(de, ExpertLocation{-1, 0u});
            lw.gpu_experts.resize(n_devs);
            lw.host_experts.resize(de);
            for (std::uint32_t e = 0; e < de; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                auto m1 = map_host_mxfp4_matrix(ckpt.index_, ep + "w1", c.moe_intermediate_size, c.hidden_size);
                if (!m1.ok()) return m1.status();
                auto m2 = map_host_mxfp4_matrix(ckpt.index_, ep + "w2", c.hidden_size, c.moe_intermediate_size);
                if (!m2.ok()) return m2.status();
                auto m3 = map_host_mxfp4_matrix(ckpt.index_, ep + "w3", c.moe_intermediate_size, c.hidden_size);
                if (!m3.ok()) return m3.status();
                lw.expert_loc[e] = ExpertLocation{-1, e};
                lw.host_experts[e] = HostMxfp4Expert{m1.value(), m2.value(), m3.value()};
            }
            for (std::uint32_t oi = 0; oi < dspark_gpu_per_layer; ++oi) {
                const std::uint32_t e = ds_orders[ml][oi];
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                auto ex_res = upload_mxfp4_expert_contiguous(ckpt.index_, ckpt.pools_[dspark_gpu_dev], ep, c,
                                                             ckpt.expert_layout_, staging, true);
                if (!ex_res.ok()) return ex_res.status();
                lw.expert_loc[e] = ExpertLocation{static_cast<std::int32_t>(dspark_gpu_dev),
                                                  static_cast<std::uint32_t>(lw.gpu_experts[dspark_gpu_dev].size())};
                lw.gpu_experts[dspark_gpu_dev].push_back(ex_res.value());
            }
        }
        ds.loaded = true;
    }

    for (std::size_t li = 0; li < c.engram_layer_ids.size(); ++li) {
        const std::string name = "layers." + std::to_string(c.engram_layer_ids[li]) + ".engram.embed.weight";
        auto te = ckpt.index_.find(name);
        if (te.ok()) {
            (void)ckpt.index_.advise_shard_dontneed(te.value().shard_index);
        }
    }

    (void)dtype_bytes;
    return ckpt;
}

}
