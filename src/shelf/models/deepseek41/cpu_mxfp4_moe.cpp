#include <shelf/models/deepseek41/cpu_mxfp4_moe.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

namespace shelf::deepseek41 {
namespace {

inline float round_f32_to_bf16(float val) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    if ((bits & 0x7F800000u) != 0x7F800000u) {
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        bits &= 0xFFFF0000u;
    }
    float rounded = 0.0f;
    std::memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

struct HalfE8m0Table {
    float v[256];
    HalfE8m0Table() noexcept {
        for (int e = 0; e < 256; ++e) {
            if (e == 255) {
                v[e] = NAN;
            } else if (e == 0) {
                std::uint32_t bits = 0x00400000u;
                float x = 0.0f;
                std::memcpy(&x, &bits, sizeof(x));
                v[e] = 0.5f * x;
            } else {
                std::uint32_t bits = static_cast<std::uint32_t>(e) << 23;
                float x = 0.0f;
                std::memcpy(&x, &bits, sizeof(x));
                v[e] = 0.5f * x;
            }
        }
    }
};

const HalfE8m0Table kHalfE8m0{};

alignas(16) constexpr std::uint8_t kE2m1U24[16] = {
    12u, 13u, 14u, 15u, 16u, 18u, 20u, 24u,
    12u, 11u, 10u, 9u, 8u, 6u, 4u, 0u,
};

inline __m256i broadcast_u24_lut() noexcept {
    return _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1U24)));
}

inline float hmax256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline std::int32_t hsum256_epi32(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

inline void quantize_f32_block32_i(
    __m256 v0, __m256 v1, __m256 v2, __m256 v3, float& out_scale, std::int32_t& out_ma12,
    __m256i& i0, __m256i& i1, __m256i& i2, __m256i& i3) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 a01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    const __m256 a23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    const float amax = hmax256_ps(_mm256_max_ps(a01, a23));
    if (amax <= 0.0f) {
        out_scale = 0.0f;
        out_ma12 = 0;
        i0 = _mm256_setzero_si256();
        i1 = _mm256_setzero_si256();
        i2 = _mm256_setzero_si256();
        i3 = _mm256_setzero_si256();
        return;
    }
    const float sc = amax * (1.0f / 127.0f);
    out_scale = sc;
    const __m256 vinv = _mm256_set1_ps(1.0f / sc);
    const __m256i lo_lim = _mm256_set1_epi32(-127);
    const __m256i hi_lim = _mm256_set1_epi32(127);

    i0 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv))));
    i1 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv))));
    i2 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv))));
    i3 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv))));

    const __m256i s32 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    out_ma12 = 12 * hsum256_epi32(s32);
}

inline __m256i pack_block32_deint(__m256i i0, __m256i i1, __m256i i2, __m256i i3) noexcept {
    const __m256i p16_a = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    const __m256i p16_b = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p16_a, p16_b), 0xD8);
    const __m256i deint_shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(p8, deint_shuf), 0xD8);
}

inline void store_block32_seq(std::int8_t* dst, __m256i i0, __m256i i1, __m256i i2, __m256i i3) noexcept {
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_packs_epi16(p2, p3));
}

inline __m256 load_bf16_8(const std::uint16_t* s) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s))), 16));
}

void quantize_bf16_row(const std::uint16_t* src, std::int8_t* dst_s64, float* scale_s64,
                       std::int32_t* ma12_s64, std::int8_t* dst_seq, float* scale_seq,
                       std::int32_t* ma12_seq, std::uint32_t k, bool do_s64, bool do_seq) noexcept {
    const std::uint32_t blocks = k >> 5;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const std::uint16_t* s0 = src + (b << 5);
        const std::uint16_t* s1 = s0 + 32u;
        __m256i i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b;
        float sc0 = 0.0f, sc1 = 0.0f;
        std::int32_t ma0 = 0, ma1 = 0;
        quantize_f32_block32_i(
            load_bf16_8(s0), load_bf16_8(s0 + 8), load_bf16_8(s0 + 16), load_bf16_8(s0 + 24),
            sc0, ma0, i0a, i1a, i2a, i3a);
        quantize_f32_block32_i(
            load_bf16_8(s1), load_bf16_8(s1 + 8), load_bf16_8(s1 + 16), load_bf16_8(s1 + 24),
            sc1, ma1, i0b, i1b, i2b, i3b);
        if (do_s64) {
            scale_s64[b] = sc0;
            scale_s64[b + 1u] = sc1;
            ma12_s64[b] = ma0;
            ma12_s64[b + 1u] = ma1;
            const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
            const __m256i d1 = pack_block32_deint(i0b, i1b, i2b, i3b);
            const __m256i ev = _mm256_permute2x128_si256(d0, d1, 0x20);
            const __m256i od = _mm256_permute2x128_si256(d0, d1, 0x31);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_s64 + (b << 5)), ev);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_s64 + (b << 5) + 32u), od);
        }
        if (do_seq) {
            scale_seq[b] = sc0;
            scale_seq[b + 1u] = sc1;
            ma12_seq[b] = ma0;
            ma12_seq[b + 1u] = ma1;
            store_block32_seq(dst_seq + (b << 5), i0a, i1a, i2a, i3a);
            store_block32_seq(dst_seq + (b << 5) + 32u, i0b, i1b, i2b, i3b);
        }
    }
    if (b < blocks) {
        const std::uint16_t* s0 = src + (b << 5);
        __m256i i0a, i1a, i2a, i3a;
        float sc0 = 0.0f;
        std::int32_t ma0 = 0;
        quantize_f32_block32_i(
            load_bf16_8(s0), load_bf16_8(s0 + 8), load_bf16_8(s0 + 16), load_bf16_8(s0 + 24),
            sc0, ma0, i0a, i1a, i2a, i3a);
        if (do_s64) {
            scale_s64[b] = sc0;
            ma12_s64[b] = ma0;
            const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_s64 + (b << 5)), d0);
        }
        if (do_seq) {
            scale_seq[b] = sc0;
            ma12_seq[b] = ma0;
            store_block32_seq(dst_seq + (b << 5), i0a, i1a, i2a, i3a);
        }
    }
}

void quantize_f32_row(const float* src, std::int8_t* dst_s64, float* scale_s64,
                      std::int32_t* ma12_s64, std::int8_t* dst_seq, float* scale_seq,
                      std::int32_t* ma12_seq, std::uint32_t k, bool do_s64, bool do_seq) noexcept {
    const std::uint32_t blocks = k >> 5;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const float* s0 = src + (b << 5);
        const float* s1 = s0 + 32u;
        __m256i i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b;
        float sc0 = 0.0f, sc1 = 0.0f;
        std::int32_t ma0 = 0, ma1 = 0;
        quantize_f32_block32_i(
            _mm256_loadu_ps(s0), _mm256_loadu_ps(s0 + 8), _mm256_loadu_ps(s0 + 16),
            _mm256_loadu_ps(s0 + 24), sc0, ma0, i0a, i1a, i2a, i3a);
        quantize_f32_block32_i(
            _mm256_loadu_ps(s1), _mm256_loadu_ps(s1 + 8), _mm256_loadu_ps(s1 + 16),
            _mm256_loadu_ps(s1 + 24), sc1, ma1, i0b, i1b, i2b, i3b);
        if (do_s64) {
            scale_s64[b] = sc0;
            scale_s64[b + 1u] = sc1;
            ma12_s64[b] = ma0;
            ma12_s64[b + 1u] = ma1;
            const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
            const __m256i d1 = pack_block32_deint(i0b, i1b, i2b, i3b);
            const __m256i ev = _mm256_permute2x128_si256(d0, d1, 0x20);
            const __m256i od = _mm256_permute2x128_si256(d0, d1, 0x31);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_s64 + (b << 5)), ev);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_s64 + (b << 5) + 32u), od);
        }
        if (do_seq) {
            scale_seq[b] = sc0;
            scale_seq[b + 1u] = sc1;
            ma12_seq[b] = ma0;
            ma12_seq[b + 1u] = ma1;
            store_block32_seq(dst_seq + (b << 5), i0a, i1a, i2a, i3a);
            store_block32_seq(dst_seq + (b << 5) + 32u, i0b, i1b, i2b, i3b);
        }
    }
    if (b < blocks) {
        const float* s0 = src + (b << 5);
        __m256i i0a, i1a, i2a, i3a;
        float sc0 = 0.0f;
        std::int32_t ma0 = 0;
        quantize_f32_block32_i(
            _mm256_loadu_ps(s0), _mm256_loadu_ps(s0 + 8), _mm256_loadu_ps(s0 + 16),
            _mm256_loadu_ps(s0 + 24), sc0, ma0, i0a, i1a, i2a, i3a);
        if (do_s64) {
            scale_s64[b] = sc0;
            ma12_s64[b] = ma0;
            const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_s64 + (b << 5)), d0);
        }
        if (do_seq) {
            scale_seq[b] = sc0;
            ma12_seq[b] = ma0;
            store_block32_seq(dst_seq + (b << 5), i0a, i1a, i2a, i3a);
        }
    }
}

inline __m256 dot64_u24_acc(const std::uint8_t* w_ptr, float sc0, float sc1,
                            __m256i x_ev, __m256i x_od, __m256i v_ma12,
                            __m256i mask0f, __m256i u24_lut, __m256i ones16, __m256 acc) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr));
    const __m256i lo_nib = _mm256_and_si256(raw, mask0f);
    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);

    const __m256i wu_lo = _mm256_shuffle_epi8(u24_lut, lo_nib);
    const __m256i p16_lo = _mm256_maddubs_epi16(wu_lo, x_ev);

    const __m256i wu_hi = _mm256_shuffle_epi8(u24_lut, hi_nib);
    const __m256i p16_hi = _mm256_maddubs_epi16(wu_hi, x_od);

    const __m256i p32 = _mm256_sub_epi32(
        _mm256_madd_epi16(_mm256_add_epi16(p16_lo, p16_hi), ones16), v_ma12);
    const __m256 vsc = _mm256_set_m128(_mm_set1_ps(sc1), _mm_set1_ps(sc0));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vsc, acc);
}

inline __m256 dot32_tail_u24_acc(const std::uint8_t* w_ptr, float sc, __m256i xv, __m256i v_ma12,
                                 __m256i mask0f, __m256i u24_lut, __m256i ones16, __m256 acc) noexcept {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_ptr));
    const __m128i hi_raw = _mm_srli_epi16(packed, 4);
    const __m256i nib = _mm256_and_si256(
        _mm256_inserti128_si256(_mm256_castsi128_si256(packed), hi_raw, 1), mask0f);
    const __m256i wu = _mm256_shuffle_epi8(u24_lut, nib);
    const __m256i p16 = _mm256_maddubs_epi16(wu, xv);
    const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(p16, ones16), v_ma12);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), acc);
}

void dot_4rows_single(const std::uint8_t* w0_c, const std::uint8_t* w0_s,
                      const std::uint8_t* w1_c, const std::uint8_t* w1_s,
                      const std::uint8_t* w2_c, const std::uint8_t* w2_s,
                      const std::uint8_t* w3_c, const std::uint8_t* w3_s,
                      const std::int8_t* x, const float* xs, const std::int32_t* x_ma12,
                      std::uint32_t k, float& r0, float& r1, float& r2, float& r3) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i u24_lut = broadcast_u24_lut();
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const std::uint32_t blocks = k >> 5;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        if ((b & 2u) == 0u && b + 32u < blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_c + woff + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_c + woff + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2_c + woff + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3_c + woff + 512u), _MM_HINT_T0);
        }
        const __m256i x_ev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + xoff));
        const __m256i x_od = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + xoff + 32u));
        const __m256i v_ma12 = _mm256_setr_epi32(
            x_ma12[b], 0, 0, 0, x_ma12[b + 1u], 0, 0, 0);
        const float sx0 = xs[b];
        const float sx1 = xs[b + 1u];
        acc0 = dot64_u24_acc(w0_c + woff, sx0 * kHalfE8m0.v[w0_s[b]], sx1 * kHalfE8m0.v[w0_s[b + 1u]],
                             x_ev, x_od, v_ma12, mask0f, u24_lut, ones16, acc0);
        acc1 = dot64_u24_acc(w1_c + woff, sx0 * kHalfE8m0.v[w1_s[b]], sx1 * kHalfE8m0.v[w1_s[b + 1u]],
                             x_ev, x_od, v_ma12, mask0f, u24_lut, ones16, acc1);
        acc2 = dot64_u24_acc(w2_c + woff, sx0 * kHalfE8m0.v[w2_s[b]], sx1 * kHalfE8m0.v[w2_s[b + 1u]],
                             x_ev, x_od, v_ma12, mask0f, u24_lut, ones16, acc2);
        acc3 = dot64_u24_acc(w3_c + woff, sx0 * kHalfE8m0.v[w3_s[b]], sx1 * kHalfE8m0.v[w3_s[b + 1u]],
                             x_ev, x_od, v_ma12, mask0f, u24_lut, ones16, acc3);
    }
    if (b < blocks) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + xoff));
        const __m256i v_ma12 = _mm256_setr_epi32(x_ma12[b], 0, 0, 0, 0, 0, 0, 0);
        const float sx = xs[b];
        acc0 = dot32_tail_u24_acc(w0_c + woff, sx * kHalfE8m0.v[w0_s[b]], xv, v_ma12, mask0f, u24_lut, ones16, acc0);
        acc1 = dot32_tail_u24_acc(w1_c + woff, sx * kHalfE8m0.v[w1_s[b]], xv, v_ma12, mask0f, u24_lut, ones16, acc1);
        acc2 = dot32_tail_u24_acc(w2_c + woff, sx * kHalfE8m0.v[w2_s[b]], xv, v_ma12, mask0f, u24_lut, ones16, acc2);
        acc3 = dot32_tail_u24_acc(w3_c + woff, sx * kHalfE8m0.v[w3_s[b]], xv, v_ma12, mask0f, u24_lut, ones16, acc3);
    }

    r0 = hsum256_ps(acc0);
    r1 = hsum256_ps(acc1);
    r2 = hsum256_ps(acc2);
    r3 = hsum256_ps(acc3);
}

constexpr std::uint32_t kMaxBatch = 8u;

void dot_2rows_multi(const std::uint8_t* w0_c, const std::uint8_t* w0_s,
                     const std::uint8_t* w1_c, const std::uint8_t* w1_s,
                     const std::int8_t* const* xp, const float* const* xs,
                     const std::int32_t* const* x_ma12, std::uint32_t g_cnt, std::uint32_t k,
                     float* out0, float* out1) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i u24_lut = broadcast_u24_lut();
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc0[kMaxBatch];
    __m256 acc1[kMaxBatch];
    for (std::uint32_t t = 0; t < g_cnt; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }

    const std::uint32_t blocks = k >> 5;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        if ((b & 2u) == 0u && b + 32u < blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_c + woff + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_c + woff + 512u), _MM_HINT_T0);
        }
        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_c + woff));
        const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_c + woff));
        const __m256i wu0_lo = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(raw0, mask0f));
        const __m256i wu0_hi = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f));
        const __m256i wu1_lo = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(raw1, mask0f));
        const __m256i wu1_hi = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f));

        const float sw0_a = kHalfE8m0.v[w0_s[b]];
        const float sw0_b = kHalfE8m0.v[w0_s[b + 1u]];
        const float sw1_a = kHalfE8m0.v[w1_s[b]];
        const float sw1_b = kHalfE8m0.v[w1_s[b + 1u]];

        for (std::uint32_t t = 0; t < g_cnt; ++t) {
            const __m256i x_ev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[t] + xoff));
            const __m256i x_od = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[t] + xoff + 32u));
            const __m256i v_ma12 = _mm256_setr_epi32(
                x_ma12[t][b], 0, 0, 0, x_ma12[t][b + 1u], 0, 0, 0);
            const float sx0 = xs[t][b];
            const float sx1 = xs[t][b + 1u];

            const __m256i p0_16 = _mm256_add_epi16(
                _mm256_maddubs_epi16(wu0_lo, x_ev),
                _mm256_maddubs_epi16(wu0_hi, x_od));
            const __m256i p1_16 = _mm256_add_epi16(
                _mm256_maddubs_epi16(wu1_lo, x_ev),
                _mm256_maddubs_epi16(wu1_hi, x_od));

            const __m256i d0_32 = _mm256_sub_epi32(_mm256_madd_epi16(p0_16, ones16), v_ma12);
            const __m256i d1_32 = _mm256_sub_epi32(_mm256_madd_epi16(p1_16, ones16), v_ma12);
            const __m256 vsc0 = _mm256_set_m128(_mm_set1_ps(sx1 * sw0_b), _mm_set1_ps(sx0 * sw0_a));
            const __m256 vsc1 = _mm256_set_m128(_mm_set1_ps(sx1 * sw1_b), _mm_set1_ps(sx0 * sw1_a));
            acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0_32), vsc0, acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1_32), vsc1, acc1[t]);
        }
    }
    if (b < blocks) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        const float sw0 = kHalfE8m0.v[w0_s[b]];
        const float sw1 = kHalfE8m0.v[w1_s[b]];
        for (std::uint32_t t = 0; t < g_cnt; ++t) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[t] + xoff));
            const __m256i v_ma12 = _mm256_setr_epi32(x_ma12[t][b], 0, 0, 0, 0, 0, 0, 0);
            const float sx = xs[t][b];
            acc0[t] = dot32_tail_u24_acc(w0_c + woff, sx * sw0, xv, v_ma12, mask0f, u24_lut, ones16, acc0[t]);
            acc1[t] = dot32_tail_u24_acc(w1_c + woff, sx * sw1, xv, v_ma12, mask0f, u24_lut, ones16, acc1[t]);
        }
    }

    for (std::uint32_t t = 0; t < g_cnt; ++t) {
        out0[t] = hsum256_ps(acc0[t]);
        out1[t] = hsum256_ps(acc1[t]);
    }
}

constexpr std::uint32_t kZeroHaddKTile = 2048u;
constexpr std::uint32_t kZeroHaddMaxTokens = 32u;
constexpr std::uint32_t kZeroHaddMinRoutes = 8u;

void gemm_mxfp4_zero_hadd_nr8_strip(
    const HostMxfp4Matrix& w, std::uint32_t row_ni, std::uint32_t k,
    const std::int8_t* const* xp, const float* const* xs, const std::int32_t* const* x_ma12,
    std::uint32_t m_cnt, float* out_rows_stride8) noexcept {
    const std::uint32_t k_c = k >> 1;
    const std::uint32_t k_s = k >> 5;
    const __m256i v_u24 = broadcast_u24_lut();
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256i v_ones = _mm256_set1_epi16(1);

    alignas(32) std::uint8_t u_blk[8u * kZeroHaddKTile];
    alignas(32) float sc_blk[(kZeroHaddKTile >> 5) * 8u];

    for (std::uint32_t k0 = 0u; k0 < k; k0 += kZeroHaddKTile) {
        const std::uint32_t k1 = std::min(k, k0 + kZeroHaddKTile);
        const std::uint32_t g0 = k0 >> 5;
        const std::uint32_t g1 = k1 >> 5;
        const std::uint32_t ng_tile = g1 - g0;

        for (std::uint32_t gt = 0u; gt < ng_tile; ++gt) {
            const std::uint32_t g = g0 + gt;
            float* sg = sc_blk + gt * 8u;
            __m256i r[8];
            for (std::uint32_t ri = 0u; ri < 8u; ++ri) {
                const std::uint32_t nr = row_ni + ri;
                sg[ri] = kHalfE8m0.v[w.scales[static_cast<std::size_t>(nr) * k_s + g]];
                const __m128i p16 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(w.codes + static_cast<std::size_t>(nr) * k_c + (static_cast<std::size_t>(g) << 4)));
                const __m128i lo = _mm_and_si128(p16, m0f_128);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(p16, 4), m0f_128);
                const __m256i seq = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
                r[ri] = _mm256_shuffle_epi8(v_u24, seq);
            }
            const __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]);
            const __m256i t1 = _mm256_unpackhi_epi32(r[0], r[1]);
            const __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]);
            const __m256i t3 = _mm256_unpackhi_epi32(r[2], r[3]);
            const __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]);
            const __m256i t5 = _mm256_unpackhi_epi32(r[4], r[5]);
            const __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]);
            const __m256i t7 = _mm256_unpackhi_epi32(r[6], r[7]);
            const __m256i s0 = _mm256_unpacklo_epi64(t0, t2);
            const __m256i s1 = _mm256_unpackhi_epi64(t0, t2);
            const __m256i s2 = _mm256_unpacklo_epi64(t1, t3);
            const __m256i s3 = _mm256_unpackhi_epi64(t1, t3);
            const __m256i s4 = _mm256_unpacklo_epi64(t4, t6);
            const __m256i s5 = _mm256_unpackhi_epi64(t4, t6);
            const __m256i s6 = _mm256_unpacklo_epi64(t5, t7);
            const __m256i s7 = _mm256_unpackhi_epi64(t5, t7);
            std::uint8_t* dst = u_blk + static_cast<std::size_t>(gt) * 256u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 0u * 32u), _mm256_permute2x128_si256(s0, s4, 0x20));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 1u * 32u), _mm256_permute2x128_si256(s1, s5, 0x20));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 2u * 32u), _mm256_permute2x128_si256(s2, s6, 0x20));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 3u * 32u), _mm256_permute2x128_si256(s3, s7, 0x20));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 4u * 32u), _mm256_permute2x128_si256(s0, s4, 0x31));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 5u * 32u), _mm256_permute2x128_si256(s1, s5, 0x31));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 6u * 32u), _mm256_permute2x128_si256(s2, s6, 0x31));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 7u * 32u), _mm256_permute2x128_si256(s3, s7, 0x31));
        }

        std::uint32_t m0 = 0u;
        for (; m0 + 3u < m_cnt; m0 += 4u) {
            __m256 f0 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 0u) * 8u);
            __m256 f1 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 1u) * 8u);
            __m256 f2 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 2u) * 8u);
            __m256 f3 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 3u) * 8u);
            const std::int32_t* a0 = reinterpret_cast<const std::int32_t*>(xp[m0 + 0u] + k0);
            const std::int32_t* a1 = reinterpret_cast<const std::int32_t*>(xp[m0 + 1u] + k0);
            const std::int32_t* a2 = reinterpret_cast<const std::int32_t*>(xp[m0 + 2u] + k0);
            const std::int32_t* a3 = reinterpret_cast<const std::int32_t*>(xp[m0 + 3u] + k0);
            const float* sa0 = xs[m0 + 0u] + g0;
            const float* sa1 = xs[m0 + 1u] + g0;
            const float* sa2 = xs[m0 + 2u] + g0;
            const float* sa3 = xs[m0 + 3u] + g0;
            const std::int32_t* ma0 = x_ma12[m0 + 0u] + g0;
            const std::int32_t* ma1 = x_ma12[m0 + 1u] + g0;
            const std::int32_t* ma2 = x_ma12[m0 + 2u] + g0;
            const std::int32_t* ma3 = x_ma12[m0 + 3u] + g0;

            for (std::uint32_t gt = 0u; gt < ng_tile; ++gt) {
                const std::uint8_t* ug = u_blk + static_cast<std::size_t>(gt) * 256u;
                const std::uint32_t tb = gt * 8u;
                __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug));
                __m256i p0 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[tb]));
                __m256i p1 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[tb]));
                __m256i p2 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[tb]));
                __m256i p3 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[tb]));
                #pragma GCC unroll 3
                for (std::uint32_t t = 1u; t < 4u; ++t) {
                    u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u));
                    p0 = _mm256_add_epi16(p0, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[tb + t])));
                    p1 = _mm256_add_epi16(p1, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[tb + t])));
                    p2 = _mm256_add_epi16(p2, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[tb + t])));
                    p3 = _mm256_add_epi16(p3, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[tb + t])));
                }
                __m256i d0 = _mm256_madd_epi16(p0, v_ones);
                __m256i d1 = _mm256_madd_epi16(p1, v_ones);
                __m256i d2 = _mm256_madd_epi16(p2, v_ones);
                __m256i d3 = _mm256_madd_epi16(p3, v_ones);

                u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + 128u));
                p0 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[tb + 4u]));
                p1 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[tb + 4u]));
                p2 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[tb + 4u]));
                p3 = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[tb + 4u]));
                #pragma GCC unroll 3
                for (std::uint32_t t = 5u; t < 8u; ++t) {
                    u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u));
                    p0 = _mm256_add_epi16(p0, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[tb + t])));
                    p1 = _mm256_add_epi16(p1, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[tb + t])));
                    p2 = _mm256_add_epi16(p2, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[tb + t])));
                    p3 = _mm256_add_epi16(p3, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[tb + t])));
                }
                d0 = _mm256_sub_epi32(_mm256_add_epi32(d0, _mm256_madd_epi16(p0, v_ones)), _mm256_set1_epi32(ma0[gt]));
                d1 = _mm256_sub_epi32(_mm256_add_epi32(d1, _mm256_madd_epi16(p1, v_ones)), _mm256_set1_epi32(ma1[gt]));
                d2 = _mm256_sub_epi32(_mm256_add_epi32(d2, _mm256_madd_epi16(p2, v_ones)), _mm256_set1_epi32(ma2[gt]));
                d3 = _mm256_sub_epi32(_mm256_add_epi32(d3, _mm256_madd_epi16(p3, v_ones)), _mm256_set1_epi32(ma3[gt]));

                const __m256 sw = _mm256_load_ps(sc_blk + gt * 8u);
                f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(sw, _mm256_set1_ps(sa0[gt])), f0);
                f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps(sw, _mm256_set1_ps(sa1[gt])), f1);
                f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_mul_ps(sw, _mm256_set1_ps(sa2[gt])), f2);
                f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_mul_ps(sw, _mm256_set1_ps(sa3[gt])), f3);
            }
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 0u) * 8u, f0);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 1u) * 8u, f1);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 2u) * 8u, f2);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 3u) * 8u, f3);
        }
        for (; m0 < m_cnt; ++m0) {
            __m256 f0 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + m0 * 8u);
            const std::int32_t* a0 = reinterpret_cast<const std::int32_t*>(xp[m0] + k0);
            const float* sa0 = xs[m0] + g0;
            const std::int32_t* ma0 = x_ma12[m0] + g0;
            for (std::uint32_t gt = 0u; gt < ng_tile; ++gt) {
                const std::uint8_t* ug = u_blk + static_cast<std::size_t>(gt) * 256u;
                const std::uint32_t tb = gt * 8u;
                __m256i p0 = _mm256_maddubs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ug)), _mm256_set1_epi32(a0[tb]));
                #pragma GCC unroll 3
                for (std::uint32_t t = 1u; t < 4u; ++t) {
                    p0 = _mm256_add_epi16(
                        p0, _mm256_maddubs_epi16(
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u)),
                                _mm256_set1_epi32(a0[tb + t])));
                }
                __m256i d0 = _mm256_madd_epi16(p0, v_ones);
                p0 = _mm256_maddubs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + 128u)), _mm256_set1_epi32(a0[tb + 4u]));
                #pragma GCC unroll 3
                for (std::uint32_t t = 5u; t < 8u; ++t) {
                    p0 = _mm256_add_epi16(
                        p0, _mm256_maddubs_epi16(
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u)),
                                _mm256_set1_epi32(a0[tb + t])));
                }
                d0 = _mm256_sub_epi32(_mm256_add_epi32(d0, _mm256_madd_epi16(p0, v_ones)), _mm256_set1_epi32(ma0[gt]));
                f0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(d0),
                    _mm256_mul_ps(_mm256_load_ps(sc_blk + gt * 8u), _mm256_set1_ps(sa0[gt])), f0);
            }
            _mm256_storeu_ps(out_rows_stride8 + m0 * 8u, f0);
        }
    }
}

inline float swiglu_clamped_bf16(float g_val, float u_val, float limit, float wt) noexcept {
    float gate = round_f32_to_bf16(g_val);
    float up = round_f32_to_bf16(u_val);
    if (limit > 0.0f) {
        if (up > limit) up = limit;
        if (up < -limit) up = -limit;
        if (gate > limit) gate = limit;
    }
    const float sg = gate / (1.0f + std::exp(-gate));
    return round_f32_to_bf16((sg * up) * wt);
}

void pin_current_thread_to_cpu(std::uint32_t cpu_id, const cpu_set_t& avail) noexcept {
    if (cpu_id >= CPU_SETSIZE || !CPU_ISSET(cpu_id, &avail)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

struct ExpertGroup {
    std::uint32_t expert = 0;
    std::uint32_t route_begin = 0;
    std::uint32_t route_count = 0;
};

struct WorkTask {
    std::uint32_t group_idx = 0;
    std::uint32_t row_lo = 0;
    std::uint32_t row_hi = 0;
};

std::uint32_t choose_base_block(std::uint32_t dim, std::size_t n_groups, std::uint32_t n_threads,
                                std::uint32_t min_blk, std::uint32_t max_blk) noexcept {
    const std::size_t g = std::max<std::size_t>(1u, n_groups);
    const std::size_t target_units = std::max<std::size_t>(1u, 4u * static_cast<std::size_t>(n_threads));
    const std::uint32_t per_group = std::max<std::uint32_t>(
        1u, static_cast<std::uint32_t>((target_units + g - 1u) / g));
    const std::uint32_t raw = (dim + per_group - 1u) / per_group;
    const std::uint32_t rounded = ((raw + 31u) / 32u) * 32u;
    return std::clamp(rounded, min_blk, max_blk);
}

void build_tasks_with_tail_split(const std::vector<ExpertGroup>& groups, std::uint32_t dim,
                                 std::uint32_t base_block, std::uint32_t min_block,
                                 std::uint32_t n_threads, bool enable_tail_split,
                                 std::vector<WorkTask>& out) {
    out.clear();
    if (groups.empty() || dim == 0u) return;
    struct Coarse {
        std::uint32_t gi;
        std::uint32_t lo;
        std::uint32_t hi;
    };
    thread_local std::vector<Coarse> coarse;
    coarse.clear();
    for (std::uint32_t gi = 0u; gi < static_cast<std::uint32_t>(groups.size()); ++gi) {
        for (std::uint32_t r = 0u; r < dim; r += base_block) {
            coarse.push_back(Coarse{gi, r, std::min(dim, r + base_block)});
        }
    }
    const std::uint32_t total_u = static_cast<std::uint32_t>(coarse.size());
    const std::uint32_t tail =
        (enable_tail_split && total_u < 6u * n_threads) ? std::min(n_threads / 2u, total_u) : 0u;
    const std::uint32_t tail_start = total_u - tail;
    for (std::uint32_t u = 0u; u < total_u; ++u) {
        const Coarse& c = coarse[u];
        const std::uint32_t len = c.hi - c.lo;
        std::uint32_t d = 1u;
        if (u >= tail_start && (dim % min_block) == 0u && (len % min_block) == 0u) {
            const std::uint32_t j = u - tail_start;
            d = (j < tail / 2u) ? 2u : ((j < tail / 2u + tail / 4u) ? 4u : 8u);
            while (d > 1u && ((len % d) != 0u || ((len / d) % min_block) != 0u)) {
                d >>= 1;
            }
        }
        const std::uint32_t sub = len / d;
        for (std::uint32_t s = 0u; s < d; ++s) {
            out.push_back(WorkTask{c.gi, c.lo + s * sub, c.lo + (s + 1u) * sub});
        }
    }
}

struct TaskState {
    const HostMxfp4Expert* experts = nullptr;
    const CpuMoeRoute* sorted_routes = nullptr;
    const ExpertGroup* groups = nullptr;
    const WorkTask* tasks = nullptr;
    const std::uint32_t* tok_route_offsets = nullptr;
    const std::uint32_t* tok_route_list = nullptr;
    std::uint32_t group_count = 0;
    const std::uint16_t* input_bf16 = nullptr;
    std::int8_t* x_i8 = nullptr;
    float* x_scale = nullptr;
    std::int32_t* x_ma12 = nullptr;
    std::int8_t* x_seq_i8 = nullptr;
    float* x_seq_scale = nullptr;
    std::int32_t* x_seq_ma12 = nullptr;
    float* mid_f32 = nullptr;
    std::int8_t* mid_i8 = nullptr;
    float* mid_scale = nullptr;
    std::int32_t* mid_ma12 = nullptr;
    std::int8_t* mid_seq_i8 = nullptr;
    float* mid_seq_scale = nullptr;
    std::int32_t* mid_seq_ma12 = nullptr;
    float* partials = nullptr;
    float* output_f32 = nullptr;
    std::uint32_t tokens = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t inter_size = 0;
    float swiglu_limit = 10.0f;
    bool quant_s64 = false;
    bool quant_seq = false;
    std::uint32_t phase = 0;
    std::uint32_t total_items = 0;
    alignas(64) std::atomic<std::uint32_t> next_item{0};
};

}

struct CpuMxfp4Moe::Impl {
    std::uint32_t n_threads = 1;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<std::uint64_t> epoch{0};
    alignas(64) std::atomic<std::uint32_t> done_count{0};
    alignas(64) std::atomic<std::uint32_t> sleeping_workers{0};
    alignas(64) std::atomic<bool> stop{false};
    TaskState task{};

    std::vector<std::int8_t> x_i8_buf;
    std::vector<float> x_scale_buf;
    std::vector<std::int32_t> x_ma12_buf;
    std::vector<std::int8_t> x_seq_i8_buf;
    std::vector<float> x_seq_scale_buf;
    std::vector<std::int32_t> x_seq_ma12_buf;
    std::vector<CpuMoeRoute> sorted_routes;
    std::vector<ExpertGroup> groups;
    std::vector<WorkTask> work_tasks;
    std::vector<float> mid_f32_buf;
    std::vector<std::int8_t> mid_i8_buf;
    std::vector<float> mid_scale_buf;
    std::vector<std::int32_t> mid_ma12_buf;
    std::vector<std::int8_t> mid_seq_i8_buf;
    std::vector<float> mid_seq_scale_buf;
    std::vector<std::int32_t> mid_seq_ma12_buf;
    std::vector<float> partials_buf;
    std::vector<std::uint32_t> tok_route_counts;
    std::vector<std::uint32_t> tok_route_offsets;
    std::vector<std::uint32_t> tok_route_cursor;
    std::vector<std::uint32_t> tok_route_list;

    explicit Impl(std::uint32_t threads) : n_threads(std::max(1u, threads)) {
        cpu_set_t orig_avail;
        CPU_ZERO(&orig_avail);
        const bool have_mask = (pthread_getaffinity_np(pthread_self(), sizeof(orig_avail), &orig_avail) == 0);
        const std::uint32_t hw = std::thread::hardware_concurrency();
        const bool can_pin = (have_mask && n_threads > 1u && n_threads <= 32u && hw >= n_threads);
        workers.reserve(n_threads > 1u ? n_threads - 1u : 0u);
        for (std::uint32_t i = 1u; i < n_threads; ++i) {
            workers.emplace_back([this, i, can_pin, orig_avail]() {
                if (can_pin) pin_current_thread_to_cpu(i, orig_avail);
                worker_loop(i);
            });
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1u, std::memory_order_acq_rel);
        epoch.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    void run_chunk(std::uint32_t) {
        auto& t = task;
        const std::uint32_t H = t.hidden_size;
        const std::uint32_t I = t.inter_size;
        const std::uint32_t H_c = H >> 1;
        const std::uint32_t H_s = H >> 5;
        const std::uint32_t I_c = I >> 1;
        const std::uint32_t I_s = I >> 5;

        if (t.phase == 0u) {
            for (;;) {
                const std::uint32_t idx = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= t.total_items) break;
                const WorkTask& wt = t.tasks[idx];
                const auto& grp = t.groups[wt.group_idx];
                const auto& ex = t.experts[grp.expert];
                const std::uint32_t ridx = grp.route_begin;
                const auto& rt = t.sorted_routes[ridx];
                const std::int8_t* xp = t.x_i8 + static_cast<std::size_t>(rt.token) * H;
                const float* xs = t.x_scale + static_cast<std::size_t>(rt.token) * H_s;
                const std::int32_t* xma = t.x_ma12 + static_cast<std::size_t>(rt.token) * H_s;
                float* dst = t.mid_f32 + static_cast<std::size_t>(ridx) * I;
                std::uint32_t row = wt.row_lo;
                for (; row + 1u < wt.row_hi; row += 2u) {
                    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                    dot_4rows_single(
                        ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                        ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                        ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                        ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                        ex.w1.codes + static_cast<std::size_t>(row + 1u) * H_c,
                        ex.w1.scales + static_cast<std::size_t>(row + 1u) * H_s,
                        ex.w3.codes + static_cast<std::size_t>(row + 1u) * H_c,
                        ex.w3.scales + static_cast<std::size_t>(row + 1u) * H_s,
                        xp, xs, xma, H, g0, u0, g1, u1);
                    dst[row] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, rt.weight);
                    dst[row + 1u] = swiglu_clamped_bf16(g1, u1, t.swiglu_limit, rt.weight);
                }
                if (row < wt.row_hi) {
                    float g0 = 0.0f, u0 = 0.0f;
                    const std::int8_t* xps[1] = {xp};
                    const float* xss[1] = {xs};
                    const std::int32_t* xmas[1] = {xma};
                    dot_2rows_multi(
                        ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                        ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                        ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                        ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                        xps, xss, xmas, 1u, H, &g0, &u0);
                    dst[row] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, rt.weight);
                }
            }
        } else if (t.phase == 1u) {
            for (;;) {
                const std::uint32_t idx = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= t.total_items) break;
                const WorkTask& wt = t.tasks[idx];
                const auto& grp = t.groups[wt.group_idx];
                const auto& ex = t.experts[grp.expert];
                const std::uint32_t ridx = grp.route_begin;
                const std::int8_t* xp = t.mid_i8 + static_cast<std::size_t>(ridx) * I;
                const float* xs = t.mid_scale + static_cast<std::size_t>(ridx) * I_s;
                const std::int32_t* xma = t.mid_ma12 + static_cast<std::size_t>(ridx) * I_s;
                float* dst = t.partials + static_cast<std::size_t>(ridx) * H;
                std::uint32_t row = wt.row_lo;
                for (; row + 3u < wt.row_hi; row += 4u) {
                    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                    dot_4rows_single(
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row + 2u) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row + 2u) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row + 3u) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row + 3u) * I_s,
                        xp, xs, xma, I, y0, y1, y2, y3);
                    dst[row] = y0;
                    dst[row + 1u] = y1;
                    dst[row + 2u] = y2;
                    dst[row + 3u] = y3;
                }
                for (; row + 1u < wt.row_hi; row += 2u) {
                    float y0 = 0.0f, y1 = 0.0f;
                    const std::int8_t* xps[1] = {xp};
                    const float* xss[1] = {xs};
                    const std::int32_t* xmas[1] = {xma};
                    dot_2rows_multi(
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                        xps, xss, xmas, 1u, I, &y0, &y1);
                    dst[row] = y0;
                    dst[row + 1u] = y1;
                }
                if (row < wt.row_hi) {
                    const std::int8_t* xps[1] = {xp};
                    const float* xss[1] = {xs};
                    const std::int32_t* xmas[1] = {xma};
                    float y0 = 0.0f, y1 = 0.0f;
                    dot_2rows_multi(
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        xps, xss, xmas, 1u, I, &y0, &y1);
                    dst[row] = y0;
                }
            }
        } else if (t.phase == 2u) {
            const bool k_ok = ((H % 64u) == 0u);
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const WorkTask& wt = t.tasks[item];
                const auto& grp = t.groups[wt.group_idx];
                const auto& ex = t.experts[grp.expert];
                const std::uint32_t row_lo = wt.row_lo;
                const std::uint32_t row_hi = wt.row_hi;

                if (grp.route_count == 1u) {
                    const std::uint32_t ridx = grp.route_begin;
                    const auto& rt = t.sorted_routes[ridx];
                    const std::int8_t* xp = t.x_i8 + static_cast<std::size_t>(rt.token) * H;
                    const float* xs = t.x_scale + static_cast<std::size_t>(rt.token) * H_s;
                    const std::int32_t* xma = t.x_ma12 + static_cast<std::size_t>(rt.token) * H_s;
                    float* dst = t.mid_f32 + static_cast<std::size_t>(ridx) * I;
                    std::uint32_t row = row_lo;
                    for (; row + 1u < row_hi; row += 2u) {
                        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                        dot_4rows_single(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            ex.w1.codes + static_cast<std::size_t>(row + 1u) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row + 1u) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(row + 1u) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row + 1u) * H_s,
                            xp, xs, xma, H, g0, u0, g1, u1);
                        dst[row] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, rt.weight);
                        dst[row + 1u] = swiglu_clamped_bf16(g1, u1, t.swiglu_limit, rt.weight);
                    }
                    if (row < row_hi) {
                        float g0 = 0.0f, u0 = 0.0f;
                        const std::int8_t* xps[1] = {xp};
                        const float* xss[1] = {xs};
                        const std::int32_t* xmas[1] = {xma};
                        dot_2rows_multi(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            xps, xss, xmas, 1u, H, &g0, &u0);
                        dst[row] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, rt.weight);
                    }
                    continue;
                }

                if (k_ok && grp.route_count >= kZeroHaddMinRoutes && ((row_hi - row_lo) & 7u) == 0u) {
                    alignas(32) float g_tile[kZeroHaddMaxTokens * 8u];
                    alignas(32) float u_tile[kZeroHaddMaxTokens * 8u];
                    for (std::uint32_t off = 0u; off < grp.route_count; off += kZeroHaddMaxTokens) {
                        const std::uint32_t cnt = std::min(kZeroHaddMaxTokens, grp.route_count - off);
                        const std::int8_t* xp[kZeroHaddMaxTokens];
                        const float* xs[kZeroHaddMaxTokens];
                        const std::int32_t* xma[kZeroHaddMaxTokens];
                        float wts[kZeroHaddMaxTokens];
                        float* dsts[kZeroHaddMaxTokens];
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            const std::uint32_t ridx = grp.route_begin + off + k;
                            const auto& rt = t.sorted_routes[ridx];
                            xp[k] = t.x_seq_i8 + static_cast<std::size_t>(rt.token) * H;
                            xs[k] = t.x_seq_scale + static_cast<std::size_t>(rt.token) * H_s;
                            xma[k] = t.x_seq_ma12 + static_cast<std::size_t>(rt.token) * H_s;
                            wts[k] = rt.weight;
                            dsts[k] = t.mid_f32 + static_cast<std::size_t>(ridx) * I;
                        }
                        for (std::uint32_t ni = row_lo; ni < row_hi; ni += 8u) {
                            gemm_mxfp4_zero_hadd_nr8_strip(ex.w1, ni, H, xp, xs, xma, cnt, g_tile);
                            gemm_mxfp4_zero_hadd_nr8_strip(ex.w3, ni, H, xp, xs, xma, cnt, u_tile);
                            for (std::uint32_t k = 0u; k < cnt; ++k) {
                                float* d = dsts[k] + ni;
                                const float wt_k = wts[k];
                                const float* gk = g_tile + k * 8u;
                                const float* uk = u_tile + k * 8u;
                                for (std::uint32_t ri = 0u; ri < 8u; ++ri) {
                                    d[ri] = swiglu_clamped_bf16(gk[ri], uk[ri], t.swiglu_limit, wt_k);
                                }
                            }
                        }
                    }
                    continue;
                }

                for (std::uint32_t off = 0u; off < grp.route_count; off += kMaxBatch) {
                    const std::uint32_t cnt = std::min(kMaxBatch, grp.route_count - off);
                    const std::int8_t* xp[kMaxBatch];
                    const float* xs[kMaxBatch];
                    const std::int32_t* xma[kMaxBatch];
                    float wts[kMaxBatch];
                    float* dsts[kMaxBatch];
                    for (std::uint32_t k = 0u; k < cnt; ++k) {
                        const std::uint32_t ridx = grp.route_begin + off + k;
                        const auto& rt = t.sorted_routes[ridx];
                        xp[k] = t.x_i8 + static_cast<std::size_t>(rt.token) * H;
                        xs[k] = t.x_scale + static_cast<std::size_t>(rt.token) * H_s;
                        xma[k] = t.x_ma12 + static_cast<std::size_t>(rt.token) * H_s;
                        wts[k] = rt.weight;
                        dsts[k] = t.mid_f32 + static_cast<std::size_t>(ridx) * I;
                    }
                    float g_vals[kMaxBatch];
                    float u_vals[kMaxBatch];
                    for (std::uint32_t row = row_lo; row < row_hi; ++row) {
                        dot_2rows_multi(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            xp, xs, xma, cnt, H, g_vals, u_vals);
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            dsts[k][row] = swiglu_clamped_bf16(g_vals[k], u_vals[k], t.swiglu_limit, wts[k]);
                        }
                    }
                }
            }
        } else if (t.phase == 3u) {
            const bool k_ok = ((I % 64u) == 0u);
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const WorkTask& wt = t.tasks[item];
                const auto& grp = t.groups[wt.group_idx];
                const auto& ex = t.experts[grp.expert];
                const std::uint32_t row_lo = wt.row_lo;
                const std::uint32_t row_hi = wt.row_hi;

                if (grp.route_count == 1u) {
                    const std::uint32_t ridx = grp.route_begin;
                    const std::int8_t* xp = t.mid_i8 + static_cast<std::size_t>(ridx) * I;
                    const float* xs = t.mid_scale + static_cast<std::size_t>(ridx) * I_s;
                    const std::int32_t* xma = t.mid_ma12 + static_cast<std::size_t>(ridx) * I_s;
                    float* dst = t.partials + static_cast<std::size_t>(ridx) * H;
                    std::uint32_t row = row_lo;
                    for (; row + 3u < row_hi; row += 4u) {
                        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                        dot_4rows_single(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 2u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 2u) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 3u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 3u) * I_s,
                            xp, xs, xma, I, y0, y1, y2, y3);
                        dst[row] = y0;
                        dst[row + 1u] = y1;
                        dst[row + 2u] = y2;
                        dst[row + 3u] = y3;
                    }
                    for (; row + 1u < row_hi; row += 2u) {
                        float y0 = 0.0f, y1 = 0.0f;
                        const std::int8_t* xps[1] = {xp};
                        const float* xss[1] = {xs};
                        const std::int32_t* xmas[1] = {xma};
                        dot_2rows_multi(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                            xps, xss, xmas, 1u, I, &y0, &y1);
                        dst[row] = y0;
                        dst[row + 1u] = y1;
                    }
                    if (row < row_hi) {
                        float y0 = 0.0f, y1 = 0.0f;
                        const std::int8_t* xps[1] = {xp};
                        const float* xss[1] = {xs};
                        const std::int32_t* xmas[1] = {xma};
                        dot_2rows_multi(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            xps, xss, xmas, 1u, I, &y0, &y1);
                        dst[row] = y0;
                    }
                    continue;
                }

                if (k_ok && grp.route_count >= kZeroHaddMinRoutes && ((row_hi - row_lo) & 7u) == 0u) {
                    alignas(32) float y_tile[kZeroHaddMaxTokens * 8u];
                    for (std::uint32_t off = 0u; off < grp.route_count; off += kZeroHaddMaxTokens) {
                        const std::uint32_t cnt = std::min(kZeroHaddMaxTokens, grp.route_count - off);
                        const std::int8_t* xp[kZeroHaddMaxTokens];
                        const float* xs[kZeroHaddMaxTokens];
                        const std::int32_t* xma[kZeroHaddMaxTokens];
                        float* dsts[kZeroHaddMaxTokens];
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            const std::uint32_t ridx = grp.route_begin + off + k;
                            xp[k] = t.mid_seq_i8 + static_cast<std::size_t>(ridx) * I;
                            xs[k] = t.mid_seq_scale + static_cast<std::size_t>(ridx) * I_s;
                            xma[k] = t.mid_seq_ma12 + static_cast<std::size_t>(ridx) * I_s;
                            dsts[k] = t.partials + static_cast<std::size_t>(ridx) * H;
                        }
                        for (std::uint32_t ni = row_lo; ni < row_hi; ni += 8u) {
                            gemm_mxfp4_zero_hadd_nr8_strip(ex.w2, ni, I, xp, xs, xma, cnt, y_tile);
                            for (std::uint32_t k = 0u; k < cnt; ++k) {
                                std::memcpy(dsts[k] + ni, y_tile + k * 8u, 8u * sizeof(float));
                            }
                        }
                    }
                    continue;
                }

                for (std::uint32_t off = 0u; off < grp.route_count; off += kMaxBatch) {
                    const std::uint32_t cnt = std::min(kMaxBatch, grp.route_count - off);
                    const std::int8_t* xp[kMaxBatch];
                    const float* xs[kMaxBatch];
                    const std::int32_t* xma[kMaxBatch];
                    float* dsts[kMaxBatch];
                    for (std::uint32_t k = 0u; k < cnt; ++k) {
                        const std::uint32_t ridx = grp.route_begin + off + k;
                        xp[k] = t.mid_i8 + static_cast<std::size_t>(ridx) * I;
                        xs[k] = t.mid_scale + static_cast<std::size_t>(ridx) * I_s;
                        xma[k] = t.mid_ma12 + static_cast<std::size_t>(ridx) * I_s;
                        dsts[k] = t.partials + static_cast<std::size_t>(ridx) * H;
                    }
                    float out0[kMaxBatch];
                    float out1[kMaxBatch];
                    std::uint32_t row = row_lo;
                    for (; row + 1u < row_hi; row += 2u) {
                        dot_2rows_multi(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                            xp, xs, xma, cnt, I, out0, out1);
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            dsts[k][row] = out0[k];
                            dsts[k][row + 1u] = out1[k];
                        }
                    }
                    if (row < row_hi) {
                        dot_2rows_multi(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            xp, xs, xma, cnt, I, out0, out1);
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            dsts[k][row] = out0[k];
                        }
                    }
                }
            }
        } else if (t.phase == 4u) {
            for (;;) {
                const std::uint32_t tok = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (tok >= t.total_items) break;
                quantize_bf16_row(
                    t.input_bf16 + static_cast<std::size_t>(tok) * H,
                    t.quant_s64 ? (t.x_i8 + static_cast<std::size_t>(tok) * H) : nullptr,
                    t.quant_s64 ? (t.x_scale + static_cast<std::size_t>(tok) * H_s) : nullptr,
                    t.quant_s64 ? (t.x_ma12 + static_cast<std::size_t>(tok) * H_s) : nullptr,
                    t.quant_seq ? (t.x_seq_i8 + static_cast<std::size_t>(tok) * H) : nullptr,
                    t.quant_seq ? (t.x_seq_scale + static_cast<std::size_t>(tok) * H_s) : nullptr,
                    t.quant_seq ? (t.x_seq_ma12 + static_cast<std::size_t>(tok) * H_s) : nullptr,
                    H, t.quant_s64, t.quant_seq);
            }
        } else if (t.phase == 5u) {
            for (;;) {
                const std::uint32_t r = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (r >= t.total_items) break;
                quantize_f32_row(
                    t.mid_f32 + static_cast<std::size_t>(r) * I,
                    t.quant_s64 ? (t.mid_i8 + static_cast<std::size_t>(r) * I) : nullptr,
                    t.quant_s64 ? (t.mid_scale + static_cast<std::size_t>(r) * I_s) : nullptr,
                    t.quant_s64 ? (t.mid_ma12 + static_cast<std::size_t>(r) * I_s) : nullptr,
                    t.quant_seq ? (t.mid_seq_i8 + static_cast<std::size_t>(r) * I) : nullptr,
                    t.quant_seq ? (t.mid_seq_scale + static_cast<std::size_t>(r) * I_s) : nullptr,
                    t.quant_seq ? (t.mid_seq_ma12 + static_cast<std::size_t>(r) * I_s) : nullptr,
                    I, t.quant_s64, t.quant_seq);
            }
        } else {
            for (;;) {
                const std::uint32_t tok = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (tok >= t.total_items) break;
                const std::uint32_t r0 = t.tok_route_offsets[tok];
                const std::uint32_t r1 = t.tok_route_offsets[tok + 1u];
                float* dst = t.output_f32 + static_cast<std::size_t>(tok) * H;
                for (std::uint32_t k = r0; k < r1; ++k) {
                    const float* pr = t.partials + static_cast<std::size_t>(t.tok_route_list[k]) * H;
                    std::uint32_t c = 0u;
                    for (; c + 8u <= H; c += 8u) {
                        const __m256 a = _mm256_loadu_ps(dst + c);
                        const __m256 b = _mm256_loadu_ps(pr + c);
                        _mm256_storeu_ps(dst + c, _mm256_add_ps(a, b));
                    }
                    for (; c < H; ++c) {
                        dst[c] += pr[c];
                    }
                }
            }
        }
    }

    void worker_loop(std::uint32_t tid) {
        std::uint64_t seen = 0u;
        for (;;) {
            std::uint32_t spins = 0u;
            while (epoch.load(std::memory_order_acquire) == seen) {
                if (spins < 131072u) {
                    _mm_pause();
                    ++spins;
                } else {
                    sleeping_workers.fetch_add(1u, std::memory_order_acq_rel);
                    if (epoch.load(std::memory_order_acquire) == seen) {
                        epoch.wait(seen, std::memory_order_acquire);
                    }
                    sleeping_workers.fetch_sub(1u, std::memory_order_acq_rel);
                    spins = 0u;
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen = epoch.load(std::memory_order_acquire);
            run_chunk(tid);
            done_count.fetch_add(1u, std::memory_order_release);
        }
    }

    void dispatch(std::uint32_t phase, std::uint32_t total_items) {
        task.phase = phase;
        task.total_items = total_items;
        task.next_item.store(0u, std::memory_order_relaxed);
        if (n_threads > 1u && total_items > 1u) {
            done_count.store(0u, std::memory_order_relaxed);
            epoch.fetch_add(1u, std::memory_order_acq_rel);
            if (sleeping_workers.load(std::memory_order_acquire) > 0u) {
                epoch.notify_all();
            }
        }
        run_chunk(0u);
        if (n_threads > 1u && total_items > 1u) {
            const std::uint32_t target = n_threads - 1u;
            while (done_count.load(std::memory_order_acquire) < target) {
                _mm_pause();
            }
        }
    }
};

CpuMxfp4Moe::CpuMxfp4Moe(std::uint32_t threads) : impl_(std::make_unique<Impl>(threads)) {}
CpuMxfp4Moe::~CpuMxfp4Moe() = default;

std::uint32_t CpuMxfp4Moe::threads() const noexcept {
    return impl_->n_threads;
}

Status CpuMxfp4Moe::run(const HostMxfp4Expert* experts, std::uint32_t expert_count,
                        const CpuMoeRoute* routes, std::uint32_t route_count,
                        const std::uint16_t* input_bf16, std::uint32_t tokens,
                        std::uint32_t hidden_size, std::uint32_t inter_size,
                        float swiglu_limit, float* output_f32) {
    if (route_count == 0u) {
        return Status::make_ok();
    }
    if ((hidden_size % 32u) != 0u || (inter_size % 32u) != 0u) {
        return Status::invalid_argument("deepseek41 cpu moe: hidden/inter must be multiples of 32", __FILE__, __LINE__);
    }
    for (std::uint32_t r = 0; r < route_count; ++r) {
        if (routes[r].expert >= expert_count || routes[r].token >= tokens ||
            experts[routes[r].expert].w1.codes == nullptr) {
            return Status::invalid_argument("deepseek41 cpu moe: invalid route or unmapped expert", __FILE__, __LINE__);
        }
    }

    auto& im = *impl_;
    const std::size_t H = hidden_size;
    const std::size_t I = inter_size;
    const std::size_t H_s = H >> 5;
    const std::size_t I_s = I >> 5;

    im.sorted_routes.assign(routes, routes + route_count);
    std::sort(im.sorted_routes.begin(), im.sorted_routes.end(),
              [](const CpuMoeRoute& a, const CpuMoeRoute& b) {
                  return a.expert != b.expert ? (a.expert < b.expert) : (a.token < b.token);
              });
    im.groups.clear();
    bool all_single = true;
    bool any_lt_zh = false;
    bool any_ge_zh = false;
    for (std::uint32_t i = 0u; i < route_count;) {
        std::uint32_t j = i + 1u;
        while (j < route_count && im.sorted_routes[j].expert == im.sorted_routes[i].expert) ++j;
        const std::uint32_t cnt = j - i;
        if (cnt != 1u) all_single = false;
        if (cnt < kZeroHaddMinRoutes) any_lt_zh = true;
        else any_ge_zh = true;
        im.groups.push_back(ExpertGroup{im.sorted_routes[i].expert, i, cnt});
        i = j;
    }

    if (im.groups.size() > 1u) {
        std::sort(im.groups.begin(), im.groups.end(),
                  [](const ExpertGroup& a, const ExpertGroup& b) {
                      return a.route_count != b.route_count ? (a.route_count > b.route_count)
                                                            : (a.expert < b.expert);
                  });
    }

    const bool h_nr8_ok = ((hidden_size % 64u) == 0u) && ((inter_size % 8u) == 0u);
    const bool i_nr8_ok = ((inter_size % 64u) == 0u) && ((hidden_size % 8u) == 0u);
    const bool need_x_seq = any_ge_zh && h_nr8_ok;
    const bool need_x_s64 = any_lt_zh || !h_nr8_ok;
    const bool need_mid_seq = any_ge_zh && i_nr8_ok;
    const bool need_mid_s64 = any_lt_zh || !i_nr8_ok;

    if (need_x_s64) {
        if (im.x_i8_buf.size() < tokens * H) im.x_i8_buf.resize(tokens * H);
        if (im.x_scale_buf.size() < tokens * H_s) im.x_scale_buf.resize(tokens * H_s);
        if (im.x_ma12_buf.size() < tokens * H_s) im.x_ma12_buf.resize(tokens * H_s);
    }
    if (need_x_seq) {
        if (im.x_seq_i8_buf.size() < tokens * H) im.x_seq_i8_buf.resize(tokens * H);
        if (im.x_seq_scale_buf.size() < tokens * H_s) im.x_seq_scale_buf.resize(tokens * H_s);
        if (im.x_seq_ma12_buf.size() < tokens * H_s) im.x_seq_ma12_buf.resize(tokens * H_s);
    }
    if (im.mid_f32_buf.size() < route_count * I) im.mid_f32_buf.resize(route_count * I);
    if (need_mid_s64) {
        if (im.mid_i8_buf.size() < route_count * I) im.mid_i8_buf.resize(route_count * I);
        if (im.mid_scale_buf.size() < route_count * I_s) im.mid_scale_buf.resize(route_count * I_s);
        if (im.mid_ma12_buf.size() < route_count * I_s) im.mid_ma12_buf.resize(route_count * I_s);
    }
    if (need_mid_seq) {
        if (im.mid_seq_i8_buf.size() < route_count * I) im.mid_seq_i8_buf.resize(route_count * I);
        if (im.mid_seq_scale_buf.size() < route_count * I_s) im.mid_seq_scale_buf.resize(route_count * I_s);
        if (im.mid_seq_ma12_buf.size() < route_count * I_s) im.mid_seq_ma12_buf.resize(route_count * I_s);
    }
    if (im.partials_buf.size() < route_count * H) im.partials_buf.resize(route_count * H);

    im.task.experts = experts;
    im.task.sorted_routes = im.sorted_routes.data();
    im.task.groups = im.groups.data();
    im.task.group_count = static_cast<std::uint32_t>(im.groups.size());
    im.task.input_bf16 = input_bf16;
    im.task.x_i8 = im.x_i8_buf.data();
    im.task.x_scale = im.x_scale_buf.data();
    im.task.x_ma12 = im.x_ma12_buf.data();
    im.task.x_seq_i8 = im.x_seq_i8_buf.data();
    im.task.x_seq_scale = im.x_seq_scale_buf.data();
    im.task.x_seq_ma12 = im.x_seq_ma12_buf.data();
    im.task.mid_f32 = im.mid_f32_buf.data();
    im.task.mid_i8 = im.mid_i8_buf.data();
    im.task.mid_scale = im.mid_scale_buf.data();
    im.task.mid_ma12 = im.mid_ma12_buf.data();
    im.task.mid_seq_i8 = im.mid_seq_i8_buf.data();
    im.task.mid_seq_scale = im.mid_seq_scale_buf.data();
    im.task.mid_seq_ma12 = im.mid_seq_ma12_buf.data();
    im.task.partials = im.partials_buf.data();
    im.task.output_f32 = output_f32;
    im.task.tokens = tokens;
    im.task.hidden_size = hidden_size;
    im.task.inter_size = inter_size;
    im.task.swiglu_limit = swiglu_limit;

    if (tokens >= 8u && im.n_threads > 1u) {
        im.task.quant_s64 = need_x_s64;
        im.task.quant_seq = need_x_seq;
        im.dispatch(4u, tokens);
    } else {
        for (std::uint32_t tok = 0u; tok < tokens; ++tok) {
            quantize_bf16_row(
                input_bf16 + tok * H,
                need_x_s64 ? (im.x_i8_buf.data() + tok * H) : nullptr,
                need_x_s64 ? (im.x_scale_buf.data() + tok * H_s) : nullptr,
                need_x_s64 ? (im.x_ma12_buf.data() + tok * H_s) : nullptr,
                need_x_seq ? (im.x_seq_i8_buf.data() + tok * H) : nullptr,
                need_x_seq ? (im.x_seq_scale_buf.data() + tok * H_s) : nullptr,
                need_x_seq ? (im.x_seq_ma12_buf.data() + tok * H_s) : nullptr,
                hidden_size, need_x_s64, need_x_seq);
        }
    }

    if (all_single) {
        const std::uint32_t b0 = choose_base_block(inter_size, im.groups.size(), im.n_threads, 64u, 256u);
        build_tasks_with_tail_split(im.groups, inter_size, b0, 8u, im.n_threads, true, im.work_tasks);
        im.task.tasks = im.work_tasks.data();
        im.dispatch(0u, static_cast<std::uint32_t>(im.work_tasks.size()));
    } else {
        const std::uint32_t b2 = choose_base_block(inter_size, im.groups.size(), im.n_threads, 32u, 256u);
        build_tasks_with_tail_split(im.groups, inter_size, b2, 8u, im.n_threads, true, im.work_tasks);
        im.task.tasks = im.work_tasks.data();
        im.dispatch(2u, static_cast<std::uint32_t>(im.work_tasks.size()));
    }

    if (route_count >= 16u && im.n_threads > 1u) {
        im.task.quant_s64 = need_mid_s64;
        im.task.quant_seq = need_mid_seq;
        im.dispatch(5u, route_count);
    } else {
        for (std::uint32_t r = 0u; r < route_count; ++r) {
            quantize_f32_row(
                im.mid_f32_buf.data() + r * I,
                need_mid_s64 ? (im.mid_i8_buf.data() + r * I) : nullptr,
                need_mid_s64 ? (im.mid_scale_buf.data() + r * I_s) : nullptr,
                need_mid_s64 ? (im.mid_ma12_buf.data() + r * I_s) : nullptr,
                need_mid_seq ? (im.mid_seq_i8_buf.data() + r * I) : nullptr,
                need_mid_seq ? (im.mid_seq_scale_buf.data() + r * I_s) : nullptr,
                need_mid_seq ? (im.mid_seq_ma12_buf.data() + r * I_s) : nullptr,
                inter_size, need_mid_s64, need_mid_seq);
        }
    }

    if (all_single) {
        const std::uint32_t b1 = choose_base_block(hidden_size, im.groups.size(), im.n_threads, 128u, 512u);
        build_tasks_with_tail_split(im.groups, hidden_size, b1, 8u, im.n_threads, false, im.work_tasks);
        im.task.tasks = im.work_tasks.data();
        im.dispatch(1u, static_cast<std::uint32_t>(im.work_tasks.size()));
    } else {
        const std::uint32_t b3 = choose_base_block(hidden_size, im.groups.size(), im.n_threads, 64u, 512u);
        build_tasks_with_tail_split(im.groups, hidden_size, b3, 8u, im.n_threads, false, im.work_tasks);
        im.task.tasks = im.work_tasks.data();
        im.dispatch(3u, static_cast<std::uint32_t>(im.work_tasks.size()));
    }

    if (tokens >= 8u && im.n_threads > 1u) {
        im.tok_route_counts.assign(tokens, 0u);
        for (std::uint32_t r = 0u; r < route_count; ++r) {
            ++im.tok_route_counts[im.sorted_routes[r].token];
        }
        im.tok_route_offsets.resize(tokens + 1u);
        im.tok_route_offsets[0] = 0u;
        for (std::uint32_t tok = 0u; tok < tokens; ++tok) {
            im.tok_route_offsets[tok + 1u] = im.tok_route_offsets[tok] + im.tok_route_counts[tok];
        }
        im.tok_route_cursor.assign(im.tok_route_offsets.begin(), im.tok_route_offsets.begin() + tokens);
        im.tok_route_list.resize(route_count);
        for (std::uint32_t r = 0u; r < route_count; ++r) {
            const std::uint32_t tok = im.sorted_routes[r].token;
            im.tok_route_list[im.tok_route_cursor[tok]++] = r;
        }
        im.task.tok_route_offsets = im.tok_route_offsets.data();
        im.task.tok_route_list = im.tok_route_list.data();
        im.dispatch(6u, tokens);
    } else {
        for (std::uint32_t r = 0u; r < route_count; ++r) {
            const float* pr = im.partials_buf.data() + r * H;
            float* dst = output_f32 + static_cast<std::size_t>(im.sorted_routes[r].token) * H;
            std::uint32_t c = 0u;
            for (; c + 8u <= hidden_size; c += 8u) {
                const __m256 a = _mm256_loadu_ps(dst + c);
                const __m256 b = _mm256_loadu_ps(pr + c);
                _mm256_storeu_ps(dst + c, _mm256_add_ps(a, b));
            }
            for (; c < hidden_size; ++c) {
                dst[c] += pr[c];
            }
        }
    }
    return Status::make_ok();
}

}
