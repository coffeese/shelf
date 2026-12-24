#include <shelf/models/deepseek41/cpu_mxfp4_moe.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace shelf::deepseek41 {
namespace {

struct alignas(8) ActBlockMeta {
    float scale;
    std::int32_t neg_ma12;
};

constexpr float kActQuantMax = 85.0f;
constexpr float kActQuantInvMax = 1.0f / 85.0f;
constexpr int kActQuantLim = 85;
constexpr std::uint32_t kZeroHaddKTile = 2048u;
constexpr std::uint32_t kZeroHaddMinRoutes = 4u;
constexpr std::uint32_t kMaxBatch = 8u;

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

inline __m256 round_f32_to_bf16_avx2(__m256 x) noexcept {
    const __m256i bits = _mm256_castps_si256(x);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i is_special = _mm256_cmpeq_epi32(_mm256_and_si256(bits, exp_mask), exp_mask);
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i inc = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), odd);
    const __m256i rounded = _mm256_and_si256(
        _mm256_add_epi32(bits, inc), _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm256_castsi256_ps(_mm256_blendv_epi8(rounded, bits, is_special));
}

inline __m256 exp_f32_avx2(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(-87.3f);
    const __m256 hi = _mm256_set1_ps(88.3f);
    x = _mm256_min_ps(hi, _mm256_max_ps(lo, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 fx = _mm256_round_ps(
        _mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 t = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
    __m256 y = _mm256_set1_ps(0.008333334f);
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.041666668f));
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.16666667f));
    y = _mm256_fmadd_ps(y, t, half);
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(1.0f));
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(1.0f));
    const __m256i k = _mm256_cvtps_epi32(fx);
    const __m256 pow2k = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(y, pow2k);
}

inline __m256 swiglu_clamped_bf16_avx2(__m256 g, __m256 u, float limit, __m256 vwt) noexcept {
    __m256 gate = round_f32_to_bf16_avx2(g);
    __m256 up = round_f32_to_bf16_avx2(u);
    if (limit > 0.0f) {
        const __m256 vlim = _mm256_set1_ps(limit);
        const __m256 vnlim = _mm256_set1_ps(-limit);
        up = _mm256_min_ps(vlim, _mm256_max_ps(vnlim, up));
        gate = _mm256_min_ps(vlim, gate);
    }
    const __m256 neg_g = _mm256_sub_ps(_mm256_setzero_ps(), gate);
    const __m256 ex = exp_f32_avx2(neg_g);
    __m256 sg = _mm256_div_ps(gate, _mm256_add_ps(_mm256_set1_ps(1.0f), ex));
    const __m256 underflow = _mm256_cmp_ps(neg_g, _mm256_set1_ps(88.0f), _CMP_GT_OQ);
    sg = _mm256_andnot_ps(underflow, sg);
    return round_f32_to_bf16_avx2(_mm256_mul_ps(_mm256_mul_ps(sg, up), vwt));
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
    __m256 v0, __m256 v1, __m256 v2, __m256 v3, ActBlockMeta& out_meta,
    __m256i& i0, __m256i& i1, __m256i& i2, __m256i& i3) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 a01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    const __m256 a23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    const float amax = hmax256_ps(_mm256_max_ps(a01, a23));
    if (!(amax > 0.0f)) {
        out_meta.scale = 0.0f;
        out_meta.neg_ma12 = 0;
        i0 = _mm256_setzero_si256();
        i1 = _mm256_setzero_si256();
        i2 = _mm256_setzero_si256();
        i3 = _mm256_setzero_si256();
        return;
    }
    const float sc = amax * kActQuantInvMax;
    out_meta.scale = sc;
    const __m256 vinv = _mm256_set1_ps(kActQuantMax / amax);
    const __m256i lo_lim = _mm256_set1_epi32(-kActQuantLim);
    const __m256i hi_lim = _mm256_set1_epi32(kActQuantLim);

    i0 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv))));
    i1 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv))));
    i2 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv))));
    i3 = _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv))));

    const __m256i s32 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    out_meta.neg_ma12 = -12 * hsum256_epi32(s32);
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

inline __m256 load_bf16_8(const std::uint16_t* s) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s))), 16));
}

inline void quantize_f32_block64_s64(const float* src64, std::int8_t* dst64, ActBlockMeta* meta2) noexcept {
    __m256i i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b;
    quantize_f32_block32_i(
        _mm256_loadu_ps(src64), _mm256_loadu_ps(src64 + 8),
        _mm256_loadu_ps(src64 + 16), _mm256_loadu_ps(src64 + 24),
        meta2[0], i0a, i1a, i2a, i3a);
    quantize_f32_block32_i(
        _mm256_loadu_ps(src64 + 32), _mm256_loadu_ps(src64 + 40),
        _mm256_loadu_ps(src64 + 48), _mm256_loadu_ps(src64 + 56),
        meta2[1], i0b, i1b, i2b, i3b);
    const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
    const __m256i d1 = pack_block32_deint(i0b, i1b, i2b, i3b);
    const __m256i ev = _mm256_permute2x128_si256(d0, d1, 0x20);
    const __m256i od = _mm256_permute2x128_si256(d0, d1, 0x31);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), ev);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32u), od);
}

void quantize_bf16_row_s64(const std::uint16_t* src, std::int8_t* dst,
                           ActBlockMeta* meta, std::uint32_t k) noexcept {
    const std::uint32_t blocks = k >> 5;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const std::uint16_t* s0 = src + (b << 5);
        const std::uint16_t* s1 = s0 + 32u;
        __m256i i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b;
        quantize_f32_block32_i(
            load_bf16_8(s0), load_bf16_8(s0 + 8), load_bf16_8(s0 + 16), load_bf16_8(s0 + 24),
            meta[b], i0a, i1a, i2a, i3a);
        quantize_f32_block32_i(
            load_bf16_8(s1), load_bf16_8(s1 + 8), load_bf16_8(s1 + 16), load_bf16_8(s1 + 24),
            meta[b + 1u], i0b, i1b, i2b, i3b);
        const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
        const __m256i d1 = pack_block32_deint(i0b, i1b, i2b, i3b);
        const __m256i ev = _mm256_permute2x128_si256(d0, d1, 0x20);
        const __m256i od = _mm256_permute2x128_si256(d0, d1, 0x31);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (b << 5)), ev);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (b << 5) + 32u), od);
    }
    if (b < blocks) {
        const std::uint16_t* s0 = src + (b << 5);
        __m256i i0a, i1a, i2a, i3a;
        quantize_f32_block32_i(
            load_bf16_8(s0), load_bf16_8(s0 + 8), load_bf16_8(s0 + 16), load_bf16_8(s0 + 24),
            meta[b], i0a, i1a, i2a, i3a);
        const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (b << 5)), d0);
    }
}

void quantize_f32_row_s64(const float* src, std::int8_t* dst,
                          ActBlockMeta* meta, std::uint32_t k) noexcept {
    const std::uint32_t blocks = k >> 5;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        quantize_f32_block64_s64(src + (b << 5), dst + (b << 5), meta + b);
    }
    if (b < blocks) {
        const float* s0 = src + (b << 5);
        __m256i i0a, i1a, i2a, i3a;
        quantize_f32_block32_i(
            _mm256_loadu_ps(s0), _mm256_loadu_ps(s0 + 8),
            _mm256_loadu_ps(s0 + 16), _mm256_loadu_ps(s0 + 24),
            meta[b], i0a, i1a, i2a, i3a);
        const __m256i d0 = pack_block32_deint(i0a, i1a, i2a, i3a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (b << 5)), d0);
    }
}

inline __m256 dot64_u24_acc(const std::uint8_t* w_ptr, float sc0, float sc1,
                            __m256i x_ev, __m256i x_od, __m256i v_neg_ma12,
                            __m256i mask0f, __m256i u24_lut, __m256i ones16, __m256 acc) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr));
    const __m256i lo_nib = _mm256_and_si256(raw, mask0f);
    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);

    const __m256i wu_lo = _mm256_shuffle_epi8(u24_lut, lo_nib);
    const __m256i p16_lo = _mm256_maddubs_epi16(wu_lo, x_ev);

    const __m256i wu_hi = _mm256_shuffle_epi8(u24_lut, hi_nib);
    const __m256i p16_hi = _mm256_maddubs_epi16(wu_hi, x_od);

    const __m256i p32 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_add_epi16(p16_lo, p16_hi), ones16), v_neg_ma12);
    const __m256 vsc = _mm256_set_m128(_mm_set1_ps(sc1), _mm_set1_ps(sc0));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vsc, acc);
}

inline __m256 dot32_tail_u24_acc(const std::uint8_t* w_ptr, float sc, __m256i xv, __m256i v_neg_ma12,
                                 __m256i mask0f, __m256i u24_lut, __m256i ones16, __m256 acc) noexcept {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_ptr));
    const __m128i hi_raw = _mm_srli_epi16(packed, 4);
    const __m256i nib = _mm256_and_si256(
        _mm256_inserti128_si256(_mm256_castsi128_si256(packed), hi_raw, 1), mask0f);
    const __m256i wu = _mm256_shuffle_epi8(u24_lut, nib);
    const __m256i p16 = _mm256_maddubs_epi16(wu, xv);
    const __m256i p32 = _mm256_add_epi32(_mm256_madd_epi16(p16, ones16), v_neg_ma12);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), acc);
}

void dot_4rows_single(const std::uint8_t* w0_c, const std::uint8_t* w0_s,
                      const std::uint8_t* w1_c, const std::uint8_t* w1_s,
                      const std::uint8_t* w2_c, const std::uint8_t* w2_s,
                      const std::uint8_t* w3_c, const std::uint8_t* w3_s,
                      const std::int8_t* x, const ActBlockMeta* x_meta,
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
        const __m256i v_neg_ma12 = _mm256_setr_epi32(
            x_meta[b].neg_ma12, 0, 0, 0, x_meta[b + 1u].neg_ma12, 0, 0, 0);
        const float sx0 = x_meta[b].scale;
        const float sx1 = x_meta[b + 1u].scale;
        acc0 = dot64_u24_acc(w0_c + woff, sx0 * kHalfE8m0.v[w0_s[b]], sx1 * kHalfE8m0.v[w0_s[b + 1u]],
                             x_ev, x_od, v_neg_ma12, mask0f, u24_lut, ones16, acc0);
        acc1 = dot64_u24_acc(w1_c + woff, sx0 * kHalfE8m0.v[w1_s[b]], sx1 * kHalfE8m0.v[w1_s[b + 1u]],
                             x_ev, x_od, v_neg_ma12, mask0f, u24_lut, ones16, acc1);
        acc2 = dot64_u24_acc(w2_c + woff, sx0 * kHalfE8m0.v[w2_s[b]], sx1 * kHalfE8m0.v[w2_s[b + 1u]],
                             x_ev, x_od, v_neg_ma12, mask0f, u24_lut, ones16, acc2);
        acc3 = dot64_u24_acc(w3_c + woff, sx0 * kHalfE8m0.v[w3_s[b]], sx1 * kHalfE8m0.v[w3_s[b + 1u]],
                             x_ev, x_od, v_neg_ma12, mask0f, u24_lut, ones16, acc3);
    }
    if (b < blocks) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + xoff));
        const __m256i v_neg_ma12 = _mm256_setr_epi32(x_meta[b].neg_ma12, 0, 0, 0, 0, 0, 0, 0);
        const float sx = x_meta[b].scale;
        acc0 = dot32_tail_u24_acc(w0_c + woff, sx * kHalfE8m0.v[w0_s[b]], xv, v_neg_ma12, mask0f, u24_lut, ones16, acc0);
        acc1 = dot32_tail_u24_acc(w1_c + woff, sx * kHalfE8m0.v[w1_s[b]], xv, v_neg_ma12, mask0f, u24_lut, ones16, acc1);
        acc2 = dot32_tail_u24_acc(w2_c + woff, sx * kHalfE8m0.v[w2_s[b]], xv, v_neg_ma12, mask0f, u24_lut, ones16, acc2);
        acc3 = dot32_tail_u24_acc(w3_c + woff, sx * kHalfE8m0.v[w3_s[b]], xv, v_neg_ma12, mask0f, u24_lut, ones16, acc3);
    }

    r0 = hsum256_ps(acc0);
    r1 = hsum256_ps(acc1);
    r2 = hsum256_ps(acc2);
    r3 = hsum256_ps(acc3);
}

inline __m256 dot64_preunpacked_mem(__m256i wu_lo, __m256i wu_hi, float sw0, float sw1,
                                    const std::int8_t* x_ptr, const ActBlockMeta* m_ptr,
                                    __m256i ones16, __m256 acc) noexcept {
    const __m256i x_ev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptr));
    const __m256i x_od = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptr + 32u));
    const __m256i p16 = _mm256_add_epi16(
        _mm256_maddubs_epi16(wu_lo, x_ev),
        _mm256_maddubs_epi16(wu_hi, x_od));
    const __m256i v_neg_ma12 = _mm256_setr_epi32(
        m_ptr[0].neg_ma12, 0, 0, 0, m_ptr[1].neg_ma12, 0, 0, 0);
    const __m256i p32 = _mm256_add_epi32(_mm256_madd_epi16(p16, ones16), v_neg_ma12);
    const __m256 vsc = _mm256_set_m128(
        _mm_set1_ps(m_ptr[1].scale * sw1), _mm_set1_ps(m_ptr[0].scale * sw0));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vsc, acc);
}

void dot_1row_m2(const std::uint8_t* w_c, const std::uint8_t* w_s,
                 const std::int8_t* x_panel, const ActBlockMeta* meta_panel,
                 std::uint32_t k, float* out) noexcept {
    const std::uint32_t k_s = k >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i u24_lut = broadcast_u24_lut();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const std::int8_t* x0 = x_panel;
    const std::int8_t* x1 = x_panel + k;
    const ActBlockMeta* m0 = meta_panel;
    const ActBlockMeta* m1 = meta_panel + k_s;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    const std::uint32_t blocks = k_s;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        if ((b & 2u) == 0u && b + 32u < blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(w_c + woff + 512u), _MM_HINT_T0);
        }
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_c + woff));
        const __m256i wu_lo = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(raw, mask0f));
        const __m256i wu_hi = _mm256_shuffle_epi8(
            u24_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
        const float sw0 = kHalfE8m0.v[w_s[b]];
        const float sw1 = kHalfE8m0.v[w_s[b + 1u]];
        acc0 = dot64_preunpacked_mem(wu_lo, wu_hi, sw0, sw1, x0 + xoff, m0 + b, ones16, acc0);
        acc1 = dot64_preunpacked_mem(wu_lo, wu_hi, sw0, sw1, x1 + xoff, m1 + b, ones16, acc1);
    }
    if (b < blocks) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        const __m256i x0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + xoff));
        const __m256i x1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + xoff));
        const __m256i nm0 = _mm256_setr_epi32(m0[b].neg_ma12, 0, 0, 0, 0, 0, 0, 0);
        const __m256i nm1 = _mm256_setr_epi32(m1[b].neg_ma12, 0, 0, 0, 0, 0, 0, 0);
        const float sw = kHalfE8m0.v[w_s[b]];
        acc0 = dot32_tail_u24_acc(w_c + woff, m0[b].scale * sw, x0v, nm0, mask0f, u24_lut, ones16, acc0);
        acc1 = dot32_tail_u24_acc(w_c + woff, m1[b].scale * sw, x1v, nm1, mask0f, u24_lut, ones16, acc1);
    }

    out[0] = hsum256_ps(acc0);
    out[1] = hsum256_ps(acc1);
}

void dot_1row_m3(const std::uint8_t* w_c, const std::uint8_t* w_s,
                 const std::int8_t* x_panel, const ActBlockMeta* meta_panel,
                 std::uint32_t k, float* out) noexcept {
    const std::uint32_t k_s = k >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i u24_lut = broadcast_u24_lut();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const std::int8_t* x0 = x_panel;
    const std::int8_t* x1 = x_panel + k;
    const std::int8_t* x2 = x_panel + static_cast<std::size_t>(k) * 2u;
    const ActBlockMeta* m0 = meta_panel;
    const ActBlockMeta* m1 = meta_panel + k_s;
    const ActBlockMeta* m2 = meta_panel + static_cast<std::size_t>(k_s) * 2u;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();

    const std::uint32_t blocks = k_s;
    std::uint32_t b = 0u;
    for (; b + 1u < blocks; b += 2u) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        if ((b & 2u) == 0u && b + 32u < blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(w_c + woff + 512u), _MM_HINT_T0);
        }
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_c + woff));
        const __m256i wu_lo = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(raw, mask0f));
        const __m256i wu_hi = _mm256_shuffle_epi8(
            u24_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
        const float sw0 = kHalfE8m0.v[w_s[b]];
        const float sw1 = kHalfE8m0.v[w_s[b + 1u]];
        acc0 = dot64_preunpacked_mem(wu_lo, wu_hi, sw0, sw1, x0 + xoff, m0 + b, ones16, acc0);
        acc1 = dot64_preunpacked_mem(wu_lo, wu_hi, sw0, sw1, x1 + xoff, m1 + b, ones16, acc1);
        acc2 = dot64_preunpacked_mem(wu_lo, wu_hi, sw0, sw1, x2 + xoff, m2 + b, ones16, acc2);
    }
    if (b < blocks) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        const __m256i x0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + xoff));
        const __m256i x1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + xoff));
        const __m256i x2v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + xoff));
        const __m256i nm0 = _mm256_setr_epi32(m0[b].neg_ma12, 0, 0, 0, 0, 0, 0, 0);
        const __m256i nm1 = _mm256_setr_epi32(m1[b].neg_ma12, 0, 0, 0, 0, 0, 0, 0);
        const __m256i nm2 = _mm256_setr_epi32(m2[b].neg_ma12, 0, 0, 0, 0, 0, 0, 0);
        const float sw = kHalfE8m0.v[w_s[b]];
        acc0 = dot32_tail_u24_acc(w_c + woff, m0[b].scale * sw, x0v, nm0, mask0f, u24_lut, ones16, acc0);
        acc1 = dot32_tail_u24_acc(w_c + woff, m1[b].scale * sw, x1v, nm1, mask0f, u24_lut, ones16, acc1);
        acc2 = dot32_tail_u24_acc(w_c + woff, m2[b].scale * sw, x2v, nm2, mask0f, u24_lut, ones16, acc2);
    }

    out[0] = hsum256_ps(acc0);
    out[1] = hsum256_ps(acc1);
    out[2] = hsum256_ps(acc2);
}

inline __m256 dot64_preunpacked(__m256i wu_lo, __m256i wu_hi, float sw0, float sw1,
                                const __m256i& x_ev, const __m256i& x_od,
                                const ActBlockMeta& mb0, const ActBlockMeta& mb1,
                                __m256i ones16, __m256 acc) noexcept {
    const __m256i p16 = _mm256_add_epi16(
        _mm256_maddubs_epi16(wu_lo, x_ev),
        _mm256_maddubs_epi16(wu_hi, x_od));
    const __m256i v_neg_ma12 = _mm256_setr_epi32(mb0.neg_ma12, 0, 0, 0, mb1.neg_ma12, 0, 0, 0);
    const __m256i p32 = _mm256_add_epi32(_mm256_madd_epi16(p16, ones16), v_neg_ma12);
    const __m256 vsc = _mm256_set_m128(_mm_set1_ps(mb1.scale * sw1), _mm_set1_ps(mb0.scale * sw0));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vsc, acc);
}

void dot_2rows_multi_fallback(
    const std::uint8_t* w0_c, const std::uint8_t* w0_s,
    const std::uint8_t* w1_c, const std::uint8_t* w1_s,
    const std::int8_t* x_panel, const ActBlockMeta* meta_panel,
    std::uint32_t g_cnt, std::uint32_t k, float* out0, float* out1) noexcept {
    const std::uint32_t k_s = k >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i u24_lut = broadcast_u24_lut();
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc0[kMaxBatch];
    __m256 acc1[kMaxBatch];
    for (std::uint32_t t = 0u; t < g_cnt; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }

    const std::uint32_t blocks = k_s;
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
        const __m256i wu0_hi = _mm256_shuffle_epi8(
            u24_lut, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f));
        const __m256i wu1_lo = _mm256_shuffle_epi8(u24_lut, _mm256_and_si256(raw1, mask0f));
        const __m256i wu1_hi = _mm256_shuffle_epi8(
            u24_lut, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f));

        const float sw0_a = kHalfE8m0.v[w0_s[b]];
        const float sw0_b = kHalfE8m0.v[w0_s[b + 1u]];
        const float sw1_a = kHalfE8m0.v[w1_s[b]];
        const float sw1_b = kHalfE8m0.v[w1_s[b + 1u]];

        for (std::uint32_t t = 0u; t < g_cnt; ++t) {
            const std::int8_t* xt = x_panel + static_cast<std::size_t>(t) * k + xoff;
            const ActBlockMeta* mt = meta_panel + static_cast<std::size_t>(t) * k_s + b;
            const __m256i x_ev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt));
            const __m256i x_od = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + 32u));
            acc0[t] = dot64_preunpacked(wu0_lo, wu0_hi, sw0_a, sw0_b, x_ev, x_od, mt[0], mt[1], ones16, acc0[t]);
            acc1[t] = dot64_preunpacked(wu1_lo, wu1_hi, sw1_a, sw1_b, x_ev, x_od, mt[0], mt[1], ones16, acc1[t]);
        }
    }
    if (b < blocks) {
        const std::size_t woff = static_cast<std::size_t>(b) << 4;
        const std::size_t xoff = static_cast<std::size_t>(b) << 5;
        const float sw0 = kHalfE8m0.v[w0_s[b]];
        const float sw1 = kHalfE8m0.v[w1_s[b]];
        for (std::uint32_t t = 0u; t < g_cnt; ++t) {
            const std::int8_t* xt = x_panel + static_cast<std::size_t>(t) * k + xoff;
            const ActBlockMeta& mt = meta_panel[static_cast<std::size_t>(t) * k_s + b];
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt));
            const __m256i v_neg_ma12 = _mm256_setr_epi32(mt.neg_ma12, 0, 0, 0, 0, 0, 0, 0);
            acc0[t] = dot32_tail_u24_acc(
                w0_c + woff, mt.scale * sw0, xv, v_neg_ma12, mask0f, u24_lut, ones16, acc0[t]);
            acc1[t] = dot32_tail_u24_acc(
                w1_c + woff, mt.scale * sw1, xv, v_neg_ma12, mask0f, u24_lut, ones16, acc1[t]);
        }
    }

    for (std::uint32_t t = 0u; t < g_cnt; ++t) {
        out0[t] = hsum256_ps(acc0[t]);
        out1[t] = hsum256_ps(acc1[t]);
    }
}

inline void transpose_raw_and_lut_store(
    const __m256i (&r)[8], __m256i v_u24, __m256i mask0f,
    std::uint8_t* dst0, std::uint8_t* dst1) noexcept {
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
    auto emit = [&](__m256i v, std::uint8_t* d_ev, std::uint8_t* d_od) {
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(d_ev),
            _mm256_shuffle_epi8(v_u24, _mm256_and_si256(v, mask0f)));
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(d_od),
            _mm256_shuffle_epi8(v_u24, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f)));
    };
    emit(_mm256_permute2x128_si256(s0, s4, 0x20), dst0 + 0u * 32u, dst0 + 128u + 0u * 32u);
    emit(_mm256_permute2x128_si256(s1, s5, 0x20), dst0 + 1u * 32u, dst0 + 128u + 1u * 32u);
    emit(_mm256_permute2x128_si256(s2, s6, 0x20), dst0 + 2u * 32u, dst0 + 128u + 2u * 32u);
    emit(_mm256_permute2x128_si256(s3, s7, 0x20), dst0 + 3u * 32u, dst0 + 128u + 3u * 32u);
    emit(_mm256_permute2x128_si256(s0, s4, 0x31), dst1 + 0u * 32u, dst1 + 128u + 0u * 32u);
    emit(_mm256_permute2x128_si256(s1, s5, 0x31), dst1 + 1u * 32u, dst1 + 128u + 1u * 32u);
    emit(_mm256_permute2x128_si256(s2, s6, 0x31), dst1 + 2u * 32u, dst1 + 128u + 2u * 32u);
    emit(_mm256_permute2x128_si256(s3, s7, 0x31), dst1 + 3u * 32u, dst1 + 128u + 3u * 32u);
}

void gemm_mxfp4_zero_hadd_nr8_strip(
    const HostMxfp4Matrix& w, std::uint32_t row_ni, std::uint32_t k,
    const std::int8_t* x_panel, const ActBlockMeta* meta_panel,
    std::uint32_t m_cnt, float* out_rows_stride8) noexcept {
    const std::uint32_t k_c = k >> 1;
    const std::uint32_t k_s = k >> 5;
    const std::uint32_t k_p = k >> 6;
    const __m256i v_u24 = broadcast_u24_lut();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    alignas(32) std::uint8_t u_blk[8u * kZeroHaddKTile];
    alignas(32) float sc_blk[(kZeroHaddKTile >> 5) * 8u];

    for (std::uint32_t k0 = 0u; k0 < k; k0 += kZeroHaddKTile) {
        const std::uint32_t k1 = std::min(k, k0 + kZeroHaddKTile);
        const std::uint32_t p0 = k0 >> 6;
        const std::uint32_t p1 = k1 >> 6;
        const std::uint32_t np_tile = p1 - p0;

        for (std::uint32_t pt = 0u; pt < np_tile; ++pt) {
            const std::uint32_t p = p0 + pt;
            const std::uint32_t g = p << 1;
            const std::uint32_t gt = pt << 1;
            if ((pt & 1u) == 0u && p + 16u < k_p) {
                for (std::uint32_t ri = 0u; ri < 8u; ++ri) {
                    const std::uint32_t nr = row_ni + ri;
                    _mm_prefetch(
                        reinterpret_cast<const char*>(
                            w.codes + static_cast<std::size_t>(nr) * k_c +
                            (static_cast<std::size_t>(p) << 5) + 512u),
                        _MM_HINT_T0);
                }
            }
            float* sg0 = sc_blk + gt * 8u;
            float* sg1 = sg0 + 8u;
            std::uint8_t* dst0 = u_blk + static_cast<std::size_t>(gt) * 256u;
            std::uint8_t* dst1 = dst0 + 256u;
            __m256i raw[8];
            for (std::uint32_t ri = 0u; ri < 8u; ++ri) {
                const std::uint32_t nr = row_ni + ri;
                const std::uint8_t* ws_row = w.scales + static_cast<std::size_t>(nr) * k_s + g;
                sg0[ri] = kHalfE8m0.v[ws_row[0]];
                sg1[ri] = kHalfE8m0.v[ws_row[1]];
                raw[ri] = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                        w.codes + static_cast<std::size_t>(nr) * k_c + (static_cast<std::size_t>(p) << 5)));
            }
            transpose_raw_and_lut_store(raw, v_u24, mask0f, dst0, dst1);
        }

        const std::uint32_t g0 = p0 << 1;
        const std::size_t meta_stride = k_s;
        std::uint32_t m0 = 0u;
        for (; m0 + 3u < m_cnt; m0 += 4u) {
            __m256 f0 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 0u) * 8u);
            __m256 f1 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 1u) * 8u);
            __m256 f2 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 2u) * 8u);
            __m256 f3 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 3u) * 8u);
            const std::int32_t* a0 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0 + 0u) * k + k0);
            const std::int32_t* a1 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0 + 1u) * k + k0);
            const std::int32_t* a2 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0 + 2u) * k + k0);
            const std::int32_t* a3 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0 + 3u) * k + k0);
            const ActBlockMeta* mp0 = meta_panel + static_cast<std::size_t>(m0) * meta_stride + g0;
            const std::uint8_t* ug_pair = u_blk;
            const float* sc_pair = sc_blk;

            for (std::uint32_t pt = 0u; pt < np_tile; ++pt) {
                auto accum_group = [&](const std::uint8_t* ug, const float* sc_ptr,
                                       std::uint32_t a_off, std::uint32_t mp_off) {
                    __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug));
                    __asm__ volatile("" : "+x"(u));
                    __m256i p0_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off]));
                    __m256i p1_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[a_off]));
                    __m256i p2_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[a_off]));
                    __m256i p3_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[a_off]));
                    #pragma GCC unroll 3
                    for (std::uint32_t t = 1u; t < 4u; ++t) {
                        u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u));
                        __asm__ volatile("" : "+x"(u));
                        p0_i = _mm256_add_epi16(p0_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off + t])));
                        p1_i = _mm256_add_epi16(p1_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[a_off + t])));
                        p2_i = _mm256_add_epi16(p2_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[a_off + t])));
                        p3_i = _mm256_add_epi16(p3_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[a_off + t])));
                        __asm__ volatile("" : "+x"(p0_i), "+x"(p1_i), "+x"(p2_i), "+x"(p3_i));
                    }
                    #pragma GCC unroll 4
                    for (std::uint32_t t = 0u; t < 4u; ++t) {
                        u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + 128u + t * 32u));
                        __asm__ volatile("" : "+x"(u));
                        p0_i = _mm256_add_epi16(p0_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off + 8u + t])));
                        p1_i = _mm256_add_epi16(p1_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[a_off + 8u + t])));
                        p2_i = _mm256_add_epi16(p2_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a2[a_off + 8u + t])));
                        p3_i = _mm256_add_epi16(p3_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a3[a_off + 8u + t])));
                        __asm__ volatile("" : "+x"(p0_i), "+x"(p1_i), "+x"(p2_i), "+x"(p3_i));
                    }
                    const __m256 sw = _mm256_load_ps(sc_ptr);
                    const __m256i ones = _mm256_set1_epi16(1);
                    auto finish_tok = [&](__m256i pi, const ActBlockMeta& mb, __m256& f) {
                        const __m256i d = _mm256_add_epi32(
                            _mm256_madd_epi16(pi, ones), _mm256_set1_epi32(mb.neg_ma12));
                        f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(sw, _mm256_set1_ps(mb.scale)), f);
                    };
                    finish_tok(p0_i, mp0[mp_off], f0);
                    finish_tok(p1_i, mp0[meta_stride + mp_off], f1);
                    finish_tok(p2_i, mp0[2u * meta_stride + mp_off], f2);
                    finish_tok(p3_i, mp0[3u * meta_stride + mp_off], f3);
                };
                accum_group(ug_pair, sc_pair, 0u, 0u);
                accum_group(ug_pair + 256u, sc_pair + 8u, 4u, 1u);
                a0 += 16;
                a1 += 16;
                a2 += 16;
                a3 += 16;
                ug_pair += 512u;
                sc_pair += 16u;
                mp0 += 2u;
            }
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 0u) * 8u, f0);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 1u) * 8u, f1);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 2u) * 8u, f2);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 3u) * 8u, f3);
        }
        if (m0 + 1u < m_cnt) {
            __m256 f0 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 0u) * 8u);
            __m256 f1 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + (m0 + 1u) * 8u);
            const std::int32_t* a0 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0 + 0u) * k + k0);
            const std::int32_t* a1 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0 + 1u) * k + k0);
            const ActBlockMeta* mp0 = meta_panel + static_cast<std::size_t>(m0) * meta_stride + g0;
            const std::uint8_t* ug_pair = u_blk;
            const float* sc_pair = sc_blk;
            for (std::uint32_t pt = 0u; pt < np_tile; ++pt) {
                auto accum_group2 = [&](const std::uint8_t* ug, const float* sc_ptr,
                                        std::uint32_t a_off, std::uint32_t mp_off) {
                    __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug));
                    __asm__ volatile("" : "+x"(u));
                    __m256i p0_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off]));
                    __m256i p1_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[a_off]));
                    #pragma GCC unroll 3
                    for (std::uint32_t t = 1u; t < 4u; ++t) {
                        u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u));
                        __asm__ volatile("" : "+x"(u));
                        p0_i = _mm256_add_epi16(p0_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off + t])));
                        p1_i = _mm256_add_epi16(p1_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[a_off + t])));
                    }
                    __asm__ volatile("" : "+x"(p0_i), "+x"(p1_i));
                    #pragma GCC unroll 4
                    for (std::uint32_t t = 0u; t < 4u; ++t) {
                        u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + 128u + t * 32u));
                        __asm__ volatile("" : "+x"(u));
                        p0_i = _mm256_add_epi16(p0_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off + 8u + t])));
                        p1_i = _mm256_add_epi16(p1_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a1[a_off + 8u + t])));
                    }
                    const __m256 sw = _mm256_load_ps(sc_ptr);
                    const __m256i ones = _mm256_set1_epi16(1);
                    const ActBlockMeta& mb0 = mp0[mp_off];
                    const ActBlockMeta& mb1 = mp0[meta_stride + mp_off];
                    const __m256i d0 = _mm256_add_epi32(_mm256_madd_epi16(p0_i, ones), _mm256_set1_epi32(mb0.neg_ma12));
                    const __m256i d1 = _mm256_add_epi32(_mm256_madd_epi16(p1_i, ones), _mm256_set1_epi32(mb1.neg_ma12));
                    f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(sw, _mm256_set1_ps(mb0.scale)), f0);
                    f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps(sw, _mm256_set1_ps(mb1.scale)), f1);
                };
                accum_group2(ug_pair, sc_pair, 0u, 0u);
                accum_group2(ug_pair + 256u, sc_pair + 8u, 4u, 1u);
                a0 += 16;
                a1 += 16;
                ug_pair += 512u;
                sc_pair += 16u;
                mp0 += 2u;
            }
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 0u) * 8u, f0);
            _mm256_storeu_ps(out_rows_stride8 + (m0 + 1u) * 8u, f1);
            m0 += 2u;
        }
        if (m0 < m_cnt) {
            __m256 f0 = (k0 == 0u) ? _mm256_setzero_ps() : _mm256_loadu_ps(out_rows_stride8 + m0 * 8u);
            const std::int32_t* a0 = reinterpret_cast<const std::int32_t*>(
                x_panel + static_cast<std::size_t>(m0) * k + k0);
            const ActBlockMeta* mp0 = meta_panel + static_cast<std::size_t>(m0) * meta_stride + g0;
            const std::uint8_t* ug_pair = u_blk;
            const float* sc_pair = sc_blk;
            for (std::uint32_t pt = 0u; pt < np_tile; ++pt) {
                auto accum_group1 = [&](const std::uint8_t* ug, const float* sc_ptr,
                                        std::uint32_t a_off, std::uint32_t mp_off) {
                    __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug));
                    __m256i p0_i = _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off]));
                    #pragma GCC unroll 3
                    for (std::uint32_t t = 1u; t < 4u; ++t) {
                        u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + t * 32u));
                        p0_i = _mm256_add_epi16(p0_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off + t])));
                    }
                    #pragma GCC unroll 4
                    for (std::uint32_t t = 0u; t < 4u; ++t) {
                        u = _mm256_load_si256(reinterpret_cast<const __m256i*>(ug + 128u + t * 32u));
                        p0_i = _mm256_add_epi16(p0_i, _mm256_maddubs_epi16(u, _mm256_set1_epi32(a0[a_off + 8u + t])));
                    }
                    const __m256i ones = _mm256_set1_epi16(1);
                    const ActBlockMeta& mb0 = mp0[mp_off];
                    const __m256i d0 = _mm256_add_epi32(_mm256_madd_epi16(p0_i, ones), _mm256_set1_epi32(mb0.neg_ma12));
                    const __m256 sw = _mm256_load_ps(sc_ptr);
                    f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(sw, _mm256_set1_ps(mb0.scale)), f0);
                };
                accum_group1(ug_pair, sc_pair, 0u, 0u);
                accum_group1(ug_pair + 256u, sc_pair + 8u, 4u, 1u);
                a0 += 16;
                ug_pair += 512u;
                sc_pair += 16u;
                mp0 += 2u;
            }
            _mm256_storeu_ps(out_rows_stride8 + m0 * 8u, f0);
        }
    }
}

void pin_current_thread_to_cpu(std::uint32_t cpu_id, const cpu_set_t& avail) noexcept {
    if (cpu_id >= CPU_SETSIZE || !CPU_ISSET(cpu_id, &avail)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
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

std::vector<std::uint32_t> order_cpus_l3_spread(const std::vector<std::uint32_t>& phys) {
    struct CcxGroup {
        std::uint32_t key = 0u;
        std::vector<std::uint32_t> cpus;
    };
    std::vector<CcxGroup> groups;
    for (std::uint32_t c : phys) {
        std::uint32_t key = c;
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cache/index3/shared_cpu_list", c);
        if (std::FILE* f = std::fopen(path, "r")) {
            unsigned first_id = 0u;
            if (std::fscanf(f, "%u", &first_id) == 1 && first_id < CPU_SETSIZE) {
                key = static_cast<std::uint32_t>(first_id);
            }
            std::fclose(f);
        }
        bool found = false;
        for (auto& g : groups) {
            if (g.key == key) {
                g.cpus.push_back(c);
                found = true;
                break;
            }
        }
        if (!found) {
            groups.push_back(CcxGroup{key, {c}});
        }
    }
    std::vector<std::uint32_t> out;
    out.reserve(phys.size());
    std::size_t round = 0u;
    while (out.size() < phys.size()) {
        bool added = false;
        for (const auto& g : groups) {
            if (round < g.cpus.size()) {
                out.push_back(g.cpus[round]);
                added = true;
            }
        }
        if (!added) break;
        ++round;
    }
    return out;
}

void maybe_advise_hugepage(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes < (std::size_t{2} << 20)) return;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t page = 4096u;
    const std::uintptr_t aligned = addr & ~(page - 1u);
    const std::size_t len = bytes + static_cast<std::size_t>(addr - aligned);
    (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_HUGEPAGE);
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
                                std::uint32_t min_blk, std::uint32_t max_blk,
                                std::uint32_t step = 32u) noexcept {
    const std::size_t g = std::max<std::size_t>(1u, n_groups);
    const std::size_t target_units = std::max<std::size_t>(1u, 4u * static_cast<std::size_t>(n_threads));
    const std::uint32_t per_group = std::max<std::uint32_t>(
        1u, static_cast<std::uint32_t>((target_units + g - 1u) / g));
    const std::uint32_t raw = (dim + per_group - 1u) / per_group;
    const std::uint32_t rounded = ((raw + step - 1u) / step) * step;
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
    std::int8_t* x_tok_i8 = nullptr;
    ActBlockMeta* x_tok_meta = nullptr;
    std::int8_t* x_grp_i8 = nullptr;
    ActBlockMeta* x_grp_meta = nullptr;
    float* mid_f32 = nullptr;
    std::int8_t* mid_i8 = nullptr;
    ActBlockMeta* mid_meta = nullptr;
    float* partials = nullptr;
    float* output_f32 = nullptr;
    float* add_dst = nullptr;
    const float* add_src = nullptr;
    const float* add_src2 = nullptr;
    std::uint16_t* bf16_dst = nullptr;
    const std::uint16_t* bf16_src = nullptr;
    std::size_t add_len = 0;
    std::uint32_t tokens = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t inter_size = 0;
    float swiglu_limit = 10.0f;
    bool fuse_mid_quant = false;
    std::uint32_t phase = 0;
    std::uint32_t total_items = 0;
    alignas(64) std::atomic<std::uint32_t> next_item{0};
};

inline std::uint16_t f32_to_bf16_rne_scalar(float val) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return (bits & 0x007FFFFFu) != 0u ? static_cast<std::uint16_t>(0x7FC0u)
                                          : static_cast<std::uint16_t>(bits >> 16);
    }
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_to_f32_scalar(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

#ifdef __AVX2__
inline __m256i f32x8_to_bf16_i32(__m256 vf) noexcept {
    const __m256i u = _mm256_castps_si256(vf);
    const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
    const __m256i is_inf_nan = _mm256_cmpeq_epi32(
        _mm256_and_si256(u, _mm256_set1_epi32(0x7F800000)), _mm256_set1_epi32(0x7F800000));
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i rounded = _mm256_srli_epi32(
        _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb)), 16);
    const __m256i special = _mm256_blendv_epi8(
        _mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x7FC0), is_nan);
    return _mm256_blendv_epi8(rounded, special, is_inf_nan);
}

inline __m256i pack_bf16_i32_pair(__m256i lo, __m256i hi) noexcept {
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xD8);
}
#endif

inline void convert_f32_to_bf16_avx2(std::uint16_t* dst, const float* src, std::size_t n) noexcept {
    std::size_t c = 0u;
#ifdef __AVX2__
    for (; c + 16u <= n; c += 16u) {
        const __m256i r0 = f32x8_to_bf16_i32(_mm256_loadu_ps(src + c));
        const __m256i r1 = f32x8_to_bf16_i32(_mm256_loadu_ps(src + c + 8u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), pack_bf16_i32_pair(r0, r1));
    }
#endif
    for (; c < n; ++c) {
        dst[c] = f32_to_bf16_rne_scalar(src[c]);
    }
}

inline void add_bf16_to_f32_avx2(float* dst, const std::uint16_t* src, std::size_t n) noexcept {
    std::size_t c = 0u;
#ifdef __AVX2__
    for (; c + 16u <= n; c += 16u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + c));
        const __m256 b0 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(raw)), 16));
        const __m256 b1 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(raw, 1)), 16));
        _mm256_storeu_ps(dst + c, _mm256_add_ps(_mm256_loadu_ps(dst + c), b0));
        _mm256_storeu_ps(dst + c + 8u, _mm256_add_ps(_mm256_loadu_ps(dst + c + 8u), b1));
    }
#endif
    for (; c < n; ++c) {
        dst[c] += bf16_to_f32_scalar(src[c]);
    }
}

inline void merge_f32_bf16_to_bf16_avx2(std::uint16_t* dst, const float* src_f32,
                                        const std::uint16_t* src_bf16, std::size_t n) noexcept {
    std::size_t c = 0u;
#ifdef __AVX2__
    for (; c + 16u <= n; c += 16u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bf16 + c));
        const __m256 b0 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(raw)), 16));
        const __m256 b1 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(raw, 1)), 16));
        const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(src_f32 + c), b0);
        const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(src_f32 + c + 8u), b1);
        const __m256i r0 = f32x8_to_bf16_i32(s0);
        const __m256i r1 = f32x8_to_bf16_i32(s1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), pack_bf16_i32_pair(r0, r1));
    }
#endif
    for (; c < n; ++c) {
        dst[c] = f32_to_bf16_rne_scalar(src_f32[c] + bf16_to_f32_scalar(src_bf16[c]));
    }
}

inline void add_f32_avx2(float* dst, const float* src, std::size_t n) {
    std::size_t c = 0u;
    for (; c + 8u <= n; c += 8u) {
        const __m256 a = _mm256_loadu_ps(dst + c);
        const __m256 b = _mm256_loadu_ps(src + c);
        _mm256_storeu_ps(dst + c, _mm256_add_ps(a, b));
    }
    for (; c < n; ++c) {
        dst[c] += src[c];
    }
}

inline void sum2_f32_avx2(float* dst, const float* s0, const float* s1, std::size_t n) noexcept {
    std::size_t c = 0u;
    for (; c + 8u <= n; c += 8u) {
        const __m256 v = _mm256_add_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(s1 + c));
        _mm256_storeu_ps(dst + c, v);
    }
    for (; c < n; ++c) {
        dst[c] = s0[c] + s1[c];
    }
}

inline void sum3_f32_avx2(float* dst, const float* s0, const float* s1, const float* s2, std::size_t n) noexcept {
    std::size_t c = 0u;
    for (; c + 8u <= n; c += 8u) {
        const __m256 a = _mm256_add_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(s1 + c));
        _mm256_storeu_ps(dst + c, _mm256_add_ps(a, _mm256_loadu_ps(s2 + c)));
    }
    for (; c < n; ++c) {
        dst[c] = s0[c] + s1[c] + s2[c];
    }
}

inline void sum4_f32_avx2(float* dst, const float* s0, const float* s1,
                          const float* s2, const float* s3, std::size_t n) noexcept {
    std::size_t c = 0u;
    for (; c + 8u <= n; c += 8u) {
        const __m256 a = _mm256_add_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(s1 + c));
        const __m256 b = _mm256_add_ps(_mm256_loadu_ps(s2 + c), _mm256_loadu_ps(s3 + c));
        _mm256_storeu_ps(dst + c, _mm256_add_ps(a, b));
    }
    for (; c < n; ++c) {
        dst[c] = (s0[c] + s1[c]) + (s2[c] + s3[c]);
    }
}

}

struct CpuMxfp4Moe::Impl {
    std::uint32_t n_threads = 1;
    CpuMoePinPolicy pin_policy = CpuMoePinPolicy::Seq;
    bool use_thp = false;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<std::uint64_t> epoch{0};
    alignas(64) std::atomic<std::uint32_t> done_count{0};
    alignas(64) std::atomic<std::uint32_t> sleeping_workers{0};
    alignas(64) std::atomic<bool> stop{false};
    TaskState task{};

    std::vector<std::int8_t> x_tok_i8_buf;
    std::vector<ActBlockMeta> x_tok_meta_buf;
    std::vector<std::int8_t> x_grp_i8_buf;
    std::vector<ActBlockMeta> x_grp_meta_buf;
    std::vector<CpuMoeRoute> sorted_routes;
    std::vector<ExpertGroup> groups;
    std::vector<WorkTask> work_tasks;
    std::vector<float> mid_f32_buf;
    std::vector<std::int8_t> mid_i8_buf;
    std::vector<ActBlockMeta> mid_meta_buf;
    std::vector<float> partials_buf;
    std::vector<std::uint32_t> tok_route_counts;
    std::vector<std::uint32_t> tok_route_offsets;
    std::vector<std::uint32_t> tok_route_cursor;
    std::vector<std::uint32_t> tok_route_list;

    explicit Impl(std::uint32_t threads, CpuMoePinPolicy pin, bool thp)
        : n_threads(std::max(1u, threads)), pin_policy(pin), use_thp(thp) {
        cpu_set_t orig_avail;
        CPU_ZERO(&orig_avail);
        const bool have_mask = (pthread_getaffinity_np(pthread_self(), sizeof(orig_avail), &orig_avail) == 0);
        std::vector<std::uint32_t> phys =
            have_mask ? detect_physical_cpus(orig_avail) : std::vector<std::uint32_t>{};
        if (pin_policy == CpuMoePinPolicy::L3Spread && !phys.empty()) {
            phys = order_cpus_l3_spread(phys);
        }
        const bool can_pin = (have_mask && n_threads > 1u && n_threads <= phys.size());
        workers.reserve(n_threads > 1u ? n_threads - 1u : 0u);
        for (std::uint32_t i = 1u; i < n_threads; ++i) {
            const std::uint32_t cpu_id = can_pin ? phys[i] : i;
            workers.emplace_back([this, i, can_pin, cpu_id, orig_avail]() {
                if (can_pin) pin_current_thread_to_cpu(cpu_id, orig_avail);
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
                const std::int8_t* xp = t.x_tok_i8 + static_cast<std::size_t>(rt.token) * H;
                const ActBlockMeta* xm = t.x_tok_meta + static_cast<std::size_t>(rt.token) * H_s;
                float* dst = t.mid_f32 + static_cast<std::size_t>(ridx) * I;
                const __m256 vwt = _mm256_set1_ps(rt.weight);
                std::uint32_t row = wt.row_lo;
                for (; row + 7u < wt.row_hi; row += 8u) {
                    alignas(32) float g8[8];
                    alignas(32) float u8[8];
                    for (std::uint32_t r = 0u; r < 8u; r += 2u) {
                        const std::uint32_t rn = row + r;
                        dot_4rows_single(
                            ex.w1.codes + static_cast<std::size_t>(rn) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(rn) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(rn) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(rn) * H_s,
                            ex.w1.codes + static_cast<std::size_t>(rn + 1u) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(rn + 1u) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(rn + 1u) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(rn + 1u) * H_s,
                            xp, xm, H, g8[r], u8[r], g8[r + 1u], u8[r + 1u]);
                    }
                    const __m256 vg = _mm256_load_ps(g8);
                    const __m256 vu = _mm256_load_ps(u8);
                    _mm256_storeu_ps(dst + row, swiglu_clamped_bf16_avx2(vg, vu, t.swiglu_limit, vwt));
                }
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
                        xp, xm, H, g0, u0, g1, u1);
                    dst[row] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, rt.weight);
                    dst[row + 1u] = swiglu_clamped_bf16(g1, u1, t.swiglu_limit, rt.weight);
                }
                if (row < wt.row_hi) {
                    float g0 = 0.0f, u0 = 0.0f;
                    dot_2rows_multi_fallback(
                        ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                        ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                        ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                        ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                        xp, xm, 1u, H, &g0, &u0);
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
                const ActBlockMeta* xm = t.mid_meta + static_cast<std::size_t>(ridx) * I_s;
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
                        xp, xm, I, y0, y1, y2, y3);
                    dst[row] = y0;
                    dst[row + 1u] = y1;
                    dst[row + 2u] = y2;
                    dst[row + 3u] = y3;
                }
                for (; row + 1u < wt.row_hi; row += 2u) {
                    float y0 = 0.0f, y1 = 0.0f;
                    dot_2rows_multi_fallback(
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                        xp, xm, 1u, I, &y0, &y1);
                    dst[row] = y0;
                    dst[row + 1u] = y1;
                }
                if (row < wt.row_hi) {
                    float y0 = 0.0f, y1 = 0.0f;
                    dot_2rows_multi_fallback(
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                        ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                        xp, xm, 1u, I, &y0, &y1);
                    dst[row] = y0;
                }
            }
        } else if (t.phase == 2u) {
            const bool k_ok = ((H % 64u) == 0u);
            thread_local std::vector<float> tl_g;
            thread_local std::vector<float> tl_u;
            thread_local std::vector<float> tl_mid64;

            auto compute_swiglu_range = [&](const ExpertGroup& grp, const HostMxfp4Expert& ex,
                                            std::uint32_t r_lo, std::uint32_t r_hi,
                                            float* out_base, std::size_t out_stride, std::uint32_t out_col_base) {
                const std::uint32_t cnt = grp.route_count;
                const std::int8_t* xp = t.x_grp_i8 + static_cast<std::size_t>(grp.route_begin) * H;
                const ActBlockMeta* xm = t.x_grp_meta + static_cast<std::size_t>(grp.route_begin) * H_s;

                if (cnt == 1u) {
                    const float wt_k = t.sorted_routes[grp.route_begin].weight;
                    const __m256 vwt = _mm256_set1_ps(wt_k);
                    float* dst = out_base;
                    std::uint32_t row = r_lo;
                    for (; row + 7u < r_hi; row += 8u) {
                        alignas(32) float g8[8];
                        alignas(32) float u8[8];
                        for (std::uint32_t r = 0u; r < 8u; r += 2u) {
                            const std::uint32_t rn = row + r;
                            dot_4rows_single(
                                ex.w1.codes + static_cast<std::size_t>(rn) * H_c,
                                ex.w1.scales + static_cast<std::size_t>(rn) * H_s,
                                ex.w3.codes + static_cast<std::size_t>(rn) * H_c,
                                ex.w3.scales + static_cast<std::size_t>(rn) * H_s,
                                ex.w1.codes + static_cast<std::size_t>(rn + 1u) * H_c,
                                ex.w1.scales + static_cast<std::size_t>(rn + 1u) * H_s,
                                ex.w3.codes + static_cast<std::size_t>(rn + 1u) * H_c,
                                ex.w3.scales + static_cast<std::size_t>(rn + 1u) * H_s,
                                xp, xm, H, g8[r], u8[r], g8[r + 1u], u8[r + 1u]);
                        }
                        const __m256 vg = _mm256_load_ps(g8);
                        const __m256 vu = _mm256_load_ps(u8);
                        _mm256_storeu_ps(dst + (row - out_col_base), swiglu_clamped_bf16_avx2(vg, vu, t.swiglu_limit, vwt));
                    }
                    for (; row + 1u < r_hi; row += 2u) {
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
                            xp, xm, H, g0, u0, g1, u1);
                        dst[row - out_col_base] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, wt_k);
                        dst[row + 1u - out_col_base] = swiglu_clamped_bf16(g1, u1, t.swiglu_limit, wt_k);
                    }
                    if (row < r_hi) {
                        float g0 = 0.0f, u0 = 0.0f;
                        dot_2rows_multi_fallback(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            xp, xm, 1u, H, &g0, &u0);
                        dst[row - out_col_base] = swiglu_clamped_bf16(g0, u0, t.swiglu_limit, wt_k);
                    }
                    return;
                }

                if (cnt == 2u) {
                    const float w0 = t.sorted_routes[grp.route_begin].weight;
                    const float w1 = t.sorted_routes[grp.route_begin + 1u].weight;
                    const __m256 vw0 = _mm256_set1_ps(w0);
                    const __m256 vw1 = _mm256_set1_ps(w1);
                    float* d0 = out_base;
                    float* d1 = out_base + out_stride;
                    std::uint32_t row = r_lo;
                    for (; row + 7u < r_hi; row += 8u) {
                        alignas(32) float g0_8[8], g1_8[8], u0_8[8], u1_8[8];
                        for (std::uint32_t r = 0u; r < 8u; ++r) {
                            const std::uint32_t rn = row + r;
                            float tg[2], tu[2];
                            dot_1row_m2(
                                ex.w1.codes + static_cast<std::size_t>(rn) * H_c,
                                ex.w1.scales + static_cast<std::size_t>(rn) * H_s,
                                xp, xm, H, tg);
                            dot_1row_m2(
                                ex.w3.codes + static_cast<std::size_t>(rn) * H_c,
                                ex.w3.scales + static_cast<std::size_t>(rn) * H_s,
                                xp, xm, H, tu);
                            g0_8[r] = tg[0]; g1_8[r] = tg[1];
                            u0_8[r] = tu[0]; u1_8[r] = tu[1];
                        }
                        _mm256_storeu_ps(
                            d0 + (row - out_col_base),
                            swiglu_clamped_bf16_avx2(_mm256_load_ps(g0_8), _mm256_load_ps(u0_8), t.swiglu_limit, vw0));
                        _mm256_storeu_ps(
                            d1 + (row - out_col_base),
                            swiglu_clamped_bf16_avx2(_mm256_load_ps(g1_8), _mm256_load_ps(u1_8), t.swiglu_limit, vw1));
                    }
                    for (; row < r_hi; ++row) {
                        float tg[2], tu[2];
                        dot_1row_m2(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            xp, xm, H, tg);
                        dot_1row_m2(
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            xp, xm, H, tu);
                        d0[row - out_col_base] = swiglu_clamped_bf16(tg[0], tu[0], t.swiglu_limit, w0);
                        d1[row - out_col_base] = swiglu_clamped_bf16(tg[1], tu[1], t.swiglu_limit, w1);
                    }
                    return;
                }

                if (cnt == 3u) {
                    const float w0 = t.sorted_routes[grp.route_begin].weight;
                    const float w1 = t.sorted_routes[grp.route_begin + 1u].weight;
                    const float w2 = t.sorted_routes[grp.route_begin + 2u].weight;
                    const __m256 vw0 = _mm256_set1_ps(w0);
                    const __m256 vw1 = _mm256_set1_ps(w1);
                    const __m256 vw2 = _mm256_set1_ps(w2);
                    float* d0 = out_base;
                    float* d1 = out_base + out_stride;
                    float* d2 = out_base + 2u * out_stride;
                    std::uint32_t row = r_lo;
                    for (; row + 7u < r_hi; row += 8u) {
                        alignas(32) float g0_8[8], g1_8[8], g2_8[8];
                        alignas(32) float u0_8[8], u1_8[8], u2_8[8];
                        for (std::uint32_t r = 0u; r < 8u; ++r) {
                            const std::uint32_t rn = row + r;
                            float tg[3], tu[3];
                            dot_1row_m3(
                                ex.w1.codes + static_cast<std::size_t>(rn) * H_c,
                                ex.w1.scales + static_cast<std::size_t>(rn) * H_s,
                                xp, xm, H, tg);
                            dot_1row_m3(
                                ex.w3.codes + static_cast<std::size_t>(rn) * H_c,
                                ex.w3.scales + static_cast<std::size_t>(rn) * H_s,
                                xp, xm, H, tu);
                            g0_8[r] = tg[0]; g1_8[r] = tg[1]; g2_8[r] = tg[2];
                            u0_8[r] = tu[0]; u1_8[r] = tu[1]; u2_8[r] = tu[2];
                        }
                        _mm256_storeu_ps(
                            d0 + (row - out_col_base),
                            swiglu_clamped_bf16_avx2(_mm256_load_ps(g0_8), _mm256_load_ps(u0_8), t.swiglu_limit, vw0));
                        _mm256_storeu_ps(
                            d1 + (row - out_col_base),
                            swiglu_clamped_bf16_avx2(_mm256_load_ps(g1_8), _mm256_load_ps(u1_8), t.swiglu_limit, vw1));
                        _mm256_storeu_ps(
                            d2 + (row - out_col_base),
                            swiglu_clamped_bf16_avx2(_mm256_load_ps(g2_8), _mm256_load_ps(u2_8), t.swiglu_limit, vw2));
                    }
                    for (; row < r_hi; ++row) {
                        float tg[3], tu[3];
                        dot_1row_m3(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            xp, xm, H, tg);
                        dot_1row_m3(
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            xp, xm, H, tu);
                        d0[row - out_col_base] = swiglu_clamped_bf16(tg[0], tu[0], t.swiglu_limit, w0);
                        d1[row - out_col_base] = swiglu_clamped_bf16(tg[1], tu[1], t.swiglu_limit, w1);
                        d2[row - out_col_base] = swiglu_clamped_bf16(tg[2], tu[2], t.swiglu_limit, w2);
                    }
                    return;
                }

                if (k_ok && cnt >= kZeroHaddMinRoutes && ((r_hi - r_lo) & 7u) == 0u) {
                    const std::size_t tile_floats = static_cast<std::size_t>(cnt) * 8u;
                    if (tl_g.size() < tile_floats) tl_g.resize(tile_floats);
                    if (tl_u.size() < tile_floats) tl_u.resize(tile_floats);
                    float* g_tile = tl_g.data();
                    float* u_tile = tl_u.data();
                    for (std::uint32_t ni = r_lo; ni < r_hi; ni += 8u) {
                        gemm_mxfp4_zero_hadd_nr8_strip(ex.w1, ni, H, xp, xm, cnt, g_tile);
                        gemm_mxfp4_zero_hadd_nr8_strip(ex.w3, ni, H, xp, xm, cnt, u_tile);
                        const std::uint32_t col_off = ni - out_col_base;
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            const float wt_k = t.sorted_routes[grp.route_begin + k].weight;
                            const __m256 vg = _mm256_loadu_ps(g_tile + static_cast<std::size_t>(k) * 8u);
                            const __m256 vu = _mm256_loadu_ps(u_tile + static_cast<std::size_t>(k) * 8u);
                            const __m256 vres = swiglu_clamped_bf16_avx2(
                                vg, vu, t.swiglu_limit, _mm256_set1_ps(wt_k));
                            _mm256_storeu_ps(out_base + static_cast<std::size_t>(k) * out_stride + col_off, vres);
                        }
                    }
                    return;
                }

                for (std::uint32_t off = 0u; off < cnt; off += kMaxBatch) {
                    const std::uint32_t c_sub = std::min(kMaxBatch, cnt - off);
                    const std::int8_t* xps = xp + static_cast<std::size_t>(off) * H;
                    const ActBlockMeta* xms = xm + static_cast<std::size_t>(off) * H_s;
                    float g_vals[kMaxBatch];
                    float u_vals[kMaxBatch];
                    for (std::uint32_t row = r_lo; row < r_hi; ++row) {
                        dot_2rows_multi_fallback(
                            ex.w1.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w1.scales + static_cast<std::size_t>(row) * H_s,
                            ex.w3.codes + static_cast<std::size_t>(row) * H_c,
                            ex.w3.scales + static_cast<std::size_t>(row) * H_s,
                            xps, xms, c_sub, H, g_vals, u_vals);
                        for (std::uint32_t k = 0u; k < c_sub; ++k) {
                            const float wt_k = t.sorted_routes[grp.route_begin + off + k].weight;
                            out_base[static_cast<std::size_t>(off + k) * out_stride + (row - out_col_base)] =
                                swiglu_clamped_bf16(g_vals[k], u_vals[k], t.swiglu_limit, wt_k);
                        }
                    }
                }
            };

            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const WorkTask& wt = t.tasks[item];
                const auto& grp = t.groups[wt.group_idx];
                const auto& ex = t.experts[grp.expert];
                if (t.fuse_mid_quant) {
                    const std::uint32_t cnt = grp.route_count;
                    const std::size_t need64 = static_cast<std::size_t>(cnt) * 64u;
                    if (tl_mid64.size() < need64) tl_mid64.resize(need64);
                    for (std::uint32_t row_blk = wt.row_lo; row_blk < wt.row_hi; row_blk += 64u) {
                        compute_swiglu_range(grp, ex, row_blk, row_blk + 64u, tl_mid64.data(), 64u, row_blk);
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            const std::uint32_t ridx = grp.route_begin + k;
                            quantize_f32_block64_s64(
                                tl_mid64.data() + static_cast<std::size_t>(k) * 64u,
                                t.mid_i8 + static_cast<std::size_t>(ridx) * I + row_blk,
                                t.mid_meta + static_cast<std::size_t>(ridx) * I_s + (row_blk >> 5));
                        }
                    }
                } else {
                    float* out_base = t.mid_f32 + static_cast<std::size_t>(grp.route_begin) * I + wt.row_lo;
                    compute_swiglu_range(grp, ex, wt.row_lo, wt.row_hi, out_base, I, wt.row_lo);
                }
            }
        } else if (t.phase == 3u) {
            const bool k_ok = ((I % 64u) == 0u);
            thread_local std::vector<float> tl_y;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const WorkTask& wt = t.tasks[item];
                const auto& grp = t.groups[wt.group_idx];
                const auto& ex = t.experts[grp.expert];
                const std::uint32_t row_lo = wt.row_lo;
                const std::uint32_t row_hi = wt.row_hi;
                const std::uint32_t cnt = grp.route_count;
                const std::int8_t* xp = t.mid_i8 + static_cast<std::size_t>(grp.route_begin) * I;
                const ActBlockMeta* xm = t.mid_meta + static_cast<std::size_t>(grp.route_begin) * I_s;
                float* dst_base = t.partials + static_cast<std::size_t>(grp.route_begin) * H;

                if (cnt == 1u) {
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
                            xp, xm, I, y0, y1, y2, y3);
                        dst_base[row] = y0;
                        dst_base[row + 1u] = y1;
                        dst_base[row + 2u] = y2;
                        dst_base[row + 3u] = y3;
                    }
                    for (; row + 1u < row_hi; row += 2u) {
                        float y0 = 0.0f, y1 = 0.0f;
                        dot_2rows_multi_fallback(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                            xp, xm, 1u, I, &y0, &y1);
                        dst_base[row] = y0;
                        dst_base[row + 1u] = y1;
                    }
                    if (row < row_hi) {
                        float y0 = 0.0f, y1 = 0.0f;
                        dot_2rows_multi_fallback(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            xp, xm, 1u, I, &y0, &y1);
                        dst_base[row] = y0;
                    }
                    continue;
                }

                if (cnt == 2u) {
                    float* d0 = dst_base;
                    float* d1 = dst_base + H;
                    for (std::uint32_t row = row_lo; row < row_hi; ++row) {
                        float y[2];
                        dot_1row_m2(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            xp, xm, I, y);
                        d0[row] = y[0]; d1[row] = y[1];
                    }
                    continue;
                }

                if (cnt == 3u) {
                    float* d0 = dst_base;
                    float* d1 = dst_base + H;
                    float* d2 = dst_base + 2u * H;
                    for (std::uint32_t row = row_lo; row < row_hi; ++row) {
                        float y[3];
                        dot_1row_m3(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            xp, xm, I, y);
                        d0[row] = y[0]; d1[row] = y[1]; d2[row] = y[2];
                    }
                    continue;
                }

                if (k_ok && cnt >= kZeroHaddMinRoutes && ((row_hi - row_lo) & 7u) == 0u) {
                    const std::size_t y_need = static_cast<std::size_t>(cnt) * 8u;
                    if (tl_y.size() < y_need) tl_y.resize(y_need);
                    float* y_tile = tl_y.data();
                    for (std::uint32_t ni = row_lo; ni < row_hi; ni += 8u) {
                        gemm_mxfp4_zero_hadd_nr8_strip(ex.w2, ni, I, xp, xm, cnt, y_tile);
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            const __m256 vy = _mm256_loadu_ps(y_tile + static_cast<std::size_t>(k) * 8u);
                            _mm256_storeu_ps(dst_base + static_cast<std::size_t>(k) * H + ni, vy);
                        }
                    }
                    continue;
                }

                for (std::uint32_t off = 0u; off < cnt; off += kMaxBatch) {
                    const std::uint32_t c_sub = std::min(kMaxBatch, cnt - off);
                    const std::int8_t* xps = xp + static_cast<std::size_t>(off) * I;
                    const ActBlockMeta* xms = xm + static_cast<std::size_t>(off) * I_s;
                    float out0[kMaxBatch];
                    float out1[kMaxBatch];
                    std::uint32_t row = row_lo;
                    for (; row + 1u < row_hi; row += 2u) {
                        dot_2rows_multi_fallback(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row + 1u) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row + 1u) * I_s,
                            xps, xms, c_sub, I, out0, out1);
                        for (std::uint32_t k = 0u; k < c_sub; ++k) {
                            float* dk = dst_base + static_cast<std::size_t>(off + k) * H;
                            dk[row] = out0[k];
                            dk[row + 1u] = out1[k];
                        }
                    }
                    if (row < row_hi) {
                        dot_2rows_multi_fallback(
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            ex.w2.codes + static_cast<std::size_t>(row) * I_c,
                            ex.w2.scales + static_cast<std::size_t>(row) * I_s,
                            xps, xms, c_sub, I, out0, out1);
                        for (std::uint32_t k = 0u; k < c_sub; ++k) {
                            dst_base[static_cast<std::size_t>(off + k) * H + row] = out0[k];
                        }
                    }
                }
            }
        } else if (t.phase == 4u) {
            constexpr std::uint32_t kTokChunk = 8u;
            for (;;) {
                const std::uint32_t beg = t.next_item.fetch_add(kTokChunk, std::memory_order_relaxed);
                if (beg >= t.total_items) break;
                const std::uint32_t end = std::min(beg + kTokChunk, t.total_items);
                for (std::uint32_t tok = beg; tok < end; ++tok) {
                    quantize_bf16_row_s64(
                        t.input_bf16 + static_cast<std::size_t>(tok) * H,
                        t.x_tok_i8 + static_cast<std::size_t>(tok) * H,
                        t.x_tok_meta + static_cast<std::size_t>(tok) * H_s, H);
                }
            }
        } else if (t.phase == 5u) {
            constexpr std::uint32_t kMidChunk = 8u;
            for (;;) {
                const std::uint32_t beg = t.next_item.fetch_add(kMidChunk, std::memory_order_relaxed);
                if (beg >= t.total_items) break;
                const std::uint32_t end = std::min(beg + kMidChunk, t.total_items);
                for (std::uint32_t r = beg; r < end; ++r) {
                    quantize_f32_row_s64(
                        t.mid_f32 + static_cast<std::size_t>(r) * I,
                        t.mid_i8 + static_cast<std::size_t>(r) * I,
                        t.mid_meta + static_cast<std::size_t>(r) * I_s, I);
                }
            }
        } else if (t.phase == 6u) {
            constexpr std::uint32_t kRedChunk = 8u;
            for (;;) {
                const std::uint32_t beg = t.next_item.fetch_add(kRedChunk, std::memory_order_relaxed);
                if (beg >= t.total_items) break;
                const std::uint32_t end = std::min(beg + kRedChunk, t.total_items);
                for (std::uint32_t tok = beg; tok < end; ++tok) {
                    const std::uint32_t r0 = t.tok_route_offsets[tok];
                    const std::uint32_t r1 = t.tok_route_offsets[tok + 1u];
                    const std::uint32_t cnt = r1 - r0;
                    float* dst = t.output_f32 + static_cast<std::size_t>(tok) * H;
                    if (cnt == 0u) {
                        std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
                    } else if (cnt == 1u) {
                        std::memcpy(
                            dst, t.partials + static_cast<std::size_t>(t.tok_route_list[r0]) * H,
                            static_cast<std::size_t>(H) * sizeof(float));
                    } else if (cnt == 2u) {
                        sum2_f32_avx2(
                            dst,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0]) * H,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0 + 1u]) * H, H);
                    } else if (cnt == 3u) {
                        sum3_f32_avx2(
                            dst,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0]) * H,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0 + 1u]) * H,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0 + 2u]) * H, H);
                    } else {
                        sum4_f32_avx2(
                            dst,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0]) * H,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0 + 1u]) * H,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0 + 2u]) * H,
                            t.partials + static_cast<std::size_t>(t.tok_route_list[r0 + 3u]) * H, H);
                        for (std::uint32_t k = r0 + 4u; k < r1; ++k) {
                            add_f32_avx2(dst, t.partials + static_cast<std::size_t>(t.tok_route_list[k]) * H, H);
                        }
                    }
                }
            }
        } else if (t.phase == 7u) {
            constexpr std::size_t kAddChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kAddChunk;
                const std::size_t end = std::min(beg + kAddChunk, t.add_len);
                add_f32_avx2(t.add_dst + beg, t.add_src + beg, end - beg);
            }
        } else if (t.phase == 8u) {
            constexpr std::uint32_t kQChunk = 8u;
            for (;;) {
                const std::uint32_t beg = t.next_item.fetch_add(kQChunk, std::memory_order_relaxed);
                if (beg >= t.total_items) break;
                const std::uint32_t end = std::min(beg + kQChunk, t.total_items);
                for (std::uint32_t r = beg; r < end; ++r) {
                    const std::uint32_t tok = t.sorted_routes[r].token;
                    quantize_bf16_row_s64(
                        t.input_bf16 + static_cast<std::size_t>(tok) * H,
                        t.x_grp_i8 + static_cast<std::size_t>(r) * H,
                        t.x_grp_meta + static_cast<std::size_t>(r) * H_s, H);
                }
            }
        } else if (t.phase == 9u) {
            constexpr std::uint32_t kGChunk = 16u;
            for (;;) {
                const std::uint32_t beg = t.next_item.fetch_add(kGChunk, std::memory_order_relaxed);
                if (beg >= t.total_items) break;
                const std::uint32_t end = std::min(beg + kGChunk, t.total_items);
                for (std::uint32_t r = beg; r < end; ++r) {
                    const std::uint32_t tok = t.sorted_routes[r].token;
                    std::memcpy(
                        t.x_grp_i8 + static_cast<std::size_t>(r) * H,
                        t.x_tok_i8 + static_cast<std::size_t>(tok) * H, H);
                    std::memcpy(
                        t.x_grp_meta + static_cast<std::size_t>(r) * H_s,
                        t.x_tok_meta + static_cast<std::size_t>(tok) * H_s,
                        static_cast<std::size_t>(H_s) * sizeof(ActBlockMeta));
                }
            }
        } else if (t.phase == 10u) {
            constexpr std::size_t kZeroChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kZeroChunk;
                const std::size_t end = std::min(beg + kZeroChunk, t.add_len);
                std::memset(t.output_f32 + beg, 0, (end - beg) * sizeof(float));
            }
        } else if (t.phase == 11u) {
            constexpr std::size_t kChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kChunk;
                const std::size_t end = std::min(beg + kChunk, t.add_len);
                convert_f32_to_bf16_avx2(t.bf16_dst + beg, t.add_src + beg, end - beg);
            }
        } else if (t.phase == 12u) {
            constexpr std::size_t kChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kChunk;
                const std::size_t end = std::min(beg + kChunk, t.add_len);
                add_bf16_to_f32_avx2(t.add_dst + beg, t.bf16_src + beg, end - beg);
            }
        } else if (t.phase == 13u) {
            constexpr std::size_t kChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kChunk;
                const std::size_t end = std::min(beg + kChunk, t.add_len);
                merge_f32_bf16_to_bf16_avx2(t.bf16_dst + beg, t.add_src + beg,
                                            t.bf16_src + beg, end - beg);
            }
        } else if (t.phase == 14u) {
            constexpr std::size_t kAddChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kAddChunk;
                const std::size_t end = std::min(beg + kAddChunk, t.add_len);
                sum2_f32_avx2(t.add_dst + beg, t.add_src + beg, t.add_src2 + beg, end - beg);
            }
        } else if (t.phase == 15u) {
            constexpr std::size_t kAddChunk = 16384u;
            for (;;) {
                const std::uint32_t item = t.next_item.fetch_add(1u, std::memory_order_relaxed);
                if (item >= t.total_items) break;
                const std::size_t beg = static_cast<std::size_t>(item) * kAddChunk;
                const std::size_t end = std::min(beg + kAddChunk, t.add_len);
                sum3_f32_avx2(t.add_dst + beg, t.add_dst + beg, t.add_src + beg,
                              t.add_src2 + beg, end - beg);
            }
        }
    }

    void worker_loop(std::uint32_t tid) {
        std::uint64_t seen = 0u;
        for (;;) {
            std::uint32_t spins = 0u;
            while (epoch.load(std::memory_order_acquire) == seen) {
                if (spins < 65536u) {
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

CpuMxfp4Moe::CpuMxfp4Moe(std::uint32_t threads, CpuMoePinPolicy pin, bool use_thp)
    : impl_(std::make_unique<Impl>(threads, pin, use_thp)) {}

CpuMoePinPolicy CpuMxfp4Moe::pin_policy() const noexcept {
    return impl_ ? impl_->pin_policy : CpuMoePinPolicy::Seq;
}

bool CpuMxfp4Moe::use_thp() const noexcept {
    return impl_ ? impl_->use_thp : false;
}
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
        if (tokens > 0u && hidden_size > 0u && output_f32 != nullptr) {
            const std::size_t elems = static_cast<std::size_t>(tokens) * hidden_size;
            if (elems < 16384u || impl_->n_threads <= 1u) {
                std::memset(output_f32, 0, elems * sizeof(float));
            } else {
                impl_->task.output_f32 = output_f32;
                impl_->task.add_len = elems;
                const std::uint32_t items = static_cast<std::uint32_t>((elems + 16383u) / 16384u);
                impl_->dispatch(10u, items);
            }
        }
        return Status::make_ok();
    }
    if ((hidden_size % 32u) != 0u || (inter_size % 32u) != 0u) {
        return Status::invalid_argument("deepseek41 cpu moe: hidden/inter must be multiples of 32", __FILE__, __LINE__);
    }
    for (std::uint32_t r = 0u; r < route_count; ++r) {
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
    for (std::uint32_t i = 0u; i < route_count;) {
        std::uint32_t j = i + 1u;
        while (j < route_count && im.sorted_routes[j].expert == im.sorted_routes[i].expert) ++j;
        const std::uint32_t cnt = j - i;
        if (cnt != 1u) all_single = false;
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

    const bool fuse_mid_quant = (!all_single) && ((inter_size % 64u) == 0u) &&
                                (im.groups.size() * (inter_size / 64u) >= 8u * im.n_threads);
    const bool direct_x_grp = (!all_single) && (route_count <= tokens);
    const bool need_x_tok = all_single || !direct_x_grp;

    if (need_x_tok) {
        if (im.x_tok_i8_buf.size() < tokens * H) {
            im.x_tok_i8_buf.resize(tokens * H);
            if (im.use_thp) maybe_advise_hugepage(im.x_tok_i8_buf.data(), im.x_tok_i8_buf.size());
        }
        if (im.x_tok_meta_buf.size() < tokens * H_s) im.x_tok_meta_buf.resize(tokens * H_s);
    }
    if (!all_single) {
        if (im.x_grp_i8_buf.size() < route_count * H) {
            im.x_grp_i8_buf.resize(route_count * H);
            if (im.use_thp) maybe_advise_hugepage(im.x_grp_i8_buf.data(), im.x_grp_i8_buf.size());
        }
        if (im.x_grp_meta_buf.size() < route_count * H_s) im.x_grp_meta_buf.resize(route_count * H_s);
    }
    if (!fuse_mid_quant) {
        if (im.mid_f32_buf.size() < route_count * I) {
            im.mid_f32_buf.resize(route_count * I);
            if (im.use_thp) maybe_advise_hugepage(im.mid_f32_buf.data(), im.mid_f32_buf.size() * sizeof(float));
        }
    }
    if (im.mid_i8_buf.size() < route_count * I) {
        im.mid_i8_buf.resize(route_count * I);
        if (im.use_thp) maybe_advise_hugepage(im.mid_i8_buf.data(), im.mid_i8_buf.size());
    }
    if (im.mid_meta_buf.size() < route_count * I_s) im.mid_meta_buf.resize(route_count * I_s);
    if (im.partials_buf.size() < route_count * H) {
        im.partials_buf.resize(route_count * H);
        if (im.use_thp) maybe_advise_hugepage(im.partials_buf.data(), im.partials_buf.size() * sizeof(float));
    }

    im.task.experts = experts;
    im.task.sorted_routes = im.sorted_routes.data();
    im.task.groups = im.groups.data();
    im.task.group_count = static_cast<std::uint32_t>(im.groups.size());
    im.task.input_bf16 = input_bf16;
    im.task.x_tok_i8 = im.x_tok_i8_buf.data();
    im.task.x_tok_meta = im.x_tok_meta_buf.data();
    im.task.x_grp_i8 = im.x_grp_i8_buf.data();
    im.task.x_grp_meta = im.x_grp_meta_buf.data();
    im.task.mid_f32 = im.mid_f32_buf.data();
    im.task.mid_i8 = im.mid_i8_buf.data();
    im.task.mid_meta = im.mid_meta_buf.data();
    im.task.partials = im.partials_buf.data();
    im.task.output_f32 = output_f32;
    im.task.tokens = tokens;
    im.task.hidden_size = hidden_size;
    im.task.inter_size = inter_size;
    im.task.swiglu_limit = swiglu_limit;
    im.task.fuse_mid_quant = fuse_mid_quant;

    if (direct_x_grp) {
        if (route_count >= 16u && im.n_threads > 1u) {
            im.dispatch(8u, route_count);
        } else {
            for (std::uint32_t r = 0u; r < route_count; ++r) {
                const std::uint32_t tok = im.sorted_routes[r].token;
                quantize_bf16_row_s64(
                    input_bf16 + static_cast<std::size_t>(tok) * H,
                    im.x_grp_i8_buf.data() + static_cast<std::size_t>(r) * H,
                    im.x_grp_meta_buf.data() + static_cast<std::size_t>(r) * H_s, hidden_size);
            }
        }
    } else {
        if (tokens >= 16u && im.n_threads > 1u) {
            im.dispatch(4u, tokens);
        } else {
            for (std::uint32_t tok = 0u; tok < tokens; ++tok) {
                quantize_bf16_row_s64(
                    input_bf16 + static_cast<std::size_t>(tok) * H,
                    im.x_tok_i8_buf.data() + static_cast<std::size_t>(tok) * H,
                    im.x_tok_meta_buf.data() + static_cast<std::size_t>(tok) * H_s, hidden_size);
            }
        }
        if (!all_single) {
            if (route_count >= 32u && im.n_threads > 1u) {
                im.dispatch(9u, route_count);
            } else {
                for (std::uint32_t r = 0u; r < route_count; ++r) {
                    const std::uint32_t tok = im.sorted_routes[r].token;
                    std::memcpy(
                        im.x_grp_i8_buf.data() + static_cast<std::size_t>(r) * H,
                        im.x_tok_i8_buf.data() + static_cast<std::size_t>(tok) * H, H);
                    std::memcpy(
                        im.x_grp_meta_buf.data() + static_cast<std::size_t>(r) * H_s,
                        im.x_tok_meta_buf.data() + static_cast<std::size_t>(tok) * H_s,
                        static_cast<std::size_t>(H_s) * sizeof(ActBlockMeta));
                }
            }
        }
    }

    if (all_single) {
        const std::uint32_t b0 = choose_base_block(inter_size, im.groups.size(), im.n_threads, 64u, 256u);
        build_tasks_with_tail_split(im.groups, inter_size, b0, 8u, im.n_threads, true, im.work_tasks);
        im.task.tasks = im.work_tasks.data();
        im.dispatch(0u, static_cast<std::uint32_t>(im.work_tasks.size()));
    } else {
        const std::uint32_t b2 = fuse_mid_quant
                                     ? choose_base_block(inter_size, im.groups.size(), im.n_threads, 64u, 256u, 64u)
                                     : choose_base_block(inter_size, im.groups.size(), im.n_threads, 32u, 256u);
        const std::uint32_t min2 = fuse_mid_quant ? 64u : 8u;
        build_tasks_with_tail_split(im.groups, inter_size, b2, min2, im.n_threads, true, im.work_tasks);
        im.task.tasks = im.work_tasks.data();
        im.dispatch(2u, static_cast<std::uint32_t>(im.work_tasks.size()));
    }

    if (!fuse_mid_quant) {
        if (route_count >= 16u && im.n_threads > 1u) {
            im.dispatch(5u, route_count);
        } else {
            for (std::uint32_t r = 0u; r < route_count; ++r) {
                quantize_f32_row_s64(
                    im.mid_f32_buf.data() + static_cast<std::size_t>(r) * I,
                    im.mid_i8_buf.data() + static_cast<std::size_t>(r) * I,
                    im.mid_meta_buf.data() + static_cast<std::size_t>(r) * I_s, inter_size);
            }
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
        std::memset(output_f32, 0, static_cast<std::size_t>(tokens) * H * sizeof(float));
        for (std::uint32_t r = 0u; r < route_count; ++r) {
            const float* pr = im.partials_buf.data() + static_cast<std::size_t>(r) * H;
            float* dst = output_f32 + static_cast<std::size_t>(im.sorted_routes[r].token) * H;
            add_f32_avx2(dst, pr, hidden_size);
        }
    }
    return Status::make_ok();
}

Status CpuMxfp4Moe::add_f32_inplace(float* dst, const float* src, std::size_t count) {
    if (!impl_) return Status::invalid_argument("cpu mxfp4 moe not initialized", __FILE__, __LINE__);
    if (count == 0u || dst == nullptr || src == nullptr) return Status::make_ok();
    constexpr std::size_t kAddChunk = 16384u;
    if (count < 16384u || impl_->n_threads <= 1u) {
        add_f32_avx2(dst, src, count);
        return Status::make_ok();
    }
    impl_->task.add_dst = dst;
    impl_->task.add_src = src;
    impl_->task.add_len = count;
    const std::uint32_t items = static_cast<std::uint32_t>((count + kAddChunk - 1u) / kAddChunk);
    impl_->dispatch(7u, items);
    return Status::make_ok();
}

Status CpuMxfp4Moe::sum2_f32(float* dst, const float* src0, const float* src1, std::size_t count) {
    if (!impl_) return Status::invalid_argument("cpu mxfp4 moe not initialized", __FILE__, __LINE__);
    if (count == 0u || dst == nullptr || src0 == nullptr || src1 == nullptr) return Status::make_ok();
    constexpr std::size_t kAddChunk = 16384u;
    if (count < kAddChunk || impl_->n_threads <= 1u) {
        sum2_f32_avx2(dst, src0, src1, count);
        return Status::make_ok();
    }
    impl_->task.add_dst = dst;
    impl_->task.add_src = src0;
    impl_->task.add_src2 = src1;
    impl_->task.add_len = count;
    const std::uint32_t items = static_cast<std::uint32_t>((count + kAddChunk - 1u) / kAddChunk);
    impl_->dispatch(14u, items);
    return Status::make_ok();
}

Status CpuMxfp4Moe::add2_f32_inplace(float* dst, const float* src0, const float* src1,
                                     std::size_t count) {
    if (!impl_) return Status::invalid_argument("cpu mxfp4 moe not initialized", __FILE__, __LINE__);
    if (count == 0u || dst == nullptr || src0 == nullptr || src1 == nullptr) return Status::make_ok();
    constexpr std::size_t kAddChunk = 16384u;
    if (count < kAddChunk || impl_->n_threads <= 1u) {
        sum3_f32_avx2(dst, dst, src0, src1, count);
        return Status::make_ok();
    }
    impl_->task.add_dst = dst;
    impl_->task.add_src = src0;
    impl_->task.add_src2 = src1;
    impl_->task.add_len = count;
    const std::uint32_t items = static_cast<std::uint32_t>((count + kAddChunk - 1u) / kAddChunk);
    impl_->dispatch(15u, items);
    return Status::make_ok();
}

Status CpuMxfp4Moe::convert_f32_to_bf16(std::uint16_t* dst_bf16, const float* src_f32,
                                        std::size_t count) {
    if (!impl_) return Status::invalid_argument("cpu mxfp4 moe not initialized", __FILE__, __LINE__);
    if (count == 0u || dst_bf16 == nullptr || src_f32 == nullptr) return Status::make_ok();
    constexpr std::size_t kChunk = 16384u;
    if (count < kChunk || impl_->n_threads <= 1u) {
        convert_f32_to_bf16_avx2(dst_bf16, src_f32, count);
        return Status::make_ok();
    }
    impl_->task.bf16_dst = dst_bf16;
    impl_->task.add_src = src_f32;
    impl_->task.add_len = count;
    const std::uint32_t items = static_cast<std::uint32_t>((count + kChunk - 1u) / kChunk);
    impl_->dispatch(11u, items);
    return Status::make_ok();
}

Status CpuMxfp4Moe::add_bf16_to_f32_inplace(float* dst_f32, const std::uint16_t* src_bf16,
                                            std::size_t count) {
    if (!impl_) return Status::invalid_argument("cpu mxfp4 moe not initialized", __FILE__, __LINE__);
    if (count == 0u || dst_f32 == nullptr || src_bf16 == nullptr) return Status::make_ok();
    constexpr std::size_t kChunk = 16384u;
    if (count < kChunk || impl_->n_threads <= 1u) {
        add_bf16_to_f32_avx2(dst_f32, src_bf16, count);
        return Status::make_ok();
    }
    impl_->task.add_dst = dst_f32;
    impl_->task.bf16_src = src_bf16;
    impl_->task.add_len = count;
    const std::uint32_t items = static_cast<std::uint32_t>((count + kChunk - 1u) / kChunk);
    impl_->dispatch(12u, items);
    return Status::make_ok();
}

Status CpuMxfp4Moe::merge_f32_bf16_to_bf16(std::uint16_t* dst_bf16, const float* src_f32,
                                           const std::uint16_t* src_bf16, std::size_t count) {
    if (!impl_) return Status::invalid_argument("cpu mxfp4 moe not initialized", __FILE__, __LINE__);
    if (count == 0u || dst_bf16 == nullptr || src_f32 == nullptr || src_bf16 == nullptr) {
        return Status::make_ok();
    }
    constexpr std::size_t kChunk = 16384u;
    if (count < kChunk || impl_->n_threads <= 1u) {
        merge_f32_bf16_to_bf16_avx2(dst_bf16, src_f32, src_bf16, count);
        return Status::make_ok();
    }
    impl_->task.bf16_dst = dst_bf16;
    impl_->task.add_src = src_f32;
    impl_->task.bf16_src = src_bf16;
    impl_->task.add_len = count;
    const std::uint32_t items = static_cast<std::uint32_t>((count + kChunk - 1u) / kChunk);
    impl_->dispatch(13u, items);
    return Status::make_ok();
}

}
