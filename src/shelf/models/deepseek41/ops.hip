#include <shelf/models/deepseek41/ops.h>

#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace shelf::deepseek41 {
namespace {

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using float2_t = float __attribute__((ext_vector_type(2)));
using float8_t = float __attribute__((ext_vector_type(8)));

constexpr std::uint32_t kE2m1MagT0 = 0x3C383000u;
constexpr std::uint32_t kE2m1MagT1 = 0x4C484440u;

Status hip_check(hipError_t err, const char* expr, const char* file, int line) {
    if (err == hipSuccess) return Status::make_ok();
    return Status::hip_error(expr, hipGetErrorString(err), file, line);
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ float fp16_to_f32(std::uint16_t bits) {
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (u & 0x007FFFFFu) != 0u ? static_cast<std::uint16_t>(0x7FC0u)
                                       : static_cast<std::uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float decode_e8m0(std::uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(e == 0u ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23));
}

__device__ __forceinline__ float inv_e8m0(std::uint8_t sc_u8) {
    return decode_e8m0(static_cast<std::uint8_t>(254u - sc_u8));
}

__device__ __forceinline__ float xor16_f32(float v) {
    const int x = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(
        float, __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ std::uint32_t encode_e4m3_pk4(float a, float b, float c, float d,
                                                         float inv_sc) {
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a * inv_sc, -448.0f), 448.0f),
                                         fminf(fmaxf(b * inv_sc, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c * inv_sc, -448.0f), 448.0f),
                                         fminf(fmaxf(d * inv_sc, -448.0f), 448.0f), pk, true);
    return static_cast<std::uint32_t>(pk);
}

__device__ __forceinline__ std::uint8_t encode_e4m3_hw(float v_scaled) {
    const float cv = fminf(fmaxf(v_scaled, -448.0f), 448.0f);
    return static_cast<std::uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(cv, cv, 0, false) & 0xFFu);
}

__device__ __forceinline__ std::uint8_t encode_e8m0_ceil(float amax, float max_inv) {
    const float x = amax * max_inv;
    const std::uint32_t bits = __float_as_uint(x);
    const int exp_x = static_cast<int>((bits >> 23) & 0xFFu);
    const std::uint32_t man = bits & 0x7FFFFFu;
    int e = exp_x + (man != 0u ? 1 : 0);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return static_cast<std::uint8_t>(e);
}

__device__ __forceinline__ float decode_e4m3(std::uint8_t b) {
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<std::uint32_t>(b), 0);
}

__device__ __forceinline__ std::uint8_t encode_e4m3(float v) {
    const std::uint32_t sign = (__float_as_uint(v) >> 31) & 1u;
    float av = fabsf(v);
    if (av > 448.0f) av = 448.0f;
    if (av == 0.0f) return static_cast<std::uint8_t>(sign << 7);
    if (av < 0.015625f) {
        int q = __float2int_rn(av * 512.0f);
        if (q < 0) q = 0;
        if (q >= 8) {
            return static_cast<std::uint8_t>((sign << 7) | (1u << 3));
        }
        return static_cast<std::uint8_t>((sign << 7) | static_cast<std::uint32_t>(q));
    }
    const std::uint32_t bits = __float_as_uint(av);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const float frac = __uint_as_float((bits & 0x7FFFFFu) | 0x3F800000u) - 1.0f;
    int man = __float2int_rn(frac * 8.0f);
    if (man >= 8) {
        man = 0;
        ++exp;
    }
    int biased = exp + 7;
    if (biased <= 0) {
        int q = __float2int_rn(av * 512.0f);
        if (q > 7) q = 7;
        return static_cast<std::uint8_t>((sign << 7) | static_cast<std::uint32_t>(q));
    }
    if (biased > 15 || (biased == 15 && man > 6)) {
        biased = 15;
        man = 6;
    }
    return static_cast<std::uint8_t>((sign << 7) | (static_cast<std::uint32_t>(biased) << 3) |
                                     static_cast<std::uint32_t>(man));
}

__device__ __forceinline__ float quant_e2m1_roundtrip(float v) {
    const float av = fabsf(v);
    float q = 0.0f;
    if (av < 0.25f) q = 0.0f;
    else if (av <= 0.75f) q = 0.5f;
    else if (av < 1.25f) q = 1.0f;
    else if (av <= 1.75f) q = 1.5f;
    else if (av < 2.5f) q = 2.0f;
    else if (av <= 3.5f) q = 3.0f;
    else if (av < 5.0f) q = 4.0f;
    else q = 6.0f;
    return signbit(v) ? -q : q;
}

__device__ __forceinline__ std::uint8_t encode_e2m1(float v) {
    const float av = fabsf(v);
    std::uint32_t mag = 0u;
    if (av < 0.25f) mag = 0u;
    else if (av <= 0.75f) mag = 1u;
    else if (av < 1.25f) mag = 2u;
    else if (av <= 1.75f) mag = 3u;
    else if (av < 2.5f) mag = 4u;
    else if (av <= 3.5f) mag = 5u;
    else if (av < 5.0f) mag = 6u;
    else mag = 7u;
    return static_cast<std::uint8_t>((signbit(v) ? 8u : 0u) | mag);
}

__device__ __forceinline__ float decode_e2m1(std::uint8_t code) {
    const std::uint32_t c = static_cast<std::uint32_t>(code);
    const std::uint32_t fp8 =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, c & 7u) | ((c & 8u) << 4u);
    return __builtin_amdgcn_cvt_f32_fp8(fp8, 0);
}

__device__ __forceinline__ float half_wave_sum(float v) {
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 16);
    }
    return v;
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    v = wave_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = lane < 8 ? smem[lane] : 0.0f;
        out = wave_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

using bf16x8_t = short __attribute__((ext_vector_type(8)));

__device__ __align__(16) std::uint8_t kZeroKvRow[544];

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void wave_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

__host__ __device__ __forceinline__ std::uint32_t r4d_cliff_rows(std::uint32_t rows,
                                                                 std::uint32_t per_row,
                                                                 std::uint32_t waves) {
    constexpr std::uint32_t kCliffWaves = 2048u;
    constexpr std::uint32_t kCliffWindow = 32u;
    if ((static_cast<std::uint64_t>(per_row) * waves) % kCliffWaves == 0u) return rows;
    std::uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const std::uint64_t w = (static_cast<std::uint64_t>(r) * per_row * waves) % kCliffWaves;
        if (w != 0u && w <= kCliffWaves - kCliffWindow) return r;
    }
    return rows;
}

__device__ __forceinline__ void store_u4_lds(std::uint8_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

__device__ __forceinline__ float8_t wmma_bf16(uint4 a, uint4 b, float8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(bf16x8_t, a), __builtin_bit_cast(bf16x8_t, b), c);
}

__device__ __forceinline__ std::uint32_t wave_incl_scan_u32(std::uint32_t v, std::uint32_t lane) {
    std::uint32_t n = __shfl_up(v, 1, 32);
    if (lane >= 1u) v += n;
    n = __shfl_up(v, 2, 32);
    if (lane >= 2u) v += n;
    n = __shfl_up(v, 4, 32);
    if (lane >= 4u) v += n;
    n = __shfl_up(v, 8, 32);
    if (lane >= 8u) v += n;
    n = __shfl_up(v, 16, 32);
    if (lane >= 16u) v += n;
    return v;
}

__device__ __forceinline__ std::uint32_t ds_sortable_key(float v) {
    const std::uint32_t u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ex2_fast(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ std::uint32_t f32_rne_hi_bits(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

__device__ __forceinline__ uint4 fp8x8_to_bf16_u4(std::uint32_t c0, std::uint32_t c1, float sc) {
    const float2_t a0 = __builtin_amdgcn_cvt_pk_f32_fp8(c0, 0);
    const float2_t a1 = __builtin_amdgcn_cvt_pk_f32_fp8(c0, 1);
    const float2_t b0 = __builtin_amdgcn_cvt_pk_f32_fp8(c1, 0);
    const float2_t b1 = __builtin_amdgcn_cvt_pk_f32_fp8(c1, 1);
    const std::uint32_t w0 = __builtin_amdgcn_perm(
        __float_as_uint(a0[1] * sc), __float_as_uint(a0[0] * sc), 0x07060302u);
    const std::uint32_t w1 = __builtin_amdgcn_perm(
        __float_as_uint(a1[1] * sc), __float_as_uint(a1[0] * sc), 0x07060302u);
    const std::uint32_t w2 = __builtin_amdgcn_perm(
        __float_as_uint(b0[1] * sc), __float_as_uint(b0[0] * sc), 0x07060302u);
    const std::uint32_t w3 = __builtin_amdgcn_perm(
        __float_as_uint(b1[1] * sc), __float_as_uint(b1[0] * sc), 0x07060302u);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ uint4 fp4x8_to_bf16_u4(std::uint32_t q4, float sc) {
    const std::uint32_t ev =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, q4 & 0x07070707u) |
        ((q4 & 0x08080808u) << 4u);
    const std::uint32_t oq = q4 >> 4u;
    const std::uint32_t od =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, oq & 0x07070707u) |
        ((oq & 0x08080808u) << 4u);
    const float2_t e0 = __builtin_amdgcn_cvt_pk_f32_fp8(ev, 0);
    const float2_t e1 = __builtin_amdgcn_cvt_pk_f32_fp8(ev, 1);
    const float2_t o0 = __builtin_amdgcn_cvt_pk_f32_fp8(od, 0);
    const float2_t o1 = __builtin_amdgcn_cvt_pk_f32_fp8(od, 1);
    const std::uint32_t w0 = __builtin_amdgcn_perm(
        __float_as_uint(o0[0] * sc), __float_as_uint(e0[0] * sc), 0x07060302u);
    const std::uint32_t w1 = __builtin_amdgcn_perm(
        __float_as_uint(o0[1] * sc), __float_as_uint(e0[1] * sc), 0x07060302u);
    const std::uint32_t w2 = __builtin_amdgcn_perm(
        __float_as_uint(o1[0] * sc), __float_as_uint(e1[0] * sc), 0x07060302u);
    const std::uint32_t w3 = __builtin_amdgcn_perm(
        __float_as_uint(o1[1] * sc), __float_as_uint(e1[1] * sc), 0x07060302u);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ float dot32_fp8_preloaded(uint4 a0, uint4 a1, const std::uint8_t* b_ptr) {
    const uint4 b0 = *reinterpret_cast<const uint4*>(b_ptr);
    const uint4 b1 = *reinterpret_cast<const uint4*>(b_ptr + 16);
    float p0 = 0.0f;
    float p1 = 0.0f;
    p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.x, b0.x, p0);
    p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.y, b0.y, p1);
    p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.z, b0.z, p0);
    p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.w, b0.w, p1);
    p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.x, b1.x, p0);
    p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.y, b1.y, p1);
    p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.z, b1.z, p0);
    p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.w, b1.w, p1);
    return p0 + p1;
}

__device__ __forceinline__ float dot32_fp8_u4(const std::uint8_t* a_ptr, const std::uint8_t* b_ptr) {
    const uint4 a0 = *reinterpret_cast<const uint4*>(a_ptr);
    const uint4 a1 = *reinterpret_cast<const uint4*>(a_ptr + 16);
    return dot32_fp8_preloaded(a0, a1, b_ptr);
}

__device__ __forceinline__ void decode_mxfp4_32_fp8(const std::uint8_t* w_ptr,
                                                    std::uint32_t (&ev)[4],
                                                    std::uint32_t (&od)[4]) {
    const uint4 w = *reinterpret_cast<const uint4*>(w_ptr);
    auto dec = [](std::uint32_t q4, std::uint32_t& e_out, std::uint32_t& o_out) {
        e_out = __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, q4 & 0x07070707u) |
                ((q4 & 0x08080808u) << 4u);
        const std::uint32_t odd_q = q4 >> 4u;
        o_out = __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, odd_q & 0x07070707u) |
                ((odd_q & 0x08080808u) << 4u);
    };
    dec(w.x, ev[0], od[0]);
    dec(w.y, ev[1], od[1]);
    dec(w.z, ev[2], od[2]);
    dec(w.w, ev[3], od[3]);
}

__device__ __forceinline__ float dot32_mxfp4_decoded(const std::uint32_t (&ev)[4],
                                                     const std::uint32_t (&od)[4],
                                                     uint4 a0, uint4 a1) {
    auto step8 = [](std::uint32_t ew, std::uint32_t ow, std::uint32_t alo, std::uint32_t ahi,
                    float acc) -> float {
        const std::uint32_t ea = __builtin_amdgcn_perm(ahi, alo, 0x06040200u);
        const std::uint32_t oa = __builtin_amdgcn_perm(ahi, alo, 0x07050301u);
        acc = __builtin_amdgcn_dot4_f32_fp8_fp8(ew, ea, acc);
        acc = __builtin_amdgcn_dot4_f32_fp8_fp8(ow, oa, acc);
        return acc;
    };
    float p0 = 0.0f;
    float p1 = 0.0f;
    p0 = step8(ev[0], od[0], a0.x, a0.y, p0);
    p1 = step8(ev[1], od[1], a0.z, a0.w, p1);
    p0 = step8(ev[2], od[2], a1.x, a1.y, p0);
    p1 = step8(ev[3], od[3], a1.z, a1.w, p1);
    return p0 + p1;
}

__device__ __forceinline__ float dot32_mxfp4_preloaded(uint4 a0, uint4 a1, const std::uint8_t* w_ptr) {
    const uint4 w = *reinterpret_cast<const uint4*>(w_ptr);

    auto step8 = [](std::uint32_t q4, std::uint32_t alo, std::uint32_t ahi, float acc) -> float {
        const std::uint32_t even_w =
            __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, q4 & 0x07070707u) |
            ((q4 & 0x08080808u) << 4u);
        const std::uint32_t odd_q = q4 >> 4u;
        const std::uint32_t odd_w =
            __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, odd_q & 0x07070707u) |
            ((odd_q & 0x08080808u) << 4u);
        const std::uint32_t even_a = __builtin_amdgcn_perm(ahi, alo, 0x06040200u);
        const std::uint32_t odd_a = __builtin_amdgcn_perm(ahi, alo, 0x07050301u);
        acc = __builtin_amdgcn_dot4_f32_fp8_fp8(even_w, even_a, acc);
        acc = __builtin_amdgcn_dot4_f32_fp8_fp8(odd_w, odd_a, acc);
        return acc;
    };

    float p0 = 0.0f;
    float p1 = 0.0f;
    p0 = step8(w.x, a0.x, a0.y, p0);
    p1 = step8(w.y, a0.z, a0.w, p1);
    p0 = step8(w.z, a1.x, a1.y, p0);
    p1 = step8(w.w, a1.z, a1.w, p1);
    return p0 + p1;
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    float acc = 0.0f;
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.x & 0xFFFFu)) * bf16_to_f32(static_cast<std::uint16_t>(b.x & 0xFFFFu));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.x >> 16)) * bf16_to_f32(static_cast<std::uint16_t>(b.x >> 16));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.y & 0xFFFFu)) * bf16_to_f32(static_cast<std::uint16_t>(b.y & 0xFFFFu));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.y >> 16)) * bf16_to_f32(static_cast<std::uint16_t>(b.y >> 16));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.z & 0xFFFFu)) * bf16_to_f32(static_cast<std::uint16_t>(b.z & 0xFFFFu));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.z >> 16)) * bf16_to_f32(static_cast<std::uint16_t>(b.z >> 16));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.w & 0xFFFFu)) * bf16_to_f32(static_cast<std::uint16_t>(b.w & 0xFFFFu));
    acc += bf16_to_f32(static_cast<std::uint16_t>(a.w >> 16)) * bf16_to_f32(static_cast<std::uint16_t>(b.w >> 16));
    return acc;
}

__global__ void embed_expand_kernel(const std::uint32_t* token_ids, const std::uint16_t* embed_w,
                                    std::uint16_t* h_out, float* pre_mix_out, std::uint32_t tokens,
                                    std::uint32_t hc_mult, std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    if (t >= tokens) return;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden_size) {
        const std::uint32_t tid = token_ids[t];
        const std::uint16_t val = embed_w[static_cast<std::size_t>(tid) * hidden_size + d];
        for (std::uint32_t c = 0; c < hc_mult; ++c) {
            h_out[(static_cast<std::size_t>(t) * hc_mult + c) * hidden_size + d] = val;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < hc_mult) {
        pre_mix_out[static_cast<std::size_t>(t) * hc_mult + threadIdx.x] = (threadIdx.x == 0u) ? 1.0f : 0.0f;
    }
}

__global__ void expand_embedded_rows_kernel(const std::uint16_t* src_rows, std::uint16_t* h_out,
                                            float* pre_mix_out, std::uint32_t tokens,
                                            std::uint32_t hc_mult, std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    if (t >= tokens) return;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden_size) {
        const std::uint16_t val = src_rows[static_cast<std::size_t>(t) * hidden_size + d];
        for (std::uint32_t c = 0; c < hc_mult; ++c) {
            h_out[(static_cast<std::size_t>(t) * hc_mult + c) * hidden_size + d] = val;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < hc_mult) {
        pre_mix_out[static_cast<std::size_t>(t) * hc_mult + threadIdx.x] = (threadIdx.x == 0u) ? 1.0f : 0.0f;
    }
}

__global__ void engram_gate_add_kernel(std::uint16_t* h, const std::uint16_t* kv,
                                       const float* qk_weight, std::uint32_t tokens,
                                       std::uint32_t hc_mult, std::uint32_t hidden_size, float eps) {
    __shared__ float sh_h2[8];
    __shared__ float sh_k2[8];
    __shared__ float sh_dot[8];
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t c = blockIdx.x;
    if (t >= tokens || c >= hc_mult) return;

    const std::size_t h_base = (static_cast<std::size_t>(t) * hc_mult + c) * hidden_size;
    const std::size_t kv_stride = static_cast<std::size_t>(hc_mult + 1u) * hidden_size;
    const std::size_t k_base = static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(c) * hidden_size;
    const std::size_t v_base = static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(hc_mult) * hidden_size;
    const std::size_t w_base = static_cast<std::size_t>(c) * hidden_size;

    float sum_h2 = 0.0f;
    float sum_k2 = 0.0f;
    float sum_dot = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float hv = bf16_to_f32(h[h_base + i]);
        const float kv_v = bf16_to_f32(kv[k_base + i]);
        sum_h2 += hv * hv;
        sum_k2 += kv_v * kv_v;
        sum_dot += hv * qk_weight[w_base + i] * kv_v;
    }

    const float total_h2 = block_sum_256(sum_h2, sh_h2);
    const float total_k2 = block_sum_256(sum_k2, sh_k2);
    const float total_dot = block_sum_256(sum_dot, sh_dot);

    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    const float rstd = rsqrtf(total_h2 * inv_h + eps) * rsqrtf(total_k2 * inv_h + eps);
    const float dot = total_dot * rstd * rsqrtf(static_cast<float>(hidden_size));
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float signed_mag = copysignf(mag, dot);
    const float gate = 1.0f / (1.0f + expf(-signed_mag));

    for (std::uint32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float hv = bf16_to_f32(h[h_base + i]);
        const float vv = bf16_to_f32(kv[v_base + i]);
        h[h_base + i] = f32_to_bf16_rne(hv + gate * vv);
    }
}

constexpr std::uint32_t kMhcSplitK = 4u;

__global__ void __launch_bounds__(256)
mhc_mix_dot_prefill_kernel(const std::uint16_t* __restrict__ h, const float* __restrict__ fn,
                           float* __restrict__ partials, std::uint32_t tokens,
                           std::uint32_t hidden_size) {
    __shared__ __align__(16) std::uint16_t lds_h[16u][136u];
    const std::uint32_t t0 = blockIdx.x << 4;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t load_t = tid >> 4;
    const std::uint32_t load_k = (tid & 15u) << 3;
    const bool load_valid = (t0 + load_t) < tokens;

    const std::uint32_t hc_dim = 4u * hidden_size;
    const std::uint32_t k_tiles = hc_dim >> 7;
    const std::uint32_t kt_per = (k_tiles + kMhcSplitK - 1u) / kMhcSplitK;
    const std::uint32_t kt_lo = sp * kt_per;
    const std::uint32_t kt_hi = (kt_lo + kt_per < k_tiles) ? (kt_lo + kt_per) : k_tiles;

    const std::uint16_t* const h_load_base =
        load_valid ? (h + static_cast<std::size_t>(t0 + load_t) * hc_dim + load_k) : nullptr;
    const std::uint32_t m0 = wid * 3u;
    const std::uint32_t m1 = m0 + 1u;
    const std::uint32_t m2 = m0 + 2u;
    const std::uint32_t fn_lane = lane << 2;
    const float* const fn0_base = fn + static_cast<std::size_t>(m0) * hc_dim + fn_lane;
    const float* const fn1_base = fn + static_cast<std::size_t>(m1) * hc_dim + fn_lane;
    const float* const fn2_base = fn + static_cast<std::size_t>(m2) * hc_dim + fn_lane;

    float acc0[16];
    float acc1[16];
    float acc2[16];
    #pragma unroll
    for (int tb = 0; tb < 16; ++tb) {
        acc0[tb] = 0.0f;
        acc1[tb] = 0.0f;
        acc2[tb] = 0.0f;
    }
    float my_sq = 0.0f;

    uint4 cur_h = make_uint4(0u, 0u, 0u, 0u);
    if (load_valid && kt_lo < kt_hi) {
        cur_h = *reinterpret_cast<const uint4*>(h_load_base + (static_cast<std::size_t>(kt_lo) << 7));
    }

    for (std::uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        if (kt > kt_lo) lds_barrier();
        *reinterpret_cast<uint4*>(&lds_h[load_t][load_k]) = cur_h;
        my_sq += dot8_bf16_u4(cur_h, cur_h);
        lds_barrier();

        uint4 next_h = make_uint4(0u, 0u, 0u, 0u);
        if (load_valid && (kt + 1u) < kt_hi) {
            next_h = *reinterpret_cast<const uint4*>(
                h_load_base + (static_cast<std::size_t>(kt + 1u) << 7));
        }

        const std::size_t k_off = static_cast<std::size_t>(kt) << 7;
        const float4 f0 = *reinterpret_cast<const float4*>(fn0_base + k_off);
        const float4 f1 = *reinterpret_cast<const float4*>(fn1_base + k_off);
        const float4 f2 = *reinterpret_cast<const float4*>(fn2_base + k_off);

        #pragma unroll
        for (int tb = 0; tb < 16; ++tb) {
            const uint2 hv = *reinterpret_cast<const uint2*>(&lds_h[tb][fn_lane]);
            const float h0 = bf16_to_f32(static_cast<std::uint16_t>(hv.x & 0xFFFFu));
            const float h1 = bf16_to_f32(static_cast<std::uint16_t>(hv.x >> 16));
            const float h2 = bf16_to_f32(static_cast<std::uint16_t>(hv.y & 0xFFFFu));
            const float h3 = bf16_to_f32(static_cast<std::uint16_t>(hv.y >> 16));
            acc0[tb] = __builtin_fmaf(h0, f0.x, acc0[tb]);
            acc0[tb] = __builtin_fmaf(h1, f0.y, acc0[tb]);
            acc0[tb] = __builtin_fmaf(h2, f0.z, acc0[tb]);
            acc0[tb] = __builtin_fmaf(h3, f0.w, acc0[tb]);
            acc1[tb] = __builtin_fmaf(h0, f1.x, acc1[tb]);
            acc1[tb] = __builtin_fmaf(h1, f1.y, acc1[tb]);
            acc1[tb] = __builtin_fmaf(h2, f1.z, acc1[tb]);
            acc1[tb] = __builtin_fmaf(h3, f1.w, acc1[tb]);
            acc2[tb] = __builtin_fmaf(h0, f2.x, acc2[tb]);
            acc2[tb] = __builtin_fmaf(h1, f2.y, acc2[tb]);
            acc2[tb] = __builtin_fmaf(h2, f2.z, acc2[tb]);
            acc2[tb] = __builtin_fmaf(h3, f2.w, acc2[tb]);
        }
        cur_h = next_h;
    }

    my_sq = half_wave_sum(my_sq);
    if ((tid & 15u) == 0u && load_valid) {
        partials[(static_cast<std::size_t>(t0 + load_t) * 25u + 24u) * kMhcSplitK + sp] = my_sq;
    }
    #pragma unroll
    for (int tb = 0; tb < 16; ++tb) {
        const std::uint32_t t = t0 + static_cast<std::uint32_t>(tb);
        if (t >= tokens) break;
        const float s0 = wave_sum(acc0[tb]);
        const float s1 = wave_sum(acc1[tb]);
        const float s2 = wave_sum(acc2[tb]);
        if (lane == 0u) {
            const std::size_t base = static_cast<std::size_t>(t) * 25u;
            partials[(base + m0) * kMhcSplitK + sp] = s0;
            partials[(base + m1) * kMhcSplitK + sp] = s1;
            partials[(base + m2) * kMhcSplitK + sp] = s2;
        }
    }
}

__global__ void __launch_bounds__(256)
mhc_mix_dot_kernel(const std::uint16_t* __restrict__ h, const float* __restrict__ fn,
                   float* __restrict__ partials, std::uint32_t tokens, std::uint32_t hc_mult,
                   std::uint32_t hidden_size) {
    __shared__ float smem[8];
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t t = blockIdx.z;
    const std::uint32_t mix_hc = (2u + hc_mult) * hc_mult;
    if (t >= tokens || m > mix_hc) return;

    const std::uint32_t hc_dim = hc_mult * hidden_size;
    const std::uint32_t vec_n = hc_dim >> 3;
    const std::uint32_t chunk = (vec_n + kMhcSplitK - 1u) / kMhcSplitK;
    const std::uint32_t i_lo = sp * chunk;
    const std::uint32_t i_hi = (i_lo + chunk < vec_n) ? (i_lo + chunk) : vec_n;

    const std::uint16_t* h_row = h + static_cast<std::size_t>(t) * hc_dim;
    const auto* h_u4 = reinterpret_cast<const uint4*>(h_row);
    const std::size_t out_idx =
        (static_cast<std::size_t>(t) * (mix_hc + 1u) + m) * kMhcSplitK + sp;

    if (m == mix_hc) {
        float sum_sq = 0.0f;
        for (std::uint32_t i = i_lo + threadIdx.x; i < i_hi; i += blockDim.x) {
            const uint4 v = h_u4[i];
            sum_sq += dot8_bf16_u4(v, v);
        }
        const float total = block_sum_256(sum_sq, smem);
        if (threadIdx.x == 0u) {
            partials[out_idx] = total;
        }
        return;
    }

    const float* fn_row = fn + static_cast<std::size_t>(m) * hc_dim;
    const auto* fn_f4 = reinterpret_cast<const float4*>(fn_row);
    float dot = 0.0f;
    for (std::uint32_t i = i_lo + threadIdx.x; i < i_hi; i += blockDim.x) {
        const uint4 hv = h_u4[i];
        const float4 f0 = fn_f4[i * 2u];
        const float4 f1 = fn_f4[i * 2u + 1u];
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.x & 0xFFFFu)) * f0.x;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.x >> 16)) * f0.y;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.y & 0xFFFFu)) * f0.z;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.y >> 16)) * f0.w;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.z & 0xFFFFu)) * f1.x;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.z >> 16)) * f1.y;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.w & 0xFFFFu)) * f1.z;
        dot += bf16_to_f32(static_cast<std::uint16_t>(hv.w >> 16)) * f1.w;
    }
    const float val = block_sum_256(dot, smem);
    if (threadIdx.x == 0u) {
        partials[out_idx] = val;
    }
}

__global__ void mhc_mix_sinkhorn_kernel(const float* __restrict__ scale, const float* __restrict__ base,
                                        const float* __restrict__ partials, float* __restrict__ next_pre,
                                        float* __restrict__ post, float* __restrict__ comb,
                                        std::uint32_t tokens, std::uint32_t hc_mult,
                                        std::uint32_t hidden_size, std::uint32_t sinkhorn_iters,
                                        float norm_eps, float hc_eps) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;

    const std::uint32_t mix_hc = (2u + hc_mult) * hc_mult;
    const std::uint32_t hc_dim = hc_mult * hidden_size;
    const float* pt = partials + static_cast<std::size_t>(t) * (mix_hc + 1u) * kMhcSplitK;

    auto reduce_m = [&](std::uint32_t m) -> float {
        const float* p = pt + static_cast<std::size_t>(m) * kMhcSplitK;
        return (p[0] + p[1]) + (p[2] + p[3]);
    };

    const float rsqrt_val = rsqrtf(reduce_m(mix_hc) / static_cast<float>(hc_dim) + norm_eps);
    const float s0 = scale[0];
    const float s1 = scale[1];
    const float s2 = scale[2];

    float* np = next_pre + static_cast<std::size_t>(t) * hc_mult;
    float* po = post + static_cast<std::size_t>(t) * hc_mult;
    float* cm = comb + static_cast<std::size_t>(t) * hc_mult * hc_mult;

    for (std::uint32_t j = 0; j < hc_mult; ++j) {
        const float vp = (reduce_m(j) * rsqrt_val) * s0 + base[j];
        np[j] = 1.0f / (1.0f + expf(-vp)) + hc_eps;
        const float vq = (reduce_m(hc_mult + j) * rsqrt_val) * s1 + base[hc_mult + j];
        po[j] = 2.0f / (1.0f + expf(-vq));
    }

    if (hc_mult == 4u) {
        float c00 = (reduce_m(8u) * rsqrt_val) * s2 + base[8u];
        float c01 = (reduce_m(9u) * rsqrt_val) * s2 + base[9u];
        float c02 = (reduce_m(10u) * rsqrt_val) * s2 + base[10u];
        float c03 = (reduce_m(11u) * rsqrt_val) * s2 + base[11u];
        float c10 = (reduce_m(12u) * rsqrt_val) * s2 + base[12u];
        float c11 = (reduce_m(13u) * rsqrt_val) * s2 + base[13u];
        float c12 = (reduce_m(14u) * rsqrt_val) * s2 + base[14u];
        float c13 = (reduce_m(15u) * rsqrt_val) * s2 + base[15u];
        float c20 = (reduce_m(16u) * rsqrt_val) * s2 + base[16u];
        float c21 = (reduce_m(17u) * rsqrt_val) * s2 + base[17u];
        float c22 = (reduce_m(18u) * rsqrt_val) * s2 + base[18u];
        float c23 = (reduce_m(19u) * rsqrt_val) * s2 + base[19u];
        float c30 = (reduce_m(20u) * rsqrt_val) * s2 + base[20u];
        float c31 = (reduce_m(21u) * rsqrt_val) * s2 + base[21u];
        float c32 = (reduce_m(22u) * rsqrt_val) * s2 + base[22u];
        float c33 = (reduce_m(23u) * rsqrt_val) * s2 + base[23u];

        auto softmax4 = [&](float& a, float& b, float& c, float& d) {
            const float mx = fmaxf(fmaxf(a, b), fmaxf(c, d));
            a = expf(a - mx);
            b = expf(b - mx);
            c = expf(c - mx);
            d = expf(d - mx);
            const float inv = 1.0f / (a + b + c + d);
            a = a * inv + hc_eps;
            b = b * inv + hc_eps;
            c = c * inv + hc_eps;
            d = d * inv + hc_eps;
        };
        auto norm4 = [&](float& a, float& b, float& c, float& d) {
            const float inv = 1.0f / ((a + b) + (c + d) + hc_eps);
            a *= inv;
            b *= inv;
            c *= inv;
            d *= inv;
        };

        softmax4(c00, c01, c02, c03);
        softmax4(c10, c11, c12, c13);
        softmax4(c20, c21, c22, c23);
        softmax4(c30, c31, c32, c33);

        norm4(c00, c10, c20, c30);
        norm4(c01, c11, c21, c31);
        norm4(c02, c12, c22, c32);
        norm4(c03, c13, c23, c33);

        for (std::uint32_t it = 1u; it < sinkhorn_iters; ++it) {
            norm4(c00, c01, c02, c03);
            norm4(c10, c11, c12, c13);
            norm4(c20, c21, c22, c23);
            norm4(c30, c31, c32, c33);
            norm4(c00, c10, c20, c30);
            norm4(c01, c11, c21, c31);
            norm4(c02, c12, c22, c32);
            norm4(c03, c13, c23, c33);
        }

        cm[0] = c00; cm[1] = c01; cm[2] = c02; cm[3] = c03;
        cm[4] = c10; cm[5] = c11; cm[6] = c12; cm[7] = c13;
        cm[8] = c20; cm[9] = c21; cm[10] = c22; cm[11] = c23;
        cm[12] = c30; cm[13] = c31; cm[14] = c32; cm[15] = c33;
        return;
    }

    float cmat[64];
    for (std::uint32_t j = 0; j < hc_mult; ++j) {
        float rmax = -1e30f;
        for (std::uint32_t k = 0; k < hc_mult; ++k) {
            const std::uint32_t idx = j * hc_mult + k;
            const float v = (reduce_m(2u * hc_mult + idx) * rsqrt_val) * s2 + base[2u * hc_mult + idx];
            cmat[idx] = v;
            if (v > rmax) rmax = v;
        }
        float rsum = 0.0f;
        for (std::uint32_t k = 0; k < hc_mult; ++k) {
            const float e = expf(cmat[j * hc_mult + k] - rmax);
            cmat[j * hc_mult + k] = e;
            rsum += e;
        }
        for (std::uint32_t k = 0; k < hc_mult; ++k) {
            cmat[j * hc_mult + k] = cmat[j * hc_mult + k] / rsum + hc_eps;
        }
    }

    for (std::uint32_t k = 0; k < hc_mult; ++k) {
        float csum = 0.0f;
        for (std::uint32_t j = 0; j < hc_mult; ++j) csum += cmat[j * hc_mult + k];
        const float inv = 1.0f / (csum + hc_eps);
        for (std::uint32_t j = 0; j < hc_mult; ++j) cmat[j * hc_mult + k] *= inv;
    }

    for (std::uint32_t it = 1u; it < sinkhorn_iters; ++it) {
        for (std::uint32_t j = 0; j < hc_mult; ++j) {
            float rsum = 0.0f;
            for (std::uint32_t k = 0; k < hc_mult; ++k) rsum += cmat[j * hc_mult + k];
            const float inv = 1.0f / (rsum + hc_eps);
            for (std::uint32_t k = 0; k < hc_mult; ++k) cmat[j * hc_mult + k] *= inv;
        }
        for (std::uint32_t k = 0; k < hc_mult; ++k) {
            float csum = 0.0f;
            for (std::uint32_t j = 0; j < hc_mult; ++j) csum += cmat[j * hc_mult + k];
            const float inv = 1.0f / (csum + hc_eps);
            for (std::uint32_t j = 0; j < hc_mult; ++j) cmat[j * hc_mult + k] *= inv;
        }
    }

    for (std::uint32_t i = 0; i < hc_mult * hc_mult; ++i) {
        cm[i] = cmat[i];
    }
}

__global__ void __launch_bounds__(256)
mhc_pre_norm_kernel(const std::uint16_t* __restrict__ h, const float* __restrict__ pre_mix,
                    const std::uint16_t* __restrict__ norm_w, std::uint16_t* __restrict__ out,
                    std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                    float eps, std::uint16_t* __restrict__ raw_out) {
    __shared__ float smem[8];
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    const float* pm = pre_mix + static_cast<std::size_t>(t) * hc_mult;
    const std::uint16_t* h_t = h + static_cast<std::size_t>(t) * hc_mult * hidden_size;
    std::uint16_t* out_t = out + static_cast<std::size_t>(t) * hidden_size;
    std::uint16_t* raw_t = raw_out ? (raw_out + static_cast<std::size_t>(t) * hidden_size) : nullptr;

    if (hc_mult == 4u && (hidden_size & 7u) == 0u && hidden_size <= 8192u) {
        const std::uint32_t vec_n = hidden_size >> 3;
        const float pm0 = pm[0];
        const float pm1 = pm[1];
        const float pm2 = pm[2];
        const float pm3 = pm[3];
        const auto* h0_u4 = reinterpret_cast<const uint4*>(h_t);
        const auto* h1_u4 = reinterpret_cast<const uint4*>(h_t + hidden_size);
        const auto* h2_u4 = reinterpret_cast<const uint4*>(h_t + static_cast<std::size_t>(2u) * hidden_size);
        const auto* h3_u4 = reinterpret_cast<const uint4*>(h_t + static_cast<std::size_t>(3u) * hidden_size);
        float cached[4][8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (std::uint32_t slot = 0u; slot < 4u; ++slot) {
            const std::uint32_t vi = threadIdx.x + slot * 256u;
            if (vi < vec_n) {
                const uint4 r0 = h0_u4[vi];
                const uint4 r1 = h1_u4[vi];
                const uint4 r2 = h2_u4[vi];
                const uint4 r3 = h3_u4[vi];
                float acc[8];
                acc[0] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.x & 0xFFFFu)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.x & 0xFFFFu)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.x & 0xFFFFu)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.x & 0xFFFFu));
                acc[1] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.x >> 16)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.x >> 16)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.x >> 16)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.x >> 16));
                acc[2] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.y & 0xFFFFu)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.y & 0xFFFFu)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.y & 0xFFFFu)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.y & 0xFFFFu));
                acc[3] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.y >> 16)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.y >> 16)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.y >> 16)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.y >> 16));
                acc[4] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.z & 0xFFFFu)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.z & 0xFFFFu)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.z & 0xFFFFu)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.z & 0xFFFFu));
                acc[5] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.z >> 16)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.z >> 16)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.z >> 16)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.z >> 16));
                acc[6] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.w & 0xFFFFu)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.w & 0xFFFFu)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.w & 0xFFFFu)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.w & 0xFFFFu));
                acc[7] = pm0 * bf16_to_f32(static_cast<std::uint16_t>(r0.w >> 16)) +
                         pm1 * bf16_to_f32(static_cast<std::uint16_t>(r1.w >> 16)) +
                         pm2 * bf16_to_f32(static_cast<std::uint16_t>(r2.w >> 16)) +
                         pm3 * bf16_to_f32(static_cast<std::uint16_t>(r3.w >> 16));
                std::uint16_t b[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    b[k] = f32_to_bf16_rne(acc[k]);
                    const float v = bf16_to_f32(b[k]);
                    cached[slot][k] = v;
                    sum_sq += v * v;
                }
                if (raw_t) {
                    uint4 rv{};
                    rv.x = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 16);
                    rv.y = static_cast<std::uint32_t>(b[2]) | (static_cast<std::uint32_t>(b[3]) << 16);
                    rv.z = static_cast<std::uint32_t>(b[4]) | (static_cast<std::uint32_t>(b[5]) << 16);
                    rv.w = static_cast<std::uint32_t>(b[6]) | (static_cast<std::uint32_t>(b[7]) << 16);
                    reinterpret_cast<uint4*>(raw_t)[vi] = rv;
                }
            }
        }
        const float rstd = rsqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(hidden_size) + eps);
        auto* out_u4 = reinterpret_cast<uint4*>(out_t);
        const auto* nw_u4 = norm_w ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
        #pragma unroll
        for (std::uint32_t slot = 0u; slot < 4u; ++slot) {
            const std::uint32_t vi = threadIdx.x + slot * 256u;
            if (vi < vec_n) {
                float nw[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
                if (nw_u4) {
                    const uint4 wv = nw_u4[vi];
                    nw[0] = bf16_to_f32(static_cast<std::uint16_t>(wv.x & 0xFFFFu));
                    nw[1] = bf16_to_f32(static_cast<std::uint16_t>(wv.x >> 16));
                    nw[2] = bf16_to_f32(static_cast<std::uint16_t>(wv.y & 0xFFFFu));
                    nw[3] = bf16_to_f32(static_cast<std::uint16_t>(wv.y >> 16));
                    nw[4] = bf16_to_f32(static_cast<std::uint16_t>(wv.z & 0xFFFFu));
                    nw[5] = bf16_to_f32(static_cast<std::uint16_t>(wv.z >> 16));
                    nw[6] = bf16_to_f32(static_cast<std::uint16_t>(wv.w & 0xFFFFu));
                    nw[7] = bf16_to_f32(static_cast<std::uint16_t>(wv.w >> 16));
                }
                uint4 ov{};
                ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][0] * rstd * nw[0])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][1] * rstd * nw[1])) << 16);
                ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][2] * rstd * nw[2])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][3] * rstd * nw[3])) << 16);
                ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][4] * rstd * nw[4])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][5] * rstd * nw[5])) << 16);
                ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][6] * rstd * nw[6])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][7] * rstd * nw[7])) << 16);
                out_u4[vi] = ov;
            }
        }
        return;
    }

    if ((hidden_size & 7u) == 0u && hidden_size <= 8192u) {
        const std::uint32_t vec_n = hidden_size >> 3;
        float pm_r[8];
        for (std::uint32_t c = 0; c < hc_mult; ++c) pm_r[c] = pm[c];

        float cached[4][8];
        float sum_sq = 0.0f;
        std::uint32_t slot = 0u;
        for (std::uint32_t vi = threadIdx.x; vi < vec_n; vi += blockDim.x, ++slot) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (std::uint32_t c = 0; c < hc_mult; ++c) {
                const auto* h_u4 = reinterpret_cast<const uint4*>(
                    h_t + static_cast<std::size_t>(c) * hidden_size);
                const uint4 hv = h_u4[vi];
                const float w = pm_r[c];
                acc[0] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.x & 0xFFFFu));
                acc[1] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.x >> 16));
                acc[2] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.y & 0xFFFFu));
                acc[3] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.y >> 16));
                acc[4] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.z & 0xFFFFu));
                acc[5] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.z >> 16));
                acc[6] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.w & 0xFFFFu));
                acc[7] += w * bf16_to_f32(static_cast<std::uint16_t>(hv.w >> 16));
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = bf16_to_f32(f32_to_bf16_rne(acc[k]));
                cached[slot][k] = v;
                sum_sq += v * v;
            }
            if (raw_t) {
                uint4 rv{};
                rv.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[0])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[1])) << 16);
                rv.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[2])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[3])) << 16);
                rv.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[4])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[5])) << 16);
                rv.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[6])) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[7])) << 16);
                reinterpret_cast<uint4*>(raw_t)[vi] = rv;
            }
        }
        const float rstd = rsqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(hidden_size) + eps);
        auto* out_u4 = reinterpret_cast<uint4*>(out_t);
        const auto* nw_u4 = norm_w ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
        slot = 0u;
        for (std::uint32_t vi = threadIdx.x; vi < vec_n; vi += blockDim.x, ++slot) {
            float nw[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
            if (nw_u4) {
                const uint4 wv = nw_u4[vi];
                nw[0] = bf16_to_f32(static_cast<std::uint16_t>(wv.x & 0xFFFFu));
                nw[1] = bf16_to_f32(static_cast<std::uint16_t>(wv.x >> 16));
                nw[2] = bf16_to_f32(static_cast<std::uint16_t>(wv.y & 0xFFFFu));
                nw[3] = bf16_to_f32(static_cast<std::uint16_t>(wv.y >> 16));
                nw[4] = bf16_to_f32(static_cast<std::uint16_t>(wv.z & 0xFFFFu));
                nw[5] = bf16_to_f32(static_cast<std::uint16_t>(wv.z >> 16));
                nw[6] = bf16_to_f32(static_cast<std::uint16_t>(wv.w & 0xFFFFu));
                nw[7] = bf16_to_f32(static_cast<std::uint16_t>(wv.w >> 16));
            }
            uint4 ov{};
            ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][0] * rstd * nw[0])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][1] * rstd * nw[1])) << 16);
            ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][2] * rstd * nw[2])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][3] * rstd * nw[3])) << 16);
            ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][4] * rstd * nw[4])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][5] * rstd * nw[5])) << 16);
            ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][6] * rstd * nw[6])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(cached[slot][7] * rstd * nw[7])) << 16);
            out_u4[vi] = ov;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float acc = 0.0f;
        for (std::uint32_t c = 0; c < hc_mult; ++c) {
            acc += pm[c] * bf16_to_f32(h_t[static_cast<std::size_t>(c) * hidden_size + i]);
        }
        const std::uint16_t b = f32_to_bf16_rne(acc);
        out_t[i] = b;
        if (raw_t) raw_t[i] = b;
        const float v = bf16_to_f32(b);
        sum_sq += v * v;
    }
    const float rstd = rsqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(hidden_size) + eps);
    for (std::uint32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float v = bf16_to_f32(out_t[i]) * rstd;
        const float w = norm_w ? bf16_to_f32(norm_w[i]) : 1.0f;
        out_t[i] = f32_to_bf16_rne(v * w);
    }
}

__global__ void __launch_bounds__(256)
mhc_post_vec_hc4_kernel(const std::uint16_t* __restrict__ sub_out,
                        const std::uint16_t* __restrict__ residual, const float* __restrict__ post,
                        const float* __restrict__ comb, std::uint16_t* __restrict__ h_out,
                        std::uint32_t tokens, std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t vec_n = hidden_size >> 3;
    const std::uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || vi >= vec_n) return;

    const float* p = post + static_cast<std::size_t>(t) * 4u;
    const float* cm = comb + static_cast<std::size_t>(t) * 16u;
    const std::uint16_t* res_t = residual + static_cast<std::size_t>(t) * 4u * hidden_size;
    std::uint16_t* dst_t = h_out + static_cast<std::size_t>(t) * 4u * hidden_size;

    const uint4 xv = reinterpret_cast<const uint4*>(
        sub_out + static_cast<std::size_t>(t) * hidden_size)[vi];
    float x[8];
    x[0] = bf16_to_f32(static_cast<std::uint16_t>(xv.x & 0xFFFFu));
    x[1] = bf16_to_f32(static_cast<std::uint16_t>(xv.x >> 16));
    x[2] = bf16_to_f32(static_cast<std::uint16_t>(xv.y & 0xFFFFu));
    x[3] = bf16_to_f32(static_cast<std::uint16_t>(xv.y >> 16));
    x[4] = bf16_to_f32(static_cast<std::uint16_t>(xv.z & 0xFFFFu));
    x[5] = bf16_to_f32(static_cast<std::uint16_t>(xv.z >> 16));
    x[6] = bf16_to_f32(static_cast<std::uint16_t>(xv.w & 0xFFFFu));
    x[7] = bf16_to_f32(static_cast<std::uint16_t>(xv.w >> 16));

    float rv[4][8];
    #pragma unroll
    for (std::uint32_t c = 0u; c < 4u; ++c) {
        const uint4 r = reinterpret_cast<const uint4*>(
            res_t + static_cast<std::size_t>(c) * hidden_size)[vi];
        rv[c][0] = bf16_to_f32(static_cast<std::uint16_t>(r.x & 0xFFFFu));
        rv[c][1] = bf16_to_f32(static_cast<std::uint16_t>(r.x >> 16));
        rv[c][2] = bf16_to_f32(static_cast<std::uint16_t>(r.y & 0xFFFFu));
        rv[c][3] = bf16_to_f32(static_cast<std::uint16_t>(r.y >> 16));
        rv[c][4] = bf16_to_f32(static_cast<std::uint16_t>(r.z & 0xFFFFu));
        rv[c][5] = bf16_to_f32(static_cast<std::uint16_t>(r.z >> 16));
        rv[c][6] = bf16_to_f32(static_cast<std::uint16_t>(r.w & 0xFFFFu));
        rv[c][7] = bf16_to_f32(static_cast<std::uint16_t>(r.w >> 16));
    }

    #pragma unroll
    for (std::uint32_t out_c = 0u; out_c < 4u; ++out_c) {
        const float po = p[out_c];
        const float cw0 = cm[out_c];
        const float cw1 = cm[4u + out_c];
        const float cw2 = cm[8u + out_c];
        const float cw3 = cm[12u + out_c];
        float a[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[k] = po * x[k] + cw0 * rv[0][k] + cw1 * rv[1][k] + cw2 * rv[2][k] + cw3 * rv[3][k];
        }
        uint4 ov{};
        ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(a[0])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[1])) << 16);
        ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(a[2])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[3])) << 16);
        ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(a[4])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[5])) << 16);
        ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(a[6])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[7])) << 16);
        reinterpret_cast<uint4*>(dst_t + static_cast<std::size_t>(out_c) * hidden_size)[vi] = ov;
    }
}

__global__ void __launch_bounds__(256)
mhc_post_vec_kernel(const std::uint16_t* __restrict__ sub_out,
                    const std::uint16_t* __restrict__ residual, const float* __restrict__ post,
                    const float* __restrict__ comb, std::uint16_t* __restrict__ h_out,
                    std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t vec_n = hidden_size >> 3;
    const std::uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || vi >= vec_n) return;

    const float* p = post + static_cast<std::size_t>(t) * hc_mult;
    const float* cm = comb + static_cast<std::size_t>(t) * hc_mult * hc_mult;
    const std::uint16_t* res_t = residual + static_cast<std::size_t>(t) * hc_mult * hidden_size;
    std::uint16_t* dst_t = h_out + static_cast<std::size_t>(t) * hc_mult * hidden_size;

    const uint4 xv = reinterpret_cast<const uint4*>(
        sub_out + static_cast<std::size_t>(t) * hidden_size)[vi];
    float x[8];
    x[0] = bf16_to_f32(static_cast<std::uint16_t>(xv.x & 0xFFFFu));
    x[1] = bf16_to_f32(static_cast<std::uint16_t>(xv.x >> 16));
    x[2] = bf16_to_f32(static_cast<std::uint16_t>(xv.y & 0xFFFFu));
    x[3] = bf16_to_f32(static_cast<std::uint16_t>(xv.y >> 16));
    x[4] = bf16_to_f32(static_cast<std::uint16_t>(xv.z & 0xFFFFu));
    x[5] = bf16_to_f32(static_cast<std::uint16_t>(xv.z >> 16));
    x[6] = bf16_to_f32(static_cast<std::uint16_t>(xv.w & 0xFFFFu));
    x[7] = bf16_to_f32(static_cast<std::uint16_t>(xv.w >> 16));

    float rv[8][8];
    for (std::uint32_t c = 0; c < hc_mult; ++c) {
        const uint4 r = reinterpret_cast<const uint4*>(
            res_t + static_cast<std::size_t>(c) * hidden_size)[vi];
        rv[c][0] = bf16_to_f32(static_cast<std::uint16_t>(r.x & 0xFFFFu));
        rv[c][1] = bf16_to_f32(static_cast<std::uint16_t>(r.x >> 16));
        rv[c][2] = bf16_to_f32(static_cast<std::uint16_t>(r.y & 0xFFFFu));
        rv[c][3] = bf16_to_f32(static_cast<std::uint16_t>(r.y >> 16));
        rv[c][4] = bf16_to_f32(static_cast<std::uint16_t>(r.z & 0xFFFFu));
        rv[c][5] = bf16_to_f32(static_cast<std::uint16_t>(r.z >> 16));
        rv[c][6] = bf16_to_f32(static_cast<std::uint16_t>(r.w & 0xFFFFu));
        rv[c][7] = bf16_to_f32(static_cast<std::uint16_t>(r.w >> 16));
    }

    for (std::uint32_t out_c = 0; out_c < hc_mult; ++out_c) {
        const float po = p[out_c];
        float a[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = po * x[k];
        for (std::uint32_t in_c = 0; in_c < hc_mult; ++in_c) {
            const float cw = cm[in_c * hc_mult + out_c];
            #pragma unroll
            for (int k = 0; k < 8; ++k) a[k] += cw * rv[in_c][k];
        }
        uint4 ov{};
        ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(a[0])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[1])) << 16);
        ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(a[2])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[3])) << 16);
        ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(a[4])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[5])) << 16);
        ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(a[6])) |
               (static_cast<std::uint32_t>(f32_to_bf16_rne(a[7])) << 16);
        reinterpret_cast<uint4*>(dst_t + static_cast<std::size_t>(out_c) * hidden_size)[vi] = ov;
    }
}

__global__ void mhc_post_kernel(const std::uint16_t* sub_out, const std::uint16_t* residual,
                                const float* post, const float* comb, std::uint16_t* h_out,
                                std::uint32_t tokens, std::uint32_t hc_mult,
                                std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || d >= hidden_size) return;

    const float x = bf16_to_f32(sub_out[static_cast<std::size_t>(t) * hidden_size + d]);
    const float* p = post + static_cast<std::size_t>(t) * hc_mult;
    const float* cm = comb + static_cast<std::size_t>(t) * hc_mult * hc_mult;
    const std::uint16_t* res_t = residual + static_cast<std::size_t>(t) * hc_mult * hidden_size;
    std::uint16_t* dst_t = h_out + static_cast<std::size_t>(t) * hc_mult * hidden_size;

    float rvals[8];
    for (std::uint32_t c = 0; c < hc_mult; ++c) {
        rvals[c] = bf16_to_f32(res_t[static_cast<std::size_t>(c) * hidden_size + d]);
    }
    for (std::uint32_t out_c = 0; out_c < hc_mult; ++out_c) {
        float acc = p[out_c] * x;
        for (std::uint32_t in_c = 0; in_c < hc_mult; ++in_c) {
            acc += cm[in_c * hc_mult + out_c] * rvals[in_c];
        }
        dst_t[static_cast<std::size_t>(out_c) * hidden_size + d] = f32_to_bf16_rne(acc);
    }
}

__global__ void rmsnorm_kernel(const std::uint16_t* x, const std::uint16_t* w, std::uint16_t* y,
                               std::uint32_t rows, std::uint32_t dim, float eps) {
    __shared__ float smem[8];
    const std::uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const std::uint16_t* xr = x + static_cast<std::size_t>(r) * dim;
    std::uint16_t* yr = y + static_cast<std::size_t>(r) * dim;
    float sum_sq = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = bf16_to_f32(xr[i]);
        sum_sq += v * v;
    }
    const float rstd = rsqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(dim) + eps);
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = bf16_to_f32(xr[i]) * rstd * bf16_to_f32(w[i]);
        yr[i] = f32_to_bf16_rne(v);
    }
}

__global__ void __launch_bounds__(256)
act_quant_fp8_32_vec_kernel(const std::uint16_t* __restrict__ x, std::uint8_t* __restrict__ x_fp8,
                            std::uint8_t* __restrict__ x_scale, std::uint32_t rows,
                            std::uint32_t k) {
    const std::uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const std::uint32_t n_blocks = k >> 5;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane >> 3;
    const std::uint32_t slane = lane & 7u;
    const std::uint16_t* const x_row = x + static_cast<std::size_t>(r) * k;
    std::uint8_t* const q_row = x_fp8 + static_cast<std::size_t>(r) * k;
    std::uint8_t* const s_row = x_scale + static_cast<std::size_t>(r) * n_blocks;
    const std::uint32_t stride = gridDim.x * 32u;
    for (std::uint32_t wbase = (blockIdx.x * 8u + wid) * 4u; wbase < n_blocks; wbase += stride) {
        const std::uint32_t kb = wbase + sub;
        const bool valid = (kb < n_blocks);
        float v0 = 0.0f;
        float v1 = 0.0f;
        float v2 = 0.0f;
        float v3 = 0.0f;
        const std::uint32_t c0 = (kb << 5) + (slane << 2);
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_row + c0);
            v0 = bf16_to_f32(static_cast<std::uint16_t>(raw.x & 0xFFFFu));
            v1 = bf16_to_f32(static_cast<std::uint16_t>(raw.x >> 16));
            v2 = bf16_to_f32(static_cast<std::uint16_t>(raw.y & 0xFFFFu));
            v3 = bf16_to_f32(static_cast<std::uint16_t>(raw.y >> 16));
        }
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        m = fmaxf(m, __shfl_xor(m, 4, 32));
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        if (valid) {
            const float amax = fmaxf(m, 1e-4f);
            const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
            const float inv_sc = inv_e8m0(sc_u8);
            *reinterpret_cast<std::uint32_t*>(q_row + c0) =
                encode_e4m3_pk4(v0, v1, v2, v3, inv_sc);
            if (slane == 0u) s_row[kb] = sc_u8;
        }
    }
}

__global__ void act_quant_fp8_32_kernel(const std::uint16_t* x, std::uint8_t* x_fp8,
                                        std::uint8_t* x_scale, std::uint32_t rows, std::uint32_t k) {
    const std::uint32_t n_blocks = k >> 5;
    const std::uint32_t global_wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t total_waves = rows * n_blocks;
    if (global_wave >= total_waves) return;

    const std::uint32_t r = global_wave / n_blocks;
    const std::uint32_t b = global_wave % n_blocks;
    const std::size_t idx = static_cast<std::size_t>(r) * k + (static_cast<std::size_t>(b) << 5) + lane;
    const float v = bf16_to_f32(x[idx]);
    float amax = wave_max(fabsf(v));
    amax = __shfl(amax, 0, 32);
    amax = fmaxf(amax, 1e-4f);
    const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
    const float inv_sc = inv_e8m0(sc_u8);
    x_fp8[idx] = encode_e4m3_hw(v * inv_sc);
    if (lane == 0u) {
        x_scale[static_cast<std::size_t>(r) * n_blocks + b] = sc_u8;
    }
}

__global__ void act_quant_fp8_32_inplace_kernel(std::uint16_t* x, std::uint32_t rows,
                                                std::uint32_t k) {
    const std::uint32_t n_blocks = k >> 5;
    const std::uint32_t global_wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t total_waves = rows * n_blocks;
    if (global_wave >= total_waves) return;

    const std::uint32_t r = global_wave / n_blocks;
    const std::uint32_t b = global_wave % n_blocks;
    const std::size_t idx = static_cast<std::size_t>(r) * k + (static_cast<std::size_t>(b) << 5) + lane;
    const float v = bf16_to_f32(x[idx]);
    float amax = wave_max(fabsf(v));
    amax = __shfl(amax, 0, 32);
    amax = fmaxf(amax, 1e-4f);
    const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
    const float sc = decode_e8m0(sc_u8);
    const float q = decode_e4m3(encode_e4m3_hw(v * inv_e8m0(sc_u8))) * sc;
    x[idx] = f32_to_bf16_rne(q);
}

__global__ void fp4_roundtrip_inplace_kernel(std::uint16_t* x, std::uint32_t rows, std::uint32_t k,
                                             std::uint32_t block_size, bool e4m3_scale) {
    const std::uint32_t n_blocks = k / block_size;
    const std::uint32_t global_wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (block_size == 32u) {
        if (global_wave >= rows * n_blocks) return;
        const std::uint32_t r = global_wave / n_blocks;
        const std::uint32_t b = global_wave % n_blocks;
        const std::size_t idx = static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u + lane;
        const float v = bf16_to_f32(x[idx]);
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        float sc = 1.0f;
        if (e4m3_scale) {
            amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
            sc = decode_e4m3(encode_e4m3(amax / 6.0f));
        } else {
            amax = fmaxf(amax, ldexpf(6.0f, -126));
            sc = decode_e8m0(encode_e8m0_ceil(amax, 1.0f / 6.0f));
        }
        const float q = quant_e2m1_roundtrip(v / sc) * sc;
        x[idx] = f32_to_bf16_rne(q);
    } else {
        const std::uint32_t group_id = global_wave * 2u + (lane >> 4);
        const std::uint32_t sub = lane & 15u;
        if (group_id >= rows * n_blocks) return;
        const std::uint32_t r = group_id / n_blocks;
        const std::uint32_t b = group_id % n_blocks;
        const std::size_t idx = static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 16u + sub;
        const float v = bf16_to_f32(x[idx]);
        float amax = fabsf(v);
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        float sc = 1.0f;
        if (e4m3_scale) {
            amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
            sc = decode_e4m3(encode_e4m3(amax / 6.0f));
        } else {
            amax = fmaxf(amax, ldexpf(6.0f, -126));
            sc = decode_e8m0(encode_e8m0_ceil(amax, 1.0f / 6.0f));
        }
        const float q = quant_e2m1_roundtrip(v / sc) * sc;
        x[idx] = f32_to_bf16_rne(q);
    }
}

__global__ void kv_quant_fp8_32_pack_kernel(const std::uint16_t* __restrict__ x,
                                            std::uint8_t* __restrict__ dst,
                                            std::uint32_t rows, std::uint32_t k,
                                            std::uint32_t row_bytes) {
    const std::uint32_t n_blocks = k >> 5;
    const std::uint32_t global_wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (global_wave >= rows * n_blocks) return;

    const std::uint32_t r = global_wave / n_blocks;
    const std::uint32_t b = global_wave % n_blocks;
    const std::size_t col = (static_cast<std::size_t>(b) << 5) + lane;
    const float v = bf16_to_f32(x[static_cast<std::size_t>(r) * k + col]);
    float amax = wave_max(fabsf(v));
    amax = __shfl(amax, 0, 32);
    amax = fmaxf(amax, 1e-4f);
    const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
    std::uint8_t* dst_row = dst + static_cast<std::size_t>(r) * row_bytes;
    dst_row[col] = encode_e4m3_hw(v * inv_e8m0(sc_u8));
    if (lane == 0u) {
        dst_row[k + b] = sc_u8;
    }
}

__global__ void kv_quant_fp4_pack_kernel(const std::uint16_t* __restrict__ x,
                                         std::uint8_t* __restrict__ dst,
                                         std::uint32_t rows, std::uint32_t k,
                                         std::uint32_t row_bytes, std::uint32_t block_size,
                                         bool e4m3_scale, const std::uint32_t* d_pos,
                                         std::uint32_t comp_ratio) {
    std::uint8_t* dst_base = dst;
    if (d_pos != nullptr) {
        const std::uint32_t sp = *d_pos;
        const std::uint32_t prev = sp / comp_ratio;
        if ((sp + 1u) / comp_ratio == prev) return;
        dst_base = dst + static_cast<std::size_t>(prev) * row_bytes;
        rows = 1u;
    }
    const std::uint32_t n_blocks = k / block_size;
    const std::uint32_t global_wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (block_size == 32u) {
        if (global_wave >= rows * n_blocks) return;
        const std::uint32_t r = global_wave / n_blocks;
        const std::uint32_t b = global_wave % n_blocks;
        const float v = bf16_to_f32(
            x[static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u + lane]);
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        std::uint8_t sc_u8 = 0u;
        float sc = 1.0f;
        if (e4m3_scale) {
            amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
            sc_u8 = encode_e4m3(amax / 6.0f);
            sc = decode_e4m3(sc_u8);
        } else {
            amax = fmaxf(amax, ldexpf(6.0f, -126));
            sc_u8 = encode_e8m0_ceil(amax, 1.0f / 6.0f);
            sc = decode_e8m0(sc_u8);
        }
        const std::uint32_t c = encode_e2m1(v / sc);
        const std::uint32_t partner = __shfl_xor(c, 1, 32);
        std::uint8_t* dst_row = dst_base + static_cast<std::size_t>(r) * row_bytes;
        if ((lane & 1u) == 0u) {
            dst_row[static_cast<std::size_t>(b) * 16u + (lane >> 1)] =
                static_cast<std::uint8_t>(c | (partner << 4));
        }
        if (lane == 0u) {
            dst_row[(k >> 1) + b] = sc_u8;
        }
    } else {
        const std::uint32_t group_id = global_wave * 2u + (lane >> 4);
        const std::uint32_t sub = lane & 15u;
        if (group_id >= rows * n_blocks) return;
        const std::uint32_t r = group_id / n_blocks;
        const std::uint32_t b = group_id % n_blocks;
        const float v = bf16_to_f32(
            x[static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 16u + sub]);
        float amax = fabsf(v);
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        std::uint8_t sc_u8 = 0u;
        float sc = 1.0f;
        if (e4m3_scale) {
            amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
            sc_u8 = encode_e4m3(amax / 6.0f);
            sc = decode_e4m3(sc_u8);
        } else {
            amax = fmaxf(amax, ldexpf(6.0f, -126));
            sc_u8 = encode_e8m0_ceil(amax, 1.0f / 6.0f);
            sc = decode_e8m0(sc_u8);
        }
        const std::uint32_t c = encode_e2m1(v / sc);
        const std::uint32_t partner = __shfl_xor(c, 1, 32);
        std::uint8_t* dst_row = dst_base + static_cast<std::size_t>(r) * row_bytes;
        if ((sub & 1u) == 0u) {
            dst_row[static_cast<std::size_t>(b) * 8u + (sub >> 1)] =
                static_cast<std::uint8_t>(c | (partner << 4));
        }
        if (sub == 0u) {
            dst_row[(k >> 1) + b] = sc_u8;
        }
    }
}

__global__ void __launch_bounds__(256)
linear_fp8_32_dot4_multirow_kernel(const std::uint8_t* __restrict__ a_fp8,
                                   const std::uint8_t* __restrict__ a_scale,
                                   const std::uint8_t* __restrict__ b_fp8,
                                   const std::uint8_t* __restrict__ b_scale,
                                   std::uint16_t* __restrict__ c_bf16, std::uint32_t rows,
                                   std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t hw_id = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const std::uint32_t n0 = hw_id * 2u;
    if (n0 >= out_dim) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::uint8_t* b_row0 = b_fp8 + static_cast<std::size_t>(n0) * in_dim;
    const std::uint8_t* b_row1 = has1 ? (b_fp8 + static_cast<std::size_t>(n1) * in_dim) : b_row0;
    const std::uint8_t* bs_row = b_scale + static_cast<std::size_t>(n0 >> 5) * k_blocks;

    float t0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float t1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t off = static_cast<std::size_t>(kb) << 5;
        const uint4 b0_lo = *reinterpret_cast<const uint4*>(b_row0 + off);
        const uint4 b0_hi = *reinterpret_cast<const uint4*>(b_row0 + off + 16);
        uint4 b1_lo{}, b1_hi{};
        if (has1) {
            b1_lo = *reinterpret_cast<const uint4*>(b_row1 + off);
            b1_hi = *reinterpret_cast<const uint4*>(b_row1 + off + 16);
        }
        const float sb = decode_e8m0(bs_row[kb]);
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r) * in_dim + off;
            const uint4 a0 = *reinterpret_cast<const uint4*>(a_row);
            const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + 16);
            const float sc = decode_e8m0(a_scale[static_cast<std::size_t>(r) * k_blocks + kb]) * sb;
            float d0 = 0.0f;
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.x, b0_lo.x, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.y, b0_lo.y, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.z, b0_lo.z, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.w, b0_lo.w, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.x, b0_hi.x, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.y, b0_hi.y, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.z, b0_hi.z, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.w, b0_hi.w, d0);
            t0[r] = __builtin_fmaf(d0, sc, t0[r]);
            if (has1) {
                float d1 = 0.0f;
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.x, b1_lo.x, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.y, b1_lo.y, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.z, b1_lo.z, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.w, b1_lo.w, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.x, b1_hi.x, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.y, b1_hi.y, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.z, b1_hi.z, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.w, b1_hi.w, d1);
                t1[r] = __builtin_fmaf(d1, sc, t1[r]);
            }
        }
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        t0[r] = half_wave_sum(t0[r]);
        if (has1) t1[r] = half_wave_sum(t1[r]);
    }
    if (sub == 0u) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::size_t base = static_cast<std::size_t>(r) * out_dim;
            c_bf16[base + n0] = f32_to_bf16_rne(t0[r]);
            if (has1) c_bf16[base + n1] = f32_to_bf16_rne(t1[r]);
        }
    }
}

__global__ void __launch_bounds__(256)
linear_fp8_32_dot4_kernel(const std::uint8_t* __restrict__ a_fp8,
                          const std::uint8_t* __restrict__ a_scale,
                          const std::uint8_t* __restrict__ b_fp8,
                          const std::uint8_t* __restrict__ b_scale,
                          std::uint16_t* __restrict__ c_bf16, std::uint32_t rows,
                          std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t hw_id = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const std::uint32_t n0 = hw_id * 2u;
    const std::uint32_t r = blockIdx.y;
    if (n0 >= out_dim || r >= rows) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r) * in_dim;
    const std::uint8_t* as_row = a_scale + static_cast<std::size_t>(r) * k_blocks;
    const std::uint8_t* b_row0 = b_fp8 + static_cast<std::size_t>(n0) * in_dim;
    const std::uint8_t* b_row1 = has1 ? (b_fp8 + static_cast<std::size_t>(n1) * in_dim) : b_row0;
    const std::uint8_t* bs_row = b_scale + static_cast<std::size_t>(n0 >> 5) * k_blocks;

    float t0 = 0.0f;
    float t1 = 0.0f;
    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t off = static_cast<std::size_t>(kb) << 5;
        const uint4 a0 = *reinterpret_cast<const uint4*>(a_row + off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + off + 16);
        const float sc = decode_e8m0(as_row[kb]) * decode_e8m0(bs_row[kb]);
        t0 = __builtin_fmaf(dot32_fp8_preloaded(a0, a1, b_row0 + off), sc, t0);
        if (has1) {
            t1 = __builtin_fmaf(dot32_fp8_preloaded(a0, a1, b_row1 + off), sc, t1);
        }
    }
    t0 = half_wave_sum(t0);
    if (has1) t1 = half_wave_sum(t1);
    if (sub == 0u) {
        const std::size_t base = static_cast<std::size_t>(r) * out_dim;
        c_bf16[base + n0] = f32_to_bf16_rne(t0);
        if (has1) c_bf16[base + n1] = f32_to_bf16_rne(t1);
    }
}

__global__ void __launch_bounds__(128)
linear_fp8_32_wmma_kernel(const std::uint8_t* __restrict__ a_fp8,
                          const std::uint8_t* __restrict__ a_scale,
                          const std::uint8_t* __restrict__ b_fp8,
                          const std::uint8_t* __restrict__ b_scale,
                          std::uint16_t* __restrict__ c_bf16, std::uint32_t rows,
                          std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4;

    const std::uint32_t out_start = (blockIdx.x * 4u + wid) * 16u;
    const std::uint32_t row_start = blockIdx.y * 16u;
    if (out_start >= out_dim || row_start >= rows) return;

    const std::uint32_t o_self = out_start + m_lane;
    const std::uint32_t r_self = row_start + m_lane;
    const bool o_valid = o_self < out_dim;
    const bool r_valid = r_self < rows;

    const std::uint32_t k_blocks = in_dim >> 5;
    const std::uint8_t* w_row = b_fp8 + static_cast<std::size_t>(o_self) * in_dim;
    const std::uint8_t* ws_row = b_scale + static_cast<std::size_t>(out_start >> 5) * k_blocks;
    const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r_self) * in_dim;

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t kb = 0u; kb < k_blocks; ++kb) {
        const std::size_t k0 = (static_cast<std::size_t>(kb) << 5) + static_cast<std::size_t>(k_group) * 8u;
        const std::size_t k1 = k0 + 16u;
        int32x2_t w0 = {0, 0};
        int32x2_t w1 = {0, 0};
        int32x2_t a0 = {0, 0};
        int32x2_t a1 = {0, 0};
        if (o_valid) {
            w0 = *reinterpret_cast<const int32x2_t*>(w_row + k0);
            w1 = *reinterpret_cast<const int32x2_t*>(w_row + k1);
        }
        if (r_valid) {
            a0 = *reinterpret_cast<const int32x2_t*>(a_row + k0);
            a1 = *reinterpret_cast<const int32x2_t*>(a_row + k1);
        }
        float8_t step = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        step = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, step);
        step = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, step);
        const float sw = decode_e8m0(ws_row[kb]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t rr = row_start + k_group * 8u + static_cast<std::uint32_t>(i);
            const float sa = (rr < rows) ? decode_e8m0(a_scale[static_cast<std::size_t>(rr) * k_blocks + kb]) : 0.0f;
            acc[i] = __builtin_fmaf(step[i], sa * sw, acc[i]);
        }
    }

    if (o_valid) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t rr = row_start + k_group * 8u + static_cast<std::uint32_t>(i);
            if (rr < rows) {
                c_bf16[static_cast<std::size_t>(rr) * out_dim + o_self] = f32_to_bf16_rne(acc[i]);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
linear_bf16_multirow_kernel(const std::uint16_t* __restrict__ a, const std::uint16_t* __restrict__ b,
                            std::uint16_t* __restrict__ c_bf16, float* __restrict__ c_f32,
                            std::uint32_t rows, std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= out_dim) return;

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint16_t* b_row = b + static_cast<std::size_t>(n) * in_dim;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((in_dim & 7u) == 0u) {
        const std::uint32_t vec_n = in_dim >> 3;
        const auto* b_u4 = reinterpret_cast<const uint4*>(b_row);
        const auto* a_base = reinterpret_cast<const uint4*>(a);
        for (std::uint32_t i = lane; i < vec_n; i += 32u) {
            const uint4 bv = b_u4[i];
            for (std::uint32_t r = 0u; r < rows; ++r) {
                acc[r] += dot8_bf16_u4(a_base[static_cast<std::size_t>(r) * vec_n + i], bv);
            }
        }
    } else {
        for (std::uint32_t k = lane; k < in_dim; k += 32u) {
            const float bv = bf16_to_f32(b_row[k]);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                acc[r] = __builtin_fmaf(bf16_to_f32(a[static_cast<std::size_t>(r) * in_dim + k]), bv, acc[r]);
            }
        }
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        acc[r] = wave_sum(acc[r]);
    }
    if (lane == 0u) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::size_t dst = static_cast<std::size_t>(r) * out_dim + n;
            if (c_f32) c_f32[dst] = acc[r];
            if (c_bf16) c_bf16[dst] = f32_to_bf16_rne(acc[r]);
        }
    }
}

__global__ void __launch_bounds__(256)
linear_int8_w32_multirow_kernel(const std::uint16_t* __restrict__ a,
                                const std::int8_t* __restrict__ w_codes,
                                const std::uint16_t* __restrict__ w_scales_f16,
                                float* __restrict__ c_f32, std::uint32_t rows,
                                std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n = blockIdx.x * 8u + (threadIdx.x >> 5);
    const std::uint32_t row_start = blockIdx.y * 8u;
    if (n >= out_dim || row_start >= rows) return;

    const std::uint32_t rem = rows - row_start;
    const std::uint32_t r_cnt = (rem < 8u) ? rem : 8u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::int8_t* c_row = w_codes + static_cast<std::size_t>(n) * in_dim;
    const std::uint16_t* s_row = w_scales_f16 + static_cast<std::size_t>(n) * (in_dim >> 5);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t base = 0u; base < in_dim; base += 512u) {
        const std::uint32_t offset = base + (lane << 4);
        if (offset < in_dim) {
            const uint4 cv = *reinterpret_cast<const uint4*>(c_row + offset);
            const float sc = fp16_to_f32(s_row[offset >> 5]);
            const std::uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
            float w[16];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t wd = words[q];
                w[q * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(wd & 0xFFu));
                w[q * 4 + 1] = static_cast<float>(static_cast<std::int8_t>((wd >> 8u) & 0xFFu));
                w[q * 4 + 2] = static_cast<float>(static_cast<std::int8_t>((wd >> 16u) & 0xFFu));
                w[q * 4 + 3] = static_cast<float>(static_cast<std::int8_t>((wd >> 24u) & 0xFFu));
            }
            for (std::uint32_t r = 0u; r < r_cnt; ++r) {
                const std::uint16_t* ar =
                    a + static_cast<std::size_t>(row_start + r) * in_dim + offset;
                const uint4 a0 = *reinterpret_cast<const uint4*>(ar);
                const uint4 a1 = *reinterpret_cast<const uint4*>(ar + 8);
                float d = 0.0f;
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.x & 0xFFFFu)), w[0], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.x >> 16)), w[1], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.y & 0xFFFFu)), w[2], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.y >> 16)), w[3], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.z & 0xFFFFu)), w[4], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.z >> 16)), w[5], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.w & 0xFFFFu)), w[6], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a0.w >> 16)), w[7], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.x & 0xFFFFu)), w[8], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.x >> 16)), w[9], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.y & 0xFFFFu)), w[10], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.y >> 16)), w[11], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.z & 0xFFFFu)), w[12], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.z >> 16)), w[13], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.w & 0xFFFFu)), w[14], d);
                d = __builtin_fmaf(bf16_to_f32(static_cast<std::uint16_t>(a1.w >> 16)), w[15], d);
                acc[r] = __builtin_fmaf(d, sc, acc[r]);
            }
        }
    }
    for (std::uint32_t r = 0u; r < r_cnt; ++r) {
        acc[r] = wave_sum(acc[r]);
    }
    if (lane == 0u) {
        for (std::uint32_t r = 0u; r < r_cnt; ++r) {
            c_f32[static_cast<std::size_t>(row_start + r) * out_dim + n] = acc[r];
        }
    }
}

__global__ void __launch_bounds__(256)
linear_bf16_vec_kernel(const std::uint16_t* __restrict__ a, const std::uint16_t* __restrict__ b,
                       std::uint16_t* __restrict__ c_bf16, float* __restrict__ c_f32,
                       std::uint32_t rows, std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const std::uint32_t r = blockIdx.y;
    if (n >= out_dim || r >= rows) return;

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint16_t* a_row = a + static_cast<std::size_t>(r) * in_dim;
    const std::uint16_t* b_row = b + static_cast<std::size_t>(n) * in_dim;

    float acc = 0.0f;
    if ((in_dim & 7u) == 0u) {
        const std::uint32_t vec_n = in_dim >> 3;
        const auto* a_u4 = reinterpret_cast<const uint4*>(a_row);
        const auto* b_u4 = reinterpret_cast<const uint4*>(b_row);
        for (std::uint32_t i = lane; i < vec_n; i += 32u) {
            acc += dot8_bf16_u4(a_u4[i], b_u4[i]);
        }
    } else {
        for (std::uint32_t k = lane; k < in_dim; k += 32u) {
            acc += bf16_to_f32(a_row[k]) * bf16_to_f32(b_row[k]);
        }
    }
    acc = wave_sum(acc);
    if (lane == 0u) {
        const std::size_t dst = static_cast<std::size_t>(r) * out_dim + n;
        if (c_f32) c_f32[dst] = acc;
        if (c_bf16) c_bf16[dst] = f32_to_bf16_rne(acc);
    }
}

__global__ void __launch_bounds__(256)
linear_bf16_w_f32_kernel(const std::uint16_t* __restrict__ a, const float* __restrict__ b,
                         float* __restrict__ c_f32, std::uint32_t rows, std::uint32_t out_dim,
                         std::uint32_t in_dim) {
    const std::uint32_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const std::uint32_t r = blockIdx.y;
    if (n >= out_dim || r >= rows) return;

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint16_t* a_row = a + static_cast<std::size_t>(r) * in_dim;
    const float* b_row = b + static_cast<std::size_t>(n) * in_dim;

    float acc = 0.0f;
    if ((in_dim & 7u) == 0u) {
        const std::uint32_t vec_n = in_dim >> 3;
        const auto* a_u4 = reinterpret_cast<const uint4*>(a_row);
        const auto* b_f4 = reinterpret_cast<const float4*>(b_row);
        for (std::uint32_t i = lane; i < vec_n; i += 32u) {
            const uint4 av = a_u4[i];
            const float4 f0 = b_f4[i * 2u];
            const float4 f1 = b_f4[i * 2u + 1u];
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.x & 0xFFFFu)) * f0.x;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.x >> 16)) * f0.y;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.y & 0xFFFFu)) * f0.z;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.y >> 16)) * f0.w;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.z & 0xFFFFu)) * f1.x;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.z >> 16)) * f1.y;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.w & 0xFFFFu)) * f1.z;
            acc += bf16_to_f32(static_cast<std::uint16_t>(av.w >> 16)) * f1.w;
        }
    } else {
        for (std::uint32_t k = lane; k < in_dim; k += 32u) {
            acc += bf16_to_f32(a_row[k]) * b_row[k];
        }
    }
    acc = wave_sum(acc);
    if (lane == 0u) {
        c_f32[static_cast<std::size_t>(r) * out_dim + n] = acc;
    }
}

__global__ void __launch_bounds__(128)
grouped_wo_a_fp8_wmma_kernel(const std::uint8_t* __restrict__ a_fp8,
                             const std::uint8_t* __restrict__ a_scale,
                             const std::uint8_t* __restrict__ b_fp8,
                             const std::uint8_t* __restrict__ b_scale,
                             std::uint16_t* __restrict__ c_bf16, std::uint32_t rows,
                             std::uint32_t o_groups, std::uint32_t o_lora_rank,
                             std::uint32_t group_in_dim) {
    const std::uint32_t out_total = o_groups * o_lora_rank;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4;

    const std::uint32_t out_start = (blockIdx.x * 4u + wid) * 16u;
    const std::uint32_t row_start = blockIdx.y * 16u;
    if (out_start >= out_total || row_start >= rows) return;

    const std::uint32_t g = out_start / o_lora_rank;
    const std::uint32_t o_self = out_start + m_lane;
    const std::uint32_t r_self = row_start + m_lane;
    const bool o_valid = o_self < out_total;
    const bool r_valid = r_self < rows;

    const std::uint32_t k_blocks = group_in_dim >> 5;
    const std::uint32_t a_row_stride = o_groups * group_in_dim;
    const std::uint32_t as_row_stride = o_groups * k_blocks;
    const std::uint8_t* w_row = b_fp8 + static_cast<std::size_t>(o_self) * group_in_dim;
    const std::uint8_t* ws_row = b_scale + static_cast<std::size_t>(out_start >> 5) * k_blocks;
    const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r_self) * a_row_stride +
                                static_cast<std::size_t>(g) * group_in_dim;

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t kb = 0u; kb < k_blocks; ++kb) {
        const std::size_t k0 = (static_cast<std::size_t>(kb) << 5) + static_cast<std::size_t>(k_group) * 8u;
        const std::size_t k1 = k0 + 16u;
        int32x2_t w0 = {0, 0};
        int32x2_t w1 = {0, 0};
        int32x2_t a0 = {0, 0};
        int32x2_t a1 = {0, 0};
        if (o_valid) {
            w0 = *reinterpret_cast<const int32x2_t*>(w_row + k0);
            w1 = *reinterpret_cast<const int32x2_t*>(w_row + k1);
        }
        if (r_valid) {
            a0 = *reinterpret_cast<const int32x2_t*>(a_row + k0);
            a1 = *reinterpret_cast<const int32x2_t*>(a_row + k1);
        }
        float8_t step = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        step = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, step);
        step = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, step);
        const float sw = decode_e8m0(ws_row[kb]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t rr = row_start + k_group * 8u + static_cast<std::uint32_t>(i);
            const float sa = (rr < rows)
                                 ? decode_e8m0(a_scale[static_cast<std::size_t>(rr) * as_row_stride +
                                                       static_cast<std::size_t>(g) * k_blocks + kb])
                                 : 0.0f;
            acc[i] = __builtin_fmaf(step[i], sa * sw, acc[i]);
        }
    }
    if (o_valid) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t rr = row_start + k_group * 8u + static_cast<std::uint32_t>(i);
            if (rr < rows) {
                c_bf16[static_cast<std::size_t>(rr) * out_total + o_self] = f32_to_bf16_rne(acc[i]);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
grouped_wo_a_fp8_dot4_multirow_kernel(const std::uint8_t* __restrict__ a_fp8,
                                      const std::uint8_t* __restrict__ a_scale,
                                      const std::uint8_t* __restrict__ b_fp8,
                                      const std::uint8_t* __restrict__ b_scale,
                                      std::uint16_t* __restrict__ c_bf16, std::uint32_t rows,
                                      std::uint32_t o_groups, std::uint32_t o_lora_rank,
                                      std::uint32_t group_in_dim) {
    const std::uint32_t out_total = o_groups * o_lora_rank;
    const std::uint32_t hw_id = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const std::uint32_t n0 = hw_id * 2u;
    if (n0 >= out_total) return;
    const std::uint32_t n1 = n0 + 1u;
    const std::uint32_t g0 = n0 / o_lora_rank;
    const bool same_g1 = (n1 < out_total && (n1 / o_lora_rank) == g0);

    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = group_in_dim >> 5;
    const std::uint32_t a_row_stride = o_groups * group_in_dim;
    const std::uint32_t as_row_stride = o_groups * k_blocks;

    const std::uint8_t* b_row0 = b_fp8 + static_cast<std::size_t>(n0) * group_in_dim;
    const std::uint8_t* b_row1 = same_g1 ? (b_fp8 + static_cast<std::size_t>(n1) * group_in_dim) : b_row0;
    const std::uint8_t* bs_row = b_scale + static_cast<std::size_t>(n0 >> 5) * k_blocks;

    float t0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float t1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t off = static_cast<std::size_t>(kb) << 5;
        const uint4 b0_lo = *reinterpret_cast<const uint4*>(b_row0 + off);
        const uint4 b0_hi = *reinterpret_cast<const uint4*>(b_row0 + off + 16);
        uint4 b1_lo{}, b1_hi{};
        if (same_g1) {
            b1_lo = *reinterpret_cast<const uint4*>(b_row1 + off);
            b1_hi = *reinterpret_cast<const uint4*>(b_row1 + off + 16);
        }
        const float sb = decode_e8m0(bs_row[kb]);
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r) * a_row_stride +
                                        static_cast<std::size_t>(g0) * group_in_dim + off;
            const uint4 a0 = *reinterpret_cast<const uint4*>(a_row);
            const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + 16);
            const float sc =
                decode_e8m0(a_scale[static_cast<std::size_t>(r) * as_row_stride +
                                    static_cast<std::size_t>(g0) * k_blocks + kb]) *
                sb;
            float d0 = 0.0f;
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.x, b0_lo.x, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.y, b0_lo.y, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.z, b0_lo.z, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.w, b0_lo.w, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.x, b0_hi.x, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.y, b0_hi.y, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.z, b0_hi.z, d0);
            d0 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.w, b0_hi.w, d0);
            t0[r] = __builtin_fmaf(d0, sc, t0[r]);
            if (same_g1) {
                float d1 = 0.0f;
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.x, b1_lo.x, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.y, b1_lo.y, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.z, b1_lo.z, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a0.w, b1_lo.w, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.x, b1_hi.x, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.y, b1_hi.y, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.z, b1_hi.z, d1);
                d1 = __builtin_amdgcn_dot4_f32_fp8_fp8(a1.w, b1_hi.w, d1);
                t1[r] = __builtin_fmaf(d1, sc, t1[r]);
            }
        }
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        t0[r] = half_wave_sum(t0[r]);
        if (same_g1) t1[r] = half_wave_sum(t1[r]);
    }
    if (sub == 0u) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::size_t base = static_cast<std::size_t>(r) * out_total;
            c_bf16[base + n0] = f32_to_bf16_rne(t0[r]);
            if (same_g1) c_bf16[base + n1] = f32_to_bf16_rne(t1[r]);
        }
    }
}

__global__ void __launch_bounds__(256)
grouped_wo_a_fp8_dot4_kernel(const std::uint8_t* __restrict__ a_fp8,
                             const std::uint8_t* __restrict__ a_scale,
                             const std::uint8_t* __restrict__ b_fp8,
                             const std::uint8_t* __restrict__ b_scale,
                             std::uint16_t* __restrict__ c_bf16, std::uint32_t rows,
                             std::uint32_t o_groups, std::uint32_t o_lora_rank,
                             std::uint32_t group_in_dim) {
    const std::uint32_t out_total = o_groups * o_lora_rank;
    const std::uint32_t hw_id = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const std::uint32_t n0 = hw_id * 2u;
    const std::uint32_t r = blockIdx.y;
    if (n0 >= out_total || r >= rows) return;
    const std::uint32_t n1 = n0 + 1u;
    const std::uint32_t g0 = n0 / o_lora_rank;
    const bool same_g1 = (n1 < out_total && (n1 / o_lora_rank) == g0);

    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = group_in_dim >> 5;
    const std::uint32_t a_row_stride = o_groups * group_in_dim;
    const std::uint32_t as_row_stride = o_groups * k_blocks;

    const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r) * a_row_stride +
                                static_cast<std::size_t>(g0) * group_in_dim;
    const std::uint8_t* as_row = a_scale + static_cast<std::size_t>(r) * as_row_stride +
                                 static_cast<std::size_t>(g0) * k_blocks;
    const std::uint8_t* b_row0 = b_fp8 + static_cast<std::size_t>(n0) * group_in_dim;
    const std::uint8_t* b_row1 = same_g1 ? (b_fp8 + static_cast<std::size_t>(n1) * group_in_dim) : b_row0;
    const std::uint8_t* bs_row = b_scale + static_cast<std::size_t>(n0 >> 5) * k_blocks;

    float t0 = 0.0f;
    float t1 = 0.0f;
    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t off = static_cast<std::size_t>(kb) << 5;
        const uint4 a0 = *reinterpret_cast<const uint4*>(a_row + off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + off + 16);
        const float sc = decode_e8m0(as_row[kb]) * decode_e8m0(bs_row[kb]);
        t0 = __builtin_fmaf(dot32_fp8_preloaded(a0, a1, b_row0 + off), sc, t0);
        if (same_g1) {
            t1 = __builtin_fmaf(dot32_fp8_preloaded(a0, a1, b_row1 + off), sc, t1);
        }
    }
    t0 = half_wave_sum(t0);
    if (same_g1) t1 = half_wave_sum(t1);
    if (sub == 0u) {
        const std::size_t base = static_cast<std::size_t>(r) * out_total;
        c_bf16[base + n0] = f32_to_bf16_rne(t0);
        if (same_g1) c_bf16[base + n1] = f32_to_bf16_rne(t1);
    }
    if (!same_g1 && n1 < out_total) {
        const std::uint32_t g1 = n1 / o_lora_rank;
        const std::uint8_t* a1_row = a_fp8 + static_cast<std::size_t>(r) * a_row_stride +
                                     static_cast<std::size_t>(g1) * group_in_dim;
        const std::uint8_t* as1_row = a_scale + static_cast<std::size_t>(r) * as_row_stride +
                                      static_cast<std::size_t>(g1) * k_blocks;
        const std::uint8_t* b1_row = b_fp8 + static_cast<std::size_t>(n1) * group_in_dim;
        const std::uint8_t* bs1_row = b_scale + static_cast<std::size_t>(n1 >> 5) * k_blocks;
        float s1 = 0.0f;
        for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
            const std::size_t off = static_cast<std::size_t>(kb) << 5;
            s1 = __builtin_fmaf(dot32_fp8_u4(a1_row + off, b1_row + off),
                                decode_e8m0(as1_row[kb]) * decode_e8m0(bs1_row[kb]), s1);
        }
        s1 = half_wave_sum(s1);
        if (sub == 0u) {
            c_bf16[static_cast<std::size_t>(r) * out_total + n1] = f32_to_bf16_rne(s1);
        }
    }
}

__global__ void grouped_wo_a_bf16_kernel(const std::uint16_t* a, const std::uint16_t* b,
                                         std::uint16_t* c_bf16, std::uint32_t rows,
                                         std::uint32_t o_groups, std::uint32_t o_lora_rank,
                                         std::uint32_t group_in_dim) {
    const std::uint32_t out_total = o_groups * o_lora_rank;
    const std::uint32_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const std::uint32_t r = blockIdx.y;
    if (n >= out_total || r >= rows) return;

    const std::uint32_t g = n / o_lora_rank;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint16_t* a_row = a + static_cast<std::size_t>(r) * o_groups * group_in_dim +
                                 static_cast<std::size_t>(g) * group_in_dim;
    const std::uint16_t* b_row = b + static_cast<std::size_t>(n) * group_in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < group_in_dim; k += 32u) {
        acc += bf16_to_f32(a_row[k]) * bf16_to_f32(b_row[k]);
    }
    acc = wave_sum(acc);
    if (lane == 0u) {
        c_bf16[static_cast<std::size_t>(r) * out_total + n] = f32_to_bf16_rne(acc);
    }
}

template <std::uint32_t BM, std::uint32_t BN, bool Grouped>
__global__ __launch_bounds__(BM * 2u) void fp8_32_wmma_tiled_kernel(
    const std::uint8_t* __restrict__ a_fp8,
    const std::uint8_t* __restrict__ a_scale,
    const std::uint8_t* __restrict__ b_fp8,
    const std::uint8_t* __restrict__ b_scale,
    std::uint16_t* __restrict__ c_bf16,
    std::uint32_t rows,
    std::uint32_t out_dim,
    std::uint32_t in_dim,
    std::uint32_t o_groups,
    std::uint32_t o_lora_rank) {
    static_assert(BM == BN && (BM == 64u || BM == 128u));
    constexpr std::uint32_t kBK = 64u;
    constexpr std::uint32_t kPitch = 72u;
    constexpr std::uint32_t kNW_N = BN >> 5;
    constexpr std::uint32_t kTM = BM >> 5;

    __shared__ __align__(16) std::uint8_t lds_a[BM * kPitch];
    __shared__ __align__(16) std::uint8_t lds_b[BN * kPitch];
    __shared__ __align__(16) float lds_sa[2][BM];

    const std::uint32_t out_limit = Grouped ? (o_groups * o_lora_rank) : out_dim;
    const std::uint32_t m_tiles = (rows + BM - 1u) / BM;
    const std::uint32_t n_tiles = (out_limit + BN - 1u) / BN;
    std::uint32_t bm = blockIdx.x;
    std::uint32_t bn = blockIdx.y;
    if (bn >= n_tiles || bm >= m_tiles) return;
    if (m_tiles > 8u) {
        const std::uint32_t per = 8u * n_tiles;
        const std::uint32_t lin = bn * m_tiles + bm;
        const std::uint32_t first = (lin / per) * 8u;
        const std::uint32_t r = lin % per;
        const std::uint32_t gm = (m_tiles - first < 8u) ? (m_tiles - first) : 8u;
        bm = first + (r % gm);
        bn = r / gm;
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wid = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5));
    const std::uint32_t wn = wid & (kNW_N - 1u);
    const std::uint32_t wm = wid >> (BN == 128u ? 2u : 1u);
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4;

    const std::uint32_t m0 = bm * BM;
    const std::uint32_t n0 = bn * BN;
    const std::uint32_t g = Grouped ? (n0 / o_lora_rank) : 0u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::uint32_t k_tiles = in_dim / kBK;
    const std::uint32_t a_row_stride = Grouped ? (o_groups * in_dim) : in_dim;
    const std::uint32_t as_row_stride = Grouped ? (o_groups * k_blocks) : k_blocks;
    const std::uint32_t a_g_off = Grouped ? (g * in_dim) : 0u;
    const std::uint32_t as_g_off = Grouped ? (g * k_blocks) : 0u;
    const std::uint32_t out_stride = out_limit;

    const std::uint32_t sr = tid >> 1;
    const std::uint32_t sc = (tid & 1u) << 5;
    const std::uint32_t ra = (m0 + sr < rows) ? (m0 + sr) : (rows - 1u);
    const std::uint32_t rb = (n0 + sr < out_limit) ? (n0 + sr) : (out_limit - 1u);
    const std::uint8_t* const a_base = a_fp8 + static_cast<std::size_t>(ra) * a_row_stride + a_g_off + sc;
    const std::uint8_t* const b_base = b_fp8 + static_cast<std::size_t>(rb) * in_dim + sc;

    const std::uint32_t sa_r = tid & (BM - 1u);
    const std::uint32_t sa_kb = tid >> (BM == 128u ? 7u : 6u);
    const std::uint32_t rsa = (m0 + sa_r < rows) ? (m0 + sa_r) : (rows - 1u);
    const std::uint8_t* const sa_base =
        a_scale + static_cast<std::size_t>(rsa) * as_row_stride + as_g_off + sa_kb;

    const std::uint32_t max_ws_row = ((out_limit + 31u) >> 5) - 1u;
    const std::uint32_t raw_ws_row = (n0 >> 5) + wn;
    const std::uint32_t ws_row_idx = (raw_ws_row < max_ws_row) ? raw_ws_row : max_ws_row;
    const std::uint8_t* const ws_row = b_scale + static_cast<std::size_t>(ws_row_idx) * k_blocks;

    float8_t acc[2][kTM];
    #pragma unroll
    for (std::uint32_t ti = 0u; ti < 2u; ++ti) {
        #pragma unroll
        for (std::uint32_t tj = 0u; tj < kTM; ++tj) {
            acc[ti][tj] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    uint4 cur_a0 = *reinterpret_cast<const uint4*>(a_base);
    uint4 cur_a1 = *reinterpret_cast<const uint4*>(a_base + 16u);
    uint4 cur_b0 = *reinterpret_cast<const uint4*>(b_base);
    uint4 cur_b1 = *reinterpret_cast<const uint4*>(b_base + 16u);
    std::uint8_t cur_sa = *sa_base;

    for (std::uint32_t kt = 0u; kt < k_tiles; ++kt) {
        if (kt > 0u) lds_barrier();
        store_u4_lds(&lds_a[sr * kPitch + sc], cur_a0);
        store_u4_lds(&lds_a[sr * kPitch + sc + 16u], cur_a1);
        store_u4_lds(&lds_b[sr * kPitch + sc], cur_b0);
        store_u4_lds(&lds_b[sr * kPitch + sc + 16u], cur_b1);
        lds_sa[sa_kb][sa_r] = decode_e8m0(cur_sa);
        lds_barrier();

        const std::uint32_t next_kt = (kt + 1u < k_tiles) ? (kt + 1u) : kt;
        const std::size_t next_k = static_cast<std::size_t>(next_kt) << 6;
        const std::size_t next_kb = static_cast<std::size_t>(next_kt) << 1;
        cur_a0 = *reinterpret_cast<const uint4*>(a_base + next_k);
        cur_a1 = *reinterpret_cast<const uint4*>(a_base + next_k + 16u);
        cur_b0 = *reinterpret_cast<const uint4*>(b_base + next_k);
        cur_b1 = *reinterpret_cast<const uint4*>(b_base + next_k + 16u);
        cur_sa = sa_base[next_kb];

        const std::uint32_t kb_base = kt << 1;
        const float sw_arr[2] = {
            decode_e8m0(ws_row[kb_base]),
            decode_e8m0(ws_row[kb_base + 1u])
        };

        #pragma unroll
        for (std::uint32_t kb_sub = 0u; kb_sub < 2u; ++kb_sub) {
            const float sw = sw_arr[kb_sub];
            const std::uint32_t k_off = (kb_sub << 5) + (k_group << 3);
            int32x2_t fw00 = *reinterpret_cast<const int32x2_t*>(&lds_b[(wn * 32u + m_lane) * kPitch + k_off]);
            int32x2_t fw01 = *reinterpret_cast<const int32x2_t*>(&lds_b[(wn * 32u + m_lane) * kPitch + k_off + 16u]);
            int32x2_t fw10 = *reinterpret_cast<const int32x2_t*>(&lds_b[(wn * 32u + 16u + m_lane) * kPitch + k_off]);
            int32x2_t fw11 = *reinterpret_cast<const int32x2_t*>(&lds_b[(wn * 32u + 16u + m_lane) * kPitch + k_off + 16u]);

            #pragma unroll
            for (std::uint32_t tj = 0u; tj < kTM; ++tj) {
                const std::uint32_t a_row_idx = (wm * kTM + tj) * 16u + m_lane;
                const int32x2_t fa0 = *reinterpret_cast<const int32x2_t*>(&lds_a[a_row_idx * kPitch + k_off]);
                const int32x2_t fa1 = *reinterpret_cast<const int32x2_t*>(&lds_a[a_row_idx * kPitch + k_off + 16u]);
                const float sc = lds_sa[kb_sub][a_row_idx] * sw;
                float8_t s0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float8_t s1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fw00, fa0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fw10, fa0, s1);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fw01, fa1, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fw11, fa1, s1);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[0][tj][e] = __builtin_fmaf(s0[e], sc, acc[0][tj][e]);
                    acc[1][tj][e] = __builtin_fmaf(s1[e], sc, acc[1][tj][e]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t ti = 0u; ti < 2u; ++ti) {
        const std::uint32_t o0 = n0 + (wn * 2u + ti) * 16u + (k_group << 3);
        if (o0 >= out_limit) continue;
        #pragma unroll
        for (std::uint32_t tj = 0u; tj < kTM; ++tj) {
            const std::uint32_t r = m0 + (wm * kTM + tj) * 16u + m_lane;
            if (r < rows) {
                uint4 out_v{};
                out_v.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][0])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][1])) << 16);
                out_v.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][2])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][3])) << 16);
                out_v.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][4])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][5])) << 16);
                out_v.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][6])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[ti][tj][7])) << 16);
                *reinterpret_cast<uint4*>(c_bf16 + static_cast<std::size_t>(r) * out_stride + o0) = out_v;
            }
        }
    }
}

template <bool BIsF32, int Epilogue>
__global__ __launch_bounds__(128) void linear_bf16_wmma_tiled_kernel(
    const std::uint16_t* __restrict__ a,
    const void* __restrict__ b,
    const float* __restrict__ gate_bias,
    std::uint16_t* __restrict__ c_bf16,
    float* __restrict__ c_f32,
    float* __restrict__ c_biased,
    std::uint32_t rows,
    std::uint32_t out_dim,
    std::uint32_t in_dim) {
    constexpr std::uint32_t kBM = 64u;
    constexpr std::uint32_t kBN = 32u;
    constexpr std::uint32_t kBK = 32u;
    constexpr std::uint32_t kPitch = 40u;

    __shared__ __align__(16) std::uint16_t lds_a[kBM * kPitch];
    __shared__ __align__(16) std::uint16_t lds_b_hi[kBN * kPitch];
    __shared__ __align__(16) std::uint16_t lds_b_lo[BIsF32 ? (kBN * kPitch) : 1u];

    const std::uint32_t m_tiles = (rows + kBM - 1u) / kBM;
    const std::uint32_t n_tiles = (out_dim + kBN - 1u) / kBN;
    std::uint32_t bm = blockIdx.x;
    std::uint32_t bn = blockIdx.y;
    if (bn >= n_tiles || bm >= m_tiles) return;
    if (m_tiles > 8u) {
        const std::uint32_t per = 8u * n_tiles;
        const std::uint32_t lin = bn * m_tiles + bm;
        const std::uint32_t first = (lin / per) * 8u;
        const std::uint32_t r = lin % per;
        const std::uint32_t gm = (m_tiles - first < 8u) ? (m_tiles - first) : 8u;
        bm = first + (r % gm);
        bn = r / gm;
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wid = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5));
    const std::uint32_t wm = wid >> 1;
    const std::uint32_t wn = wid & 1u;
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4;

    const std::uint32_t m0 = bm * kBM;
    const std::uint32_t n0 = bn * kBN;
    const std::uint32_t k_tiles = in_dim / kBK;

    const std::uint32_t ar = tid >> 1;
    const std::uint32_t ac = (tid & 1u) << 4;
    const std::uint32_t ra = (m0 + ar < rows) ? (m0 + ar) : (rows - 1u);
    const std::uint16_t* const a_base = a + static_cast<std::size_t>(ra) * in_dim + ac;

    const std::uint32_t br = tid >> 2;
    const std::uint32_t bc = (tid & 3u) << 3;
    const std::uint32_t rb = (n0 + br < out_dim) ? (n0 + br) : (out_dim - 1u);
    const std::uint16_t* const b16_base =
        BIsF32 ? nullptr : (static_cast<const std::uint16_t*>(b) + static_cast<std::size_t>(rb) * in_dim + bc);
    const float* const bf32_base =
        BIsF32 ? (static_cast<const float*>(b) + static_cast<std::size_t>(rb) * in_dim + bc) : nullptr;

    auto split_f32x8 = [](float4 f0, float4 f1, uint4& out_hi, uint4& out_lo) {
        const float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        std::uint32_t h[4], l[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float v0 = vals[q * 2];
            const float v1 = vals[q * 2 + 1];
            const std::uint32_t u0 = __float_as_uint(v0) & 0xFFFF0000u;
            const std::uint32_t u1 = __float_as_uint(v1) & 0xFFFF0000u;
            h[q] = (u0 >> 16) | u1;
            l[q] = static_cast<std::uint32_t>(f32_to_bf16_rne(v0 - __uint_as_float(u0))) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(v1 - __uint_as_float(u1))) << 16);
        }
        out_hi = make_uint4(h[0], h[1], h[2], h[3]);
        out_lo = make_uint4(l[0], l[1], l[2], l[3]);
    };

    float8_t acc[2];
    acc[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint4 cur_a0 = *reinterpret_cast<const uint4*>(a_base);
    uint4 cur_a1 = *reinterpret_cast<const uint4*>(a_base + 8u);
    uint4 cur_bh{}, cur_bl{};
    float4 cur_f0{}, cur_f1{};
    if constexpr (BIsF32) {
        cur_f0 = *reinterpret_cast<const float4*>(bf32_base);
        cur_f1 = *reinterpret_cast<const float4*>(bf32_base + 4u);
    } else {
        cur_bh = *reinterpret_cast<const uint4*>(b16_base);
    }

    for (std::uint32_t kt = 0u; kt < k_tiles; ++kt) {
        if constexpr (BIsF32) {
            split_f32x8(cur_f0, cur_f1, cur_bh, cur_bl);
        }
        if (kt > 0u) lds_barrier();
        *reinterpret_cast<uint4*>(&lds_a[ar * kPitch + ac]) = cur_a0;
        *reinterpret_cast<uint4*>(&lds_a[ar * kPitch + ac + 8u]) = cur_a1;
        *reinterpret_cast<uint4*>(&lds_b_hi[br * kPitch + bc]) = cur_bh;
        if constexpr (BIsF32) {
            *reinterpret_cast<uint4*>(&lds_b_lo[br * kPitch + bc]) = cur_bl;
        }
        lds_barrier();

        const std::size_t next_k = static_cast<std::size_t>((kt + 1u < k_tiles) ? (kt + 1u) : kt) * kBK;
        cur_a0 = *reinterpret_cast<const uint4*>(a_base + next_k);
        cur_a1 = *reinterpret_cast<const uint4*>(a_base + next_k + 8u);
        if constexpr (BIsF32) {
            cur_f0 = *reinterpret_cast<const float4*>(bf32_base + next_k);
            cur_f1 = *reinterpret_cast<const float4*>(bf32_base + next_k + 4u);
        } else {
            cur_bh = *reinterpret_cast<const uint4*>(b16_base + next_k);
        }

        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 2u; ++ks) {
            const std::uint32_t k_off = (ks << 4) + (k_group << 3);
            const uint4 fb_hi = *reinterpret_cast<const uint4*>(&lds_b_hi[(wn * 16u + m_lane) * kPitch + k_off]);
            const uint4 fa0 = *reinterpret_cast<const uint4*>(&lds_a[(wm * 32u + m_lane) * kPitch + k_off]);
            const uint4 fa1 = *reinterpret_cast<const uint4*>(&lds_a[(wm * 32u + 16u + m_lane) * kPitch + k_off]);
            acc[0] = wmma_bf16(fb_hi, fa0, acc[0]);
            acc[1] = wmma_bf16(fb_hi, fa1, acc[1]);
            if constexpr (BIsF32) {
                const uint4 fb_lo = *reinterpret_cast<const uint4*>(&lds_b_lo[(wn * 16u + m_lane) * kPitch + k_off]);
                acc[0] = wmma_bf16(fb_lo, fa0, acc[0]);
                acc[1] = wmma_bf16(fb_lo, fa1, acc[1]);
            }
        }
    }

    const std::uint32_t o0 = n0 + wn * 16u + (k_group << 3);
    if (o0 >= out_dim) return;
    #pragma unroll
    for (std::uint32_t tm = 0u; tm < 2u; ++tm) {
        const std::uint32_t r = m0 + (wm * 2u + tm) * 16u + m_lane;
        if (r < rows) {
            const std::size_t dst_idx = static_cast<std::size_t>(r) * out_dim + o0;
            if constexpr (Epilogue == 0) {
                uint4 out_v{};
                out_v.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][0])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][1])) << 16);
                out_v.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][2])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][3])) << 16);
                out_v.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][4])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][5])) << 16);
                out_v.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][6])) |
                          (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[tm][7])) << 16);
                *reinterpret_cast<uint4*>(c_bf16 + dst_idx) = out_v;
            } else if constexpr (Epilogue == 1) {
                *reinterpret_cast<float4*>(c_f32 + dst_idx) =
                    make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
                *reinterpret_cast<float4*>(c_f32 + dst_idx + 4u) =
                    make_float4(acc[tm][4], acc[tm][5], acc[tm][6], acc[tm][7]);
            } else {
                const float4 bv0 =
                    (gate_bias != nullptr) ? *reinterpret_cast<const float4*>(gate_bias + o0)
                                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 bv1 =
                    (gate_bias != nullptr) ? *reinterpret_cast<const float4*>(gate_bias + o0 + 4u)
                                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float bv[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
                float raw_v[8];
                float bia_v[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float v = acc[tm][e];
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    const float sc = sqrtf(sp);
                    raw_v[e] = sc;
                    bia_v[e] = sc + bv[e];
                }
                *reinterpret_cast<float4*>(c_f32 + dst_idx) =
                    make_float4(raw_v[0], raw_v[1], raw_v[2], raw_v[3]);
                *reinterpret_cast<float4*>(c_f32 + dst_idx + 4u) =
                    make_float4(raw_v[4], raw_v[5], raw_v[6], raw_v[7]);
                *reinterpret_cast<float4*>(c_biased + dst_idx) =
                    make_float4(bia_v[0], bia_v[1], bia_v[2], bia_v[3]);
                *reinterpret_cast<float4*>(c_biased + dst_idx + 4u) =
                    make_float4(bia_v[4], bia_v[5], bia_v[6], bia_v[7]);
            }
        }
    }
}

struct RopeFreq64 {
    double freq[64];
};

__global__ void rope_tail_fast_kernel(std::uint16_t* x, std::uint32_t rows, std::uint32_t heads,
                                      std::uint32_t head_dim, std::uint32_t rope_dim,
                                      std::uint32_t pos_base, std::uint32_t pos_stride,
                                      bool inverse, RopeFreq64 tbl, const std::uint32_t* d_pos,
                                      std::uint32_t comp_ratio) {
    if (d_pos != nullptr) {
        const std::uint32_t sp = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t prev = sp / comp_ratio;
            if ((sp + 1u) / comp_ratio == prev) return;
            pos_base = prev * comp_ratio;
        } else {
            pos_base = sp;
        }
    }
    const std::uint32_t r = blockIdx.x;
    if (r >= rows) return;

    const std::uint32_t half_r = rope_dim >> 1;
    __shared__ float c_sh[64];
    __shared__ float s_sh[64];
    if (threadIdx.x < half_r) {
        const double pos = static_cast<double>(pos_base + r * pos_stride);
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        constexpr double kTwoPiHi = 6.28318530717958623199592693708837;
        constexpr double kTwoPiLo = 2.44929359829470641379276885912989e-16;
        const double ang = pos * tbl.freq[threadIdx.x];
        const double k = rint(ang * kInvTwoPi);
        const float red = static_cast<float>((ang - k * kTwoPiHi) - k * kTwoPiLo);
        float sv = 0.0f;
        float cv = 1.0f;
        __sincosf(red, &sv, &cv);
        c_sh[threadIdx.x] = cv;
        s_sh[threadIdx.x] = inverse ? -sv : sv;
    }
    __syncthreads();

    const std::uint32_t total_pairs = heads * half_r;
    const std::size_t row_off =
        static_cast<std::size_t>(r) * heads * head_dim + (head_dim - rope_dim);
    const bool aligned_u32 =
        ((head_dim & 1u) == 0u) && ((rope_dim & 1u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(x) & 3u) == 0u);
    if (aligned_u32 && half_r == 32u) {
        for (std::uint32_t pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
            const std::uint32_t h = pair >> 5;
            const std::uint32_t p = pair & 31u;
            const float c = c_sh[p];
            const float s = s_sh[p];
            const std::size_t base = row_off + static_cast<std::size_t>(h) * head_dim + (p << 1);
            const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(x + base);
            const float x0 = bf16_to_f32(static_cast<std::uint16_t>(packed & 0xFFFFu));
            const float x1 = bf16_to_f32(static_cast<std::uint16_t>(packed >> 16));
            const std::uint32_t out_pk =
                static_cast<std::uint32_t>(f32_to_bf16_rne(x0 * c - x1 * s)) |
                (static_cast<std::uint32_t>(f32_to_bf16_rne(x0 * s + x1 * c)) << 16);
            *reinterpret_cast<std::uint32_t*>(x + base) = out_pk;
        }
        return;
    }
    for (std::uint32_t pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
        const std::uint32_t h = pair / half_r;
        const std::uint32_t p = pair - h * half_r;
        const float c = c_sh[p];
        const float s = s_sh[p];
        const std::size_t base = row_off + static_cast<std::size_t>(h) * head_dim + 2u * p;
        const float x0 = bf16_to_f32(x[base]);
        const float x1 = bf16_to_f32(x[base + 1u]);
        x[base] = f32_to_bf16_rne(x0 * c - x1 * s);
        x[base + 1u] = f32_to_bf16_rne(x0 * s + x1 * c);
    }
}

__global__ void rope_tail_kernel(std::uint16_t* x, std::uint32_t rows, std::uint32_t heads,
                                 std::uint32_t head_dim, std::uint32_t rope_dim,
                                 std::uint32_t pos_base, std::uint32_t pos_stride, bool inverse,
                                 float theta, float yarn_factor, float yarn_low, float yarn_high,
                                 bool use_yarn, const std::uint32_t* d_pos,
                                 std::uint32_t comp_ratio) {
    if (d_pos != nullptr) {
        const std::uint32_t sp = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t prev = sp / comp_ratio;
            if ((sp + 1u) / comp_ratio == prev) return;
            pos_base = prev * comp_ratio;
        } else {
            pos_base = sp;
        }
    }
    const std::uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t half_r = rope_dim >> 1;
    const std::uint32_t total_pairs = heads * half_r;
    const std::uint32_t r = blockIdx.y;
    if (r >= rows || pair >= total_pairs) return;

    const std::uint32_t h = pair / half_r;
    const std::uint32_t p = pair % half_r;
    const double pos = static_cast<double>(pos_base + r * pos_stride);
    double freq = 1.0 / pow(static_cast<double>(theta),
                            static_cast<double>(2u * p) / static_cast<double>(rope_dim));
    if (use_yarn) {
        const double denom = fmax(static_cast<double>(yarn_high) - static_cast<double>(yarn_low), 1e-3);
        double ramp = (static_cast<double>(p) - static_cast<double>(yarn_low)) / denom;
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        const double smooth = 1.0 - ramp;
        freq = (freq / static_cast<double>(yarn_factor)) * (1.0 - smooth) + freq * smooth;
    }
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    constexpr double kTwoPiHi = 6.28318530717958623199592693708837;
    constexpr double kTwoPiLo = 2.44929359829470641379276885912989e-16;
    const double ang = pos * freq;
    const double k = rint(ang * kInvTwoPi);
    const float red = static_cast<float>((ang - k * kTwoPiHi) - k * kTwoPiLo);
    float sv = 0.0f;
    float cv = 1.0f;
    __sincosf(red, &sv, &cv);
    const float c = cv;
    const float s = inverse ? -sv : sv;

    const std::size_t base =
        (static_cast<std::size_t>(r) * heads + h) * head_dim + (head_dim - rope_dim) + 2u * p;
    const float x0 = bf16_to_f32(x[base]);
    const float x1 = bf16_to_f32(x[base + 1u]);
    x[base] = f32_to_bf16_rne(x0 * c - x1 * s);
    x[base + 1u] = f32_to_bf16_rne(x0 * s + x1 * c);
}

__global__ void compressor_pool_r2_kernel(const float* kv_in, const float* score_in,
                                          float* kv_state, float* score_state,
                                          const std::uint16_t* norm_w, std::uint16_t* latent_out,
                                          std::uint32_t tokens, std::uint32_t start_pos,
                                          std::uint32_t head_dim, float eps,
                                          const std::uint32_t* d_pos, bool update_state) {
    __shared__ float smem[8];
    if (d_pos != nullptr) start_pos = *d_pos;
    const std::uint32_t g = blockIdx.x;
    const std::uint32_t first_comp = start_pos / 2u;
    const std::uint32_t end_comp = (start_pos + tokens) / 2u;
    const std::uint32_t n_comp = end_comp - first_comp;

    if (g < n_comp) {
        const std::uint32_t pos0 = (first_comp + g) * 2u;
        const std::uint32_t pos1 = pos0 + 1u;
        std::uint16_t* out_r = latent_out + static_cast<std::size_t>(g) * head_dim;

        float sum_sq = 0.0f;
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float k0 = 0.0f, s0 = -1e30f;
            if (pos0 < start_pos) {
                k0 = kv_state[d];
                s0 = score_state[d];
            } else {
                const std::size_t idx0 = static_cast<std::size_t>(pos0 - start_pos) * head_dim + d;
                k0 = kv_in[idx0];
                s0 = score_in[idx0];
            }
            const std::size_t idx1 = static_cast<std::size_t>(pos1 - start_pos) * head_dim + d;
            const float k1 = kv_in[idx1];
            const float s1 = score_in[idx1];
            const float sm = fmaxf(s0, s1);
            const float e0 = expf(s0 - sm);
            const float e1 = expf(s1 - sm);
            const float inv = 1.0f / (e0 + e1);
            const std::uint16_t b = f32_to_bf16_rne((k0 * e0 + k1 * e1) * inv);
            out_r[d] = b;
            const float fv = bf16_to_f32(b);
            sum_sq += fv * fv;
        }
        const float rstd = rsqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(head_dim) + eps);
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            out_r[d] = f32_to_bf16_rne(bf16_to_f32(out_r[d]) * rstd * bf16_to_f32(norm_w[d]));
        }
    } else if (update_state && g == n_comp) {
        const std::uint32_t end_pos = start_pos + tokens;
        if ((end_pos & 1u) != 0u) {
            const std::size_t last_idx = static_cast<std::size_t>(tokens - 1u) * head_dim;
            for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                kv_state[d] = kv_in[last_idx + d];
                score_state[d] = score_in[last_idx + d];
            }
        }
    }
}

__global__ void store_comp_slice_decode_kernel(const std::uint16_t* __restrict__ src,
                                               std::uint16_t* __restrict__ cache,
                                               const std::uint32_t* __restrict__ d_pos,
                                               std::uint32_t ratio, std::uint32_t dim) {
    const std::uint32_t sp = *d_pos;
    const std::uint32_t prev = sp / ratio;
    if ((sp + 1u) / ratio == prev) return;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        cache[static_cast<std::size_t>(prev) * dim + d] = src[d];
    }
}

__global__ void index_score_kernel(const std::uint16_t* q, const void* k_cache,
                                   bool k_is_fp4, std::uint32_t k_row_bytes,
                                   const std::uint16_t* weights,
                                   const std::uint32_t* cand_bits,
                                   std::uint32_t cand_block_size,
                                   std::uint32_t cand_words_stride, float* scores_out,
                                   std::uint32_t tokens, std::uint32_t start_pos,
                                   std::uint32_t ratio, std::uint32_t comp_len,
                                   std::uint32_t index_heads, std::uint32_t index_head_dim,
                                   const std::uint32_t* d_pos) {
    const std::uint32_t t = blockIdx.y;
    if (t >= tokens) return;
    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
    }

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave_in_blk = threadIdx.x >> 5;
    const std::uint32_t waves_per_blk = blockDim.x >> 5;
    const std::uint32_t wave_id = blockIdx.x * waves_per_blk + wave_in_blk;
    const std::uint32_t wave_stride = gridDim.x * waves_per_blk;
    const std::uint32_t visible = (start_pos + t + 1u) / ratio;
    const float w_scale = rsqrtf(static_cast<float>(index_head_dim)) * rsqrtf(static_cast<float>(index_heads));
    const std::uint16_t* w_row = weights + static_cast<std::size_t>(t) * index_heads;
    const std::uint32_t* c_row = (cand_bits != nullptr)
                                     ? (cand_bits + static_cast<std::size_t>(t) * cand_words_stride)
                                     : nullptr;

    for (std::uint32_t j = wave_id; j < comp_len; j += wave_stride) {
        const std::size_t out_idx = static_cast<std::size_t>(t) * comp_len + j;
        bool skip = (j >= visible);
        if (!skip && c_row != nullptr) {
            const std::uint32_t blk = j / cand_block_size;
            if (((c_row[blk >> 5] >> (blk & 31u)) & 1u) == 0u) {
                skip = true;
            }
        }
        if (skip) {
            if (lane == 0u) scores_out[out_idx] = -INFINITY;
            continue;
        }

        float total = 0.0f;
        if (k_is_fp4 && index_head_dim == 128u) {
            const std::uint8_t* k_row =
                static_cast<const std::uint8_t*>(k_cache) + static_cast<std::size_t>(j) * k_row_bytes;
            const float sc = decode_e8m0(k_row[64u + (lane >> 3)]);
            const std::uint32_t pk = reinterpret_cast<const std::uint16_t*>(k_row)[lane];
            const std::uint32_t ev =
                __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, pk & 0x0707u) | ((pk & 0x0808u) << 4u);
            const std::uint32_t oq = pk >> 4u;
            const std::uint32_t od =
                __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, oq & 0x0707u) | ((oq & 0x0808u) << 4u);
            const float2_t evf = __builtin_amdgcn_cvt_pk_f32_fp8(ev, 0);
            const float2_t odf = __builtin_amdgcn_cvt_pk_f32_fp8(od, 0);
            const float kv0 = evf[0] * sc;
            const float kv1 = odf[0] * sc;
            const float kv2 = evf[1] * sc;
            const float kv3 = odf[1] * sc;
            const auto* q_base = reinterpret_cast<const uint2*>(
                q + static_cast<std::size_t>(t) * index_heads * 128u);
            for (std::uint32_t h = 0u; h < index_heads; ++h) {
                const uint2 qv = q_base[h * 32u + lane];
                float dot = bf16_to_f32(static_cast<std::uint16_t>(qv.x & 0xFFFFu)) * kv0 +
                            bf16_to_f32(static_cast<std::uint16_t>(qv.x >> 16)) * kv1 +
                            bf16_to_f32(static_cast<std::uint16_t>(qv.y & 0xFFFFu)) * kv2 +
                            bf16_to_f32(static_cast<std::uint16_t>(qv.y >> 16)) * kv3;
                dot = wave_sum(dot);
                if (lane == 0u && dot > 0.0f) {
                    total += dot * (bf16_to_f32(w_row[h]) * w_scale);
                }
            }
        } else if (k_is_fp4) {
            const std::uint8_t* k_row =
                static_cast<const std::uint8_t*>(k_cache) + static_cast<std::size_t>(j) * k_row_bytes;
            const std::uint32_t half_d = index_head_dim >> 1;
            for (std::uint32_t h = 0u; h < index_heads; ++h) {
                const std::uint16_t* q_row =
                    q + (static_cast<std::size_t>(t) * index_heads + h) * index_head_dim;
                float dot = 0.0f;
                for (std::uint32_t d = lane; d < index_head_dim; d += 32u) {
                    const std::uint8_t b = k_row[d >> 1];
                    const std::uint8_t nib = (d & 1u) ? (b >> 4) : (b & 0xFu);
                    const float kv = decode_e2m1(nib) * decode_e8m0(k_row[half_d + (d >> 5)]);
                    dot += bf16_to_f32(q_row[d]) * kv;
                }
                dot = wave_sum(dot);
                if (lane == 0u && dot > 0.0f) {
                    total += dot * (bf16_to_f32(w_row[h]) * w_scale);
                }
            }
        } else {
            const std::uint16_t* k_row =
                static_cast<const std::uint16_t*>(k_cache) + static_cast<std::size_t>(j) * index_head_dim;
            for (std::uint32_t h = 0u; h < index_heads; ++h) {
                const std::uint16_t* q_row =
                    q + (static_cast<std::size_t>(t) * index_heads + h) * index_head_dim;
                float dot = 0.0f;
                for (std::uint32_t d = lane; d < index_head_dim; d += 32u) {
                    dot += bf16_to_f32(q_row[d]) * bf16_to_f32(k_row[d]);
                }
                dot = wave_sum(dot);
                if (lane == 0u && dot > 0.0f) {
                    total += dot * (bf16_to_f32(w_row[h]) * w_scale);
                }
            }
        }
        if (lane == 0u) {
            scores_out[out_idx] = total;
        }
    }
}

template <bool KIsFp4>
__global__ __launch_bounds__(256) void index_score_wmma_kernel(
    const std::uint16_t* __restrict__ q,
    const void* __restrict__ k_cache,
    std::uint32_t k_row_bytes,
    const std::uint16_t* __restrict__ weights,
    const std::uint32_t* __restrict__ cand_bits,
    std::uint32_t cand_block_size,
    std::uint32_t cand_words_stride,
    float* __restrict__ scores_out,
    std::uint32_t tokens,
    std::uint32_t start_pos,
    std::uint32_t ratio,
    std::uint32_t comp_len,
    std::uint32_t index_heads,
    std::uint32_t index_head_dim) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t hf = lane >> 4;
    const std::uint32_t k_lane = lane & 15u;
    const std::uint32_t wave =
        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5)));
    const std::uint32_t m = blockIdx.y * 8u + wave;
    if (m >= tokens) return;

    const std::uint32_t jb = blockIdx.x * 128u;
    const std::uint32_t jend = (jb + 128u < comp_len) ? (jb + 128u) : comp_len;
    const std::uint32_t visible = (start_pos + m + 1u) / ratio;
    float* const srow = scores_out + static_cast<std::size_t>(m) * comp_len;
    if (jb >= visible) {
        for (std::uint32_t j = jb + lane; j < jend; j += 32u) {
            srow[j] = -INFINITY;
        }
        return;
    }

    const float w_scale = rsqrtf(static_cast<float>(index_head_dim)) *
                          rsqrtf(static_cast<float>(index_heads));
    const std::uint16_t* const w_row = weights + static_cast<std::size_t>(m) * 32u;
    const std::uint16_t* const q_tok = q + static_cast<std::size_t>(m) * 32u * 128u;
    const std::uint32_t* const c_row = (cand_bits != nullptr)
                                           ? (cand_bits + static_cast<std::size_t>(m) * cand_words_stride)
                                           : nullptr;

    uint4 qf[2][8];
    float wh[2][8];
    #pragma unroll
    for (std::uint32_t t = 0u; t < 2u; ++t) {
        const std::uint32_t h = t * 16u + k_lane;
        const std::uint16_t* const qp = q_tok + static_cast<std::size_t>(h) * 128u + hf * 64u;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            qf[t][i] = *reinterpret_cast<const uint4*>(qp + i * 8u);
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            wh[t][e] = bf16_to_f32(w_row[t * 16u + hf * 8u + e]) * w_scale;
        }
    }

    for (std::uint32_t j0 = jb; j0 < jend; j0 += 16u) {
        if (j0 >= visible) {
            for (std::uint32_t j = j0 + lane; j < jend; j += 32u) {
                srow[j] = -INFINITY;
            }
            break;
        }
        const std::uint32_t j = j0 + k_lane;
        bool valid = (j < jend) && (j < visible);
        if (valid && c_row != nullptr) {
            const std::uint32_t blk = j / cand_block_size;
            if (((c_row[blk >> 5] >> (blk & 31u)) & 1u) == 0u) valid = false;
        }
        if (__builtin_amdgcn_ballot_w32(valid) == 0u) {
            if (hf == 0u && j < jend) srow[j] = -INFINITY;
            continue;
        }
        uint4 kb[8];
        if (!valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) kb[i] = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (KIsFp4) {
            const std::uint8_t* const k_row =
                static_cast<const std::uint8_t*>(k_cache) + static_cast<std::size_t>(j) * k_row_bytes;
            const std::uint32_t* const kp32 = reinterpret_cast<const std::uint32_t*>(k_row + hf * 32u);
            const float sc0 = decode_e8m0(k_row[64u + hf * 2u]);
            const float sc1 = decode_e8m0(k_row[64u + hf * 2u + 1u]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kb[i] = fp4x8_to_bf16_u4(kp32[i], (i < 4) ? sc0 : sc1);
            }
        } else {
            const std::uint16_t* const k_row =
                static_cast<const std::uint16_t*>(k_cache) + static_cast<std::size_t>(j) * 128u + hf * 64u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kb[i] = *reinterpret_cast<const uint4*>(k_row + i * 8u);
            }
        }
        float8_t d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t d1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0 = wmma_bf16(qf[0][i], kb[i], d0);
            d1 = wmma_bf16(qf[1][i], kb[i], d1);
        }
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (d0[e] > 0.0f) acc = __builtin_fmaf(d0[e], wh[0][e], acc);
            if (d1[e] > 0.0f) acc = __builtin_fmaf(d1[e], wh[1][e], acc);
        }
        acc += __shfl_xor(acc, 16, 32);
        if (hf == 0u && j < jend) {
            srow[j] = valid ? acc : -INFINITY;
        }
    }
}

template <bool KIsFp4>
__global__ __launch_bounds__(256) void index_score_wmma_shared_k_kernel(
    const std::uint16_t* __restrict__ q,
    const void* __restrict__ k_cache,
    std::uint32_t k_row_bytes,
    const std::uint16_t* __restrict__ weights,
    const std::uint32_t* __restrict__ cand_bits,
    std::uint32_t cand_block_size,
    std::uint32_t cand_words_stride,
    float* __restrict__ scores_out,
    std::uint32_t tokens,
    std::uint32_t start_pos,
    std::uint32_t ratio,
    std::uint32_t comp_len,
    std::uint32_t index_heads,
    std::uint32_t index_head_dim) {
    constexpr std::uint32_t kPitch = 17u;
    __shared__ uint4 lds_k[16u * kPitch];
    __shared__ std::uint32_t tile_mask[2];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t hf = lane >> 4;
    const std::uint32_t k_lane = lane & 15u;
    const std::uint32_t wave =
        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5)));
    const std::uint32_t m = blockIdx.y * 8u + wave;
    const bool m_valid = (m < tokens);

    const std::uint32_t jb = blockIdx.x * 128u;
    const std::uint32_t jend = (jb + 128u < comp_len) ? (jb + 128u) : comp_len;
    const std::uint32_t visible = m_valid ? ((start_pos + m + 1u) / ratio) : 0u;
    float* const srow = m_valid ? (scores_out + static_cast<std::size_t>(m) * comp_len) : nullptr;
    if (m_valid && jb >= visible) {
        for (std::uint32_t j = jb + lane; j < jend; j += 32u) {
            srow[j] = -INFINITY;
        }
    }

    const float w_scale = rsqrtf(static_cast<float>(index_head_dim)) *
                          rsqrtf(static_cast<float>(index_heads));
    const std::uint32_t* const c_row =
        (m_valid && cand_bits != nullptr)
            ? (cand_bits + static_cast<std::size_t>(m) * cand_words_stride)
            : nullptr;

    uint4 qf[2][8];
    float wh[2][8];
    if (m_valid && jb < visible) {
        const std::uint16_t* const w_row = weights + static_cast<std::size_t>(m) * 32u;
        const std::uint16_t* const q_tok = q + static_cast<std::size_t>(m) * 32u * 128u;
        #pragma unroll
        for (std::uint32_t t = 0u; t < 2u; ++t) {
            const std::uint32_t h = t * 16u + k_lane;
            const std::uint16_t* const qp = q_tok + static_cast<std::size_t>(h) * 128u + hf * 64u;
            #pragma unroll
            for (std::uint32_t i = 0u; i < 8u; ++i) {
                qf[t][i] = *reinterpret_cast<const uint4*>(qp + i * 8u);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                wh[t][e] = bf16_to_f32(w_row[t * 16u + hf * 8u + e]) * w_scale;
            }
        }
    }

    if (tid == 0u) {
        tile_mask[0] = 0u;
        tile_mask[1] = 0u;
    }
    __syncthreads();

    const std::uint32_t k_r = tid >> 4;
    const std::uint32_t k_c = tid & 15u;
    const std::uint32_t k_hf = k_c >> 3;
    const std::uint32_t k_i = k_c & 7u;

    for (std::uint32_t j0 = jb; j0 < jend; j0 += 16u) {
        const std::uint32_t slot = (j0 >> 4) & 1u;
        const std::uint32_t j = j0 + k_lane;
        bool valid = m_valid && (j < jend) && (j < visible);
        if (valid && c_row != nullptr) {
            const std::uint32_t blk = j / cand_block_size;
            if (((c_row[blk >> 5] >> (blk & 31u)) & 1u) == 0u) valid = false;
        }
        const std::uint32_t w_bits =
            static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(valid)) & 0xFFFFu;
        if (lane == 0u && w_bits != 0u) {
            atomicOr(&tile_mask[slot], w_bits);
        }
        __syncthreads();
        const std::uint32_t tm = tile_mask[slot];
        if (tid == 0u) tile_mask[slot ^ 1u] = 0u;
        if (tm == 0u) {
            if (m_valid && jb < visible && hf == 0u && j < jend) srow[j] = -INFINITY;
            continue;
        }
        uint4 loaded = make_uint4(0u, 0u, 0u, 0u);
        if (((tm >> k_r) & 1u) != 0u) {
            const std::uint32_t jr = j0 + k_r;
            if constexpr (KIsFp4) {
                const std::uint8_t* const k_row =
                    static_cast<const std::uint8_t*>(k_cache) + static_cast<std::size_t>(jr) * k_row_bytes;
                const std::uint32_t pk =
                    *reinterpret_cast<const std::uint32_t*>(k_row + k_hf * 32u + k_i * 4u);
                const float sc = decode_e8m0(k_row[64u + k_hf * 2u + (k_i >> 2)]);
                loaded = fp4x8_to_bf16_u4(pk, sc);
            } else {
                const std::uint16_t* const k_row =
                    static_cast<const std::uint16_t*>(k_cache) + static_cast<std::size_t>(jr) * 128u + k_hf * 64u + k_i * 8u;
                loaded = *reinterpret_cast<const uint4*>(k_row);
            }
        }
        lds_k[k_r * kPitch + k_c] = loaded;
        __syncthreads();

        if (m_valid && jb < visible) {
            if (w_bits == 0u) {
                if (hf == 0u && j < jend) srow[j] = -INFINITY;
            } else {
                float8_t d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float8_t d1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const std::uint32_t row_off = k_lane * kPitch + hf * 8u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 kv = lds_k[row_off + static_cast<std::uint32_t>(i)];
                    d0 = wmma_bf16(qf[0][i], kv, d0);
                    d1 = wmma_bf16(qf[1][i], kv, d1);
                }
                float acc = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (d0[e] > 0.0f) acc = __builtin_fmaf(d0[e], wh[0][e], acc);
                    if (d1[e] > 0.0f) acc = __builtin_fmaf(d1[e], wh[1][e], acc);
                }
                acc += __shfl_xor(acc, 16, 32);
                if (hf == 0u && j < jend) {
                    srow[j] = valid ? acc : -INFINITY;
                }
            }
        }
    }
}

template <bool KIsFp4>
__global__ __launch_bounds__(256) void index_score_small_wmma_1t_kernel(
    const std::uint16_t* __restrict__ q,
    const void* __restrict__ k_cache,
    std::uint32_t k_row_bytes,
    const std::uint16_t* __restrict__ weights,
    const std::uint32_t* __restrict__ cand_bits,
    std::uint32_t cand_block_size,
    float* __restrict__ scores_out,
    std::uint32_t start_pos,
    std::uint32_t ratio,
    std::uint32_t comp_len,
    std::uint32_t index_heads,
    std::uint32_t index_head_dim,
    const std::uint32_t* __restrict__ d_pos) {
    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
    }
    if (comp_len == 0u) return;

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t hf = lane >> 4;
    const std::uint32_t k_lane = lane & 15u;
    const std::uint32_t wave_in_blk =
        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5)));
    const std::uint32_t wave_id = blockIdx.x * (blockDim.x >> 5) + wave_in_blk;
    const std::uint32_t wave_stride = gridDim.x * (blockDim.x >> 5);
    const std::uint32_t visible = (start_pos + 1u) / ratio;
    const std::uint32_t n_tiles = (comp_len + 15u) >> 4;
    if (wave_id >= n_tiles) return;

    const float w_scale = rsqrtf(static_cast<float>(index_head_dim)) *
                          rsqrtf(static_cast<float>(index_heads));
    uint4 qf[2][8];
    float wh[2][8];
    #pragma unroll
    for (std::uint32_t t = 0u; t < 2u; ++t) {
        const std::uint32_t h = t * 16u + k_lane;
        const std::uint16_t* const qp = q + static_cast<std::size_t>(h) * 128u + hf * 64u;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            qf[t][i] = *reinterpret_cast<const uint4*>(qp + i * 8u);
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            wh[t][e] = bf16_to_f32(weights[t * 16u + hf * 8u + e]) * w_scale;
        }
    }

    for (std::uint32_t ti = wave_id; ti < n_tiles; ti += wave_stride) {
        const std::uint32_t j0 = ti << 4;
        const std::uint32_t jend = (j0 + 16u < comp_len) ? (j0 + 16u) : comp_len;
        if (j0 >= visible) {
            if (lane < (jend - j0)) scores_out[j0 + lane] = -INFINITY;
            continue;
        }
        const std::uint32_t j = j0 + k_lane;
        bool valid = (j < jend) && (j < visible);
        if (valid && cand_bits != nullptr) {
            const std::uint32_t blk = j / cand_block_size;
            if (((cand_bits[blk >> 5] >> (blk & 31u)) & 1u) == 0u) valid = false;
        }
        if (__builtin_amdgcn_ballot_w32(valid) == 0u) {
            if (hf == 0u && j < jend) scores_out[j] = -INFINITY;
            continue;
        }
        uint4 kb[8];
        if (!valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) kb[i] = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (KIsFp4) {
            const std::uint8_t* const k_row =
                static_cast<const std::uint8_t*>(k_cache) + static_cast<std::size_t>(j) * k_row_bytes;
            const std::uint32_t* const kp32 = reinterpret_cast<const std::uint32_t*>(k_row + hf * 32u);
            const float sc0 = decode_e8m0(k_row[64u + hf * 2u]);
            const float sc1 = decode_e8m0(k_row[64u + hf * 2u + 1u]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kb[i] = fp4x8_to_bf16_u4(kp32[i], (i < 4) ? sc0 : sc1);
            }
        } else {
            const std::uint16_t* const k_row =
                static_cast<const std::uint16_t*>(k_cache) + static_cast<std::size_t>(j) * 128u + hf * 64u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kb[i] = *reinterpret_cast<const uint4*>(k_row + i * 8u);
            }
        }
        float8_t d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t d1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0 = wmma_bf16(qf[0][i], kb[i], d0);
            d1 = wmma_bf16(qf[1][i], kb[i], d1);
        }
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (d0[e] > 0.0f) acc = __builtin_fmaf(d0[e], wh[0][e], acc);
            if (d1[e] > 0.0f) acc = __builtin_fmaf(d1[e], wh[1][e], acc);
        }
        acc += __shfl_xor(acc, 16, 32);
        if (hf == 0u && j < jend) {
            scores_out[j] = valid ? acc : -INFINITY;
        }
    }
}

constexpr std::uint32_t kSelThreads = 1024u;
constexpr std::uint32_t kSelCache = 8192u;

struct SelShared {
    std::uint32_t hist[2048];
    std::uint32_t ws[33];
    std::uint32_t prefix;
    std::uint32_t need;
    std::uint32_t total;
    std::uint32_t all;
    std::uint32_t digit;
};

__device__ __forceinline__ std::uint32_t ds_block_excl_scan(std::uint32_t v,
                                                             std::uint32_t* ws,
                                                             std::uint32_t* total) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5;
    const std::uint32_t inc = wave_incl_scan_u32(v, lane);
    if (lane == 31u) ws[wave] = inc;
    __syncthreads();
    if (wave == 0u) {
        const std::uint32_t w = ws[lane];
        const std::uint32_t wi = wave_incl_scan_u32(w, lane);
        ws[lane] = wi - w;
        if (lane == 31u) ws[32] = wi;
    }
    __syncthreads();
    const std::uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void ds_find_digit(SelShared* s, std::uint32_t nbins) {
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t need = s->need;
    const std::uint32_t r0 = 2u * t;
    const std::uint32_t r1 = 2u * t + 1u;
    const std::uint32_t c0 = (r0 < nbins) ? s->hist[nbins - 1u - r0] : 0u;
    const std::uint32_t c1 = (r1 < nbins) ? s->hist[nbins - 1u - r1] : 0u;
    std::uint32_t total = 0u;
    const std::uint32_t above = ds_block_excl_scan(c0 + c1, s->ws, &total);
    if (c0 != 0u && above < need && need <= above + c0) {
        s->digit = nbins - 1u - r0;
        s->need = need - above;
    } else if (c1 != 0u && above + c0 < need && need <= above + c0 + c1) {
        s->digit = nbins - 1u - r1;
        s->need = need - above - c0;
    }
    if (t == 0u) s->total = total;
    __syncthreads();
}

template <class Get>
__device__ void ds_select(const Get& get, std::uint32_t n, std::uint32_t K,
                          std::uint32_t* cache, SelShared* s) {
    const std::uint32_t t = threadIdx.x;
    for (std::uint32_t i = t; i < 2048u; i += kSelThreads) s->hist[i] = 0u;
    if (t == 0u) {
        s->need = K;
        s->prefix = 0u;
        s->all = 0u;
    }
    __syncthreads();
    {
        std::uint32_t cur = ~0u;
        std::uint32_t cnt = 0u;
        for (std::uint32_t i = t; i < n; i += kSelThreads) {
            const std::uint32_t key = get(i);
            if (cache != nullptr) cache[i] = key;
            if (key != 0u) {
                const std::uint32_t d = key >> 21;
                if (d == cur) {
                    ++cnt;
                } else {
                    if (cnt != 0u) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt != 0u) atomicAdd(&s->hist[cur], cnt);
    }
    __syncthreads();
    ds_find_digit(s, 2048u);
    if (s->total <= K) {
        __syncthreads();
        if (t == 0u) s->all = 1u;
        __syncthreads();
        return;
    }
    std::uint32_t prefix = s->digit;
    for (int pass = 1; pass < 3; ++pass) {
        const std::uint32_t shift = (pass == 1) ? 10u : 0u;
        const std::uint32_t nbits = (pass == 1) ? 11u : 10u;
        const std::uint32_t hi = shift + nbits;
        const std::uint32_t mask = (1u << nbits) - 1u;
        __syncthreads();
        for (std::uint32_t i = t; i < 2048u; i += kSelThreads) s->hist[i] = 0u;
        __syncthreads();
        std::uint32_t cur = ~0u;
        std::uint32_t cnt = 0u;
        for (std::uint32_t i = t; i < n; i += kSelThreads) {
            const std::uint32_t key = (cache != nullptr) ? cache[i] : get(i);
            if (key != 0u && (key >> hi) == prefix) {
                const std::uint32_t d = (key >> shift) & mask;
                if (d == cur) {
                    ++cnt;
                } else {
                    if (cnt != 0u) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt != 0u) atomicAdd(&s->hist[cur], cnt);
        __syncthreads();
        ds_find_digit(s, 1u << nbits);
        prefix = (prefix << nbits) | s->digit;
    }
    __syncthreads();
    if (t == 0u) s->prefix = prefix;
    __syncthreads();
}

template <class Get, class Emit, class Finish>
__device__ void ds_emit(const Get& get, std::uint32_t n, const std::uint32_t* cache,
                        SelShared* s, const Emit& emit, const Finish& finish) {
    const bool all = (s->all != 0u);
    const std::uint32_t T = all ? 0u : s->prefix;
    const std::uint32_t need = all ? 0u : s->need;
    std::uint32_t base_gt = 0u;
    std::uint32_t base_eq = 0u;
    for (std::uint32_t i0 = 0u; i0 < n; i0 += kSelThreads) {
        const std::uint32_t i = i0 + threadIdx.x;
        const std::uint32_t key = (i < n) ? ((cache != nullptr) ? cache[i] : get(i)) : 0u;
        const std::uint32_t gt = (key > T) ? 1u : 0u;
        const std::uint32_t eq = (T != 0u && key == T) ? 1u : 0u;
        std::uint32_t tot = 0u;
        const std::uint32_t ex = ds_block_excl_scan(gt | (eq << 16), s->ws, &tot);
        const std::uint32_t eq_rank = base_eq + (ex >> 16);
        const bool take = (i < n) && ((gt != 0u) || (eq != 0u && eq_rank < need));
        const std::uint32_t eq_taken = (eq_rank < need) ? eq_rank : need;
        const std::uint32_t out = base_gt + (ex & 0xFFFFu) + eq_taken;
        emit(i, take, out);
        base_gt += (tot & 0xFFFFu);
        base_eq += (tot >> 16);
    }
    const std::uint32_t tail_eq = (base_eq < need) ? base_eq : need;
    finish(base_gt + tail_eq);
}

__global__ __launch_bounds__(kSelThreads) void select_candidate_blocks_fast_kernel(
    const float* __restrict__ scores,
    std::uint32_t* __restrict__ cand_bits_out,
    std::uint32_t cand_words_stride,
    std::uint32_t tokens,
    std::uint32_t start_pos,
    std::uint32_t ratio,
    std::uint32_t comp_len,
    std::uint32_t block_size,
    std::uint32_t topk_blocks,
    const std::uint32_t* __restrict__ d_pos) {
    __shared__ SelShared s;
    __shared__ std::uint32_t cache[kSelCache];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
        if (comp_len == 0u) return;
    }
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    const std::uint32_t visible = (start_pos + t + 1u) / ratio;
    const std::uint32_t num_blocks = (comp_len + block_size - 1u) / block_size;
    const std::uint32_t last_blk = (visible > 0u) ? ((visible - 1u) / block_size) : 0xFFFFFFFFu;
    const float* const s_row = scores + static_cast<std::size_t>(t) * comp_len;
    std::uint32_t* const m_row = cand_bits_out + static_cast<std::size_t>(t) * cand_words_stride;

    auto block_key = [&](std::uint32_t b) -> std::uint32_t {
        if (b == last_blk) return ds_sortable_key(INFINITY);
        const std::uint32_t b_lo = b * block_size;
        const std::uint32_t b_hi = (b_lo + block_size < comp_len) ? (b_lo + block_size) : comp_len;
        float bm = -INFINITY;
        for (std::uint32_t p = b_lo; p < b_hi; ++p) {
            const float v = s_row[p];
            bm = (bm < v) ? v : bm;
        }
        return (bm > -INFINITY) ? ds_sortable_key(bm) : 0u;
    };

    if (num_blocks <= topk_blocks) {
        for (std::uint32_t b0 = 0u; b0 < num_blocks; b0 += kSelThreads) {
            const std::uint32_t b = b0 + threadIdx.x;
            const bool keep = (b < num_blocks) && (block_key(b) != 0u);
            const std::uint32_t word = static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(keep));
            if ((threadIdx.x & 31u) == 0u && b < num_blocks) {
                m_row[b >> 5] = word;
            }
        }
        return;
    }

    std::uint32_t* const cache_ptr = (num_blocks <= kSelCache) ? cache : nullptr;
    ds_select(block_key, num_blocks, topk_blocks, cache_ptr, &s);
    ds_emit(
        block_key, num_blocks, cache_ptr, &s,
        [&](std::uint32_t b, bool take, std::uint32_t) {
            const std::uint32_t word = static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(take));
            if ((threadIdx.x & 31u) == 0u && b < num_blocks) {
                m_row[b >> 5] = word;
            }
        },
        [&](std::uint32_t) {});
}

__global__ __launch_bounds__(kSelThreads) void index_topk_fast_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_out,
    std::uint32_t tokens,
    std::uint32_t start_pos,
    std::uint32_t ratio,
    std::uint32_t comp_len,
    std::uint32_t topk,
    std::uint32_t offset,
    const std::uint32_t* __restrict__ d_pos) {
    __shared__ SelShared s;
    __shared__ std::uint32_t cache[kSelCache];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
        if (comp_len == 0u) return;
    }
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    const std::uint32_t visible = (start_pos + t + 1u) / ratio;
    const std::uint32_t k_out = (topk < comp_len) ? topk : comp_len;
    const float* const s_row = scores + static_cast<std::size_t>(t) * comp_len;
    std::int32_t* const dst = topk_out + static_cast<std::size_t>(t) * k_out;

    if (comp_len <= k_out) {
        for (std::uint32_t j = threadIdx.x; j < k_out; j += kSelThreads) {
            dst[j] = (j < visible && s_row[j] > -INFINITY)
                         ? static_cast<std::int32_t>(j + offset)
                         : -1;
        }
        return;
    }

    const std::uint32_t n = (visible < comp_len) ? visible : comp_len;
    if (n == 0u) {
        for (std::uint32_t j = threadIdx.x; j < k_out; j += kSelThreads) dst[j] = -1;
        return;
    }

    auto key_get = [&](std::uint32_t i) -> std::uint32_t {
        const float v = s_row[i];
        return (v > -INFINITY) ? ds_sortable_key(v) : 0u;
    };

    std::uint32_t* const cache_ptr = (n <= kSelCache) ? cache : nullptr;
    ds_select(key_get, n, k_out, cache_ptr, &s);
    ds_emit(
        key_get, n, cache_ptr, &s,
        [&](std::uint32_t i, bool take, std::uint32_t out) {
            if (i < n && take) dst[out] = static_cast<std::int32_t>(i + offset);
        },
        [&](std::uint32_t tot) {
            for (std::uint32_t j = tot + threadIdx.x; j < k_out; j += kSelThreads) {
                dst[j] = -1;
            }
        });
}

__global__ __launch_bounds__(kSelThreads) void index_topk_vec_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_out,
    std::uint32_t tokens,
    std::uint32_t start_pos,
    std::uint32_t ratio,
    std::uint32_t comp_len,
    std::uint32_t topk,
    std::uint32_t offset,
    const std::uint32_t* __restrict__ d_pos) {
    __shared__ SelShared s;
    __shared__ std::uint32_t cache[kSelCache];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
        if (comp_len == 0u) return;
    }
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    const std::uint32_t visible = (start_pos + t + 1u) / ratio;
    const std::uint32_t k_out = (topk < comp_len) ? topk : comp_len;
    const float* const s_row = scores + static_cast<std::size_t>(t) * comp_len;
    std::int32_t* const dst = topk_out + static_cast<std::size_t>(t) * k_out;

    if (comp_len <= k_out) {
        for (std::uint32_t j = threadIdx.x; j < k_out; j += kSelThreads) {
            dst[j] = (j < visible && s_row[j] > -INFINITY)
                         ? static_cast<std::int32_t>(j + offset)
                         : -1;
        }
        return;
    }

    const std::uint32_t n = (visible < comp_len) ? visible : comp_len;
    if (n == 0u) {
        for (std::uint32_t j = threadIdx.x; j < k_out; j += kSelThreads) dst[j] = -1;
        return;
    }

    if (n <= kSelCache) {
        auto key_get = [&](std::uint32_t i) -> std::uint32_t {
            const float v = s_row[i];
            return (v > -INFINITY) ? ds_sortable_key(v) : 0u;
        };
        ds_select(key_get, n, k_out, cache, &s);
        ds_emit(
            key_get, n, cache, &s,
            [&](std::uint32_t i, bool take, std::uint32_t out) {
                if (i < n && take) dst[out] = static_cast<std::int32_t>(i + offset);
            },
            [&](std::uint32_t tot) {
                for (std::uint32_t j = tot + threadIdx.x; j < k_out; j += kSelThreads) {
                    dst[j] = -1;
                }
            });
        return;
    }

    const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(s_row) & 15u) == 0u);
    const std::uint32_t n4 = aligned4 ? (n >> 2) : 0u;
    const std::uint32_t tail0 = n4 << 2;
    const float4* const s4 = reinterpret_cast<const float4*>(s_row);
    const std::uint32_t tid = threadIdx.x;

    auto val_key = [](float v) -> std::uint32_t {
        return (v > -INFINITY) ? ds_sortable_key(v) : 0u;
    };
    auto add_bin = [&](std::uint32_t& cur, std::uint32_t& cnt, std::uint32_t d) {
        if (d == cur) {
            ++cnt;
        } else {
            if (cnt != 0u) atomicAdd(&s.hist[cur], cnt);
            cur = d;
            cnt = 1u;
        }
    };

    for (std::uint32_t i = tid; i < 2048u; i += kSelThreads) s.hist[i] = 0u;
    if (tid == 0u) {
        s.need = k_out;
        s.prefix = 0u;
        s.all = 0u;
    }
    __syncthreads();
    {
        std::uint32_t cur = ~0u;
        std::uint32_t cnt = 0u;
        for (std::uint32_t i = tid; i < n4; i += kSelThreads) {
            const float4 v4 = s4[i];
            const std::uint32_t k0 = val_key(v4.x);
            const std::uint32_t k1 = val_key(v4.y);
            const std::uint32_t k2 = val_key(v4.z);
            const std::uint32_t k3 = val_key(v4.w);
            if (k0 != 0u) add_bin(cur, cnt, k0 >> 21);
            if (k1 != 0u) add_bin(cur, cnt, k1 >> 21);
            if (k2 != 0u) add_bin(cur, cnt, k2 >> 21);
            if (k3 != 0u) add_bin(cur, cnt, k3 >> 21);
        }
        for (std::uint32_t i = tail0 + tid; i < n; i += kSelThreads) {
            const std::uint32_t k = val_key(s_row[i]);
            if (k != 0u) add_bin(cur, cnt, k >> 21);
        }
        if (cnt != 0u) atomicAdd(&s.hist[cur], cnt);
    }
    __syncthreads();
    ds_find_digit(&s, 2048u);
    if (s.total <= k_out) {
        __syncthreads();
        if (tid == 0u) s.all = 1u;
    } else {
        std::uint32_t prefix = s.digit;
        for (int pass = 1; pass < 3; ++pass) {
            const std::uint32_t shift = (pass == 1) ? 10u : 0u;
            const std::uint32_t nbits = (pass == 1) ? 11u : 10u;
            const std::uint32_t hi = shift + nbits;
            const std::uint32_t mask = (1u << nbits) - 1u;
            __syncthreads();
            for (std::uint32_t i = tid; i < 2048u; i += kSelThreads) s.hist[i] = 0u;
            __syncthreads();
            std::uint32_t cur = ~0u;
            std::uint32_t cnt = 0u;
            for (std::uint32_t i = tid; i < n4; i += kSelThreads) {
                const float4 v4 = s4[i];
                const std::uint32_t k0 = val_key(v4.x);
                const std::uint32_t k1 = val_key(v4.y);
                const std::uint32_t k2 = val_key(v4.z);
                const std::uint32_t k3 = val_key(v4.w);
                if (k0 != 0u && (k0 >> hi) == prefix) add_bin(cur, cnt, (k0 >> shift) & mask);
                if (k1 != 0u && (k1 >> hi) == prefix) add_bin(cur, cnt, (k1 >> shift) & mask);
                if (k2 != 0u && (k2 >> hi) == prefix) add_bin(cur, cnt, (k2 >> shift) & mask);
                if (k3 != 0u && (k3 >> hi) == prefix) add_bin(cur, cnt, (k3 >> shift) & mask);
            }
            for (std::uint32_t i = tail0 + tid; i < n; i += kSelThreads) {
                const std::uint32_t k = val_key(s_row[i]);
                if (k != 0u && (k >> hi) == prefix) add_bin(cur, cnt, (k >> shift) & mask);
            }
            if (cnt != 0u) atomicAdd(&s.hist[cur], cnt);
            __syncthreads();
            ds_find_digit(&s, 1u << nbits);
            prefix = (prefix << nbits) | s.digit;
        }
        __syncthreads();
        if (tid == 0u) s.prefix = prefix;
    }
    __syncthreads();

    const bool all = (s.all != 0u);
    const std::uint32_t T = all ? 0u : s.prefix;
    const std::uint32_t need = all ? 0u : s.need;
    std::uint32_t base_gt = 0u;
    std::uint32_t base_eq = 0u;
    for (std::uint32_t i0 = 0u; i0 < n4; i0 += kSelThreads) {
        const std::uint32_t qi = i0 + tid;
        std::uint32_t ks[4] = {0u, 0u, 0u, 0u};
        std::uint32_t gt_mask = 0u;
        std::uint32_t eq_mask = 0u;
        std::uint32_t l_gt = 0u;
        std::uint32_t l_eq = 0u;
        if (qi < n4) {
            const float4 v4 = s4[qi];
            ks[0] = val_key(v4.x);
            ks[1] = val_key(v4.y);
            ks[2] = val_key(v4.z);
            ks[3] = val_key(v4.w);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (ks[e] > T) {
                    gt_mask |= (1u << e);
                    ++l_gt;
                } else if (T != 0u && ks[e] == T) {
                    eq_mask |= (1u << e);
                    ++l_eq;
                }
            }
        }
        if (__syncthreads_or(l_gt | l_eq) == 0u) continue;
        std::uint32_t tot = 0u;
        const std::uint32_t ex = ds_block_excl_scan(l_gt | (l_eq << 16), s.ws, &tot);
        std::uint32_t cur_gt = base_gt + (ex & 0xFFFFu);
        std::uint32_t cur_eq = base_eq + (ex >> 16);
        if (qi < n4 && (gt_mask | eq_mask) != 0u) {
            const std::uint32_t idx0 = qi << 2;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (((gt_mask >> e) & 1u) != 0u) {
                    const std::uint32_t eq_taken = (cur_eq < need) ? cur_eq : need;
                    dst[cur_gt + eq_taken] = static_cast<std::int32_t>(idx0 + e + offset);
                    ++cur_gt;
                } else if (((eq_mask >> e) & 1u) != 0u) {
                    if (cur_eq < need) {
                        dst[cur_gt + cur_eq] = static_cast<std::int32_t>(idx0 + e + offset);
                    }
                    ++cur_eq;
                }
            }
        }
        base_gt += (tot & 0xFFFFu);
        base_eq += (tot >> 16);
    }
    for (std::uint32_t i0 = tail0; i0 < n; i0 += kSelThreads) {
        const std::uint32_t i = i0 + tid;
        const std::uint32_t key = (i < n) ? val_key(s_row[i]) : 0u;
        const std::uint32_t gt = (key > T) ? 1u : 0u;
        const std::uint32_t eq = (T != 0u && key == T) ? 1u : 0u;
        if (__syncthreads_or(gt | eq) != 0u) {
            std::uint32_t tot = 0u;
            const std::uint32_t ex = ds_block_excl_scan(gt | (eq << 16), s.ws, &tot);
            const std::uint32_t eq_rank = base_eq + (ex >> 16);
            const bool take = (i < n) && ((gt != 0u) || (eq != 0u && eq_rank < need));
            if (take) {
                const std::uint32_t eq_taken = (eq_rank < need) ? eq_rank : need;
                dst[base_gt + (ex & 0xFFFFu) + eq_taken] = static_cast<std::int32_t>(i + offset);
            }
            base_gt += (tot & 0xFFFFu);
            base_eq += (tot >> 16);
        }
    }
    const std::uint32_t tail_eq = (base_eq < need) ? base_eq : need;
    const std::uint32_t written = base_gt + tail_eq;
    for (std::uint32_t j = written + tid; j < k_out; j += kSelThreads) {
        dst[j] = -1;
    }
}

__global__ void window_kv_store_kernel(const std::uint16_t* kv_in, std::uint16_t* win_cache,
                                       std::uint32_t tokens, std::uint32_t start_pos,
                                       std::uint32_t window_size, std::uint32_t head_dim,
                                       const std::uint32_t* d_pos) {
    if (d_pos != nullptr) start_pos = *d_pos;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (d >= head_dim || t >= tokens) return;
    if (tokens > window_size && t < tokens - window_size) return;
    const std::uint32_t slot = (start_pos + t) % window_size;
    win_cache[static_cast<std::size_t>(slot) * head_dim + d] =
        kv_in[static_cast<std::size_t>(t) * head_dim + d];
}

__global__ void window_kv_store_bytes_kernel(const std::uint8_t* kv_in, std::uint8_t* win_cache,
                                             std::uint32_t tokens, std::uint32_t start_pos,
                                             std::uint32_t window_size, std::uint32_t row_bytes,
                                             const std::uint32_t* d_pos) {
    if (d_pos != nullptr) start_pos = *d_pos;
    const std::uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (b >= row_bytes || t >= tokens) return;
    if (tokens > window_size && t < tokens - window_size) return;
    const std::uint32_t slot = (start_pos + t) % window_size;
    win_cache[static_cast<std::size_t>(slot) * row_bytes + b] =
        kv_in[static_cast<std::size_t>(t) * row_bytes + b];
}

__global__ void __launch_bounds__(32)
sparse_attn_wave_512_kernel(const std::uint16_t* __restrict__ q,
                            const std::uint16_t* __restrict__ win_kv,
                            const std::uint16_t* __restrict__ comp_kv,
                            const float* __restrict__ attn_sink,
                            const std::int32_t* __restrict__ comp_topk_idxs,
                            std::uint16_t* __restrict__ o_out, std::uint32_t tokens,
                            std::uint32_t start_pos, std::uint32_t window_size,
                            std::uint32_t win_buf_len, bool prefill_direct_win,
                            std::uint32_t comp_topk, std::uint32_t comp_offset,
                            std::uint32_t n_heads, const std::uint32_t* d_pos,
                            std::uint32_t comp_ratio, const std::uint16_t* cur_kv,
                            bool bidir_cur) {
    if (d_pos != nullptr) {
        start_pos = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t cl = (start_pos + 1u) / comp_ratio;
            if (cl < comp_topk) comp_topk = cl;
        }
    }
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= tokens) return;

    const std::uint32_t lane = threadIdx.x;
    const auto* q_u4 = reinterpret_cast<const uint4*>(
        q + (static_cast<std::size_t>(t) * n_heads + h) * 512u);
    const uint4 qv0 = q_u4[lane];
    const uint4 qv1 = q_u4[32u + lane];

    float qr[16];
    qr[0] = bf16_to_f32(static_cast<std::uint16_t>(qv0.x & 0xFFFFu));
    qr[1] = bf16_to_f32(static_cast<std::uint16_t>(qv0.x >> 16));
    qr[2] = bf16_to_f32(static_cast<std::uint16_t>(qv0.y & 0xFFFFu));
    qr[3] = bf16_to_f32(static_cast<std::uint16_t>(qv0.y >> 16));
    qr[4] = bf16_to_f32(static_cast<std::uint16_t>(qv0.z & 0xFFFFu));
    qr[5] = bf16_to_f32(static_cast<std::uint16_t>(qv0.z >> 16));
    qr[6] = bf16_to_f32(static_cast<std::uint16_t>(qv0.w & 0xFFFFu));
    qr[7] = bf16_to_f32(static_cast<std::uint16_t>(qv0.w >> 16));
    qr[8] = bf16_to_f32(static_cast<std::uint16_t>(qv1.x & 0xFFFFu));
    qr[9] = bf16_to_f32(static_cast<std::uint16_t>(qv1.x >> 16));
    qr[10] = bf16_to_f32(static_cast<std::uint16_t>(qv1.y & 0xFFFFu));
    qr[11] = bf16_to_f32(static_cast<std::uint16_t>(qv1.y >> 16));
    qr[12] = bf16_to_f32(static_cast<std::uint16_t>(qv1.z & 0xFFFFu));
    qr[13] = bf16_to_f32(static_cast<std::uint16_t>(qv1.z >> 16));
    qr[14] = bf16_to_f32(static_cast<std::uint16_t>(qv1.w & 0xFFFFu));
    qr[15] = bf16_to_f32(static_cast<std::uint16_t>(qv1.w >> 16));

    float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float scale = rsqrtf(512.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    auto step_kv = [&](const std::uint16_t* kv_row) {
        const auto* kv_u4 = reinterpret_cast<const uint4*>(kv_row);
        const uint4 k0 = kv_u4[lane];
        const uint4 k1 = kv_u4[32u + lane];
        float kr[16];
        kr[0] = bf16_to_f32(static_cast<std::uint16_t>(k0.x & 0xFFFFu));
        kr[1] = bf16_to_f32(static_cast<std::uint16_t>(k0.x >> 16));
        kr[2] = bf16_to_f32(static_cast<std::uint16_t>(k0.y & 0xFFFFu));
        kr[3] = bf16_to_f32(static_cast<std::uint16_t>(k0.y >> 16));
        kr[4] = bf16_to_f32(static_cast<std::uint16_t>(k0.z & 0xFFFFu));
        kr[5] = bf16_to_f32(static_cast<std::uint16_t>(k0.z >> 16));
        kr[6] = bf16_to_f32(static_cast<std::uint16_t>(k0.w & 0xFFFFu));
        kr[7] = bf16_to_f32(static_cast<std::uint16_t>(k0.w >> 16));
        kr[8] = bf16_to_f32(static_cast<std::uint16_t>(k1.x & 0xFFFFu));
        kr[9] = bf16_to_f32(static_cast<std::uint16_t>(k1.x >> 16));
        kr[10] = bf16_to_f32(static_cast<std::uint16_t>(k1.y & 0xFFFFu));
        kr[11] = bf16_to_f32(static_cast<std::uint16_t>(k1.y >> 16));
        kr[12] = bf16_to_f32(static_cast<std::uint16_t>(k1.z & 0xFFFFu));
        kr[13] = bf16_to_f32(static_cast<std::uint16_t>(k1.z >> 16));
        kr[14] = bf16_to_f32(static_cast<std::uint16_t>(k1.w & 0xFFFFu));
        kr[15] = bf16_to_f32(static_cast<std::uint16_t>(k1.w >> 16));

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = __builtin_fmaf(qr[i], kr[i], dot);
        float s = __shfl(wave_sum(dot), 0, 32) * scale;
        const float new_max = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_max);
        const float p = expf(s - new_max);
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = __builtin_fmaf(p, kr[i], acc[i] * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    if (cur_kv != nullptr) {
        if (bidir_cur) {
            const std::uint32_t n_past = (start_pos < window_size) ? start_pos : window_size;
            for (std::uint32_t slot = 0u; slot < n_past; ++slot) {
                step_kv(win_kv + static_cast<std::size_t>(slot) * 512u);
            }
            for (std::uint32_t j = 0u; j < tokens; ++j) {
                step_kv(cur_kv + static_cast<std::size_t>(j) * 512u);
            }
        } else {
            const std::uint32_t abs_pos = start_pos + t;
            const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
            for (std::uint32_t p = w_lo; p <= abs_pos; ++p) {
                if (p < start_pos) {
                    step_kv(win_kv + static_cast<std::size_t>(p % window_size) * 512u);
                } else {
                    step_kv(cur_kv + static_cast<std::size_t>(p - start_pos) * 512u);
                }
            }
        }
    } else if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        for (std::uint32_t j = w_lo; j <= t; ++j) {
            step_kv(win_kv + static_cast<std::size_t>(j) * 512u);
        }
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        const std::uint32_t count = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
        const std::uint32_t oldest = (abs_pos + 1u < window_size) ? 0u : ((abs_pos + 1u) % window_size);
        for (std::uint32_t step = 0u; step < count; ++step) {
            const std::uint32_t slot = (oldest + step) % window_size;
            if (slot < win_buf_len) {
                step_kv(win_kv + static_cast<std::size_t>(slot) * 512u);
            }
        }
    }

    if (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u) {
        const std::int32_t* idxs = comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk;
        for (std::uint32_t i = 0u; i < comp_topk; ++i) {
            const std::int32_t raw_idx = idxs[i];
            if (raw_idx < static_cast<std::int32_t>(comp_offset)) continue;
            const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
            step_kv(comp_kv + static_cast<std::size_t>(ci) * 512u);
        }
    }

    l_sum += expf(attn_sink[h] - m_max);
    const float inv_l = 1.0f / l_sum;
    auto* o_u4 = reinterpret_cast<uint4*>(
        o_out + (static_cast<std::size_t>(t) * n_heads + h) * 512u);
    uint4 o0{}, o1{};
    o0.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[0] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[1] * inv_l)) << 16);
    o0.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[2] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[3] * inv_l)) << 16);
    o0.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[4] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[5] * inv_l)) << 16);
    o0.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[6] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[7] * inv_l)) << 16);
    o1.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[8] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[9] * inv_l)) << 16);
    o1.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[10] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[11] * inv_l)) << 16);
    o1.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[12] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[13] * inv_l)) << 16);
    o1.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[14] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[15] * inv_l)) << 16);
    o_u4[lane] = o0;
    o_u4[32u + lane] = o1;
}

__global__ void sparse_attn_kernel(const std::uint16_t* q, const std::uint16_t* win_kv,
                                   const std::uint16_t* comp_kv, const float* attn_sink,
                                   const std::int32_t* comp_topk_idxs, std::uint16_t* o_out,
                                   std::uint32_t tokens, std::uint32_t start_pos,
                                   std::uint32_t window_size, std::uint32_t win_buf_len,
                                   bool prefill_direct_win, std::uint32_t comp_topk,
                                   std::uint32_t comp_offset, std::uint32_t n_heads,
                                   std::uint32_t head_dim, const std::uint32_t* d_pos,
                                   std::uint32_t comp_ratio, const std::uint16_t* cur_kv,
                                   bool bidir_cur) {
    __shared__ float smem[8];
    __shared__ float q_sh[512];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t cl = (start_pos + 1u) / comp_ratio;
            if (cl < comp_topk) comp_topk = cl;
        }
    }
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= tokens) return;

    const std::uint16_t* q_row = q + (static_cast<std::size_t>(t) * n_heads + h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d] = bf16_to_f32(q_row[d]);
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const std::uint32_t d0 = threadIdx.x;
    const std::uint32_t d1 = threadIdx.x + 256u;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    auto step_kv = [&](const std::uint16_t* kv_row) {
        float dot = 0.0f;
        if (d0 < head_dim) dot += q_sh[d0] * bf16_to_f32(kv_row[d0]);
        if (d1 < head_dim) dot += q_sh[d1] * bf16_to_f32(kv_row[d1]);
        const float s = block_sum_256(dot, smem) * scale;
        const float new_max = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_max);
        const float p = expf(s - new_max);
        acc0 = acc0 * alpha;
        acc1 = acc1 * alpha;
        if (d0 < head_dim) acc0 += p * bf16_to_f32(kv_row[d0]);
        if (d1 < head_dim) acc1 += p * bf16_to_f32(kv_row[d1]);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    if (cur_kv != nullptr) {
        if (bidir_cur) {
            const std::uint32_t n_past = (start_pos < window_size) ? start_pos : window_size;
            for (std::uint32_t slot = 0u; slot < n_past; ++slot) {
                step_kv(win_kv + static_cast<std::size_t>(slot) * head_dim);
            }
            for (std::uint32_t j = 0u; j < tokens; ++j) {
                step_kv(cur_kv + static_cast<std::size_t>(j) * head_dim);
            }
        } else {
            const std::uint32_t abs_pos = start_pos + t;
            const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
            for (std::uint32_t p = w_lo; p <= abs_pos; ++p) {
                if (p < start_pos) {
                    step_kv(win_kv + static_cast<std::size_t>(p % window_size) * head_dim);
                } else {
                    step_kv(cur_kv + static_cast<std::size_t>(p - start_pos) * head_dim);
                }
            }
        }
    } else if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        for (std::uint32_t j = w_lo; j <= t; ++j) {
            step_kv(win_kv + static_cast<std::size_t>(j) * head_dim);
        }
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        const std::uint32_t count = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
        const std::uint32_t oldest = (abs_pos + 1u < window_size) ? 0u : ((abs_pos + 1u) % window_size);
        for (std::uint32_t step = 0u; step < count; ++step) {
            const std::uint32_t slot = (oldest + step) % window_size;
            if (slot < win_buf_len) {
                step_kv(win_kv + static_cast<std::size_t>(slot) * head_dim);
            }
        }
    }

    if (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u) {
        const std::int32_t* idxs = comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk;
        for (std::uint32_t i = 0u; i < comp_topk; ++i) {
            const std::int32_t raw_idx = idxs[i];
            if (raw_idx < static_cast<std::int32_t>(comp_offset)) continue;
            const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
            step_kv(comp_kv + static_cast<std::size_t>(ci) * head_dim);
        }
    }

    l_sum += expf(attn_sink[h] - m_max);
    const float inv_l = 1.0f / l_sum;
    std::uint16_t* o_row = o_out + (static_cast<std::size_t>(t) * n_heads + h) * head_dim;
    if (d0 < head_dim) o_row[d0] = f32_to_bf16_rne(acc0 * inv_l);
    if (d1 < head_dim) o_row[d1] = f32_to_bf16_rne(acc1 * inv_l);
}

__global__ void __launch_bounds__(32)
sparse_attn_wave_512_v41_kernel(const std::uint16_t* __restrict__ q,
                                const std::uint8_t* __restrict__ win_kv,
                                std::uint32_t win_row_bytes,
                                const std::uint8_t* __restrict__ comp_kv,
                                std::uint32_t comp_row_bytes,
                                const float* __restrict__ attn_sink,
                                const std::int32_t* __restrict__ comp_topk_idxs,
                                std::uint16_t* __restrict__ o_out, std::uint32_t tokens,
                                std::uint32_t start_pos, std::uint32_t window_size,
                                std::uint32_t win_buf_len, bool prefill_direct_win,
                                std::uint32_t comp_topk, std::uint32_t comp_offset,
                                std::uint32_t n_heads, const std::uint32_t* d_pos,
                                std::uint32_t comp_ratio, const std::uint8_t* cur_kv,
                                bool bidir_cur) {
    if (d_pos != nullptr) {
        start_pos = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t cl = (start_pos + 1u) / comp_ratio;
            if (cl < comp_topk) comp_topk = cl;
        }
    }
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= tokens) return;

    const std::uint32_t lane = threadIdx.x;
    const auto* q_u4 = reinterpret_cast<const uint4*>(
        q + (static_cast<std::size_t>(t) * n_heads + h) * 512u);
    const uint4 qv0 = q_u4[lane];
    const uint4 qv1 = q_u4[32u + lane];

    float qr[16];
    qr[0] = bf16_to_f32(static_cast<std::uint16_t>(qv0.x & 0xFFFFu));
    qr[1] = bf16_to_f32(static_cast<std::uint16_t>(qv0.x >> 16));
    qr[2] = bf16_to_f32(static_cast<std::uint16_t>(qv0.y & 0xFFFFu));
    qr[3] = bf16_to_f32(static_cast<std::uint16_t>(qv0.y >> 16));
    qr[4] = bf16_to_f32(static_cast<std::uint16_t>(qv0.z & 0xFFFFu));
    qr[5] = bf16_to_f32(static_cast<std::uint16_t>(qv0.z >> 16));
    qr[6] = bf16_to_f32(static_cast<std::uint16_t>(qv0.w & 0xFFFFu));
    qr[7] = bf16_to_f32(static_cast<std::uint16_t>(qv0.w >> 16));
    qr[8] = bf16_to_f32(static_cast<std::uint16_t>(qv1.x & 0xFFFFu));
    qr[9] = bf16_to_f32(static_cast<std::uint16_t>(qv1.x >> 16));
    qr[10] = bf16_to_f32(static_cast<std::uint16_t>(qv1.y & 0xFFFFu));
    qr[11] = bf16_to_f32(static_cast<std::uint16_t>(qv1.y >> 16));
    qr[12] = bf16_to_f32(static_cast<std::uint16_t>(qv1.z & 0xFFFFu));
    qr[13] = bf16_to_f32(static_cast<std::uint16_t>(qv1.z >> 16));
    qr[14] = bf16_to_f32(static_cast<std::uint16_t>(qv1.w & 0xFFFFu));
    qr[15] = bf16_to_f32(static_cast<std::uint16_t>(qv1.w >> 16));

    float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float scale = rsqrtf(512.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    auto step_online_scaled = [&](const float (&u)[16], float sc0, float sc1) {
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot0 = __builtin_fmaf(qr[i], u[i], dot0);
        #pragma unroll
        for (int i = 8; i < 16; ++i) dot1 = __builtin_fmaf(qr[i], u[i], dot1);
        const float dot = __builtin_fmaf(dot0, sc0, dot1 * sc1);
        const float s = __shfl(wave_sum(dot), 0, 32) * scale;
        const float new_max = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_max);
        const float p = expf(s - new_max);
        const float p0 = p * sc0;
        const float p1 = p * sc1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __builtin_fmaf(p0, u[i], acc[i] * alpha);
        #pragma unroll
        for (int i = 8; i < 16; ++i) acc[i] = __builtin_fmaf(p1, u[i], acc[i] * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    auto step_win_fp8 = [&](const std::uint8_t* row) {
        const auto* c_u2 = reinterpret_cast<const uint2*>(row);
        const uint2 c0 = c_u2[lane];
        const uint2 c1 = c_u2[32u + lane];
        const float sc0 = decode_e8m0(row[512u + (lane >> 2)]);
        const float sc1 = decode_e8m0(row[520u + (lane >> 2)]);
        const float2_t a0 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.x, 0);
        const float2_t a1 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.x, 1);
        const float2_t a2 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.y, 0);
        const float2_t a3 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.y, 1);
        const float2_t b0 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.x, 0);
        const float2_t b1 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.x, 1);
        const float2_t b2 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.y, 0);
        const float2_t b3 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.y, 1);
        float u[16] = {a0[0], a0[1], a1[0], a1[1], a2[0], a2[1], a3[0], a3[1],
                       b0[0], b0[1], b1[0], b1[1], b2[0], b2[1], b3[0], b3[1]};
        step_online_scaled(u, sc0, sc1);
    };

    auto step_comp_fp4 = [&](const std::uint8_t* row) {
        const auto* c_u32 = reinterpret_cast<const std::uint32_t*>(row);
        const std::uint32_t p0 = c_u32[lane];
        const std::uint32_t p1 = c_u32[32u + lane];
        const float sc0 = decode_e4m3(row[256u + (lane >> 1)]);
        const float sc1 = decode_e4m3(row[272u + (lane >> 1)]);
        const std::uint32_t e0 =
            __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, p0 & 0x07070707u) | ((p0 & 0x08080808u) << 4u);
        const std::uint32_t oq0 = p0 >> 4u;
        const std::uint32_t o0 =
            __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, oq0 & 0x07070707u) | ((oq0 & 0x08080808u) << 4u);
        const std::uint32_t e1 =
            __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, p1 & 0x07070707u) | ((p1 & 0x08080808u) << 4u);
        const std::uint32_t oq1 = p1 >> 4u;
        const std::uint32_t o1 =
            __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, oq1 & 0x07070707u) | ((oq1 & 0x08080808u) << 4u);
        const float2_t e0a = __builtin_amdgcn_cvt_pk_f32_fp8(e0, 0);
        const float2_t e0b = __builtin_amdgcn_cvt_pk_f32_fp8(e0, 1);
        const float2_t o0a = __builtin_amdgcn_cvt_pk_f32_fp8(o0, 0);
        const float2_t o0b = __builtin_amdgcn_cvt_pk_f32_fp8(o0, 1);
        const float2_t e1a = __builtin_amdgcn_cvt_pk_f32_fp8(e1, 0);
        const float2_t e1b = __builtin_amdgcn_cvt_pk_f32_fp8(e1, 1);
        const float2_t o1a = __builtin_amdgcn_cvt_pk_f32_fp8(o1, 0);
        const float2_t o1b = __builtin_amdgcn_cvt_pk_f32_fp8(o1, 1);
        float u[16] = {e0a[0], o0a[0], e0a[1], o0a[1], e0b[0], o0b[0], e0b[1], o0b[1],
                       e1a[0], o1a[0], e1a[1], o1a[1], e1b[0], o1b[0], e1b[1], o1b[1]};
        step_online_scaled(u, sc0, sc1);
    };

    if (cur_kv != nullptr) {
        if (bidir_cur) {
            const std::uint32_t n_past = (start_pos < window_size) ? start_pos : window_size;
            for (std::uint32_t slot = 0u; slot < n_past; ++slot) {
                step_win_fp8(win_kv + static_cast<std::size_t>(slot) * win_row_bytes);
            }
            for (std::uint32_t j = 0u; j < tokens; ++j) {
                step_win_fp8(cur_kv + static_cast<std::size_t>(j) * win_row_bytes);
            }
        } else {
            const std::uint32_t abs_pos = start_pos + t;
            const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
            for (std::uint32_t p = w_lo; p <= abs_pos; ++p) {
                if (p < start_pos) {
                    step_win_fp8(win_kv + static_cast<std::size_t>(p % window_size) * win_row_bytes);
                } else {
                    step_win_fp8(cur_kv + static_cast<std::size_t>(p - start_pos) * win_row_bytes);
                }
            }
        }
    } else if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        for (std::uint32_t j = w_lo; j <= t; ++j) {
            step_win_fp8(win_kv + static_cast<std::size_t>(j) * win_row_bytes);
        }
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        const std::uint32_t count = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
        const std::uint32_t oldest = (abs_pos + 1u < window_size) ? 0u : ((abs_pos + 1u) % window_size);
        for (std::uint32_t step = 0u; step < count; ++step) {
            const std::uint32_t slot = (oldest + step) % window_size;
            if (slot < win_buf_len) {
                step_win_fp8(win_kv + static_cast<std::size_t>(slot) * win_row_bytes);
            }
        }
    }

    if (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u) {
        const std::int32_t* idxs = comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk;
        for (std::uint32_t i = 0u; i < comp_topk; ++i) {
            const std::int32_t raw_idx = idxs[i];
            if (raw_idx < static_cast<std::int32_t>(comp_offset)) continue;
            const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
            step_comp_fp4(comp_kv + static_cast<std::size_t>(ci) * comp_row_bytes);
        }
    }

    l_sum += expf(attn_sink[h] - m_max);
    const float inv_l = 1.0f / l_sum;
    auto* o_u4 = reinterpret_cast<uint4*>(
        o_out + (static_cast<std::size_t>(t) * n_heads + h) * 512u);
    uint4 o0{}, o1{};
    o0.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[0] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[1] * inv_l)) << 16);
    o0.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[2] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[3] * inv_l)) << 16);
    o0.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[4] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[5] * inv_l)) << 16);
    o0.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[6] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[7] * inv_l)) << 16);
    o1.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[8] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[9] * inv_l)) << 16);
    o1.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[10] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[11] * inv_l)) << 16);
    o1.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[12] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[13] * inv_l)) << 16);
    o1.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[14] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[15] * inv_l)) << 16);
    o_u4[lane] = o0;
    o_u4[32u + lane] = o1;
}

__global__ void sparse_attn_v41_kernel(const std::uint16_t* q, const std::uint8_t* win_kv,
                                       std::uint32_t win_row_bytes,
                                       const std::uint8_t* comp_kv,
                                       std::uint32_t comp_row_bytes,
                                       const float* attn_sink,
                                       const std::int32_t* comp_topk_idxs,
                                       std::uint16_t* o_out, std::uint32_t tokens,
                                       std::uint32_t start_pos, std::uint32_t window_size,
                                       std::uint32_t win_buf_len, bool prefill_direct_win,
                                       std::uint32_t comp_topk, std::uint32_t comp_offset,
                                       std::uint32_t n_heads, std::uint32_t head_dim,
                                       const std::uint32_t* d_pos, std::uint32_t comp_ratio,
                                       const std::uint8_t* cur_kv, bool bidir_cur) {
    __shared__ float smem[8];
    __shared__ float q_sh[512];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t cl = (start_pos + 1u) / comp_ratio;
            if (cl < comp_topk) comp_topk = cl;
        }
    }
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= tokens) return;

    const std::uint16_t* q_row = q + (static_cast<std::size_t>(t) * n_heads + h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d] = bf16_to_f32(q_row[d]);
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const std::uint32_t d0 = threadIdx.x;
    const std::uint32_t d1 = threadIdx.x + 256u;
    const std::uint32_t half_d = head_dim >> 1;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    auto step_vals = [&](float v0, float v1) {
        float dot = 0.0f;
        if (d0 < head_dim) dot += q_sh[d0] * v0;
        if (d1 < head_dim) dot += q_sh[d1] * v1;
        const float s = block_sum_256(dot, smem) * scale;
        const float new_max = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_max);
        const float p = expf(s - new_max);
        acc0 *= alpha;
        acc1 *= alpha;
        if (d0 < head_dim) acc0 += p * v0;
        if (d1 < head_dim) acc1 += p * v1;
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    auto step_win_fp8 = [&](const std::uint8_t* row) {
        const float v0 = (d0 < head_dim) ? (decode_e4m3(row[d0]) * decode_e8m0(row[head_dim + (d0 >> 5)])) : 0.0f;
        const float v1 = (d1 < head_dim) ? (decode_e4m3(row[d1]) * decode_e8m0(row[head_dim + (d1 >> 5)])) : 0.0f;
        step_vals(v0, v1);
    };

    auto step_comp_fp4 = [&](const std::uint8_t* row) {
        auto load_fp4 = [&](std::uint32_t d) -> float {
            const std::uint8_t b = row[d >> 1];
            const std::uint8_t nib = (d & 1u) ? (b >> 4) : (b & 0xFu);
            return decode_e2m1(nib) * decode_e4m3(row[half_d + (d >> 4)]);
        };
        const float v0 = (d0 < head_dim) ? load_fp4(d0) : 0.0f;
        const float v1 = (d1 < head_dim) ? load_fp4(d1) : 0.0f;
        step_vals(v0, v1);
    };

    if (cur_kv != nullptr) {
        if (bidir_cur) {
            const std::uint32_t n_past = (start_pos < window_size) ? start_pos : window_size;
            for (std::uint32_t slot = 0u; slot < n_past; ++slot) {
                step_win_fp8(win_kv + static_cast<std::size_t>(slot) * win_row_bytes);
            }
            for (std::uint32_t j = 0u; j < tokens; ++j) {
                step_win_fp8(cur_kv + static_cast<std::size_t>(j) * win_row_bytes);
            }
        } else {
            const std::uint32_t abs_pos = start_pos + t;
            const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
            for (std::uint32_t p = w_lo; p <= abs_pos; ++p) {
                if (p < start_pos) {
                    step_win_fp8(win_kv + static_cast<std::size_t>(p % window_size) * win_row_bytes);
                } else {
                    step_win_fp8(cur_kv + static_cast<std::size_t>(p - start_pos) * win_row_bytes);
                }
            }
        }
    } else if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        for (std::uint32_t j = w_lo; j <= t; ++j) {
            step_win_fp8(win_kv + static_cast<std::size_t>(j) * win_row_bytes);
        }
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        const std::uint32_t count = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
        const std::uint32_t oldest = (abs_pos + 1u < window_size) ? 0u : ((abs_pos + 1u) % window_size);
        for (std::uint32_t step = 0u; step < count; ++step) {
            const std::uint32_t slot = (oldest + step) % window_size;
            if (slot < win_buf_len) {
                step_win_fp8(win_kv + static_cast<std::size_t>(slot) * win_row_bytes);
            }
        }
    }

    if (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u) {
        const std::int32_t* idxs = comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk;
        for (std::uint32_t i = 0u; i < comp_topk; ++i) {
            const std::int32_t raw_idx = idxs[i];
            if (raw_idx < static_cast<std::int32_t>(comp_offset)) continue;
            const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
            step_comp_fp4(comp_kv + static_cast<std::size_t>(ci) * comp_row_bytes);
        }
    }

    l_sum += expf(attn_sink[h] - m_max);
    const float inv_l = 1.0f / l_sum;
    std::uint16_t* o_row = o_out + (static_cast<std::size_t>(t) * n_heads + h) * head_dim;
    if (d0 < head_dim) o_row[d0] = f32_to_bf16_rne(acc0 * inv_l);
    if (d1 < head_dim) o_row[d1] = f32_to_bf16_rne(acc1 * inv_l);
}

__device__ __forceinline__ void sa_kvshare_decode_win_fp8(const std::uint8_t* row,
                                                          std::uint32_t lane,
                                                          float (&u)[16], float& sc0,
                                                          float& sc1) {
    const auto* c_u2 = reinterpret_cast<const uint2*>(row);
    const uint2 c0 = c_u2[lane];
    const uint2 c1 = c_u2[32u + lane];
    sc0 = decode_e8m0(row[512u + (lane >> 2)]);
    sc1 = decode_e8m0(row[520u + (lane >> 2)]);
    const float2_t a0 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.x, 0);
    const float2_t a1 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.x, 1);
    const float2_t a2 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.y, 0);
    const float2_t a3 = __builtin_amdgcn_cvt_pk_f32_fp8(c0.y, 1);
    const float2_t b0 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.x, 0);
    const float2_t b1 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.x, 1);
    const float2_t b2 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.y, 0);
    const float2_t b3 = __builtin_amdgcn_cvt_pk_f32_fp8(c1.y, 1);
    u[0] = a0[0]; u[1] = a0[1]; u[2] = a1[0]; u[3] = a1[1];
    u[4] = a2[0]; u[5] = a2[1]; u[6] = a3[0]; u[7] = a3[1];
    u[8] = b0[0]; u[9] = b0[1]; u[10] = b1[0]; u[11] = b1[1];
    u[12] = b2[0]; u[13] = b2[1]; u[14] = b3[0]; u[15] = b3[1];
}

__device__ __forceinline__ void sa_kvshare_decode_comp_fp4(const std::uint8_t* row,
                                                           std::uint32_t lane,
                                                           float (&u)[16], float& sc0,
                                                           float& sc1) {
    const auto* c_u32 = reinterpret_cast<const std::uint32_t*>(row);
    const std::uint32_t p0 = c_u32[lane];
    const std::uint32_t p1 = c_u32[32u + lane];
    sc0 = decode_e4m3(row[256u + (lane >> 1)]);
    sc1 = decode_e4m3(row[272u + (lane >> 1)]);
    const std::uint32_t e0 =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, p0 & 0x07070707u) | ((p0 & 0x08080808u) << 4u);
    const std::uint32_t oq0 = p0 >> 4u;
    const std::uint32_t o0 =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, oq0 & 0x07070707u) | ((oq0 & 0x08080808u) << 4u);
    const std::uint32_t e1 =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, p1 & 0x07070707u) | ((p1 & 0x08080808u) << 4u);
    const std::uint32_t oq1 = p1 >> 4u;
    const std::uint32_t o1 =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, oq1 & 0x07070707u) | ((oq1 & 0x08080808u) << 4u);
    const float2_t e0a = __builtin_amdgcn_cvt_pk_f32_fp8(e0, 0);
    const float2_t e0b = __builtin_amdgcn_cvt_pk_f32_fp8(e0, 1);
    const float2_t o0a = __builtin_amdgcn_cvt_pk_f32_fp8(o0, 0);
    const float2_t o0b = __builtin_amdgcn_cvt_pk_f32_fp8(o0, 1);
    const float2_t e1a = __builtin_amdgcn_cvt_pk_f32_fp8(e1, 0);
    const float2_t e1b = __builtin_amdgcn_cvt_pk_f32_fp8(e1, 1);
    const float2_t o1a = __builtin_amdgcn_cvt_pk_f32_fp8(o1, 0);
    const float2_t o1b = __builtin_amdgcn_cvt_pk_f32_fp8(o1, 1);
    u[0] = e0a[0]; u[1] = o0a[0]; u[2] = e0a[1]; u[3] = o0a[1];
    u[4] = e0b[0]; u[5] = o0b[0]; u[6] = e0b[1]; u[7] = o0b[1];
    u[8] = e1a[0]; u[9] = o1a[0]; u[10] = e1a[1]; u[11] = o1a[1];
    u[12] = e1b[0]; u[13] = o1b[0]; u[14] = e1b[1]; u[15] = o1b[1];
}

__device__ __forceinline__ void sa_kvshare_load_qr(const std::uint16_t* q, std::uint32_t t,
                                                   std::uint32_t h, std::uint32_t n_heads,
                                                   std::uint32_t lane, float (&qr)[16]) {
    const auto* q_u4 = reinterpret_cast<const uint4*>(
        q + (static_cast<std::size_t>(t) * n_heads + h) * 512u);
    const uint4 qv0 = q_u4[lane];
    const uint4 qv1 = q_u4[32u + lane];
    qr[0] = bf16_to_f32(static_cast<std::uint16_t>(qv0.x & 0xFFFFu));
    qr[1] = bf16_to_f32(static_cast<std::uint16_t>(qv0.x >> 16));
    qr[2] = bf16_to_f32(static_cast<std::uint16_t>(qv0.y & 0xFFFFu));
    qr[3] = bf16_to_f32(static_cast<std::uint16_t>(qv0.y >> 16));
    qr[4] = bf16_to_f32(static_cast<std::uint16_t>(qv0.z & 0xFFFFu));
    qr[5] = bf16_to_f32(static_cast<std::uint16_t>(qv0.z >> 16));
    qr[6] = bf16_to_f32(static_cast<std::uint16_t>(qv0.w & 0xFFFFu));
    qr[7] = bf16_to_f32(static_cast<std::uint16_t>(qv0.w >> 16));
    qr[8] = bf16_to_f32(static_cast<std::uint16_t>(qv1.x & 0xFFFFu));
    qr[9] = bf16_to_f32(static_cast<std::uint16_t>(qv1.x >> 16));
    qr[10] = bf16_to_f32(static_cast<std::uint16_t>(qv1.y & 0xFFFFu));
    qr[11] = bf16_to_f32(static_cast<std::uint16_t>(qv1.y >> 16));
    qr[12] = bf16_to_f32(static_cast<std::uint16_t>(qv1.z & 0xFFFFu));
    qr[13] = bf16_to_f32(static_cast<std::uint16_t>(qv1.z >> 16));
    qr[14] = bf16_to_f32(static_cast<std::uint16_t>(qv1.w & 0xFFFFu));
    qr[15] = bf16_to_f32(static_cast<std::uint16_t>(qv1.w >> 16));
}

__device__ __forceinline__ const std::uint8_t* sa_kvshare_win_ptr(
    const std::uint8_t* win_kv, std::uint32_t win_row_bytes,
    const std::uint8_t* cur_kv, bool bidir_cur, bool prefill_direct_win,
    std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t window_size,
    std::uint32_t win_buf_len, std::uint32_t t, std::uint32_t idx, std::uint32_t n_past) {
    if (cur_kv != nullptr) {
        if (bidir_cur) {
            if (idx < n_past) {
                return win_kv + static_cast<std::size_t>(idx) * win_row_bytes;
            }
            if (idx - n_past < tokens) {
                return cur_kv + static_cast<std::size_t>(idx - n_past) * win_row_bytes;
            }
            return nullptr;
        }
        const std::uint32_t abs_pos = start_pos + t;
        const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
        const std::uint32_t p = w_lo + idx;
        if (p < start_pos) {
            return win_kv + static_cast<std::size_t>(p % window_size) * win_row_bytes;
        }
        return cur_kv + static_cast<std::size_t>(p - start_pos) * win_row_bytes;
    }
    if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        return win_kv + static_cast<std::size_t>(w_lo + idx) * win_row_bytes;
    }
    const std::uint32_t abs_pos = start_pos + t;
    const std::uint32_t oldest = (abs_pos + 1u < window_size) ? 0u : ((abs_pos + 1u) % window_size);
    const std::uint32_t slot = (oldest + idx) % window_size;
    if (slot < win_buf_len) {
        return win_kv + static_cast<std::size_t>(slot) * win_row_bytes;
    }
    return nullptr;
}

template <int G>
__device__ __forceinline__ void sa_kvshare_consume_tile(
    const float4 (&lds_u)[G][4][32], const float (&lds_sc0)[G][32],
    const float (&lds_sc1)[G][32], const std::uint8_t (&lds_valid)[G],
    int nr, std::uint32_t lane, const float (&qr)[16], float scale,
    float (&acc)[16], float& m_max, float& l_sum) {
    float s[G];
    float tmax = m_max;
    const bool fast_all = (nr == G) && (lds_valid[0] != 0u) && (lds_valid[1] != 0u) &&
                          (lds_valid[2] != 0u) && (lds_valid[3] != 0u);
    if (fast_all) {
        #pragma unroll
        for (int r = 0; r < G; ++r) {
            const float4 u0 = lds_u[r][0][lane];
            const float4 u1 = lds_u[r][1][lane];
            const float4 u2 = lds_u[r][2][lane];
            const float4 u3 = lds_u[r][3][lane];
            const float sc0 = lds_sc0[r][lane];
            const float sc1 = lds_sc1[r][lane];
            const float d0 = qr[0] * u0.x + qr[1] * u0.y + qr[2] * u0.z + qr[3] * u0.w +
                             qr[4] * u1.x + qr[5] * u1.y + qr[6] * u1.z + qr[7] * u1.w;
            const float d1 = qr[8] * u2.x + qr[9] * u2.y + qr[10] * u2.z + qr[11] * u2.w +
                             qr[12] * u3.x + qr[13] * u3.y + qr[14] * u3.z + qr[15] * u3.w;
            s[r] = __shfl(wave_sum(__builtin_fmaf(d0, sc0, d1 * sc1)), 0, 32) * scale;
            tmax = fmaxf(tmax, s[r]);
        }
        const float alpha = exp2f(m_max - tmax);
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] *= alpha;
        l_sum *= alpha;
        #pragma unroll
        for (int r = 0; r < G; ++r) {
            const float p = exp2f(s[r] - tmax);
            const float p0 = p * lds_sc0[r][lane];
            const float p1 = p * lds_sc1[r][lane];
            const float4 u0 = lds_u[r][0][lane];
            const float4 u1 = lds_u[r][1][lane];
            const float4 u2 = lds_u[r][2][lane];
            const float4 u3 = lds_u[r][3][lane];
            acc[0] = __builtin_fmaf(p0, u0.x, acc[0]);
            acc[1] = __builtin_fmaf(p0, u0.y, acc[1]);
            acc[2] = __builtin_fmaf(p0, u0.z, acc[2]);
            acc[3] = __builtin_fmaf(p0, u0.w, acc[3]);
            acc[4] = __builtin_fmaf(p0, u1.x, acc[4]);
            acc[5] = __builtin_fmaf(p0, u1.y, acc[5]);
            acc[6] = __builtin_fmaf(p0, u1.z, acc[6]);
            acc[7] = __builtin_fmaf(p0, u1.w, acc[7]);
            acc[8] = __builtin_fmaf(p1, u2.x, acc[8]);
            acc[9] = __builtin_fmaf(p1, u2.y, acc[9]);
            acc[10] = __builtin_fmaf(p1, u2.z, acc[10]);
            acc[11] = __builtin_fmaf(p1, u2.w, acc[11]);
            acc[12] = __builtin_fmaf(p1, u3.x, acc[12]);
            acc[13] = __builtin_fmaf(p1, u3.y, acc[13]);
            acc[14] = __builtin_fmaf(p1, u3.z, acc[14]);
            acc[15] = __builtin_fmaf(p1, u3.w, acc[15]);
            l_sum += p;
        }
        m_max = tmax;
        return;
    }
    bool any_valid = false;
    #pragma unroll
    for (int r = 0; r < G; ++r) {
        if (r < nr && lds_valid[r] != 0u) {
            const float4 u0 = lds_u[r][0][lane];
            const float4 u1 = lds_u[r][1][lane];
            const float4 u2 = lds_u[r][2][lane];
            const float4 u3 = lds_u[r][3][lane];
            const float sc0 = lds_sc0[r][lane];
            const float sc1 = lds_sc1[r][lane];
            const float d0 = qr[0] * u0.x + qr[1] * u0.y + qr[2] * u0.z + qr[3] * u0.w +
                             qr[4] * u1.x + qr[5] * u1.y + qr[6] * u1.z + qr[7] * u1.w;
            const float d1 = qr[8] * u2.x + qr[9] * u2.y + qr[10] * u2.z + qr[11] * u2.w +
                             qr[12] * u3.x + qr[13] * u3.y + qr[14] * u3.z + qr[15] * u3.w;
            s[r] = __shfl(wave_sum(__builtin_fmaf(d0, sc0, d1 * sc1)), 0, 32) * scale;
            tmax = fmaxf(tmax, s[r]);
            any_valid = true;
        }
    }
    if (!any_valid) return;
    const float alpha = exp2f(m_max - tmax);
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] *= alpha;
    l_sum *= alpha;
    #pragma unroll
    for (int r = 0; r < G; ++r) {
        if (r < nr && lds_valid[r] != 0u) {
            const float p = exp2f(s[r] - tmax);
            const float p0 = p * lds_sc0[r][lane];
            const float p1 = p * lds_sc1[r][lane];
            const float4 u0 = lds_u[r][0][lane];
            const float4 u1 = lds_u[r][1][lane];
            const float4 u2 = lds_u[r][2][lane];
            const float4 u3 = lds_u[r][3][lane];
            acc[0] = __builtin_fmaf(p0, u0.x, acc[0]);
            acc[1] = __builtin_fmaf(p0, u0.y, acc[1]);
            acc[2] = __builtin_fmaf(p0, u0.z, acc[2]);
            acc[3] = __builtin_fmaf(p0, u0.w, acc[3]);
            acc[4] = __builtin_fmaf(p0, u1.x, acc[4]);
            acc[5] = __builtin_fmaf(p0, u1.y, acc[5]);
            acc[6] = __builtin_fmaf(p0, u1.z, acc[6]);
            acc[7] = __builtin_fmaf(p0, u1.w, acc[7]);
            acc[8] = __builtin_fmaf(p1, u2.x, acc[8]);
            acc[9] = __builtin_fmaf(p1, u2.y, acc[9]);
            acc[10] = __builtin_fmaf(p1, u2.z, acc[10]);
            acc[11] = __builtin_fmaf(p1, u2.w, acc[11]);
            acc[12] = __builtin_fmaf(p1, u3.x, acc[12]);
            acc[13] = __builtin_fmaf(p1, u3.y, acc[13]);
            acc[14] = __builtin_fmaf(p1, u3.z, acc[14]);
            acc[15] = __builtin_fmaf(p1, u3.w, acc[15]);
            l_sum += p;
        }
    }
    m_max = tmax;
}

template <int G>
__global__ __launch_bounds__(G * 32)
void sparse_attn_v41_kvshare_kernel(const std::uint16_t* __restrict__ q,
                                    const std::uint8_t* __restrict__ win_kv,
                                    std::uint32_t win_row_bytes,
                                    const std::uint8_t* __restrict__ comp_kv,
                                    std::uint32_t comp_row_bytes,
                                    const float* __restrict__ attn_sink,
                                    const std::int32_t* __restrict__ comp_topk_idxs,
                                    std::uint16_t* __restrict__ o_out,
                                    std::uint32_t tokens,
                                    std::uint32_t start_pos,
                                    std::uint32_t window_size,
                                    std::uint32_t win_buf_len,
                                    bool prefill_direct_win,
                                    std::uint32_t comp_topk,
                                    std::uint32_t comp_offset,
                                    std::uint32_t n_heads,
                                    const std::uint32_t* __restrict__ d_pos,
                                    std::uint32_t comp_ratio,
                                    const std::uint8_t* __restrict__ cur_kv,
                                    bool bidir_cur) {
    __shared__ float4 lds_u[G][4][32];
    __shared__ float lds_sc0[G][32];
    __shared__ float lds_sc1[G][32];
    __shared__ std::uint8_t lds_valid[G];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t cl = (start_pos + 1u) / comp_ratio;
            if (cl < comp_topk) comp_topk = cl;
        }
    }
    const std::uint32_t wave = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t h = blockIdx.x * G + wave;
    if (t >= tokens || blockIdx.x * G >= n_heads) return;

    const bool h_valid = (h < n_heads);
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale = rsqrtf(512.0f) * kLog2e;
    float qr[16] = {};
    float acc[16] = {};
    float m_max = -1e30f;
    float l_sum = 0.0f;
    if (h_valid) {
        sa_kvshare_load_qr(q, t, h, n_heads, lane, qr);
        m_max = attn_sink[h] * kLog2e;
        l_sum = 1.0f;
    }

    const std::uint32_t n_past = (start_pos < window_size) ? start_pos : window_size;
    std::uint32_t n_win = 0u;
    if (cur_kv != nullptr) {
        if (bidir_cur) {
            n_win = n_past + tokens;
        } else {
            const std::uint32_t abs_pos = start_pos + t;
            const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
            n_win = abs_pos - w_lo + 1u;
        }
    } else if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        n_win = t - w_lo + 1u;
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        n_win = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
    }

    for (std::uint32_t i0 = 0u; i0 < n_win; i0 += G) {
        const std::uint32_t idx = i0 + wave;
        std::uint8_t valid = 0u;
        if (idx < n_win) {
            const std::uint8_t* ptr = sa_kvshare_win_ptr(
                win_kv, win_row_bytes, cur_kv, bidir_cur, prefill_direct_win,
                tokens, start_pos, window_size, win_buf_len, t, idx, n_past);
            if (ptr != nullptr) {
                float u[16], sc0, sc1;
                sa_kvshare_decode_win_fp8(ptr, lane, u, sc0, sc1);
                lds_u[wave][0][lane] = make_float4(u[0], u[1], u[2], u[3]);
                lds_u[wave][1][lane] = make_float4(u[4], u[5], u[6], u[7]);
                lds_u[wave][2][lane] = make_float4(u[8], u[9], u[10], u[11]);
                lds_u[wave][3][lane] = make_float4(u[12], u[13], u[14], u[15]);
                lds_sc0[wave][lane] = sc0;
                lds_sc1[wave][lane] = sc1;
                valid = 1u;
            }
        }
        if (lane == 0u) lds_valid[wave] = valid;
        __syncthreads();
        const int nr = static_cast<int>((i0 + G <= n_win) ? G : (n_win - i0));
        if (h_valid) {
            sa_kvshare_consume_tile<G>(lds_u, lds_sc0, lds_sc1, lds_valid,
                                       nr, lane, qr, scale, acc, m_max, l_sum);
        }
        __syncthreads();
    }

    if (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u) {
        const std::int32_t* idxs = comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk;
        for (std::uint32_t i0 = 0u; i0 < comp_topk; i0 += G) {
            const std::uint32_t idx = i0 + wave;
            std::uint8_t valid = 0u;
            if (idx < comp_topk) {
                const std::int32_t raw_idx = idxs[idx];
                if (raw_idx >= static_cast<std::int32_t>(comp_offset)) {
                    const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
                    float u[16], sc0, sc1;
                    sa_kvshare_decode_comp_fp4(comp_kv + static_cast<std::size_t>(ci) * comp_row_bytes,
                                               lane, u, sc0, sc1);
                    lds_u[wave][0][lane] = make_float4(u[0], u[1], u[2], u[3]);
                    lds_u[wave][1][lane] = make_float4(u[4], u[5], u[6], u[7]);
                    lds_u[wave][2][lane] = make_float4(u[8], u[9], u[10], u[11]);
                    lds_u[wave][3][lane] = make_float4(u[12], u[13], u[14], u[15]);
                    lds_sc0[wave][lane] = sc0;
                    lds_sc1[wave][lane] = sc1;
                    valid = 1u;
                }
            }
            if (lane == 0u) lds_valid[wave] = valid;
            __syncthreads();
            const int nr = static_cast<int>((i0 + G <= comp_topk) ? G : (comp_topk - i0));
            if (h_valid) {
                sa_kvshare_consume_tile<G>(lds_u, lds_sc0, lds_sc1, lds_valid,
                                           nr, lane, qr, scale, acc, m_max, l_sum);
            }
            __syncthreads();
        }
    }

    if (!h_valid) return;
    const float inv_l = 1.0f / l_sum;
    auto* o_u4 = reinterpret_cast<uint4*>(
        o_out + (static_cast<std::size_t>(t) * n_heads + h) * 512u);
    uint4 o0{}, o1{};
    o0.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[0] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[1] * inv_l)) << 16);
    o0.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[2] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[3] * inv_l)) << 16);
    o0.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[4] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[5] * inv_l)) << 16);
    o0.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[6] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[7] * inv_l)) << 16);
    o1.x = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[8] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[9] * inv_l)) << 16);
    o1.y = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[10] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[11] * inv_l)) << 16);
    o1.z = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[12] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[13] * inv_l)) << 16);
    o1.w = static_cast<std::uint32_t>(f32_to_bf16_rne(acc[14] * inv_l)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(acc[15] * inv_l)) << 16);
    o_u4[lane] = o0;
    o_u4[32u + lane] = o1;
}

template <int G, int SPLITS>
__global__ __launch_bounds__(G * 32)
void sparse_attn_v41_kvshare_split_kernel(const std::uint16_t* __restrict__ q,
                                          const std::uint8_t* __restrict__ win_kv,
                                          std::uint32_t win_row_bytes,
                                          const std::uint8_t* __restrict__ comp_kv,
                                          std::uint32_t comp_row_bytes,
                                          const std::int32_t* __restrict__ comp_topk_idxs,
                                          float* __restrict__ p_out,
                                          float* __restrict__ p_ml,
                                          std::uint32_t tokens,
                                          std::uint32_t start_pos,
                                          std::uint32_t window_size,
                                          std::uint32_t win_buf_len,
                                          bool prefill_direct_win,
                                          std::uint32_t comp_topk,
                                          std::uint32_t comp_offset,
                                          std::uint32_t n_heads,
                                          const std::uint32_t* __restrict__ d_pos,
                                          std::uint32_t comp_ratio,
                                          const std::uint8_t* __restrict__ cur_kv,
                                          bool bidir_cur) {
    __shared__ float4 lds_u[G][4][32];
    __shared__ float lds_sc0[G][32];
    __shared__ float lds_sc1[G][32];
    __shared__ std::uint8_t lds_valid[G];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        if (comp_ratio > 0u) {
            const std::uint32_t cl = (start_pos + 1u) / comp_ratio;
            if (cl < comp_topk) comp_topk = cl;
        }
    }
    const std::uint32_t wave = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t s_id = blockIdx.z;
    const std::uint32_t h = blockIdx.x * G + wave;
    if (t >= tokens || blockIdx.x * G >= n_heads) return;

    const bool h_valid = (h < n_heads);
    const std::uint32_t n_past = (start_pos < window_size) ? start_pos : window_size;
    std::uint32_t n_win = 0u;
    if (cur_kv != nullptr) {
        if (bidir_cur) {
            n_win = n_past + tokens;
        } else {
            const std::uint32_t abs_pos = start_pos + t;
            const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
            n_win = abs_pos - w_lo + 1u;
        }
    } else if (prefill_direct_win) {
        const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        n_win = t - w_lo + 1u;
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        n_win = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
    }
    const bool has_comp = (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u);
    const std::uint32_t n_comp = has_comp ? comp_topk : 0u;
    const std::uint32_t total = n_win + n_comp;
    const std::uint32_t chunk = (total + SPLITS - 1u) / SPLITS;
    const std::uint32_t lo = s_id * chunk;
    const std::uint32_t hi = (lo + chunk < total) ? (lo + chunk) : total;

    if (lo >= hi) {
        if (h_valid && lane == 0u) {
            const std::size_t slot = (static_cast<std::size_t>(t) * n_heads + h) * SPLITS + s_id;
            p_ml[slot * 2u] = -1e30f;
            p_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale = rsqrtf(512.0f) * kLog2e;
    float qr[16] = {};
    float acc[16] = {};
    float m_max = -1e30f;
    float l_sum = 0.0f;
    if (h_valid) {
        sa_kvshare_load_qr(q, t, h, n_heads, lane, qr);
    }

    const std::int32_t* idxs = has_comp ? (comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk) : nullptr;
    for (std::uint32_t i0 = lo; i0 < hi; i0 += G) {
        const std::uint32_t idx = i0 + wave;
        std::uint8_t valid = 0u;
        if (idx < hi) {
            if (idx < n_win) {
                const std::uint8_t* ptr = sa_kvshare_win_ptr(
                    win_kv, win_row_bytes, cur_kv, bidir_cur, prefill_direct_win,
                    tokens, start_pos, window_size, win_buf_len, t, idx, n_past);
                if (ptr != nullptr) {
                    float u[16], sc0, sc1;
                    sa_kvshare_decode_win_fp8(ptr, lane, u, sc0, sc1);
                    lds_u[wave][0][lane] = make_float4(u[0], u[1], u[2], u[3]);
                    lds_u[wave][1][lane] = make_float4(u[4], u[5], u[6], u[7]);
                    lds_u[wave][2][lane] = make_float4(u[8], u[9], u[10], u[11]);
                    lds_u[wave][3][lane] = make_float4(u[12], u[13], u[14], u[15]);
                    lds_sc0[wave][lane] = sc0;
                    lds_sc1[wave][lane] = sc1;
                    valid = 1u;
                }
            } else if (idxs != nullptr) {
                const std::int32_t raw_idx = idxs[idx - n_win];
                if (raw_idx >= static_cast<std::int32_t>(comp_offset)) {
                    const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
                    float u[16], sc0, sc1;
                    sa_kvshare_decode_comp_fp4(comp_kv + static_cast<std::size_t>(ci) * comp_row_bytes,
                                               lane, u, sc0, sc1);
                    lds_u[wave][0][lane] = make_float4(u[0], u[1], u[2], u[3]);
                    lds_u[wave][1][lane] = make_float4(u[4], u[5], u[6], u[7]);
                    lds_u[wave][2][lane] = make_float4(u[8], u[9], u[10], u[11]);
                    lds_u[wave][3][lane] = make_float4(u[12], u[13], u[14], u[15]);
                    lds_sc0[wave][lane] = sc0;
                    lds_sc1[wave][lane] = sc1;
                    valid = 1u;
                }
            }
        }
        if (lane == 0u) lds_valid[wave] = valid;
        __syncthreads();
        const int nr = static_cast<int>((i0 + G <= hi) ? G : (hi - i0));
        if (h_valid) {
            sa_kvshare_consume_tile<G>(lds_u, lds_sc0, lds_sc1, lds_valid,
                                       nr, lane, qr, scale, acc, m_max, l_sum);
        }
        __syncthreads();
    }

    if (!h_valid) return;
    const std::size_t slot = (static_cast<std::size_t>(t) * n_heads + h) * SPLITS + s_id;
    float* dst = p_out + slot * 512u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        reinterpret_cast<float4*>(dst)[i * 32u + lane] =
            make_float4(acc[i * 4], acc[i * 4 + 1], acc[i * 4 + 2], acc[i * 4 + 3]);
    }
    if (lane == 0u) {
        p_ml[slot * 2u] = m_max;
        p_ml[slot * 2u + 1u] = l_sum;
    }
}

template <int SPLITS>
__global__ __launch_bounds__(128)
void sparse_attn_v41_split_reduce_kernel(const float* __restrict__ p_out,
                                         const float* __restrict__ p_ml,
                                         const float* __restrict__ attn_sink,
                                         std::uint16_t* __restrict__ o_out,
                                         std::uint32_t n_heads) {
    constexpr float kLog2e = 1.4426950408889634f;
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    const std::size_t base = (static_cast<std::size_t>(t) * n_heads + h) * SPLITS;
    const float sink_l2 = attn_sink[h] * kLog2e;
    float m_max = sink_l2;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        const float l_s = p_ml[(base + s) * 2u + 1u];
        if (l_s > 0.0f) {
            m_max = fmaxf(m_max, p_ml[(base + s) * 2u]);
        }
    }
    float l_sum = exp2f(sink_l2 - m_max);
    float w[SPLITS];
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        const float l_s = p_ml[(base + s) * 2u + 1u];
        if (l_s > 0.0f) {
            w[s] = exp2f(p_ml[(base + s) * 2u] - m_max);
            l_sum += l_s * w[s];
        } else {
            w[s] = 0.0f;
        }
    }
    const float inv_l = 1.0f / l_sum;
    const std::uint32_t g_i = d & 31u;
    const std::uint32_t q_i = d >> 5;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        if (w[s] > 0.0f) {
            const float4 pv = reinterpret_cast<const float4*>(p_out + (base + s) * 512u)[d];
            v0 = __builtin_fmaf(pv.x, w[s], v0);
            v1 = __builtin_fmaf(pv.y, w[s], v1);
            v2 = __builtin_fmaf(pv.z, w[s], v2);
            v3 = __builtin_fmaf(pv.w, w[s], v3);
        }
    }
    std::uint16_t* dst = o_out + (static_cast<std::size_t>(t) * n_heads + h) * 512u;
    const std::uint32_t off = (q_i < 2u ? (g_i * 8u + q_i * 4u) : (256u + g_i * 8u + (q_i - 2u) * 4u));
    uint2 out_v{};
    out_v.x = static_cast<std::uint32_t>(f32_to_bf16_rne(v0 * inv_l)) |
              (static_cast<std::uint32_t>(f32_to_bf16_rne(v1 * inv_l)) << 16);
    out_v.y = static_cast<std::uint32_t>(f32_to_bf16_rne(v2 * inv_l)) |
              (static_cast<std::uint32_t>(f32_to_bf16_rne(v3 * inv_l)) << 16);
    *reinterpret_cast<uint2*>(dst + off) = out_v;
}

extern __shared__ __align__(16) std::uint8_t sparse_attn_wmma_lds[];

__global__ void __launch_bounds__(128)
sparse_attn_v41_wmma_kernel(const std::uint16_t* __restrict__ q,
                            const std::uint8_t* __restrict__ win_kv,
                            std::uint32_t win_row_bytes,
                            const std::uint8_t* __restrict__ comp_kv,
                            std::uint32_t comp_row_bytes,
                            const float* __restrict__ attn_sink,
                            const std::int32_t* __restrict__ comp_topk_idxs,
                            std::uint16_t* __restrict__ o_out,
                            std::uint32_t tokens,
                            std::uint32_t start_pos,
                            std::uint32_t window_size,
                            std::uint32_t win_buf_len,
                            bool prefill_direct_win,
                            std::uint32_t comp_topk,
                            std::uint32_t comp_offset,
                            std::uint32_t n_heads,
                            const std::uint8_t* __restrict__ cur_kv,
                            std::uint32_t max_win_pad,
                            std::uint32_t max_comp_pad) {
    constexpr std::uint32_t kTrPitch = 272u;
    constexpr float kLog2e = 1.4426950408889634f;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t hf = lane >> 4;
    const std::uint32_t kq = lane & 15u;
    const std::uint32_t wave =
        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5)));
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t hl = blockIdx.x * 16u + kq;
    if (t >= tokens || hl >= n_heads) return;

    const std::uint32_t max_n_pad = max_win_pad + max_comp_pad;
    const std::uint32_t max_tiles = max_n_pad >> 4;
    const std::size_t vmask_off = static_cast<std::size_t>(max_n_pad) * sizeof(const std::uint8_t*);
    const std::size_t sbuf_off =
        (vmask_off + static_cast<std::size_t>(max_tiles) * sizeof(std::uint32_t) + 15u) &
        ~static_cast<std::size_t>(15u);

    const std::uint8_t** kp = reinterpret_cast<const std::uint8_t**>(sparse_attn_wmma_lds);
    std::uint32_t* vmask = reinterpret_cast<std::uint32_t*>(sparse_attn_wmma_lds + vmask_off);
    float4* sbuf = reinterpret_cast<float4*>(sparse_attn_wmma_lds + sbuf_off);
    std::uint8_t* tr_buf = sparse_attn_wmma_lds + sbuf_off + 2u * 4u * 64u * sizeof(float4);

    std::uint32_t n_win = 0u;
    std::uint32_t w_lo = 0u;
    std::uint32_t oldest = 0u;
    if (cur_kv != nullptr) {
        const std::uint32_t abs_pos = start_pos + t;
        w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
        n_win = abs_pos - w_lo + 1u;
    } else if (prefill_direct_win) {
        w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
        n_win = t - w_lo + 1u;
    } else {
        const std::uint32_t abs_pos = start_pos + t;
        n_win = (abs_pos + 1u < window_size) ? (abs_pos + 1u) : window_size;
        oldest = (abs_pos + 1u < window_size) ? 0u : ((abs_pos + 1u) % window_size);
    }

    const std::uint32_t n_win_tiles = (n_win + 15u) >> 4;
    const std::uint32_t n_win_pad = n_win_tiles << 4;
    for (std::uint32_t k0 = 0u; k0 < n_win_pad; k0 += 128u) {
        const std::uint32_t k = k0 + tid;
        const std::uint8_t* ptr = nullptr;
        if (k < n_win) {
            if (cur_kv != nullptr) {
                const std::uint32_t p = w_lo + k;
                ptr = (p < start_pos)
                          ? (win_kv + static_cast<std::size_t>(p % window_size) * win_row_bytes)
                          : (cur_kv + static_cast<std::size_t>(p - start_pos) * win_row_bytes);
            } else if (prefill_direct_win) {
                ptr = win_kv + static_cast<std::size_t>(w_lo + k) * win_row_bytes;
            } else {
                const std::uint32_t slot = (oldest + k) % window_size;
                if (slot < win_buf_len) {
                    ptr = win_kv + static_cast<std::size_t>(slot) * win_row_bytes;
                }
            }
        }
        if (k < n_win_pad) kp[k] = (ptr != nullptr) ? ptr : kZeroKvRow;
        const std::uint32_t b = static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(ptr != nullptr));
        const std::uint32_t t0 = (k0 + wave * 32u) >> 4;
        if (lane == 0u) {
            if (t0 < n_win_tiles) vmask[t0] = b & 0xFFFFu;
            if (t0 + 1u < n_win_tiles) vmask[t0 + 1u] = b >> 16;
        }
    }

    const std::uint32_t n_comp =
        (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u) ? comp_topk : 0u;
    const std::uint32_t n_comp_tiles = (n_comp + 15u) >> 4;
    const std::uint32_t n_comp_pad = n_comp_tiles << 4;
    if (n_comp_pad > 0u) {
        const std::int32_t* const idxs = comp_topk_idxs + static_cast<std::size_t>(t) * comp_topk;
        for (std::uint32_t k0 = 0u; k0 < n_comp_pad; k0 += 128u) {
            const std::uint32_t k = k0 + tid;
            const std::uint8_t* ptr = nullptr;
            if (k < n_comp) {
                const std::int32_t raw_idx = idxs[k];
                if (raw_idx >= static_cast<std::int32_t>(comp_offset)) {
                    const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
                    ptr = comp_kv + static_cast<std::size_t>(ci) * comp_row_bytes;
                }
            }
            if (k < n_comp_pad) kp[n_win_pad + k] = (ptr != nullptr) ? ptr : kZeroKvRow;
            const std::uint32_t b = static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(ptr != nullptr));
            const std::uint32_t t0 = n_win_tiles + ((k0 + wave * 32u) >> 4);
            if (lane == 0u) {
                if (t0 < n_win_tiles + n_comp_tiles) vmask[t0] = b & 0xFFFFu;
                if (t0 + 1u < n_win_tiles + n_comp_tiles) vmask[t0 + 1u] = b >> 16;
            }
        }
    }
    __syncthreads();

    const std::uint32_t c0 = wave * 128u;
    const std::uint32_t c_off = c0 + hf * 64u;
    uint4 qf[8];
    {
        const std::uint16_t* const qp = q + (static_cast<std::size_t>(t) * n_heads + hl) * 512u + c_off;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            qf[i] = *reinterpret_cast<const uint4*>(qp + i * 8u);
        }
    }

    float8_t o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float mrun = -1e30f;
    float den = 0.0f;
    const float sl2 = rsqrtf(512.0f) * kLog2e;
    std::uint8_t* const tb = tr_buf + static_cast<std::size_t>(wave) * (16u * kTrPitch);
    std::uint32_t step_idx = 0u;

    auto process_tile = [&](const uint4 (&kn)[8], std::uint32_t tile_vmask, auto&& prefetch_next) {
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            *reinterpret_cast<uint4*>(tb + kq * kTrPitch + hf * 128u + i * 16u) = kn[i];
        }
        wave_lds_sync();
        uint4 kt[8];
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            const std::uint32_t col_byte = (j * 16u + kq) * 2u;
            std::uint32_t w[4];
            #pragma unroll
            for (std::uint32_t q_i = 0u; q_i < 4u; ++q_i) {
                const std::uint32_t k0_idx = hf * 8u + q_i * 2u;
                const std::uint32_t e0 = *reinterpret_cast<const std::uint16_t*>(tb + k0_idx * kTrPitch + col_byte);
                const std::uint32_t e1 = *reinterpret_cast<const std::uint16_t*>(tb + (k0_idx + 1u) * kTrPitch + col_byte);
                w[q_i] = e0 | (e1 << 16);
            }
            kt[j] = make_uint4(w[0], w[1], w[2], w[3]);
        }

        float8_t sp = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) sp = wmma_bf16(kn[i], qf[i], sp);
        prefetch_next();

        float4* const sb = sbuf + (step_idx & 1u) * (4u * 64u);
        ++step_idx;
        sb[wave * 64u + lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
        sb[wave * 64u + 32u + lane] = make_float4(sp[4], sp[5], sp[6], sp[7]);
        lds_barrier();

        float x[8];
        {
            const float4 l0 = sb[lane];
            const float4 h0 = sb[32u + lane];
            x[0] = l0.x; x[1] = l0.y; x[2] = l0.z; x[3] = l0.w;
            x[4] = h0.x; x[5] = h0.y; x[6] = h0.z; x[7] = h0.w;
            #pragma unroll
            for (std::uint32_t w = 1u; w < 4u; ++w) {
                const float4 l = sb[w * 64u + lane];
                const float4 h = sb[w * 64u + 32u + lane];
                x[0] += l.x; x[1] += l.y; x[2] += l.z; x[3] += l.w;
                x[4] += h.x; x[5] += h.y; x[6] += h.z; x[7] += h.w;
            }
        }

        const std::uint32_t vm = tile_vmask >> (8u * hf);
        float tmax = -INFINITY;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            x[e] = ((vm >> e) & 1u) ? (x[e] * sl2) : -INFINITY;
            tmax = fmaxf(tmax, x[e]);
        }
        tmax = fmaxf(tmax, xor16_f32(tmax));
        const float mnew = fmaxf(mrun, tmax);
        const float alpha = ex2_fast(mrun - mnew);
        float pe[8];
        float ps = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            pe[e] = ex2_fast(x[e] - mnew);
            ps += pe[e];
        }
        den = den * alpha + ps;
        if (__builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0u) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] *= alpha;
        }
        mrun = mnew;

        std::uint32_t hw[4];
        std::uint32_t lw[4];
        #pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const float p0 = pe[2 * q_i];
            const float p1 = pe[2 * q_i + 1];
            const std::uint32_t u0 = __float_as_uint(p0) & 0xFFFF0000u;
            const std::uint32_t u1 = __float_as_uint(p1) & 0xFFFF0000u;
            hw[q_i] = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
            lw[q_i] = __builtin_amdgcn_perm(
                f32_rne_hi_bits(p1 - __uint_as_float(u1)),
                f32_rne_hi_bits(p0 - __uint_as_float(u0)),
                0x07060302u);
        }
        const uint4 ph = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        const uint4 pl = make_uint4(lw[0], lw[1], lw[2], lw[3]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = wmma_bf16(kt[j], ph, o[j]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = wmma_bf16(kt[j], pl, o[j]);
    };

    auto load_win_raw = [&](std::uint32_t ti, uint4 (&rv)[4], std::uint8_t& sc0_u8,
                            std::uint8_t& sc1_u8) {
        const std::uint8_t* const row = kp[ti * 16u + kq];
        const std::uint8_t* const code_ptr = row + c_off;
        sc0_u8 = row[512u + (c_off >> 5)];
        sc1_u8 = row[512u + (c_off >> 5) + 1u];
        #pragma unroll
        for (std::uint32_t b = 0u; b < 4u; ++b) {
            rv[b] = *reinterpret_cast<const uint4*>(code_ptr + b * 16u);
        }
    };
    if (n_win_tiles > 0u) {
        uint4 rv[4];
        std::uint8_t sc0_u8 = 127u;
        std::uint8_t sc1_u8 = 127u;
        load_win_raw(0u, rv, sc0_u8, sc1_u8);
        for (std::uint32_t ti = 0u; ti < n_win_tiles; ++ti) {
            const float sc0 = decode_e8m0(sc0_u8);
            const float sc1 = decode_e8m0(sc1_u8);
            uint4 kn[8];
            #pragma unroll
            for (std::uint32_t b = 0u; b < 4u; ++b) {
                const float sc = (b < 2u) ? sc0 : sc1;
                kn[b * 2u] = fp8x8_to_bf16_u4(rv[b].x, rv[b].y, sc);
                kn[b * 2u + 1u] = fp8x8_to_bf16_u4(rv[b].z, rv[b].w, sc);
            }
            process_tile(kn, vmask[ti], [&]() {
                if (ti + 1u < n_win_tiles) {
                    load_win_raw(ti + 1u, rv, sc0_u8, sc1_u8);
                }
            });
        }
    }

    auto load_comp_raw = [&](std::uint32_t ti, uint4& r0, uint4& r1, std::uint32_t& s4) {
        const std::uint8_t* const row = kp[n_win_pad + ti * 16u + kq];
        const std::uint8_t* const code_ptr = row + (c_off >> 1);
        s4 = *reinterpret_cast<const std::uint32_t*>(row + 256u + (c_off >> 4));
        r0 = *reinterpret_cast<const uint4*>(code_ptr);
        r1 = *reinterpret_cast<const uint4*>(code_ptr + 16u);
    };
    std::uint32_t cur_ti = 0u;
    while (cur_ti < n_comp_tiles && vmask[n_win_tiles + cur_ti] == 0u) ++cur_ti;
    if (cur_ti < n_comp_tiles) {
        uint4 r0{};
        uint4 r1{};
        std::uint32_t s4 = 0u;
        load_comp_raw(cur_ti, r0, r1, s4);
        while (cur_ti < n_comp_tiles) {
            std::uint32_t nxt_ti = cur_ti + 1u;
            while (nxt_ti < n_comp_tiles && vmask[n_win_tiles + nxt_ti] == 0u) ++nxt_ti;
            const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            uint4 kn[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sc =
                    decode_e4m3(static_cast<std::uint8_t>((s4 >> (8 * (i >> 1))) & 0xFFu));
                kn[i] = fp4x8_to_bf16_u4(words[i], sc);
            }
            const std::uint32_t tv = vmask[n_win_tiles + cur_ti];
            process_tile(kn, tv, [&]() {
                if (nxt_ti < n_comp_tiles) {
                    load_comp_raw(nxt_ti, r0, r1, s4);
                }
            });
            cur_ti = nxt_ti;
        }
    }

    float dt = den + xor16_f32(den);
    dt += ex2_fast(attn_sink[hl] * kLog2e - mrun);
    const float inv_dt = 1.0f / dt;
    std::uint16_t* const op = o_out + (static_cast<std::size_t>(t) * n_heads + hl) * 512u + c0 + hf * 8u;
    #pragma unroll
    for (std::uint32_t j = 0u; j < 8u; ++j) {
        uint4 out_v{};
        out_v.x = static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][0] * inv_dt)) |
                  (static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][1] * inv_dt)) << 16);
        out_v.y = static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][2] * inv_dt)) |
                  (static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][3] * inv_dt)) << 16);
        out_v.z = static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][4] * inv_dt)) |
                  (static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][5] * inv_dt)) << 16);
        out_v.w = static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][6] * inv_dt)) |
                  (static_cast<std::uint32_t>(f32_to_bf16_rne(o[j][7] * inv_dt)) << 16);
        *reinterpret_cast<uint4*>(op + j * 16u) = out_v;
    }
}

__global__ void __launch_bounds__(256)
moe_router_scores_kernel(const std::uint16_t* __restrict__ x, const void* __restrict__ gate_w,
                         bool gate_is_f32, const float* __restrict__ gate_bias,
                         float* __restrict__ raw_out, float* __restrict__ biased_out,
                         std::uint32_t tokens, std::uint32_t hidden_size, std::uint32_t n_experts) {
    const std::uint32_t e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const std::uint32_t t = blockIdx.y;
    if (e >= n_experts || t >= tokens) return;

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint16_t* x_row = x + static_cast<std::size_t>(t) * hidden_size;

    float acc = 0.0f;
    if ((hidden_size & 7u) == 0u) {
        const std::uint32_t vec_n = hidden_size >> 3;
        const auto* x_u4 = reinterpret_cast<const uint4*>(x_row);
        if (gate_is_f32) {
            const auto* w_f4 = reinterpret_cast<const float4*>(
                static_cast<const float*>(gate_w) + static_cast<std::size_t>(e) * hidden_size);
            for (std::uint32_t i = lane; i < vec_n; i += 32u) {
                const uint4 xv = x_u4[i];
                const float4 f0 = w_f4[i * 2u];
                const float4 f1 = w_f4[i * 2u + 1u];
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.x & 0xFFFFu)) * f0.x;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.x >> 16)) * f0.y;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.y & 0xFFFFu)) * f0.z;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.y >> 16)) * f0.w;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.z & 0xFFFFu)) * f1.x;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.z >> 16)) * f1.y;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.w & 0xFFFFu)) * f1.z;
                acc += bf16_to_f32(static_cast<std::uint16_t>(xv.w >> 16)) * f1.w;
            }
        } else {
            const auto* w_u4 = reinterpret_cast<const uint4*>(
                static_cast<const std::uint16_t*>(gate_w) + static_cast<std::size_t>(e) * hidden_size);
            for (std::uint32_t i = lane; i < vec_n; i += 32u) {
                acc += dot8_bf16_u4(x_u4[i], w_u4[i]);
            }
        }
    } else if (gate_is_f32) {
        const float* w_row = static_cast<const float*>(gate_w) + static_cast<std::size_t>(e) * hidden_size;
        for (std::uint32_t k = lane; k < hidden_size; k += 32u) {
            acc += bf16_to_f32(x_row[k]) * w_row[k];
        }
    } else {
        const std::uint16_t* w_row =
            static_cast<const std::uint16_t*>(gate_w) + static_cast<std::size_t>(e) * hidden_size;
        for (std::uint32_t k = lane; k < hidden_size; k += 32u) {
            acc += bf16_to_f32(x_row[k]) * bf16_to_f32(w_row[k]);
        }
    }

    acc = wave_sum(acc);
    if (lane == 0u) {
        const float sp = (acc > 20.0f) ? acc : log1pf(expf(acc));
        const float sc = sqrtf(sp);
        const std::size_t idx = static_cast<std::size_t>(t) * n_experts + e;
        raw_out[idx] = sc;
        biased_out[idx] = sc + gate_bias[e];
    }
}

__global__ void __launch_bounds__(32)
moe_router_topk_kernel(const float* __restrict__ raw_in, const float* __restrict__ biased_in,
                       std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
                       std::uint32_t tokens, std::uint32_t n_experts, std::uint32_t top_k,
                       bool norm_topk, float route_scale) {
    __shared__ float bias_sh[1024];
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const std::uint32_t lane = threadIdx.x;
    const float* raw_row = raw_in + static_cast<std::size_t>(t) * n_experts;
    const float* bias_row = biased_in + static_cast<std::size_t>(t) * n_experts;
    std::int32_t* ids_dst = topk_ids + static_cast<std::size_t>(t) * top_k;
    float* w_dst = topk_weights + static_cast<std::size_t>(t) * top_k;

    for (std::uint32_t e = lane; e < n_experts; e += 32u) {
        bias_sh[e] = bias_row[e];
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (std::uint32_t k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        std::uint32_t be = 0xFFFFFFFFu;
        for (std::uint32_t e = lane; e < n_experts; e += 32u) {
            const float v = bias_sh[e];
            if (v > bv || (v == bv && e < be)) {
                bv = v;
                be = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, 32);
            const std::uint32_t oe = __shfl_down(be, off, 32);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        const std::uint32_t best_e = __shfl(be, 0, 32);
        if (lane == 0u) {
            bias_sh[best_e] = -INFINITY;
            ids_dst[k] = static_cast<std::int32_t>(best_e);
            const float rv = raw_row[best_e];
            w_dst[k] = rv;
            w_sum += rv;
        }
        __syncthreads();
    }
    if (lane == 0u) {
        const float denom = (norm_topk && top_k > 1u) ? (w_sum + 1e-20f) : 1.0f;
        for (std::uint32_t k = 0u; k < top_k; ++k) {
            w_dst[k] = (w_dst[k] / denom) * route_scale;
        }
    }
}

__global__ void swiglu_clamped_kernel(const std::uint16_t* gate, const std::uint16_t* up,
                                      std::uint16_t* out, std::uint32_t total, float limit,
                                      float scale) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    if (limit > 0.0f) {
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
        if (g > limit) g = limit;
    }
    const float sg = g / (1.0f + expf(-g));
    out[i] = f32_to_bf16_rne((sg * u) * scale);
}

__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_quant_kernel(const std::uint8_t* __restrict__ a_fp8,
                                  const std::uint8_t* __restrict__ a_scale,
                                  const std::uint8_t* __restrict__ w1_codes,
                                  const std::uint8_t* __restrict__ w1_scales,
                                  const std::uint8_t* __restrict__ w3_codes,
                                  const std::uint8_t* __restrict__ w3_scales,
                                  std::uint8_t* __restrict__ mid_fp8,
                                  std::uint8_t* __restrict__ mid_scale, std::uint32_t rows,
                                  std::uint32_t inter_size, std::uint32_t hidden_size, float limit,
                                  float route_weight) {
    __shared__ float mid_sh[32];
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t r = blockIdx.y;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size || r >= rows) return;

    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r) * hidden_size;
    const std::uint8_t* as_row = a_scale + static_cast<std::size_t>(r) * k_blocks;

    const std::uint32_t n0 = base_n + wid * 4u;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        const uint4 a0 = *reinterpret_cast<const uint4*>(a_row + a_off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + a_off + 16);
        const float sa = decode_e8m0(as_row[kb]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
            const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
            const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
            const float bg = dot32_mxfp4_preloaded(a0, a1, w1_codes + row_c);
            g[k] = __builtin_fmaf(bg, sa * decode_e8m0(w1_scales[row_s]), g[k]);
            const float bu = dot32_mxfp4_preloaded(a0, a1, w3_codes + row_c);
            u[k] = __builtin_fmaf(bu, sa * decode_e8m0(w3_scales[row_s]), u[k]);
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        g[k] = wave_sum(g[k]);
        u[k] = wave_sum(u[k]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float gv = bf16_to_f32(f32_to_bf16_rne(g[k]));
            float uv = bf16_to_f32(f32_to_bf16_rne(u[k]));
            if (limit > 0.0f) {
                if (uv > limit) uv = limit;
                if (uv < -limit) uv = -limit;
                if (gv > limit) gv = limit;
            }
            const float sg = gv / (1.0f + expf(-gv));
            mid_sh[wid * 4u + static_cast<std::uint32_t>(k)] =
                bf16_to_f32(f32_to_bf16_rne((sg * uv) * route_weight));
        }
    }
    __syncthreads();

    if (wid == 0u) {
        const float v = mid_sh[lane];
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        amax = fmaxf(amax, 1e-4f);
        const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
        mid_fp8[static_cast<std::size_t>(r) * inter_size + base_n + lane] =
            encode_e4m3_hw(v * inv_e8m0(sc_u8));
        if (lane == 0u) {
            mid_scale[static_cast<std::size_t>(r) * (inter_size >> 5) + blk] = sc_u8;
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_linear_dot4_kernel(const std::uint8_t* __restrict__ a_fp8,
                         const std::uint8_t* __restrict__ a_scale,
                         const std::uint8_t* __restrict__ b_codes,
                         const std::uint8_t* __restrict__ b_scales,
                         std::uint16_t* __restrict__ c_bf16, float* __restrict__ c_f32_accum,
                         std::uint32_t rows, std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 2u;
    const std::uint32_t r = blockIdx.y;
    if (n0 >= out_dim || r >= rows) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);
    const std::uint8_t* a_row = a_fp8 + static_cast<std::size_t>(r) * in_dim;
    const std::uint8_t* as_row = a_scale + static_cast<std::size_t>(r) * k_blocks;
    const std::uint8_t* bc0 = b_codes + static_cast<std::size_t>(n0) * in_half;
    const std::uint8_t* bs0 = b_scales + static_cast<std::size_t>(n0) * k_blocks;
    const std::uint8_t* bc1 = has1 ? (b_codes + static_cast<std::size_t>(n1) * in_half) : bc0;
    const std::uint8_t* bs1 = has1 ? (b_scales + static_cast<std::size_t>(n1) * k_blocks) : bs0;

    float t0 = 0.0f;
    float t1 = 0.0f;
    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        const uint4 a0 = *reinterpret_cast<const uint4*>(a_row + a_off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + a_off + 16);
        const float sa = decode_e8m0(as_row[kb]);
        t0 = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, bc0 + w_off), sa * decode_e8m0(bs0[kb]), t0);
        if (has1) {
            t1 = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, bc1 + w_off), sa * decode_e8m0(bs1[kb]), t1);
        }
    }
    t0 = wave_sum(t0);
    if (has1) t1 = wave_sum(t1);
    if (lane == 0u) {
        const std::size_t base = static_cast<std::size_t>(r) * out_dim;
        if (c_f32_accum) {
            c_f32_accum[base + n0] += t0;
            if (has1) c_f32_accum[base + n1] += t1;
        }
        if (c_bf16) {
            c_bf16[base + n0] = f32_to_bf16_rne(t0);
            if (has1) c_bf16[base + n1] = f32_to_bf16_rne(t1);
        }
    }
}

template <std::uint32_t MaxT>
__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_quant_grouped_t_kernel(const std::uint8_t* __restrict__ a_fp8,
                                            const std::uint8_t* __restrict__ a_scale,
                                            GpuExpertGroupBatch batch,
                                            std::uint8_t* __restrict__ mid_fp8,
                                            std::uint8_t* __restrict__ mid_scale,
                                            std::uint32_t inter_size, std::uint32_t hidden_size,
                                            float limit) {
    __shared__ float mid_sh[MaxT][32];
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t gi = blockIdx.y;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size || gi >= batch.group_count) return;

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint32_t n0 = base_n + wid * 4u;

    float g[MaxT][4];
    float u[MaxT][4];
    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        g[m][0] = g[m][1] = g[m][2] = g[m][3] = 0.0f;
        u[m][0] = u[m][1] = u[m][2] = u[m][3] = 0.0f;
    }

    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        uint4 a0_m[MaxT];
        uint4 a1_m[MaxT];
        float sa_m[MaxT];
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t tok = grp.tok_idx[m];
                const std::uint8_t* ap = a_fp8 + static_cast<std::size_t>(tok) * hidden_size + a_off;
                a0_m[m] = *reinterpret_cast<const uint4*>(ap);
                a1_m[m] = *reinterpret_cast<const uint4*>(ap + 16);
                sa_m[m] = decode_e8m0(a_scale[static_cast<std::size_t>(tok) * k_blocks + kb]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
            const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
            const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
            std::uint32_t ev[4], od[4];
            decode_mxfp4_32_fp8(grp.w1_codes + row_c, ev, od);
            const float sw1 = decode_e8m0(grp.w1_scales[row_s]);
            #pragma unroll
            for (std::uint32_t m = 0u; m < MaxT; ++m) {
                if (m < tcnt) {
                    g[m][k] = __builtin_fmaf(dot32_mxfp4_decoded(ev, od, a0_m[m], a1_m[m]),
                                             sa_m[m] * sw1, g[m][k]);
                }
            }
            decode_mxfp4_32_fp8(grp.w3_codes + row_c, ev, od);
            const float sw3 = decode_e8m0(grp.w3_scales[row_s]);
            #pragma unroll
            for (std::uint32_t m = 0u; m < MaxT; ++m) {
                if (m < tcnt) {
                    u[m][k] = __builtin_fmaf(dot32_mxfp4_decoded(ev, od, a0_m[m], a1_m[m]),
                                             sa_m[m] * sw3, u[m][k]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        if (m < tcnt) {
            const float rw = grp.weights[m];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g[m][k] = wave_sum(g[m][k]);
                u[m][k] = wave_sum(u[m][k]);
            }
            if (lane == 0u) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gv = bf16_to_f32(f32_to_bf16_rne(g[m][k]));
                    float uv = bf16_to_f32(f32_to_bf16_rne(u[m][k]));
                    if (limit > 0.0f) {
                        if (uv > limit) uv = limit;
                        if (uv < -limit) uv = -limit;
                        if (gv > limit) gv = limit;
                    }
                    const float sg = gv / (1.0f + expf(-gv));
                    mid_sh[m][wid * 4u + static_cast<std::uint32_t>(k)] =
                        bf16_to_f32(f32_to_bf16_rne((sg * uv) * rw));
                }
            }
        }
    }
    __syncthreads();

    if (wid < tcnt && wid < MaxT) {
        const std::uint32_t m = wid;
        const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
        const float v = mid_sh[m][lane];
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        amax = fmaxf(amax, 1e-4f);
        const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
        mid_fp8[static_cast<std::size_t>(slot) * inter_size + base_n + lane] =
            encode_e4m3_hw(v * inv_e8m0(sc_u8));
        if (lane == 0u) {
            mid_scale[static_cast<std::size_t>(slot) * (inter_size >> 5) + blk] = sc_u8;
        }
    }
}

template <std::uint32_t MaxT>
__global__ void __launch_bounds__(256)
mxfp4_w2_grouped_accum_t_kernel(const std::uint8_t* __restrict__ mid_fp8,
                                const std::uint8_t* __restrict__ mid_scale,
                                GpuExpertGroupBatch batch,
                                float* __restrict__ out_f32_accum,
                                std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * 2u;
    const std::uint32_t gi = blockIdx.y;
    if (n0 >= out_dim || gi >= batch.group_count) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);
    const std::uint8_t* bc0 = grp.w2_codes + static_cast<std::size_t>(n0) * in_half;
    const std::uint8_t* bs0 = grp.w2_scales + static_cast<std::size_t>(n0) * k_blocks;
    const std::uint8_t* bc1 = has1 ? (grp.w2_codes + static_cast<std::size_t>(n1) * in_half) : bc0;
    const std::uint8_t* bs1 = has1 ? (grp.w2_scales + static_cast<std::size_t>(n1) * k_blocks) : bs0;

    float t0[MaxT];
    float t1[MaxT];
    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        t0[m] = 0.0f;
        t1[m] = 0.0f;
    }

    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        std::uint32_t ev0[4], od0[4], ev1[4], od1[4];
        decode_mxfp4_32_fp8(bc0 + w_off, ev0, od0);
        const float sw0 = decode_e8m0(bs0[kb]);
        float sw1 = 0.0f;
        if (has1) {
            decode_mxfp4_32_fp8(bc1 + w_off, ev1, od1);
            sw1 = decode_e8m0(bs1[kb]);
        }
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
                const std::uint8_t* ap = mid_fp8 + static_cast<std::size_t>(slot) * in_dim + a_off;
                const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
                const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
                const float sa = decode_e8m0(mid_scale[static_cast<std::size_t>(slot) * k_blocks + kb]);
                t0[m] = __builtin_fmaf(dot32_mxfp4_decoded(ev0, od0, a0, a1), sa * sw0, t0[m]);
                if (has1) {
                    t1[m] = __builtin_fmaf(dot32_mxfp4_decoded(ev1, od1, a0, a1), sa * sw1, t1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        if (m < tcnt) {
            t0[m] = half_wave_sum(t0[m]);
            if (has1) t1[m] = half_wave_sum(t1[m]);
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::size_t base = static_cast<std::size_t>(grp.tok_idx[m]) * out_dim;
                atomicAdd(&out_f32_accum[base + n0], t0[m]);
                if (has1) atomicAdd(&out_f32_accum[base + n1], t1[m]);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_quant_grouped_kernel(const std::uint8_t* __restrict__ a_fp8,
                                          const std::uint8_t* __restrict__ a_scale,
                                          GpuExpertGroupBatch batch,
                                          std::uint8_t* __restrict__ mid_fp8,
                                          std::uint8_t* __restrict__ mid_scale,
                                          std::uint32_t inter_size, std::uint32_t hidden_size,
                                          float limit) {
    __shared__ float mid_sh[GpuExpertGroup::kMaxTokens][32];
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t gi = blockIdx.y;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size || gi >= batch.group_count) return;

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint32_t n0 = base_n + wid * 4u;

    float g[GpuExpertGroup::kMaxTokens][4];
    float u[GpuExpertGroup::kMaxTokens][4];
    for (std::uint32_t m = 0u; m < tcnt; ++m) {
        g[m][0] = g[m][1] = g[m][2] = g[m][3] = 0.0f;
        u[m][0] = u[m][1] = u[m][2] = u[m][3] = 0.0f;
    }

    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        uint4 a0_m[GpuExpertGroup::kMaxTokens];
        uint4 a1_m[GpuExpertGroup::kMaxTokens];
        float sa_m[GpuExpertGroup::kMaxTokens];
        for (std::uint32_t m = 0u; m < tcnt; ++m) {
            const std::uint32_t tok = grp.tok_idx[m];
            const std::uint8_t* ap = a_fp8 + static_cast<std::size_t>(tok) * hidden_size + a_off;
            a0_m[m] = *reinterpret_cast<const uint4*>(ap);
            a1_m[m] = *reinterpret_cast<const uint4*>(ap + 16);
            sa_m[m] = decode_e8m0(a_scale[static_cast<std::size_t>(tok) * k_blocks + kb]);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
            const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
            const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
            std::uint32_t ev[4], od[4];
            decode_mxfp4_32_fp8(grp.w1_codes + row_c, ev, od);
            const float sw1 = decode_e8m0(grp.w1_scales[row_s]);
            for (std::uint32_t m = 0u; m < tcnt; ++m) {
                g[m][k] = __builtin_fmaf(dot32_mxfp4_decoded(ev, od, a0_m[m], a1_m[m]),
                                         sa_m[m] * sw1, g[m][k]);
            }
            decode_mxfp4_32_fp8(grp.w3_codes + row_c, ev, od);
            const float sw3 = decode_e8m0(grp.w3_scales[row_s]);
            for (std::uint32_t m = 0u; m < tcnt; ++m) {
                u[m][k] = __builtin_fmaf(dot32_mxfp4_decoded(ev, od, a0_m[m], a1_m[m]),
                                         sa_m[m] * sw3, u[m][k]);
            }
        }
    }

    for (std::uint32_t m = 0u; m < tcnt; ++m) {
        const float rw = grp.weights[m];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            g[m][k] = wave_sum(g[m][k]);
            u[m][k] = wave_sum(u[m][k]);
        }
        if (lane == 0u) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float gv = bf16_to_f32(f32_to_bf16_rne(g[m][k]));
                float uv = bf16_to_f32(f32_to_bf16_rne(u[m][k]));
                if (limit > 0.0f) {
                    if (uv > limit) uv = limit;
                    if (uv < -limit) uv = -limit;
                    if (gv > limit) gv = limit;
                }
                const float sg = gv / (1.0f + expf(-gv));
                mid_sh[m][wid * 4u + static_cast<std::uint32_t>(k)] =
                    bf16_to_f32(f32_to_bf16_rne((sg * uv) * rw));
            }
        }
    }
    __syncthreads();

    if (wid < tcnt) {
        const std::uint32_t m = wid;
        const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
        const float v = mid_sh[m][lane];
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        amax = fmaxf(amax, 1e-4f);
        const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
        mid_fp8[static_cast<std::size_t>(slot) * inter_size + base_n + lane] =
            encode_e4m3_hw(v * inv_e8m0(sc_u8));
        if (lane == 0u) {
            mid_scale[static_cast<std::size_t>(slot) * (inter_size >> 5) + blk] = sc_u8;
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_w2_grouped_accum_kernel(const std::uint8_t* __restrict__ mid_fp8,
                              const std::uint8_t* __restrict__ mid_scale,
                              GpuExpertGroupBatch batch,
                              float* __restrict__ out_f32_accum,
                              std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * 2u;
    const std::uint32_t gi = blockIdx.y;
    if (n0 >= out_dim || gi >= batch.group_count) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);
    const std::uint8_t* bc0 = grp.w2_codes + static_cast<std::size_t>(n0) * in_half;
    const std::uint8_t* bs0 = grp.w2_scales + static_cast<std::size_t>(n0) * k_blocks;
    const std::uint8_t* bc1 = has1 ? (grp.w2_codes + static_cast<std::size_t>(n1) * in_half) : bc0;
    const std::uint8_t* bs1 = has1 ? (grp.w2_scales + static_cast<std::size_t>(n1) * k_blocks) : bs0;

    float t0[GpuExpertGroup::kMaxTokens]{};
    float t1[GpuExpertGroup::kMaxTokens]{};

    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        std::uint32_t ev0[4], od0[4], ev1[4], od1[4];
        decode_mxfp4_32_fp8(bc0 + w_off, ev0, od0);
        const float sw0 = decode_e8m0(bs0[kb]);
        float sw1 = 0.0f;
        if (has1) {
            decode_mxfp4_32_fp8(bc1 + w_off, ev1, od1);
            sw1 = decode_e8m0(bs1[kb]);
        }
        for (std::uint32_t m = 0u; m < tcnt; ++m) {
            const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
            const std::uint8_t* ap = mid_fp8 + static_cast<std::size_t>(slot) * in_dim + a_off;
            const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
            const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
            const float sa = decode_e8m0(mid_scale[static_cast<std::size_t>(slot) * k_blocks + kb]);
            t0[m] = __builtin_fmaf(dot32_mxfp4_decoded(ev0, od0, a0, a1), sa * sw0, t0[m]);
            if (has1) {
                t1[m] = __builtin_fmaf(dot32_mxfp4_decoded(ev1, od1, a0, a1), sa * sw1, t1[m]);
            }
        }
    }

    for (std::uint32_t m = 0u; m < tcnt; ++m) {
        t0[m] = half_wave_sum(t0[m]);
        if (has1) t1[m] = half_wave_sum(t1[m]);
    }
    if (sub == 0u) {
        for (std::uint32_t m = 0u; m < tcnt; ++m) {
            const std::size_t base = static_cast<std::size_t>(grp.tok_idx[m]) * out_dim;
            atomicAdd(&out_f32_accum[base + n0], t0[m]);
            if (has1) atomicAdd(&out_f32_accum[base + n1], t1[m]);
        }
    }
}

__device__ __forceinline__ void mxfp4_unpack8_exact(std::uint32_t q4,
                                                    std::uint32_t& seq0,
                                                    std::uint32_t& seq1) {
    const std::uint32_t ev =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, q4 & 0x07070707u) |
        ((q4 & 0x08080808u) << 4u);
    const std::uint32_t odd_q = q4 >> 4u;
    const std::uint32_t od =
        __builtin_amdgcn_perm(kE2m1MagT1, kE2m1MagT0, odd_q & 0x07070707u) |
        ((odd_q & 0x08080808u) << 4u);
    seq0 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
    seq1 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
}

__device__ __forceinline__ void mxfp4_unpack32_exact(uint4 q, uint4& out0, uint4& out1) {
    mxfp4_unpack8_exact(q.x, out0.x, out0.y);
    mxfp4_unpack8_exact(q.y, out0.z, out0.w);
    mxfp4_unpack8_exact(q.z, out1.x, out1.y);
    mxfp4_unpack8_exact(q.w, out1.z, out1.w);
}

template <bool GatherA, bool WriteBf16, bool UseAtomic>
__device__ __forceinline__ void mxfp4_wmma_tile_32x64(
    const std::uint8_t* __restrict__ a_fp8,
    const std::uint8_t* __restrict__ a_scale,
    const std::uint32_t* __restrict__ tok_idx,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    void* __restrict__ out_ptr,
    std::uint32_t row_start,
    std::uint32_t row_end,
    std::uint32_t n_start,
    std::uint32_t N,
    std::uint32_t K) {
    constexpr std::uint32_t kLdsPitch = 136u;
    __shared__ __align__(16) std::uint8_t lds_a[32u * kLdsPitch];
    __shared__ __align__(16) std::uint8_t lds_b[64u * kLdsPitch];
    __shared__ __align__(16) std::uint8_t lds_sa[4u * 32u];
    __shared__ __align__(16) std::uint8_t lds_sb[64u * 4u];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wid >> 2;
    const std::uint32_t wn = wid & 3u;
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4;

    const std::uint32_t k_blocks = K >> 5;
    const std::uint32_t k_half = K >> 1;
    const std::uint32_t k_tiles = K >> 7;

    const std::uint32_t a_r = tid >> 3;
    const std::uint32_t a_koff = (tid & 7u) << 4;
    const bool a_valid = (row_start + a_r) < row_end;
    const std::uint32_t a_global_r = a_valid
        ? ((GatherA && tok_idx != nullptr) ? tok_idx[row_start + a_r] : (row_start + a_r))
        : 0u;
    const std::uint8_t* a_base = a_fp8 + static_cast<std::size_t>(a_global_r) * K + a_koff;

    const std::uint32_t sa_r = tid >> 2;
    const std::uint32_t sa_kb = tid & 3u;
    const bool sa_valid = (tid < 128u) && ((row_start + sa_r) < row_end);
    const std::uint32_t sa_global_r = sa_valid
        ? ((GatherA && tok_idx != nullptr) ? tok_idx[row_start + sa_r] : (row_start + sa_r))
        : 0u;
    const std::uint8_t* sa_base = a_scale + static_cast<std::size_t>(sa_global_r) * k_blocks + sa_kb;

    const std::uint32_t b_r = tid >> 2;
    const std::uint32_t b_k4_idx = tid & 3u;
    const std::uint32_t b_koff = b_k4_idx << 4;
    const bool b_valid = (n_start + b_r) < N;
    const std::uint8_t* b_base = b_codes + static_cast<std::size_t>(n_start + b_r) * k_half + b_koff;
    const std::uint8_t* sb_base = b_scales + static_cast<std::size_t>(n_start + b_r) * k_blocks + b_k4_idx;

    uint4 cur_a = a_valid ? *reinterpret_cast<const uint4*>(a_base) : make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_b = b_valid ? *reinterpret_cast<const uint4*>(b_base) : make_uint4(0u, 0u, 0u, 0u);
    std::uint8_t cur_sa = sa_valid ? *sa_base : 127u;
    std::uint8_t cur_sb = b_valid ? *sb_base : 127u;

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t kt = 0u; kt < k_tiles; ++kt) {
        uint4 next_a = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_b = make_uint4(0u, 0u, 0u, 0u);
        std::uint8_t next_sa = 127u;
        std::uint8_t next_sb = 127u;
        if (kt + 1u < k_tiles) {
            const std::size_t off_k = static_cast<std::size_t>(kt + 1u) << 7;
            const std::size_t off_b = static_cast<std::size_t>(kt + 1u) << 6;
            const std::size_t off_s = static_cast<std::size_t>(kt + 1u) << 2;
            if (a_valid) next_a = *reinterpret_cast<const uint4*>(a_base + off_k);
            if (b_valid) next_b = *reinterpret_cast<const uint4*>(b_base + off_b);
            if (sa_valid) next_sa = sa_base[off_s];
            if (b_valid) next_sb = sb_base[off_s];
        }

        uint4 b_seq0, b_seq1;
        mxfp4_unpack32_exact(cur_b, b_seq0, b_seq1);

        if (kt > 0u) lds_barrier();
        store_u4_lds(&lds_a[a_r * kLdsPitch + a_koff], cur_a);
        std::uint8_t* b_dst = &lds_b[b_r * kLdsPitch + (b_k4_idx << 5)];
        store_u4_lds(b_dst, b_seq0);
        store_u4_lds(b_dst + 16u, b_seq1);
        if (tid < 128u) lds_sa[(sa_kb << 5) + sa_r] = cur_sa;
        lds_sb[tid] = cur_sb;
        lds_barrier();

        const std::size_t a_lds_row = static_cast<std::size_t>((wm << 4) + m_lane) * kLdsPitch;
        const std::size_t b_lds_row = static_cast<std::size_t>((wn << 4) + m_lane) * kLdsPitch;
        const std::uint32_t sb_base_idx = ((wn << 4) + m_lane) << 2;

        #pragma unroll
        for (std::uint32_t kb = 0u; kb < 4u; ++kb) {
            const std::size_t k_sub0 = (static_cast<std::size_t>(kb) << 5) + (k_group << 3);
            const std::size_t k_sub1 = k_sub0 + 16u;
            const int32x2_t fa0 = *reinterpret_cast<const int32x2_t*>(&lds_a[a_lds_row + k_sub0]);
            const int32x2_t fb0 = *reinterpret_cast<const int32x2_t*>(&lds_b[b_lds_row + k_sub0]);
            const int32x2_t fa1 = *reinterpret_cast<const int32x2_t*>(&lds_a[a_lds_row + k_sub1]);
            const int32x2_t fb1 = *reinterpret_cast<const int32x2_t*>(&lds_b[b_lds_row + k_sub1]);
            float8_t step = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            step = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb0, step);
            step = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb1, step);
            const float sb = decode_e8m0(lds_sb[sb_base_idx + kb]);
            const uint2 sa8 =
                *reinterpret_cast<const uint2*>(&lds_sa[(kb << 5) + (wm << 4) + (k_group << 3)]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t w = (i < 4) ? sa8.x : sa8.y;
                const std::uint8_t sa_u8 = static_cast<std::uint8_t>((w >> ((i & 3) * 8)) & 0xFFu);
                acc[i] = __builtin_fmaf(step[i], decode_e8m0(sa_u8) * sb, acc[i]);
            }
        }

        cur_a = next_a;
        cur_b = next_b;
        cur_sa = next_sa;
        cur_sb = next_sb;
    }

    const std::uint32_t c_col = n_start + (wn << 4) + m_lane;
    if (c_col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t r = row_start + (wm << 4) + (k_group << 3) + static_cast<std::uint32_t>(i);
            if (r < row_end) {
                if constexpr (WriteBf16) {
                    std::uint16_t* dst = static_cast<std::uint16_t*>(out_ptr);
                    dst[static_cast<std::size_t>(r) * N + c_col] = f32_to_bf16_rne(acc[i]);
                } else {
                    const std::uint32_t tok = (tok_idx != nullptr) ? tok_idx[r] : r;
                    float* dst = static_cast<float*>(out_ptr) + static_cast<std::size_t>(tok) * N + c_col;
                    if constexpr (UseAtomic) {
                        atomicAdd(dst, acc[i]);
                    } else {
                        *dst += acc[i];
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_wmma_single_gate_up_kernel(const std::uint8_t* __restrict__ x_fp8,
                                 const std::uint8_t* __restrict__ x_scale,
                                 const std::uint32_t* __restrict__ tok_idx,
                                 const std::uint8_t* __restrict__ w1_codes,
                                 const std::uint8_t* __restrict__ w1_scales,
                                 const std::uint8_t* __restrict__ w3_codes,
                                 const std::uint8_t* __restrict__ w3_scales,
                                 std::uint16_t* __restrict__ gate_bf16,
                                 std::uint16_t* __restrict__ up_bf16,
                                 std::uint32_t rows,
                                 std::uint32_t m_tiles,
                                 std::uint32_t inter_size,
                                 std::uint32_t hidden_size) {
    if (blockIdx.y >= m_tiles) return;
    const std::uint32_t n_start = blockIdx.x << 6;
    if (n_start >= inter_size) return;
    const std::uint32_t row_start = blockIdx.y << 5;
    const bool is_up = (blockIdx.z != 0u);
    mxfp4_wmma_tile_32x64<true, true, false>(
        x_fp8, x_scale, tok_idx,
        is_up ? w3_codes : w1_codes,
        is_up ? w3_scales : w1_scales,
        is_up ? up_bf16 : gate_bf16,
        row_start, rows, n_start, inter_size, hidden_size);
}

__global__ void __launch_bounds__(256)
mxfp4_wmma_single_down_kernel(const std::uint8_t* __restrict__ mid_fp8,
                              const std::uint8_t* __restrict__ mid_scale,
                              const std::uint32_t* __restrict__ tok_idx,
                              const std::uint8_t* __restrict__ w2_codes,
                              const std::uint8_t* __restrict__ w2_scales,
                              float* __restrict__ y_f32_accum,
                              std::uint32_t rows,
                              std::uint32_t m_tiles,
                              std::uint32_t hidden_size,
                              std::uint32_t inter_size) {
    if (blockIdx.y >= m_tiles) return;
    const std::uint32_t n_start = blockIdx.x << 6;
    if (n_start >= hidden_size) return;
    const std::uint32_t row_start = blockIdx.y << 5;
    mxfp4_wmma_tile_32x64<false, false, false>(
        mid_fp8, mid_scale, tok_idx, w2_codes, w2_scales,
        y_f32_accum, row_start, rows, n_start, hidden_size, inter_size);
}

__global__ void __launch_bounds__(256)
mxfp4_wmma_multi_gate_up_kernel(const std::uint8_t* __restrict__ x_fp8,
                                const std::uint8_t* __restrict__ x_scale,
                                const std::uint32_t* __restrict__ tok_idx,
                                const GpuMxfp4ExpertDesc* __restrict__ experts,
                                const GpuMxfp4Job* __restrict__ jobs,
                                std::uint16_t* __restrict__ gate_bf16,
                                std::uint16_t* __restrict__ up_bf16,
                                std::uint32_t job_count,
                                std::uint32_t inter_size,
                                std::uint32_t hidden_size) {
    if (blockIdx.y >= job_count) return;
    const std::uint32_t n_start = blockIdx.x << 6;
    if (n_start >= inter_size) return;
    const GpuMxfp4Job job = jobs[blockIdx.y];
    const GpuMxfp4ExpertDesc desc = experts[job.expert_idx];
    const std::uint32_t row_start = desc.row_begin + job.m_offset;
    const bool is_up = (blockIdx.z != 0u);
    mxfp4_wmma_tile_32x64<true, true, false>(
        x_fp8, x_scale, tok_idx,
        is_up ? desc.w3_codes : desc.w1_codes,
        is_up ? desc.w3_scales : desc.w1_scales,
        is_up ? up_bf16 : gate_bf16,
        row_start, desc.row_end, n_start, inter_size, hidden_size);
}

template <bool UseAtomic>
__global__ void __launch_bounds__(256)
mxfp4_wmma_multi_down_kernel(const std::uint8_t* __restrict__ mid_fp8,
                             const std::uint8_t* __restrict__ mid_scale,
                             const std::uint32_t* __restrict__ tok_idx,
                             const GpuMxfp4ExpertDesc* __restrict__ experts,
                             const GpuMxfp4Job* __restrict__ jobs,
                             float* __restrict__ y_f32_accum,
                             std::uint32_t job_count,
                             std::uint32_t hidden_size,
                             std::uint32_t inter_size) {
    if (blockIdx.y >= job_count) return;
    const std::uint32_t n_start = blockIdx.x << 6;
    if (n_start >= hidden_size) return;
    const GpuMxfp4Job job = jobs[blockIdx.y];
    const GpuMxfp4ExpertDesc desc = experts[job.expert_idx];
    const std::uint32_t row_start = desc.row_begin + job.m_offset;
    mxfp4_wmma_tile_32x64<false, false, UseAtomic>(
        mid_fp8, mid_scale, tok_idx,
        desc.w2_codes, desc.w2_scales,
        y_f32_accum, row_start, desc.row_end, n_start, hidden_size, inter_size);
}

__global__ void __launch_bounds__(256)
swiglu_weighted_quant_fp8_32_kernel(const std::uint16_t* __restrict__ gate_bf16,
                                    const std::uint16_t* __restrict__ up_bf16,
                                    const float* __restrict__ weights,
                                    std::uint8_t* __restrict__ mid_fp8,
                                    std::uint8_t* __restrict__ mid_scale,
                                    std::uint32_t total_rows,
                                    std::uint32_t inter_size,
                                    float limit) {
    const std::uint32_t row = blockIdx.y;
    if (row >= total_rows) return;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane >> 3;
    const std::uint32_t slane = lane & 7u;
    const std::uint32_t kb = (blockIdx.x << 5) + (wid << 2) + sub;
    const std::uint32_t k_blocks = inter_size >> 5;
    const bool valid = (kb < k_blocks);
    const std::size_t off = static_cast<std::size_t>(row) * inter_size + (static_cast<std::size_t>(kb) << 5) + (slane << 2);

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        const uint2 gr = *reinterpret_cast<const uint2*>(gate_bf16 + off);
        const uint2 ur = *reinterpret_cast<const uint2*>(up_bf16 + off);
        const float gs[4] = {
            bf16_to_f32(static_cast<std::uint16_t>(gr.x & 0xFFFFu)),
            bf16_to_f32(static_cast<std::uint16_t>(gr.x >> 16)),
            bf16_to_f32(static_cast<std::uint16_t>(gr.y & 0xFFFFu)),
            bf16_to_f32(static_cast<std::uint16_t>(gr.y >> 16))
        };
        const float us[4] = {
            bf16_to_f32(static_cast<std::uint16_t>(ur.x & 0xFFFFu)),
            bf16_to_f32(static_cast<std::uint16_t>(ur.x >> 16)),
            bf16_to_f32(static_cast<std::uint16_t>(ur.y & 0xFFFFu)),
            bf16_to_f32(static_cast<std::uint16_t>(ur.y >> 16))
        };
        const float rw = (weights != nullptr) ? weights[row] : 1.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float gv = gs[e];
            float uv = us[e];
            if (limit > 0.0f) {
                if (uv > limit) uv = limit;
                if (uv < -limit) uv = -limit;
                if (gv > limit) gv = limit;
            }
            const float sg = gv / (1.0f + expf(-gv));
            v[e] = bf16_to_f32(f32_to_bf16_rne((sg * uv) * rw));
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    if (valid) {
        amax = fmaxf(amax, 1e-4f);
        const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
        const float inv_sc = inv_e8m0(sc_u8);
        *reinterpret_cast<std::uint32_t*>(mid_fp8 + off) =
            encode_e4m3_pk4(v[0], v[1], v[2], v[3], inv_sc);
        if (slane == 0u) {
            mid_scale[static_cast<std::size_t>(row) * k_blocks + kb] = sc_u8;
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_quant_batch_kernel(const std::uint8_t* __restrict__ a_fp8,
                                        const std::uint8_t* __restrict__ a_scale,
                                        GpuExpertBatch batch,
                                        std::uint8_t* __restrict__ mid_fp8,
                                        std::uint8_t* __restrict__ mid_scale,
                                        std::uint32_t inter_size, std::uint32_t hidden_size,
                                        float limit) {
    __shared__ float mid_sh[32];
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t bi = blockIdx.y;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size || bi >= batch.count) return;

    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint8_t* w1_codes = batch.w1_codes[bi];
    const std::uint8_t* w1_scales = batch.w1_scales[bi];
    const std::uint8_t* w3_codes = batch.w3_codes[bi];
    const std::uint8_t* w3_scales = batch.w3_scales[bi];
    const float route_weight = batch.weights[bi];

    const std::uint32_t n0 = base_n + wid * 4u;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        const uint4 a0 = *reinterpret_cast<const uint4*>(a_fp8 + a_off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(a_fp8 + a_off + 16);
        const float sa = decode_e8m0(a_scale[kb]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
            const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
            const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
            g[k] = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, w1_codes + row_c),
                                  sa * decode_e8m0(w1_scales[row_s]), g[k]);
            u[k] = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, w3_codes + row_c),
                                  sa * decode_e8m0(w3_scales[row_s]), u[k]);
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        g[k] = wave_sum(g[k]);
        u[k] = wave_sum(u[k]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float gv = bf16_to_f32(f32_to_bf16_rne(g[k]));
            float uv = bf16_to_f32(f32_to_bf16_rne(u[k]));
            if (limit > 0.0f) {
                if (uv > limit) uv = limit;
                if (uv < -limit) uv = -limit;
                if (gv > limit) gv = limit;
            }
            const float sg = gv / (1.0f + expf(-gv));
            mid_sh[wid * 4u + static_cast<std::uint32_t>(k)] =
                bf16_to_f32(f32_to_bf16_rne((sg * uv) * route_weight));
        }
    }
    __syncthreads();

    if (wid == 0u) {
        const float v = mid_sh[lane];
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        amax = fmaxf(amax, 1e-4f);
        const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
        mid_fp8[static_cast<std::size_t>(bi) * inter_size + base_n + lane] =
            encode_e4m3_hw(v * inv_e8m0(sc_u8));
        if (lane == 0u) {
            mid_scale[static_cast<std::size_t>(bi) * (inter_size >> 5) + blk] = sc_u8;
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_w2_batch_accum_kernel(const std::uint8_t* __restrict__ mid_fp8,
                            const std::uint8_t* __restrict__ mid_scale, GpuExpertBatch batch,
                            float* __restrict__ out_f32_accum, std::uint32_t out_dim,
                            std::uint32_t in_dim) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * 2u;
    if (n0 >= out_dim) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);

    float t0 = 0.0f;
    float t1 = 0.0f;
    for (std::uint32_t bi = 0u; bi < batch.count; ++bi) {
        const std::uint8_t* a_row = mid_fp8 + static_cast<std::size_t>(bi) * in_dim;
        const std::uint8_t* as_row = mid_scale + static_cast<std::size_t>(bi) * k_blocks;
        const std::uint8_t* bc0 = batch.w2_codes[bi] + static_cast<std::size_t>(n0) * in_half;
        const std::uint8_t* bs0 = batch.w2_scales[bi] + static_cast<std::size_t>(n0) * k_blocks;
        const std::uint8_t* bc1 = has1 ? (batch.w2_codes[bi] + static_cast<std::size_t>(n1) * in_half) : bc0;
        const std::uint8_t* bs1 = has1 ? (batch.w2_scales[bi] + static_cast<std::size_t>(n1) * k_blocks) : bs0;
        for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
            const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
            const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
            const uint4 a0 = *reinterpret_cast<const uint4*>(a_row + a_off);
            const uint4 a1 = *reinterpret_cast<const uint4*>(a_row + a_off + 16);
            const float sa = decode_e8m0(as_row[kb]);
            t0 = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, bc0 + w_off), sa * decode_e8m0(bs0[kb]), t0);
            if (has1) {
                t1 = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, bc1 + w_off), sa * decode_e8m0(bs1[kb]), t1);
            }
        }
    }
    t0 = half_wave_sum(t0);
    if (has1) t1 = half_wave_sum(t1);
    if (sub == 0u) {
        out_f32_accum[n0] += t0;
        if (has1) out_f32_accum[n1] += t1;
    }
}

template <bool Hc4, int PeerMode>
__global__ void __launch_bounds__(256)
add_moe_peer_and_mhc_post_vec_kernel(const float* __restrict__ moe_f32,
                                     const void* __restrict__ peer_moe,
                                     const std::uint16_t* __restrict__ sh_bf16,
                                     const std::uint16_t* __restrict__ residual,
                                     const float* __restrict__ post,
                                     const float* __restrict__ comb,
                                     std::uint16_t* __restrict__ h_out,
                                     std::uint32_t tokens,
                                     std::uint32_t hc_mult,
                                     std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t vec_n = hidden_size >> 3;
    const std::uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || vi >= vec_n) return;

    const std::uint32_t hc = Hc4 ? 4u : hc_mult;
    const float* p = post + static_cast<std::size_t>(t) * hc;
    const float* cm = comb + static_cast<std::size_t>(t) * hc * hc;
    const std::uint16_t* res_t = residual + static_cast<std::size_t>(t) * hc * hidden_size;
    std::uint16_t* dst_t = h_out + static_cast<std::size_t>(t) * hc * hidden_size;

    const std::size_t tok_off = static_cast<std::size_t>(t) * hidden_size;
    const float* m_ptr = moe_f32 + tok_off;
    float4 m0 = reinterpret_cast<const float4*>(m_ptr)[vi * 2u];
    float4 m1 = reinterpret_cast<const float4*>(m_ptr)[vi * 2u + 1u];
    if constexpr (PeerMode == 1) {
        const float* p_ptr = static_cast<const float*>(peer_moe) + tok_off;
        const float4 p0 = reinterpret_cast<const float4*>(p_ptr)[vi * 2u];
        const float4 p1 = reinterpret_cast<const float4*>(p_ptr)[vi * 2u + 1u];
        m0.x += p0.x; m0.y += p0.y; m0.z += p0.z; m0.w += p0.w;
        m1.x += p1.x; m1.y += p1.y; m1.z += p1.z; m1.w += p1.w;
    } else if constexpr (PeerMode == 2) {
        const uint4 pv = reinterpret_cast<const uint4*>(
            static_cast<const std::uint16_t*>(peer_moe) + tok_off)[vi];
        m0.x += bf16_to_f32(static_cast<std::uint16_t>(pv.x & 0xFFFFu));
        m0.y += bf16_to_f32(static_cast<std::uint16_t>(pv.x >> 16));
        m0.z += bf16_to_f32(static_cast<std::uint16_t>(pv.y & 0xFFFFu));
        m0.w += bf16_to_f32(static_cast<std::uint16_t>(pv.y >> 16));
        m1.x += bf16_to_f32(static_cast<std::uint16_t>(pv.z & 0xFFFFu));
        m1.y += bf16_to_f32(static_cast<std::uint16_t>(pv.z >> 16));
        m1.z += bf16_to_f32(static_cast<std::uint16_t>(pv.w & 0xFFFFu));
        m1.w += bf16_to_f32(static_cast<std::uint16_t>(pv.w >> 16));
    }

    const uint4 sv = reinterpret_cast<const uint4*>(sh_bf16 + tok_off)[vi];
    float x[8];
    x[0] = bf16_to_f32(f32_to_bf16_rne(m0.x + bf16_to_f32(static_cast<std::uint16_t>(sv.x & 0xFFFFu))));
    x[1] = bf16_to_f32(f32_to_bf16_rne(m0.y + bf16_to_f32(static_cast<std::uint16_t>(sv.x >> 16))));
    x[2] = bf16_to_f32(f32_to_bf16_rne(m0.z + bf16_to_f32(static_cast<std::uint16_t>(sv.y & 0xFFFFu))));
    x[3] = bf16_to_f32(f32_to_bf16_rne(m0.w + bf16_to_f32(static_cast<std::uint16_t>(sv.y >> 16))));
    x[4] = bf16_to_f32(f32_to_bf16_rne(m1.x + bf16_to_f32(static_cast<std::uint16_t>(sv.z & 0xFFFFu))));
    x[5] = bf16_to_f32(f32_to_bf16_rne(m1.y + bf16_to_f32(static_cast<std::uint16_t>(sv.z >> 16))));
    x[6] = bf16_to_f32(f32_to_bf16_rne(m1.z + bf16_to_f32(static_cast<std::uint16_t>(sv.w & 0xFFFFu))));
    x[7] = bf16_to_f32(f32_to_bf16_rne(m1.w + bf16_to_f32(static_cast<std::uint16_t>(sv.w >> 16))));

    if constexpr (Hc4) {
        float rv[4][8];
        #pragma unroll
        for (std::uint32_t c = 0u; c < 4u; ++c) {
            const uint4 r = reinterpret_cast<const uint4*>(
                res_t + static_cast<std::size_t>(c) * hidden_size)[vi];
            rv[c][0] = bf16_to_f32(static_cast<std::uint16_t>(r.x & 0xFFFFu));
            rv[c][1] = bf16_to_f32(static_cast<std::uint16_t>(r.x >> 16));
            rv[c][2] = bf16_to_f32(static_cast<std::uint16_t>(r.y & 0xFFFFu));
            rv[c][3] = bf16_to_f32(static_cast<std::uint16_t>(r.y >> 16));
            rv[c][4] = bf16_to_f32(static_cast<std::uint16_t>(r.z & 0xFFFFu));
            rv[c][5] = bf16_to_f32(static_cast<std::uint16_t>(r.z >> 16));
            rv[c][6] = bf16_to_f32(static_cast<std::uint16_t>(r.w & 0xFFFFu));
            rv[c][7] = bf16_to_f32(static_cast<std::uint16_t>(r.w >> 16));
        }
        #pragma unroll
        for (std::uint32_t out_c = 0u; out_c < 4u; ++out_c) {
            const float po = p[out_c];
            const float cw0 = cm[out_c];
            const float cw1 = cm[4u + out_c];
            const float cw2 = cm[8u + out_c];
            const float cw3 = cm[12u + out_c];
            float a[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[k] = po * x[k] + cw0 * rv[0][k] + cw1 * rv[1][k] + cw2 * rv[2][k] + cw3 * rv[3][k];
            }
            uint4 ov{};
            ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(a[0])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[1])) << 16);
            ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(a[2])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[3])) << 16);
            ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(a[4])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[5])) << 16);
            ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(a[6])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[7])) << 16);
            reinterpret_cast<uint4*>(dst_t + static_cast<std::size_t>(out_c) * hidden_size)[vi] = ov;
        }
    } else {
        float rv[8][8];
        for (std::uint32_t c = 0u; c < hc; ++c) {
            const uint4 r = reinterpret_cast<const uint4*>(
                res_t + static_cast<std::size_t>(c) * hidden_size)[vi];
            rv[c][0] = bf16_to_f32(static_cast<std::uint16_t>(r.x & 0xFFFFu));
            rv[c][1] = bf16_to_f32(static_cast<std::uint16_t>(r.x >> 16));
            rv[c][2] = bf16_to_f32(static_cast<std::uint16_t>(r.y & 0xFFFFu));
            rv[c][3] = bf16_to_f32(static_cast<std::uint16_t>(r.y >> 16));
            rv[c][4] = bf16_to_f32(static_cast<std::uint16_t>(r.z & 0xFFFFu));
            rv[c][5] = bf16_to_f32(static_cast<std::uint16_t>(r.z >> 16));
            rv[c][6] = bf16_to_f32(static_cast<std::uint16_t>(r.w & 0xFFFFu));
            rv[c][7] = bf16_to_f32(static_cast<std::uint16_t>(r.w >> 16));
        }
        for (std::uint32_t out_c = 0u; out_c < hc; ++out_c) {
            const float po = p[out_c];
            float a[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) a[k] = po * x[k];
            for (std::uint32_t in_c = 0u; in_c < hc; ++in_c) {
                const float cw = cm[in_c * hc + out_c];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] += cw * rv[in_c][k];
            }
            uint4 ov{};
            ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(a[0])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[1])) << 16);
            ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(a[2])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[3])) << 16);
            ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(a[4])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[5])) << 16);
            ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(a[6])) |
                   (static_cast<std::uint32_t>(f32_to_bf16_rne(a[7])) << 16);
            reinterpret_cast<uint4*>(dst_t + static_cast<std::size_t>(out_c) * hidden_size)[vi] = ov;
        }
    }
}

__global__ void f32_to_bf16_vec_kernel(const float* __restrict__ src,
                                       std::uint16_t* __restrict__ dst,
                                       std::uint32_t vec_n) {
    const std::uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= vec_n) return;
    const float4 f0 = reinterpret_cast<const float4*>(src)[vi * 2u];
    const float4 f1 = reinterpret_cast<const float4*>(src)[vi * 2u + 1u];
    uint4 ov{};
    ov.x = static_cast<std::uint32_t>(f32_to_bf16_rne(f0.x)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(f0.y)) << 16);
    ov.y = static_cast<std::uint32_t>(f32_to_bf16_rne(f0.z)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(f0.w)) << 16);
    ov.z = static_cast<std::uint32_t>(f32_to_bf16_rne(f1.x)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(f1.y)) << 16);
    ov.w = static_cast<std::uint32_t>(f32_to_bf16_rne(f1.z)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rne(f1.w)) << 16);
    reinterpret_cast<uint4*>(dst)[vi] = ov;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src,
                                   std::uint16_t* __restrict__ dst,
                                   std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = f32_to_bf16_rne(src[i]);
}

__global__ void add_bf16_f32_to_bf16_kernel(const float* a_f32, const std::uint16_t* b_bf16,
                                            std::uint16_t* out_bf16, std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out_bf16[i] = f32_to_bf16_rne(a_f32[i] + bf16_to_f32(b_bf16[i]));
}

__global__ void add_f32_inplace_vec_kernel(float* __restrict__ dst,
                                           const float* __restrict__ src,
                                           std::uint32_t vec_n) {
    const std::uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= vec_n) return;
    float4 a = reinterpret_cast<const float4*>(dst)[vi];
    const float4 b = reinterpret_cast<const float4*>(src)[vi];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    reinterpret_cast<float4*>(dst)[vi] = a;
}

__global__ void add_f32_inplace_kernel(float* dst, const float* src, std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] += src[i];
}

}

Status launch_embed_expand(const std::uint32_t* d_token_ids, const std::uint16_t* embed_w,
                           std::uint16_t* h_out, float* pre_mix_out, std::uint32_t tokens,
                           std::uint32_t hc_mult, std::uint32_t hidden_size, hipStream_t stream) {
    const dim3 grid((hidden_size + 255u) / 256u, tokens);
    embed_expand_kernel<<<grid, 256u, 0, stream>>>(d_token_ids, embed_w, h_out, pre_mix_out,
                                                   tokens, hc_mult, hidden_size);
    return hip_check(hipGetLastError(), "embed_expand_kernel", __FILE__, __LINE__);
}

Status launch_expand_embedded_rows(const std::uint16_t* src_rows, std::uint16_t* h_out,
                                   float* pre_mix_out, std::uint32_t tokens,
                                   std::uint32_t hc_mult, std::uint32_t hidden_size,
                                   hipStream_t stream) {
    const dim3 grid((hidden_size + 255u) / 256u, tokens);
    expand_embedded_rows_kernel<<<grid, 256u, 0, stream>>>(src_rows, h_out, pre_mix_out,
                                                           tokens, hc_mult, hidden_size);
    return hip_check(hipGetLastError(), "expand_embedded_rows_kernel", __FILE__, __LINE__);
}

Status launch_engram_gate_add(std::uint16_t* h, const std::uint16_t* kv, const float* qk_weight,
                              std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                              float eps, hipStream_t stream) {
    const dim3 grid(hc_mult, tokens);
    engram_gate_add_kernel<<<grid, 256u, 0, stream>>>(h, kv, qk_weight, tokens, hc_mult,
                                                      hidden_size, eps);
    return hip_check(hipGetLastError(), "engram_gate_add_kernel", __FILE__, __LINE__);
}

Status launch_mhc_mix(const std::uint16_t* h, const float* fn, const float* scale, const float* base,
                      float* next_pre, float* post, float* comb, float* scratch_partials,
                      std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                      std::uint32_t sinkhorn_iters, float norm_eps, float hc_eps,
                      hipStream_t stream) {
    if (tokens >= 16u && hc_mult == 4u && ((hc_mult * hidden_size) & 127u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(h) | reinterpret_cast<std::uintptr_t>(fn)) & 15u) == 0u) {
        const dim3 grid_dot((tokens + 15u) >> 4, kMhcSplitK);
        mhc_mix_dot_prefill_kernel<<<grid_dot, 256u, 0, stream>>>(
            h, fn, scratch_partials, tokens, hidden_size);
        Status st = hip_check(hipGetLastError(), "mhc_mix_dot_prefill_kernel", __FILE__, __LINE__);
        if (!st.ok()) return st;
    } else {
        const std::uint32_t mix_hc = (2u + hc_mult) * hc_mult;
        const dim3 grid_dot(mix_hc + 1u, kMhcSplitK, tokens);
        mhc_mix_dot_kernel<<<grid_dot, 256u, 0, stream>>>(h, fn, scratch_partials, tokens, hc_mult,
                                                          hidden_size);
        Status st = hip_check(hipGetLastError(), "mhc_mix_dot_kernel", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    const std::uint32_t s_blocks = (tokens + 31u) / 32u;
    mhc_mix_sinkhorn_kernel<<<s_blocks, 32u, 0, stream>>>(
        scale, base, scratch_partials, next_pre, post, comb, tokens, hc_mult, hidden_size,
        sinkhorn_iters, norm_eps, hc_eps);
    return hip_check(hipGetLastError(), "mhc_mix_sinkhorn_kernel", __FILE__, __LINE__);
}

Status launch_mhc_pre_norm(const std::uint16_t* h, const float* pre_mix, const std::uint16_t* norm_w,
                           std::uint16_t* out, std::uint32_t tokens, std::uint32_t hc_mult,
                           std::uint32_t hidden_size, float eps, hipStream_t stream,
                           std::uint16_t* raw_out) {
    mhc_pre_norm_kernel<<<tokens, 256u, 0, stream>>>(h, pre_mix, norm_w, out, tokens, hc_mult,
                                                     hidden_size, eps, raw_out);
    return hip_check(hipGetLastError(), "mhc_pre_norm_kernel", __FILE__, __LINE__);
}

Status launch_mhc_post(const std::uint16_t* sub_out, const std::uint16_t* residual,
                       const float* post, const float* comb, std::uint16_t* h_out,
                       std::uint32_t tokens, std::uint32_t hc_mult, std::uint32_t hidden_size,
                       hipStream_t stream) {
    if ((hidden_size & 7u) == 0u && hc_mult == 4u) {
        const std::uint32_t vec_n = hidden_size >> 3;
        const dim3 grid((vec_n + 255u) / 256u, tokens);
        mhc_post_vec_hc4_kernel<<<grid, 256u, 0, stream>>>(sub_out, residual, post, comb, h_out,
                                                           tokens, hidden_size);
        return hip_check(hipGetLastError(), "mhc_post_vec_hc4_kernel", __FILE__, __LINE__);
    }
    if ((hidden_size & 7u) == 0u && hc_mult <= 8u) {
        const std::uint32_t vec_n = hidden_size >> 3;
        const dim3 grid((vec_n + 255u) / 256u, tokens);
        mhc_post_vec_kernel<<<grid, 256u, 0, stream>>>(sub_out, residual, post, comb, h_out, tokens,
                                                       hc_mult, hidden_size);
        return hip_check(hipGetLastError(), "mhc_post_vec_kernel", __FILE__, __LINE__);
    }
    const dim3 grid((hidden_size + 255u) / 256u, tokens);
    mhc_post_kernel<<<grid, 256u, 0, stream>>>(sub_out, residual, post, comb, h_out, tokens,
                                               hc_mult, hidden_size);
    return hip_check(hipGetLastError(), "mhc_post_kernel", __FILE__, __LINE__);
}

Status launch_rmsnorm(const std::uint16_t* x, const std::uint16_t* w, std::uint16_t* y,
                      std::uint32_t rows, std::uint32_t dim, float eps, hipStream_t stream) {
    rmsnorm_kernel<<<rows, 256u, 0, stream>>>(x, w, y, rows, dim, eps);
    return hip_check(hipGetLastError(), "rmsnorm_kernel", __FILE__, __LINE__);
}

Status launch_act_quant_fp8_32(const std::uint16_t* x, std::uint8_t* x_fp8, std::uint8_t* x_scale,
                               std::uint32_t rows, std::uint32_t k, hipStream_t stream) {
    if (rows == 0u || k == 0u) return Status::make_ok();
    if ((k & 31u) == 0u && ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(x_fp8) & 3u) == 0u)) {
        const std::uint32_t n_blocks = k >> 5;
        std::uint32_t gx = 1u;
        if (rows < 64u && n_blocks >= 128u) {
            const std::uint32_t want = (n_blocks + 31u) >> 5;
            gx = (want < 8u) ? want : 8u;
        }
        const dim3 grid(gx, rows);
        act_quant_fp8_32_vec_kernel<<<grid, 256u, 0, stream>>>(x, x_fp8, x_scale, rows, k);
        return hip_check(hipGetLastError(), "act_quant_fp8_32_vec_kernel", __FILE__, __LINE__);
    }
    const std::uint32_t total_waves = rows * (k >> 5);
    const std::uint32_t blocks = (total_waves + 7u) / 8u;
    act_quant_fp8_32_kernel<<<blocks, 256u, 0, stream>>>(x, x_fp8, x_scale, rows, k);
    return hip_check(hipGetLastError(), "act_quant_fp8_32_kernel", __FILE__, __LINE__);
}

Status launch_act_quant_fp8_32_inplace(std::uint16_t* x, std::uint32_t rows, std::uint32_t k,
                                       hipStream_t stream) {
    const std::uint32_t total_waves = rows * (k >> 5);
    const std::uint32_t blocks = (total_waves + 7u) / 8u;
    act_quant_fp8_32_inplace_kernel<<<blocks, 256u, 0, stream>>>(x, rows, k);
    return hip_check(hipGetLastError(), "act_quant_fp8_32_inplace_kernel", __FILE__, __LINE__);
}

Status launch_fp4_roundtrip_inplace(std::uint16_t* x, std::uint32_t rows, std::uint32_t k,
                                    std::uint32_t block_size, bool e4m3_scale, hipStream_t stream) {
    const std::uint32_t n_groups = rows * (k / block_size);
    const std::uint32_t waves = (block_size == 32u) ? n_groups : ((n_groups + 1u) / 2u);
    const std::uint32_t blocks = (waves + 7u) / 8u;
    fp4_roundtrip_inplace_kernel<<<blocks, 256u, 0, stream>>>(x, rows, k, block_size, e4m3_scale);
    return hip_check(hipGetLastError(), "fp4_roundtrip_inplace_kernel", __FILE__, __LINE__);
}

Status launch_kv_quant_fp8_32_pack(const std::uint16_t* x, std::uint8_t* dst, std::uint32_t rows,
                                   std::uint32_t k, std::uint32_t row_bytes, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const std::uint32_t total_waves = rows * (k >> 5);
    const std::uint32_t blocks = (total_waves + 7u) / 8u;
    kv_quant_fp8_32_pack_kernel<<<blocks, 256u, 0, stream>>>(x, dst, rows, k, row_bytes);
    return hip_check(hipGetLastError(), "kv_quant_fp8_32_pack_kernel", __FILE__, __LINE__);
}

Status launch_kv_quant_fp4_pack(const std::uint16_t* x, std::uint8_t* dst, std::uint32_t rows,
                                std::uint32_t k, std::uint32_t row_bytes, std::uint32_t block_size,
                                bool e4m3_scale, hipStream_t stream,
                                const std::uint32_t* d_pos, std::uint32_t comp_ratio) {
    if (block_size != 32u && block_size != 16u) {
        return Status::invalid_argument("deepseek41: unsupported fp4 kv block_size", __FILE__, __LINE__);
    }
    const std::uint32_t eff_rows = (d_pos != nullptr) ? 1u : rows;
    if (eff_rows == 0u) return Status::make_ok();
    const std::uint32_t n_groups = eff_rows * (k / block_size);
    const std::uint32_t waves = (block_size == 32u) ? n_groups : ((n_groups + 1u) / 2u);
    const std::uint32_t blocks = (waves + 7u) / 8u;
    kv_quant_fp4_pack_kernel<<<blocks, 256u, 0, stream>>>(
        x, dst, eff_rows, k, row_bytes, block_size, e4m3_scale, d_pos, comp_ratio);
    return hip_check(hipGetLastError(), "kv_quant_fp4_pack_kernel", __FILE__, __LINE__);
}

Status launch_linear_prequant(const DevLinear& lin, const std::uint8_t* x_fp8,
                              const std::uint8_t* x_scale, std::uint16_t* y_bf16,
                              std::uint32_t rows, hipStream_t stream) {
    if (rows == 0u || lin.out_dim == 0u || lin.in_dim == 0u) return Status::make_ok();
    if (rows >= 128u && lin.out_dim >= 2048u && (lin.out_dim & 31u) == 0u &&
        (lin.in_dim & 63u) == 0u) {
        const std::uint32_t m_tiles = (rows + 127u) >> 7;
        const std::uint32_t n_tiles = (lin.out_dim + 127u) >> 7;
        const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 8u));
        fp8_32_wmma_tiled_kernel<128u, 128u, false><<<grid, 256u, 0, stream>>>(
            x_fp8, x_scale, static_cast<const std::uint8_t*>(lin.weight), lin.scale, y_bf16, rows,
            lin.out_dim, lin.in_dim, 1u, lin.out_dim);
        return hip_check(hipGetLastError(), "fp8_32_wmma_tiled_128", __FILE__, __LINE__);
    }
    if (rows >= 32u && (lin.out_dim & 31u) == 0u && (lin.in_dim & 63u) == 0u) {
        const std::uint32_t m_tiles = (rows + 63u) >> 6;
        const std::uint32_t n_tiles = (lin.out_dim + 63u) >> 6;
        const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 4u));
        fp8_32_wmma_tiled_kernel<64u, 64u, false><<<grid, 128u, 0, stream>>>(
            x_fp8, x_scale, static_cast<const std::uint8_t*>(lin.weight), lin.scale, y_bf16, rows,
            lin.out_dim, lin.in_dim, 1u, lin.out_dim);
        return hip_check(hipGetLastError(), "fp8_32_wmma_tiled_64", __FILE__, __LINE__);
    }
    if (rows >= 9u && (lin.out_dim & 15u) == 0u) {
        const dim3 grid((lin.out_dim + 63u) / 64u, (rows + 15u) / 16u);
        linear_fp8_32_wmma_kernel<<<grid, 128u, 0, stream>>>(
            x_fp8, x_scale, static_cast<const std::uint8_t*>(lin.weight), lin.scale, y_bf16, rows,
            lin.out_dim, lin.in_dim);
        return hip_check(hipGetLastError(), "linear_fp8_32_wmma_kernel", __FILE__, __LINE__);
    }
    if (rows >= 2u && rows <= 8u) {
        const dim3 grid((lin.out_dim + 31u) / 32u, 1u);
        linear_fp8_32_dot4_multirow_kernel<<<grid, 256u, 0, stream>>>(
            x_fp8, x_scale, static_cast<const std::uint8_t*>(lin.weight), lin.scale, y_bf16, rows,
            lin.out_dim, lin.in_dim);
        return hip_check(hipGetLastError(), "linear_fp8_32_dot4_multirow_kernel", __FILE__, __LINE__);
    }
    const dim3 grid((lin.out_dim + 31u) / 32u, rows);
    linear_fp8_32_dot4_kernel<<<grid, 256u, 0, stream>>>(
        x_fp8, x_scale, static_cast<const std::uint8_t*>(lin.weight), lin.scale, y_bf16, rows,
        lin.out_dim, lin.in_dim);
    return hip_check(hipGetLastError(), "linear_fp8_32_dot4_kernel", __FILE__, __LINE__);
}

Status launch_linear(const DevLinear& lin, const std::uint16_t* x_bf16, std::uint8_t* scratch_fp8,
                     std::uint8_t* scratch_scale, std::uint16_t* y_bf16, std::uint32_t rows,
                     hipStream_t stream) {
    if (rows == 0u || lin.out_dim == 0u || lin.in_dim == 0u) return Status::make_ok();
    if (lin.dtype == TensorDType::F8_E4M3) {
        Status st = launch_act_quant_fp8_32(x_bf16, scratch_fp8, scratch_scale, rows, lin.in_dim, stream);
        if (!st.ok()) return st;
        return launch_linear_prequant(lin, scratch_fp8, scratch_scale, y_bf16, rows, stream);
    }
    if (rows >= 16u && (lin.out_dim & 15u) == 0u && (lin.in_dim & 31u) == 0u) {
        const std::uint32_t m_tiles = (rows + 63u) >> 6;
        const std::uint32_t n_tiles = (lin.out_dim + 31u) >> 5;
        const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 4u));
        linear_bf16_wmma_tiled_kernel<false, 0><<<grid, 128u, 0, stream>>>(
            x_bf16, lin.weight, nullptr, y_bf16, nullptr, nullptr, rows, lin.out_dim, lin.in_dim);
        return hip_check(hipGetLastError(), "linear_bf16_wmma_tiled_kernel", __FILE__, __LINE__);
    }
    if (rows >= 2u && rows <= 8u) {
        const dim3 grid((lin.out_dim + 7u) / 8u, 1u);
        linear_bf16_multirow_kernel<<<grid, 256u, 0, stream>>>(
            x_bf16, static_cast<const std::uint16_t*>(lin.weight), y_bf16, nullptr, rows, lin.out_dim,
            lin.in_dim);
        return hip_check(hipGetLastError(), "linear_bf16_multirow_kernel", __FILE__, __LINE__);
    }
    const dim3 grid((lin.out_dim + 7u) / 8u, rows);
    linear_bf16_vec_kernel<<<grid, 256u, 0, stream>>>(
        x_bf16, static_cast<const std::uint16_t*>(lin.weight), y_bf16, nullptr, rows, lin.out_dim,
        lin.in_dim);
    return hip_check(hipGetLastError(), "linear_bf16_vec_kernel", __FILE__, __LINE__);
}

Status launch_linear_bf16_to_f32(const std::uint16_t* x_bf16, const std::uint16_t* w_bf16,
                                 float* y_f32, std::uint32_t rows, std::uint32_t out_dim,
                                 std::uint32_t in_dim, hipStream_t stream) {
    if (rows == 0u || out_dim == 0u || in_dim == 0u) return Status::make_ok();
    if (rows >= 16u && (out_dim & 15u) == 0u && (in_dim & 31u) == 0u) {
        const std::uint32_t m_tiles = (rows + 63u) >> 6;
        const std::uint32_t n_tiles = (out_dim + 31u) >> 5;
        const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 4u));
        linear_bf16_wmma_tiled_kernel<false, 1><<<grid, 128u, 0, stream>>>(
            x_bf16, w_bf16, nullptr, nullptr, y_f32, nullptr, rows, out_dim, in_dim);
        return hip_check(hipGetLastError(), "linear_bf16_wmma_tiled_kernel_f32", __FILE__, __LINE__);
    }
    if (rows >= 2u && rows <= 8u) {
        const dim3 grid((out_dim + 7u) / 8u, 1u);
        linear_bf16_multirow_kernel<<<grid, 256u, 0, stream>>>(
            x_bf16, w_bf16, nullptr, y_f32, rows, out_dim, in_dim);
        return hip_check(hipGetLastError(), "linear_bf16_multirow_kernel_f32", __FILE__, __LINE__);
    }
    const dim3 grid((out_dim + 7u) / 8u, rows);
    linear_bf16_vec_kernel<<<grid, 256u, 0, stream>>>(x_bf16, w_bf16, nullptr, y_f32, rows, out_dim, in_dim);
    return hip_check(hipGetLastError(), "linear_bf16_vec_kernel_f32", __FILE__, __LINE__);
}

Status launch_linear_int8_w32_to_f32(const std::uint16_t* x_bf16, const std::int8_t* w_codes,
                                     const std::uint16_t* w_scales_f16, float* y_f32,
                                     std::uint32_t rows, std::uint32_t out_dim,
                                     std::uint32_t in_dim, hipStream_t stream) {
    if ((in_dim & 31u) != 0u) {
        return Status::invalid_argument("deepseek41: in_dim must be a multiple of 32 for int8 head",
                                        __FILE__, __LINE__);
    }
    if (rows == 0u || out_dim == 0u) return Status::make_ok();
    const dim3 grid((out_dim + 7u) / 8u, (rows + 7u) / 8u);
    linear_int8_w32_multirow_kernel<<<grid, 256u, 0, stream>>>(
        x_bf16, w_codes, w_scales_f16, y_f32, rows, out_dim, in_dim);
    return hip_check(hipGetLastError(), "linear_int8_w32_multirow_kernel", __FILE__, __LINE__);
}

Status launch_linear_bf16_w_f32_to_f32(const std::uint16_t* x_bf16, const float* w_f32,
                                       float* y_f32, std::uint32_t rows, std::uint32_t out_dim,
                                       std::uint32_t in_dim, hipStream_t stream) {
    if (rows == 0u || out_dim == 0u || in_dim == 0u) return Status::make_ok();
    if (rows >= 16u && (out_dim & 15u) == 0u && (in_dim & 31u) == 0u) {
        const std::uint32_t m_tiles = (rows + 63u) >> 6;
        const std::uint32_t n_tiles = (out_dim + 31u) >> 5;
        const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 4u));
        linear_bf16_wmma_tiled_kernel<true, 1><<<grid, 128u, 0, stream>>>(
            x_bf16, w_f32, nullptr, nullptr, y_f32, nullptr, rows, out_dim, in_dim);
        return hip_check(hipGetLastError(), "linear_bf16_wmma_tiled_w_f32", __FILE__, __LINE__);
    }
    const dim3 grid((out_dim + 7u) / 8u, rows);
    linear_bf16_w_f32_kernel<<<grid, 256u, 0, stream>>>(x_bf16, w_f32, y_f32, rows, out_dim, in_dim);
    return hip_check(hipGetLastError(), "linear_bf16_w_f32_kernel", __FILE__, __LINE__);
}

Status launch_grouped_wo_a(const DevLinear& wo_a, const std::uint16_t* o_bf16,
                           std::uint8_t* scratch_fp8, std::uint8_t* scratch_scale,
                           std::uint16_t* y_bf16, std::uint32_t rows, std::uint32_t o_groups,
                           std::uint32_t o_lora_rank, std::uint32_t group_in_dim,
                           hipStream_t stream) {
    const std::uint32_t out_total = o_groups * o_lora_rank;
    if (rows == 0u || out_total == 0u || group_in_dim == 0u) return Status::make_ok();
    if (wo_a.dtype == TensorDType::F8_E4M3) {
        Status st = launch_act_quant_fp8_32(o_bf16, scratch_fp8, scratch_scale, rows,
                                            o_groups * group_in_dim, stream);
        if (!st.ok()) return st;
        if (rows >= 128u && (o_lora_rank & 127u) == 0u && (group_in_dim & 63u) == 0u) {
            const std::uint32_t m_tiles = (rows + 127u) >> 7;
            const std::uint32_t n_tiles = (out_total + 127u) >> 7;
            const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 8u));
            fp8_32_wmma_tiled_kernel<128u, 128u, true><<<grid, 256u, 0, stream>>>(
                scratch_fp8, scratch_scale, static_cast<const std::uint8_t*>(wo_a.weight), wo_a.scale,
                y_bf16, rows, out_total, group_in_dim, o_groups, o_lora_rank);
            return hip_check(hipGetLastError(), "grouped_wo_a_fp8_wmma_tiled_128", __FILE__, __LINE__);
        }
        if (rows >= 32u && (o_lora_rank & 63u) == 0u && (group_in_dim & 63u) == 0u) {
            const std::uint32_t m_tiles = (rows + 63u) >> 6;
            const std::uint32_t n_tiles = (out_total + 63u) >> 6;
            const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 4u));
            fp8_32_wmma_tiled_kernel<64u, 64u, true><<<grid, 128u, 0, stream>>>(
                scratch_fp8, scratch_scale, static_cast<const std::uint8_t*>(wo_a.weight), wo_a.scale,
                y_bf16, rows, out_total, group_in_dim, o_groups, o_lora_rank);
            return hip_check(hipGetLastError(), "grouped_wo_a_fp8_wmma_tiled_64", __FILE__, __LINE__);
        }
        if (rows >= 9u && (o_lora_rank & 15u) == 0u) {
            const dim3 grid((out_total + 63u) / 64u, (rows + 15u) / 16u);
            grouped_wo_a_fp8_wmma_kernel<<<grid, 128u, 0, stream>>>(
                scratch_fp8, scratch_scale, static_cast<const std::uint8_t*>(wo_a.weight), wo_a.scale,
                y_bf16, rows, o_groups, o_lora_rank, group_in_dim);
            return hip_check(hipGetLastError(), "grouped_wo_a_fp8_wmma_kernel", __FILE__, __LINE__);
        }
        if (rows >= 2u && rows <= 8u) {
            const dim3 grid((out_total + 31u) / 32u, 1u);
            grouped_wo_a_fp8_dot4_multirow_kernel<<<grid, 256u, 0, stream>>>(
                scratch_fp8, scratch_scale, static_cast<const std::uint8_t*>(wo_a.weight), wo_a.scale,
                y_bf16, rows, o_groups, o_lora_rank, group_in_dim);
            return hip_check(hipGetLastError(), "grouped_wo_a_fp8_dot4_multirow_kernel", __FILE__, __LINE__);
        }
        const dim3 grid((out_total + 31u) / 32u, rows);
        grouped_wo_a_fp8_dot4_kernel<<<grid, 256u, 0, stream>>>(
            scratch_fp8, scratch_scale, static_cast<const std::uint8_t*>(wo_a.weight), wo_a.scale,
            y_bf16, rows, o_groups, o_lora_rank, group_in_dim);
        return hip_check(hipGetLastError(), "grouped_wo_a_fp8_dot4_kernel", __FILE__, __LINE__);
    }
    const dim3 grid((out_total + 7u) / 8u, rows);
    grouped_wo_a_bf16_kernel<<<grid, 256u, 0, stream>>>(
        o_bf16, static_cast<const std::uint16_t*>(wo_a.weight), y_bf16, rows, o_groups, o_lora_rank,
        group_in_dim);
    return hip_check(hipGetLastError(), "grouped_wo_a_bf16_kernel", __FILE__, __LINE__);
}

Status launch_rope_tail(std::uint16_t* x, std::uint32_t rows, std::uint32_t heads,
                        std::uint32_t head_dim, std::uint32_t rope_dim, std::uint32_t pos_base,
                        std::uint32_t pos_stride, bool inverse, const RopeParams& rp,
                        hipStream_t stream, const std::uint32_t* d_pos,
                        std::uint32_t comp_ratio) {
    const bool use_yarn = rp.yarn_orig_len > 0u && rp.yarn_factor > 1.0f;
    float yarn_low = 0.0f;
    float yarn_high = static_cast<float>(rope_dim - 1u);
    if (use_yarn) {
        auto corr = [&](float rot) {
            return static_cast<float>(rope_dim) *
                   std::log(static_cast<float>(rp.yarn_orig_len) / (rot * 2.0f * 3.14159265358979323846f)) /
                   (2.0f * std::log(rp.theta));
        };
        yarn_low = std::max(std::floor(corr(rp.yarn_beta_fast)), 0.0f);
        yarn_high = std::min(std::ceil(corr(rp.yarn_beta_slow)), static_cast<float>(rope_dim - 1u));
    }
    const std::uint32_t half_r = rope_dim >> 1;
    if (rows == 0u || heads == 0u || half_r == 0u) return Status::make_ok();
    if (half_r <= 64u) {
        RopeFreq64 tbl{};
        const double theta_d = static_cast<double>(rp.theta);
        const double factor_d = static_cast<double>(rp.yarn_factor);
        const double denom =
            std::fmax(static_cast<double>(yarn_high) - static_cast<double>(yarn_low), 1e-3);
        for (std::uint32_t p = 0u; p < half_r; ++p) {
            double freq = 1.0 / std::pow(theta_d, static_cast<double>(2u * p) / static_cast<double>(rope_dim));
            if (use_yarn) {
                double ramp = (static_cast<double>(p) - static_cast<double>(yarn_low)) / denom;
                if (ramp < 0.0) ramp = 0.0;
                if (ramp > 1.0) ramp = 1.0;
                const double smooth = 1.0 - ramp;
                freq = (freq / factor_d) * (1.0 - smooth) + freq * smooth;
            }
            tbl.freq[p] = freq;
        }
        rope_tail_fast_kernel<<<rows, 256u, 0, stream>>>(x, rows, heads, head_dim, rope_dim, pos_base,
                                                         pos_stride, inverse, tbl, d_pos, comp_ratio);
        return hip_check(hipGetLastError(), "rope_tail_fast_kernel", __FILE__, __LINE__);
    }
    const std::uint32_t total_pairs = heads * half_r;
    const dim3 grid((total_pairs + 255u) / 256u, rows);
    rope_tail_kernel<<<grid, 256u, 0, stream>>>(x, rows, heads, head_dim, rope_dim, pos_base,
                                                pos_stride, inverse, rp.theta, rp.yarn_factor,
                                                yarn_low, yarn_high, use_yarn, d_pos, comp_ratio);
    return hip_check(hipGetLastError(), "rope_tail_kernel", __FILE__, __LINE__);
}

Status launch_compressor_pool_r2(const float* kv_in, const float* score_in, float* kv_state,
                                 float* score_state, const std::uint16_t* norm_w,
                                 std::uint16_t* latent_out, std::uint32_t tokens,
                                 std::uint32_t start_pos, std::uint32_t head_dim, float eps,
                                 hipStream_t stream, const std::uint32_t* d_pos) {
    const std::uint32_t n_comp =
        (d_pos != nullptr) ? 1u : ((start_pos + tokens) / 2u - start_pos / 2u);
    const std::uint32_t blocks = (d_pos != nullptr) ? 2u : (n_comp + 1u);
    const bool kernel_updates_state = (d_pos != nullptr) || (n_comp == 0u);
    compressor_pool_r2_kernel<<<blocks, 256u, 0, stream>>>(
        kv_in, score_in, kv_state, score_state, norm_w, latent_out, tokens, start_pos, head_dim,
        eps, d_pos, kernel_updates_state);
    Status st = hip_check(hipGetLastError(), "compressor_pool_r2_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (d_pos == nullptr && n_comp > 0u && ((start_pos + tokens) & 1u) != 0u) {
        const std::size_t off = static_cast<std::size_t>(tokens - 1u) * head_dim;
        st = hip_check(hipMemcpyAsync(kv_state, kv_in + off,
                                      static_cast<std::size_t>(head_dim) * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream),
                       "hipMemcpyAsync(comp_kv_state)", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = hip_check(hipMemcpyAsync(score_state, score_in + off,
                                      static_cast<std::size_t>(head_dim) * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream),
                       "hipMemcpyAsync(comp_sc_state)", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status launch_store_comp_slice_decode(const std::uint16_t* src, std::uint16_t* cache,
                                      const std::uint32_t* d_pos, std::uint32_t ratio,
                                      std::uint32_t dim, hipStream_t stream) {
    const std::uint32_t blocks = (dim + 255u) / 256u;
    store_comp_slice_decode_kernel<<<blocks, 256u, 0, stream>>>(src, cache, d_pos, ratio, dim);
    return hip_check(hipGetLastError(), "store_comp_slice_decode_kernel", __FILE__, __LINE__);
}

Status launch_index_score(const std::uint16_t* q, const void* k_cache, bool k_is_fp4,
                          std::uint32_t k_row_bytes, const std::uint16_t* weights,
                          const std::uint32_t* cand_bits, std::uint32_t cand_block_size,
                          std::uint32_t cand_words_stride, float* scores_out,
                          std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t ratio,
                          std::uint32_t comp_len, std::uint32_t index_heads,
                          std::uint32_t index_head_dim, hipStream_t stream,
                          const std::uint32_t* d_pos, bool opt_shared_k,
                          bool opt_small, bool opt_prefill_all_widths) {
    if (tokens == 0u || comp_len == 0u) return Status::make_ok();
    const bool q_aligned = (reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u;
    const bool k_aligned =
        ((reinterpret_cast<std::uintptr_t>(k_cache) & (k_is_fp4 ? 3u : 15u)) == 0u) &&
        (!k_is_fp4 || (k_row_bytes & 3u) == 0u);
    if (opt_small && tokens <= 8u && index_heads == 32u && index_head_dim == 128u &&
        (cand_bits == nullptr || cand_block_size > 0u) && q_aligned && k_aligned) {
        if (tokens == 1u) {
            const std::uint32_t raw_blks = (comp_len + 127u) / 128u;
            const std::uint32_t cap = (d_pos != nullptr) ? 256u : 512u;
            const std::uint32_t gx = (raw_blks < cap) ? raw_blks : cap;
            const dim3 grid(gx > 0u ? gx : 1u, 1u);
            if (k_is_fp4) {
                index_score_small_wmma_1t_kernel<true><<<grid, 256u, 0, stream>>>(
                    q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size,
                    scores_out, start_pos, ratio, comp_len, index_heads, index_head_dim, d_pos);
            } else {
                index_score_small_wmma_1t_kernel<false><<<grid, 256u, 0, stream>>>(
                    q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size,
                    scores_out, start_pos, ratio, comp_len, index_heads, index_head_dim, d_pos);
            }
            return hip_check(hipGetLastError(), "index_score_small_wmma_1t_kernel", __FILE__, __LINE__);
        }
        if (d_pos == nullptr) {
            const dim3 grid((comp_len + 127u) / 128u, 1u);
            if (k_is_fp4) {
                index_score_wmma_shared_k_kernel<true><<<grid, 256u, 0, stream>>>(
                    q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size, cand_words_stride,
                    scores_out, tokens, start_pos, ratio, comp_len, index_heads, index_head_dim);
            } else {
                index_score_wmma_shared_k_kernel<false><<<grid, 256u, 0, stream>>>(
                    q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size, cand_words_stride,
                    scores_out, tokens, start_pos, ratio, comp_len, index_heads, index_head_dim);
            }
            return hip_check(hipGetLastError(), "index_score_small_shared_k_kernel", __FILE__, __LINE__);
        }
    }
    if (((tokens >= 16u) || (opt_prefill_all_widths && opt_shared_k && tokens >= 1u)) &&
        d_pos == nullptr && index_heads == 32u && index_head_dim == 128u &&
        (cand_bits == nullptr || cand_block_size > 0u) && q_aligned && k_aligned) {
        const dim3 grid((comp_len + 127u) / 128u, (tokens + 7u) / 8u);
        if (opt_shared_k) {
            if (k_is_fp4) {
                index_score_wmma_shared_k_kernel<true><<<grid, 256u, 0, stream>>>(
                    q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size, cand_words_stride,
                    scores_out, tokens, start_pos, ratio, comp_len, index_heads, index_head_dim);
            } else {
                index_score_wmma_shared_k_kernel<false><<<grid, 256u, 0, stream>>>(
                    q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size, cand_words_stride,
                    scores_out, tokens, start_pos, ratio, comp_len, index_heads, index_head_dim);
            }
            return hip_check(hipGetLastError(), "index_score_wmma_shared_k_kernel", __FILE__, __LINE__);
        }
        if (k_is_fp4) {
            index_score_wmma_kernel<true><<<grid, 256u, 0, stream>>>(
                q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size, cand_words_stride,
                scores_out, tokens, start_pos, ratio, comp_len, index_heads, index_head_dim);
        } else {
            index_score_wmma_kernel<false><<<grid, 256u, 0, stream>>>(
                q, k_cache, k_row_bytes, weights, cand_bits, cand_block_size, cand_words_stride,
                scores_out, tokens, start_pos, ratio, comp_len, index_heads, index_head_dim);
        }
        return hip_check(hipGetLastError(), "index_score_wmma_kernel", __FILE__, __LINE__);
    }
    const std::uint32_t raw_blocks = (comp_len + 7u) / 8u;
    const std::uint32_t cap = (d_pos != nullptr) ? 512u : 4096u;
    const std::uint32_t gx = (raw_blocks < cap) ? raw_blocks : cap;
    const dim3 grid(gx > 0u ? gx : 1u, tokens);
    index_score_kernel<<<grid, 256u, 0, stream>>>(q, k_cache, k_is_fp4, k_row_bytes, weights,
                                                  cand_bits, cand_block_size, cand_words_stride,
                                                  scores_out, tokens, start_pos, ratio, comp_len,
                                                  index_heads, index_head_dim, d_pos);
    return hip_check(hipGetLastError(), "index_score_kernel", __FILE__, __LINE__);
}

Status launch_select_candidate_blocks(const float* scores, std::uint32_t* cand_bits_out,
                                      std::uint32_t cand_words_stride, std::uint32_t tokens,
                                      std::uint32_t start_pos, std::uint32_t ratio,
                                      std::uint32_t comp_len, std::uint32_t block_size,
                                      std::uint32_t topk_blocks, hipStream_t stream,
                                      const std::uint32_t* d_pos) {
    if (tokens == 0u || comp_len == 0u) return Status::make_ok();
    select_candidate_blocks_fast_kernel<<<tokens, kSelThreads, 0, stream>>>(
        scores, cand_bits_out, cand_words_stride, tokens, start_pos, ratio, comp_len, block_size,
        topk_blocks, d_pos);
    return hip_check(hipGetLastError(), "select_candidate_blocks_fast_kernel", __FILE__, __LINE__);
}

Status launch_index_topk(const float* scores, std::int32_t* topk_out, std::uint32_t tokens,
                         std::uint32_t start_pos, std::uint32_t ratio, std::uint32_t comp_len,
                         std::uint32_t topk, std::uint32_t offset, hipStream_t stream,
                         const std::uint32_t* d_pos, bool opt_vec) {
    if (tokens == 0u || comp_len == 0u) return Status::make_ok();
    if (opt_vec) {
        index_topk_vec_kernel<<<tokens, kSelThreads, 0, stream>>>(
            scores, topk_out, tokens, start_pos, ratio, comp_len, topk, offset, d_pos);
        return hip_check(hipGetLastError(), "index_topk_vec_kernel", __FILE__, __LINE__);
    }
    index_topk_fast_kernel<<<tokens, kSelThreads, 0, stream>>>(
        scores, topk_out, tokens, start_pos, ratio, comp_len, topk, offset, d_pos);
    return hip_check(hipGetLastError(), "index_topk_fast_kernel", __FILE__, __LINE__);
}

Status launch_window_kv_store(const std::uint16_t* kv_in, std::uint16_t* win_cache,
                              std::uint32_t tokens, std::uint32_t start_pos,
                              std::uint32_t window_size, std::uint32_t head_dim,
                              hipStream_t stream, const std::uint32_t* d_pos) {
    const dim3 grid((head_dim + 255u) / 256u, tokens);
    window_kv_store_kernel<<<grid, 256u, 0, stream>>>(kv_in, win_cache, tokens, start_pos,
                                                      window_size, head_dim, d_pos);
    return hip_check(hipGetLastError(), "window_kv_store_kernel", __FILE__, __LINE__);
}

Status launch_window_kv_store_bytes(const std::uint8_t* kv_in, std::uint8_t* win_cache,
                                    std::uint32_t tokens, std::uint32_t start_pos,
                                    std::uint32_t window_size, std::uint32_t row_bytes,
                                    hipStream_t stream, const std::uint32_t* d_pos) {
    const dim3 grid((row_bytes + 255u) / 256u, tokens);
    window_kv_store_bytes_kernel<<<grid, 256u, 0, stream>>>(kv_in, win_cache, tokens, start_pos,
                                                            window_size, row_bytes, d_pos);
    return hip_check(hipGetLastError(), "window_kv_store_bytes_kernel", __FILE__, __LINE__);
}

Status launch_sparse_attn(const std::uint16_t* q, const std::uint16_t* win_kv,
                          const std::uint16_t* comp_kv, const float* attn_sink,
                          const std::int32_t* comp_topk_idxs, std::uint16_t* o_out,
                          std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t window_size,
                          std::uint32_t win_buf_len, bool prefill_direct_win,
                          std::uint32_t comp_topk, std::uint32_t comp_offset,
                          std::uint32_t n_heads, std::uint32_t head_dim, hipStream_t stream,
                          const std::uint32_t* d_pos, std::uint32_t comp_ratio,
                          const std::uint16_t* cur_kv, bool bidir_cur) {
    const dim3 grid(n_heads, tokens);
    if (head_dim == 512u) {
        sparse_attn_wave_512_kernel<<<grid, 32u, 0, stream>>>(
            q, win_kv, comp_kv, attn_sink, comp_topk_idxs, o_out, tokens, start_pos, window_size,
            win_buf_len, prefill_direct_win, comp_topk, comp_offset, n_heads, d_pos, comp_ratio,
            cur_kv, bidir_cur);
        return hip_check(hipGetLastError(), "sparse_attn_wave_512_kernel", __FILE__, __LINE__);
    }
    sparse_attn_kernel<<<grid, 256u, 0, stream>>>(
        q, win_kv, comp_kv, attn_sink, comp_topk_idxs, o_out, tokens, start_pos, window_size,
        win_buf_len, prefill_direct_win, comp_topk, comp_offset, n_heads, head_dim, d_pos,
        comp_ratio, cur_kv, bidir_cur);
    return hip_check(hipGetLastError(), "sparse_attn_kernel", __FILE__, __LINE__);
}

Status launch_sparse_attn_v41(const std::uint16_t* q, const std::uint8_t* win_kv,
                              std::uint32_t win_row_bytes, const std::uint8_t* comp_kv,
                              std::uint32_t comp_row_bytes, const float* attn_sink,
                              const std::int32_t* comp_topk_idxs, std::uint16_t* o_out,
                              std::uint32_t tokens, std::uint32_t start_pos,
                              std::uint32_t window_size, std::uint32_t win_buf_len,
                              bool prefill_direct_win, std::uint32_t comp_topk,
                              std::uint32_t comp_offset, std::uint32_t n_heads,
                              std::uint32_t head_dim, hipStream_t stream,
                              const std::uint32_t* d_pos, std::uint32_t comp_ratio,
                              const std::uint8_t* cur_kv, bool bidir_cur,
                              bool opt_kv_share, float* split_out,
                              float* split_ml) {
    if (tokens == 0u || n_heads == 0u) return Status::make_ok();
    const bool wmma_aligned =
        ((reinterpret_cast<std::uintptr_t>(q) | reinterpret_cast<std::uintptr_t>(o_out) |
          reinterpret_cast<std::uintptr_t>(win_kv)) &
         15u) == 0u &&
        (win_row_bytes & 15u) == 0u &&
        (cur_kv == nullptr || (reinterpret_cast<std::uintptr_t>(cur_kv) & 15u) == 0u) &&
        (comp_kv == nullptr ||
         ((reinterpret_cast<std::uintptr_t>(comp_kv) & 15u) == 0u && (comp_row_bytes & 15u) == 0u));
    if (opt_kv_share && head_dim == 512u && tokens <= 8u && !bidir_cur &&
        (n_heads & 3u) == 0u && wmma_aligned) {
        if (tokens <= 4u && split_out != nullptr && split_ml != nullptr && !prefill_direct_win) {
            if (tokens == 1u) {
                const dim3 grid(n_heads >> 2, 1u, 16u);
                sparse_attn_v41_kvshare_split_kernel<4, 16><<<grid, 128u, 0, stream>>>(
                    q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, comp_topk_idxs,
                    split_out, split_ml, tokens, start_pos, window_size, win_buf_len,
                    prefill_direct_win, comp_topk, comp_offset, n_heads, d_pos, comp_ratio,
                    cur_kv, bidir_cur);
                Status st = hip_check(hipGetLastError(), "sparse_attn_v41_kvshare_split16", __FILE__, __LINE__);
                if (!st.ok()) return st;
                sparse_attn_v41_split_reduce_kernel<16><<<dim3(n_heads, 1u), 128u, 0, stream>>>(
                    split_out, split_ml, attn_sink, o_out, n_heads);
                return hip_check(hipGetLastError(), "sparse_attn_v41_split_reduce16", __FILE__, __LINE__);
            }
            if (tokens == 2u) {
                const dim3 grid(n_heads >> 2, 2u, 8u);
                sparse_attn_v41_kvshare_split_kernel<4, 8><<<grid, 128u, 0, stream>>>(
                    q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, comp_topk_idxs,
                    split_out, split_ml, tokens, start_pos, window_size, win_buf_len,
                    prefill_direct_win, comp_topk, comp_offset, n_heads, d_pos, comp_ratio,
                    cur_kv, bidir_cur);
                Status st = hip_check(hipGetLastError(), "sparse_attn_v41_kvshare_split8", __FILE__, __LINE__);
                if (!st.ok()) return st;
                sparse_attn_v41_split_reduce_kernel<8><<<dim3(n_heads, 2u), 128u, 0, stream>>>(
                    split_out, split_ml, attn_sink, o_out, n_heads);
                return hip_check(hipGetLastError(), "sparse_attn_v41_split_reduce8", __FILE__, __LINE__);
            }
            const dim3 grid(n_heads >> 2, tokens, 4u);
            sparse_attn_v41_kvshare_split_kernel<4, 4><<<grid, 128u, 0, stream>>>(
                q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, comp_topk_idxs,
                split_out, split_ml, tokens, start_pos, window_size, win_buf_len,
                prefill_direct_win, comp_topk, comp_offset, n_heads, d_pos, comp_ratio,
                cur_kv, bidir_cur);
            Status st = hip_check(hipGetLastError(), "sparse_attn_v41_kvshare_split4", __FILE__, __LINE__);
            if (!st.ok()) return st;
            sparse_attn_v41_split_reduce_kernel<4><<<dim3(n_heads, tokens), 128u, 0, stream>>>(
                split_out, split_ml, attn_sink, o_out, n_heads);
            return hip_check(hipGetLastError(), "sparse_attn_v41_split_reduce4", __FILE__, __LINE__);
        }
        const dim3 grid(n_heads >> 2, tokens);
        sparse_attn_v41_kvshare_kernel<4><<<grid, 128u, 0, stream>>>(
            q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, attn_sink, comp_topk_idxs, o_out,
            tokens, start_pos, window_size, win_buf_len, prefill_direct_win, comp_topk, comp_offset,
            n_heads, d_pos, comp_ratio, cur_kv, bidir_cur);
        return hip_check(hipGetLastError(), "sparse_attn_v41_kvshare_kernel", __FILE__, __LINE__);
    }
    if (head_dim == 512u && tokens >= 16u && d_pos == nullptr && !bidir_cur &&
        (n_heads & 15u) == 0u && window_size <= 1024u && comp_topk <= 2048u && wmma_aligned) {
        const std::uint32_t max_win_pad = (window_size + 15u) & ~15u;
        const bool has_comp = (comp_kv != nullptr && comp_topk_idxs != nullptr && comp_topk > 0u);
        const std::uint32_t max_comp_pad = has_comp ? ((comp_topk + 15u) & ~15u) : 0u;
        const std::uint32_t max_n_pad = max_win_pad + max_comp_pad;
        const std::uint32_t max_tiles = max_n_pad >> 4;
        const std::size_t vmask_off = static_cast<std::size_t>(max_n_pad) * sizeof(const std::uint8_t*);
        const std::size_t sbuf_off =
            (vmask_off + static_cast<std::size_t>(max_tiles) * sizeof(std::uint32_t) + 15u) &
            ~static_cast<std::size_t>(15u);
        const std::size_t lds_bytes = sbuf_off + 2u * 4u * 64u * sizeof(float4) + 4u * 16u * 272u;
        if (lds_bytes <= 65536u) {
            const dim3 grid(n_heads >> 4, tokens);
            sparse_attn_v41_wmma_kernel<<<grid, 128u, lds_bytes, stream>>>(
                q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, attn_sink, comp_topk_idxs, o_out,
                tokens, start_pos, window_size, win_buf_len, prefill_direct_win, comp_topk,
                comp_offset, n_heads, cur_kv, max_win_pad, max_comp_pad);
            return hip_check(hipGetLastError(), "sparse_attn_v41_wmma_kernel", __FILE__, __LINE__);
        }
    }
    const dim3 grid(n_heads, tokens);
    if (head_dim == 512u) {
        sparse_attn_wave_512_v41_kernel<<<grid, 32u, 0, stream>>>(
            q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, attn_sink, comp_topk_idxs, o_out,
            tokens, start_pos, window_size, win_buf_len, prefill_direct_win, comp_topk, comp_offset,
            n_heads, d_pos, comp_ratio, cur_kv, bidir_cur);
        return hip_check(hipGetLastError(), "sparse_attn_wave_512_v41_kernel", __FILE__, __LINE__);
    }
    sparse_attn_v41_kernel<<<grid, 256u, 0, stream>>>(
        q, win_kv, win_row_bytes, comp_kv, comp_row_bytes, attn_sink, comp_topk_idxs, o_out,
        tokens, start_pos, window_size, win_buf_len, prefill_direct_win, comp_topk, comp_offset,
        n_heads, head_dim, d_pos, comp_ratio, cur_kv, bidir_cur);
    return hip_check(hipGetLastError(), "sparse_attn_v41_kernel", __FILE__, __LINE__);
}

Status launch_moe_router(const std::uint16_t* x, const void* gate_w, TensorDType gate_dtype,
                         const float* gate_bias, float* scratch_scores, std::int32_t* topk_ids,
                         float* topk_weights, std::uint32_t tokens, std::uint32_t hidden_size,
                         std::uint32_t n_experts, std::uint32_t top_k, bool norm_topk,
                         float route_scale, hipStream_t stream) {
    if (tokens == 0u || n_experts == 0u) return Status::make_ok();
    const bool is_f32 = (gate_dtype == TensorDType::F32);
    float* raw_out = scratch_scores;
    float* biased_out = scratch_scores + static_cast<std::size_t>(tokens) * n_experts;
    if (tokens >= 16u && (n_experts & 15u) == 0u && (hidden_size & 31u) == 0u) {
        const std::uint32_t m_tiles = (tokens + 63u) >> 6;
        const std::uint32_t n_tiles = (n_experts + 31u) >> 5;
        const dim3 grid(m_tiles, r4d_cliff_rows(n_tiles, m_tiles, 4u));
        if (is_f32) {
            linear_bf16_wmma_tiled_kernel<true, 2><<<grid, 128u, 0, stream>>>(
                x, gate_w, gate_bias, nullptr, raw_out, biased_out, tokens, n_experts, hidden_size);
        } else {
            linear_bf16_wmma_tiled_kernel<false, 2><<<grid, 128u, 0, stream>>>(
                x, gate_w, gate_bias, nullptr, raw_out, biased_out, tokens, n_experts, hidden_size);
        }
        Status st = hip_check(hipGetLastError(), "moe_router_wmma_scores_kernel", __FILE__, __LINE__);
        if (!st.ok()) return st;
    } else {
        const dim3 grid((n_experts + 7u) / 8u, tokens);
        moe_router_scores_kernel<<<grid, 256u, 0, stream>>>(
            x, gate_w, is_f32, gate_bias, raw_out, biased_out, tokens, hidden_size, n_experts);
        Status st = hip_check(hipGetLastError(), "moe_router_scores_kernel", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    moe_router_topk_kernel<<<tokens, 32u, 0, stream>>>(
        raw_out, biased_out, topk_ids, topk_weights, tokens, n_experts, top_k, norm_topk, route_scale);
    return hip_check(hipGetLastError(), "moe_router_topk_kernel", __FILE__, __LINE__);
}

Status launch_swiglu_clamped(const std::uint16_t* gate, const std::uint16_t* up,
                             std::uint16_t* out, std::uint32_t rows, std::uint32_t inter_size,
                             float limit, float scale, hipStream_t stream) {
    const std::uint32_t total = rows * inter_size;
    const std::uint32_t blocks = (total + 255u) / 256u;
    swiglu_clamped_kernel<<<blocks, 256u, 0, stream>>>(gate, up, out, total, limit, scale);
    return hip_check(hipGetLastError(), "swiglu_clamped_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_linear(const DevMxfp4Matrix& mat, const std::uint8_t* x_fp8,
                           const std::uint8_t* x_scale, std::uint16_t* y_bf16, float* y_f32_accum,
                           std::uint32_t rows, hipStream_t stream) {
    const dim3 grid((mat.out_dim + 15u) / 16u, rows);
    mxfp4_linear_dot4_kernel<<<grid, 256u, 0, stream>>>(x_fp8, x_scale, mat.codes, mat.scales,
                                                        y_bf16, y_f32_accum, rows, mat.out_dim,
                                                        mat.in_dim);
    return hip_check(hipGetLastError(), "mxfp4_linear_dot4_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_gate_up_swiglu_quant(const DevMxfp4Matrix& w1, const DevMxfp4Matrix& w3,
                                         const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
                                         std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
                                         std::uint32_t rows, float limit, float route_weight,
                                         hipStream_t stream) {
    const dim3 grid((w1.out_dim + 31u) / 32u, rows);
    mxfp4_gate_up_swiglu_quant_kernel<<<grid, 256u, 0, stream>>>(
        x_fp8, x_scale, w1.codes, w1.scales, w3.codes, w3.scales, mid_fp8, mid_scale, rows,
        w1.out_dim, w1.in_dim, limit, route_weight);
    return hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_quant_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_experts_batched(const GpuExpertBatch& batch, const std::uint8_t* x_fp8,
                                    const std::uint8_t* x_scale, std::uint8_t* mid_fp8,
                                    std::uint8_t* mid_scale, float* y_f32_accum,
                                    std::uint32_t hidden_size, std::uint32_t inter_size,
                                    float limit, hipStream_t stream) {
    if (batch.count == 0u) return Status::make_ok();
    const dim3 grid_gu((inter_size + 31u) / 32u, batch.count);
    mxfp4_gate_up_swiglu_quant_batch_kernel<<<grid_gu, 256u, 0, stream>>>(
        x_fp8, x_scale, batch, mid_fp8, mid_scale, inter_size, hidden_size, limit);
    Status st = hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_quant_batch_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;
    const std::uint32_t w2_blocks = (hidden_size + 31u) / 32u;
    mxfp4_w2_batch_accum_kernel<<<w2_blocks, 256u, 0, stream>>>(
        mid_fp8, mid_scale, batch, y_f32_accum, hidden_size, inter_size);
    return hip_check(hipGetLastError(), "mxfp4_w2_batch_accum_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_experts_grouped(const GpuExpertGroupBatch& batch, const std::uint8_t* x_fp8,
                                    const std::uint8_t* x_scale, std::uint8_t* mid_fp8,
                                    std::uint8_t* mid_scale, float* y_f32_accum,
                                    std::uint32_t hidden_size, std::uint32_t inter_size,
                                    float limit, hipStream_t stream) {
    if (batch.group_count == 0u) return Status::make_ok();
    const dim3 grid_gu((inter_size + 31u) / 32u, batch.group_count);
    mxfp4_gate_up_swiglu_quant_grouped_kernel<<<grid_gu, 256u, 0, stream>>>(
        x_fp8, x_scale, batch, mid_fp8, mid_scale, inter_size, hidden_size, limit);
    Status st = hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_quant_grouped_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;
    const dim3 grid_w2((hidden_size + 31u) / 32u, batch.group_count);
    mxfp4_w2_grouped_accum_kernel<<<grid_w2, 256u, 0, stream>>>(
        mid_fp8, mid_scale, batch, y_f32_accum, hidden_size, inter_size);
    return hip_check(hipGetLastError(), "mxfp4_w2_grouped_accum_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_experts_grouped_small(const GpuExpertGroupBatch& batch,
                                          const std::uint8_t* x_fp8,
                                          const std::uint8_t* x_scale, std::uint8_t* mid_fp8,
                                          std::uint8_t* mid_scale, float* y_f32_accum,
                                          std::uint32_t hidden_size, std::uint32_t inter_size,
                                          float limit, hipStream_t stream) {
    if (batch.group_count == 0u) return Status::make_ok();
    std::uint32_t max_t = 0u;
    for (std::uint32_t i = 0u; i < batch.group_count; ++i) {
        if (batch.groups[i].tok_cnt > max_t) max_t = batch.groups[i].tok_cnt;
    }
    if (max_t == 0u) return Status::make_ok();
    const dim3 grid_gu((inter_size + 31u) / 32u, batch.group_count);
    const dim3 grid_w2((hidden_size + 31u) / 32u, batch.group_count);
    auto run_t = [&](auto tag) -> Status {
        constexpr std::uint32_t MaxT = decltype(tag)::value;
        mxfp4_gate_up_swiglu_quant_grouped_t_kernel<MaxT><<<grid_gu, 256u, 0, stream>>>(
            x_fp8, x_scale, batch, mid_fp8, mid_scale, inter_size, hidden_size, limit);
        Status st = hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_quant_grouped_t_kernel",
                              __FILE__, __LINE__);
        if (!st.ok()) return st;
        mxfp4_w2_grouped_accum_t_kernel<MaxT><<<grid_w2, 256u, 0, stream>>>(
            mid_fp8, mid_scale, batch, y_f32_accum, hidden_size, inter_size);
        return hip_check(hipGetLastError(), "mxfp4_w2_grouped_accum_t_kernel",
                         __FILE__, __LINE__);
    };
    if (max_t == 1u) return run_t(std::integral_constant<std::uint32_t, 1u>{});
    if (max_t == 2u) return run_t(std::integral_constant<std::uint32_t, 2u>{});
    if (max_t <= 4u) return run_t(std::integral_constant<std::uint32_t, 4u>{});
    if (max_t <= 8u) return run_t(std::integral_constant<std::uint32_t, 8u>{});
    return launch_mxfp4_experts_grouped(batch, x_fp8, x_scale, mid_fp8, mid_scale,
                                        y_f32_accum, hidden_size, inter_size, limit, stream);
}

__device__ __forceinline__ float decode_e2m1_f32(std::uint8_t q) {
    static constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[q & 7u];
    return (q & 8u) ? -v : v;
}

__device__ __forceinline__ float dot32_mxfp4_bf16(const std::uint16_t* a_ptr,
                                                  const std::uint8_t* w_ptr) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t b = w_ptr[i];
        const float w0 = decode_e2m1_f32(b & 0x0Fu);
        const float w1 = decode_e2m1_f32(b >> 4);
        acc = __builtin_fmaf(bf16_to_f32(a_ptr[i * 2]), w0, acc);
        acc = __builtin_fmaf(bf16_to_f32(a_ptr[i * 2 + 1]), w1, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot32_mxfp4_f32(const float* a_ptr,
                                                 const std::uint8_t* w_ptr) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t b = w_ptr[i];
        const float w0 = decode_e2m1_f32(b & 0x0Fu);
        const float w1 = decode_e2m1_f32(b >> 4);
        acc = __builtin_fmaf(a_ptr[i * 2], w0, acc);
        acc = __builtin_fmaf(a_ptr[i * 2 + 1], w1, acc);
    }
    return acc;
}

__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_highprec_kernel(const std::uint16_t* __restrict__ a_bf16,
                                     const std::uint8_t* __restrict__ a_fp8,
                                     const std::uint8_t* __restrict__ a_scale,
                                     const std::uint8_t* __restrict__ w1_codes,
                                     const std::uint8_t* __restrict__ w1_scales,
                                     const std::uint8_t* __restrict__ w3_codes,
                                     const std::uint8_t* __restrict__ w3_scales,
                                     float* __restrict__ mid_f32,
                                     std::uint8_t* __restrict__ mid_fp8,
                                     std::uint8_t* __restrict__ mid_scale,
                                     std::uint32_t inter_size, std::uint32_t hidden_size,
                                     float limit, float route_weight,
                                     bool use_bf16_x, bool quant_mid_fp8) {
    __shared__ float mid_sh[32];
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size) return;

    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint32_t n0 = base_n + wid * 4u;

    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        if (use_bf16_x) {
            const std::uint16_t* ap = a_bf16 + a_off;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
                const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
                const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
                g[k] = __builtin_fmaf(dot32_mxfp4_bf16(ap, w1_codes + row_c),
                                      decode_e8m0(w1_scales[row_s]), g[k]);
                u[k] = __builtin_fmaf(dot32_mxfp4_bf16(ap, w3_codes + row_c),
                                      decode_e8m0(w3_scales[row_s]), u[k]);
            }
        } else {
            const uint4 a0 = *reinterpret_cast<const uint4*>(a_fp8 + a_off);
            const uint4 a1 = *reinterpret_cast<const uint4*>(a_fp8 + a_off + 16);
            const float sa = decode_e8m0(a_scale[kb]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
                const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
                const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
                g[k] = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, w1_codes + row_c),
                                      sa * decode_e8m0(w1_scales[row_s]), g[k]);
                u[k] = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, w3_codes + row_c),
                                      sa * decode_e8m0(w3_scales[row_s]), u[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        g[k] = wave_sum(g[k]);
        u[k] = wave_sum(u[k]);
    }
    if (lane == 0u) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float gv = bf16_to_f32(f32_to_bf16_rne(g[k]));
            float uv = bf16_to_f32(f32_to_bf16_rne(u[k]));
            if (limit > 0.0f) {
                if (uv > limit) uv = limit;
                if (uv < -limit) uv = -limit;
                if (gv > limit) gv = limit;
            }
            const float sg = gv / (1.0f + expf(-gv));
            const float mv = bf16_to_f32(f32_to_bf16_rne((sg * uv) * route_weight));
            const std::uint32_t col = wid * 4u + static_cast<std::uint32_t>(k);
            mid_sh[col] = mv;
            if (!quant_mid_fp8) {
                mid_f32[base_n + col] = mv;
            }
        }
    }
    if (quant_mid_fp8) {
        __syncthreads();
        if (wid == 0u) {
            const float v = mid_sh[lane];
            float amax = wave_max(fabsf(v));
            amax = __shfl(amax, 0, 32);
            amax = fmaxf(amax, 1e-4f);
            const std::uint8_t sc_u8 = encode_e8m0_ceil(amax, 1.0f / 448.0f);
            mid_fp8[base_n + lane] = encode_e4m3_hw(v * inv_e8m0(sc_u8));
            if (lane == 0u) mid_scale[blk] = sc_u8;
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_w2_highprec_accum_kernel(const float* __restrict__ mid_f32,
                               const std::uint8_t* __restrict__ mid_fp8,
                               const std::uint8_t* __restrict__ mid_scale,
                               const std::uint8_t* __restrict__ w2_codes,
                               const std::uint8_t* __restrict__ w2_scales,
                               float* __restrict__ out_f32_accum,
                               std::uint32_t out_dim, std::uint32_t in_dim,
                               bool quant_mid_fp8) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * 2u;
    if (n0 >= out_dim) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);
    const std::uint8_t* bc0 = w2_codes + static_cast<std::size_t>(n0) * in_half;
    const std::uint8_t* bs0 = w2_scales + static_cast<std::size_t>(n0) * k_blocks;
    const std::uint8_t* bc1 = has1 ? (w2_codes + static_cast<std::size_t>(n1) * in_half) : bc0;
    const std::uint8_t* bs1 = has1 ? (w2_scales + static_cast<std::size_t>(n1) * k_blocks) : bs0;

    float t0 = 0.0f;
    float t1 = 0.0f;
    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        if (quant_mid_fp8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(mid_fp8 + a_off);
            const uint4 a1 = *reinterpret_cast<const uint4*>(mid_fp8 + a_off + 16);
            const float sa = decode_e8m0(mid_scale[kb]);
            t0 = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, bc0 + w_off),
                                sa * decode_e8m0(bs0[kb]), t0);
            if (has1) {
                t1 = __builtin_fmaf(dot32_mxfp4_preloaded(a0, a1, bc1 + w_off),
                                    sa * decode_e8m0(bs1[kb]), t1);
            }
        } else {
            const float* ap = mid_f32 + a_off;
            t0 = __builtin_fmaf(dot32_mxfp4_f32(ap, bc0 + w_off), decode_e8m0(bs0[kb]), t0);
            if (has1) {
                t1 = __builtin_fmaf(dot32_mxfp4_f32(ap, bc1 + w_off), decode_e8m0(bs1[kb]), t1);
            }
        }
    }
    t0 = half_wave_sum(t0);
    if (has1) t1 = half_wave_sum(t1);
    if (sub == 0u) {
        out_f32_accum[n0] += t0;
        if (has1) out_f32_accum[n1] += t1;
    }
}

Status launch_mxfp4_expert_highprec_route(const DevMxfp4Matrix& w1, const DevMxfp4Matrix& w2,
                                          const DevMxfp4Matrix& w3,
                                          const std::uint16_t* x_bf16_row,
                                          const std::uint8_t* x_fp8_row,
                                          const std::uint8_t* x_scale_row,
                                          float* mid_f32, std::uint8_t* mid_fp8,
                                          std::uint8_t* mid_scale, float* y_f32_accum_row,
                                          std::uint32_t hidden_size, std::uint32_t inter_size,
                                          float limit, float route_weight,
                                          std::uint32_t mode, hipStream_t stream) {
    const bool use_bf16_x = (mode == 1u || mode == 2u);
    const bool quant_mid_fp8 = (mode == 2u);
    const dim3 grid_gu((inter_size + 31u) / 32u);
    mxfp4_gate_up_swiglu_highprec_kernel<<<grid_gu, 256u, 0, stream>>>(
        x_bf16_row, x_fp8_row, x_scale_row,
        w1.codes, w1.scales, w3.codes, w3.scales,
        mid_f32, mid_fp8, mid_scale,
        inter_size, hidden_size, limit, route_weight,
        use_bf16_x, quant_mid_fp8);
    Status st = hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_highprec_kernel",
                          __FILE__, __LINE__);
    if (!st.ok()) return st;
    const dim3 grid_w2((hidden_size + 31u) / 32u);
    mxfp4_w2_highprec_accum_kernel<<<grid_w2, 256u, 0, stream>>>(
        mid_f32, mid_fp8, mid_scale,
        w2.codes, w2.scales, y_f32_accum_row,
        hidden_size, inter_size, quant_mid_fp8);
    return hip_check(hipGetLastError(), "mxfp4_w2_highprec_accum_kernel",
                     __FILE__, __LINE__);
}

template <std::uint32_t MaxT>
__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_highprec_grouped_t_kernel(const std::uint16_t* __restrict__ a_bf16,
                                               GpuExpertGroupBatch batch,
                                               float* __restrict__ mid_f32,
                                               std::uint32_t inter_size, std::uint32_t hidden_size,
                                               float limit) {
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t gi = blockIdx.y;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size || gi >= batch.group_count) return;

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint32_t n0 = base_n + wid * 4u;

    float g[MaxT][4];
    float u[MaxT][4];
    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        g[m][0] = g[m][1] = g[m][2] = g[m][3] = 0.0f;
        u[m][0] = u[m][1] = u[m][2] = u[m][3] = 0.0f;
    }

    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
            const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
            const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
            const std::uint8_t* w1_p = grp.w1_codes + row_c;
            const float sw1 = decode_e8m0(grp.w1_scales[row_s]);
            const std::uint8_t* w3_p = grp.w3_codes + row_c;
            const float sw3 = decode_e8m0(grp.w3_scales[row_s]);
            #pragma unroll
            for (std::uint32_t m = 0u; m < MaxT; ++m) {
                if (m < tcnt) {
                    const std::uint16_t* ap =
                        a_bf16 + static_cast<std::size_t>(grp.tok_idx[m]) * hidden_size + a_off;
                    g[m][k] = __builtin_fmaf(dot32_mxfp4_bf16(ap, w1_p), sw1, g[m][k]);
                    u[m][k] = __builtin_fmaf(dot32_mxfp4_bf16(ap, w3_p), sw3, u[m][k]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        if (m < tcnt) {
            const float rw = grp.weights[m];
            const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g[m][k] = wave_sum(g[m][k]);
                u[m][k] = wave_sum(u[m][k]);
            }
            if (lane == 0u) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gv = bf16_to_f32(f32_to_bf16_rne(g[m][k]));
                    float uv = bf16_to_f32(f32_to_bf16_rne(u[m][k]));
                    if (limit > 0.0f) {
                        if (uv > limit) uv = limit;
                        if (uv < -limit) uv = -limit;
                        if (gv > limit) gv = limit;
                    }
                    const float sg = gv / (1.0f + expf(-gv));
                    const float mv = bf16_to_f32(f32_to_bf16_rne((sg * uv) * rw));
                    mid_f32[static_cast<std::size_t>(slot) * inter_size + n0 + static_cast<std::uint32_t>(k)] = mv;
                }
            }
        }
    }
}

template <std::uint32_t MaxT>
__global__ void __launch_bounds__(256)
mxfp4_w2_highprec_grouped_t_kernel(const float* __restrict__ mid_f32,
                                   GpuExpertGroupBatch batch,
                                   float* __restrict__ tmp_route_out,
                                   std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * 2u;
    const std::uint32_t gi = blockIdx.y;
    if (n0 >= out_dim || gi >= batch.group_count) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);
    const std::uint8_t* bc0 = grp.w2_codes + static_cast<std::size_t>(n0) * in_half;
    const std::uint8_t* bs0 = grp.w2_scales + static_cast<std::size_t>(n0) * k_blocks;
    const std::uint8_t* bc1 = has1 ? (grp.w2_codes + static_cast<std::size_t>(n1) * in_half) : bc0;
    const std::uint8_t* bs1 = has1 ? (grp.w2_scales + static_cast<std::size_t>(n1) * k_blocks) : bs0;

    float t0[MaxT];
    float t1[MaxT];
    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        t0[m] = 0.0f;
        t1[m] = 0.0f;
    }

    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        const float sw0 = decode_e8m0(bs0[kb]);
        const float sw1 = has1 ? decode_e8m0(bs1[kb]) : 0.0f;
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
                const float* ap = mid_f32 + static_cast<std::size_t>(slot) * in_dim + a_off;
                t0[m] = __builtin_fmaf(dot32_mxfp4_f32(ap, bc0 + w_off), sw0, t0[m]);
                if (has1) {
                    t1[m] = __builtin_fmaf(dot32_mxfp4_f32(ap, bc1 + w_off), sw1, t1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        if (m < tcnt) {
            t0[m] = half_wave_sum(t0[m]);
            if (has1) t1[m] = half_wave_sum(t1[m]);
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
                float* outp = tmp_route_out + static_cast<std::size_t>(slot) * out_dim;
                outp[n0] = t0[m];
                if (has1) outp[n1] = t1[m];
            }
        }
    }
}

__device__ __forceinline__ std::uint32_t unpack_e2m1_u24_4(std::uint32_t q4) {
    constexpr std::uint32_t kU24PosLo = 0x0F0E0D0Cu;
    constexpr std::uint32_t kU24PosHi = 0x18141210u;
    constexpr std::uint32_t kU24NegLo = 0x090A0B0Cu;
    constexpr std::uint32_t kU24NegHi = 0x00040608u;
    const std::uint32_t mag = q4 & 0x07070707u;
    const std::uint32_t pos = __builtin_amdgcn_perm(kU24PosHi, kU24PosLo, mag);
    const std::uint32_t neg = __builtin_amdgcn_perm(kU24NegHi, kU24NegLo, mag);
    const std::uint32_t mask = ((q4 & 0x08080808u) >> 3u) * 0xFFu;
    return pos ^ ((pos ^ neg) & mask);
}

__device__ __forceinline__ void decode_mxfp4_32_u24(const std::uint8_t* w_ptr,
                                                    std::uint32_t (&ev)[4],
                                                    std::uint32_t (&od)[4]) {
    const uint4 w = *reinterpret_cast<const uint4*>(w_ptr);
    ev[0] = unpack_e2m1_u24_4(w.x & 0x0F0F0F0Fu);
    od[0] = unpack_e2m1_u24_4((w.x >> 4u) & 0x0F0F0F0Fu);
    ev[1] = unpack_e2m1_u24_4(w.y & 0x0F0F0F0Fu);
    od[1] = unpack_e2m1_u24_4((w.y >> 4u) & 0x0F0F0F0Fu);
    ev[2] = unpack_e2m1_u24_4(w.z & 0x0F0F0F0Fu);
    od[2] = unpack_e2m1_u24_4((w.z >> 4u) & 0x0F0F0F0Fu);
    ev[3] = unpack_e2m1_u24_4(w.w & 0x0F0F0F0Fu);
    od[3] = unpack_e2m1_u24_4((w.w >> 4u) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ std::int32_t dot32_u24_i8_decoded(const std::uint32_t (&ev)[4],
                                                             const std::uint32_t (&od)[4],
                                                             uint4 a0, uint4 a1) {
    auto step8 = [](std::uint32_t ew, std::uint32_t ow, std::uint32_t alo, std::uint32_t ahi,
                    std::int32_t acc) -> std::int32_t {
        const std::uint32_t ea = __builtin_amdgcn_perm(ahi, alo, 0x06040200u);
        const std::uint32_t oa = __builtin_amdgcn_perm(ahi, alo, 0x07050301u);
        acc = __builtin_amdgcn_sudot4(false, ew, true, static_cast<std::int32_t>(ea), acc, false);
        acc = __builtin_amdgcn_sudot4(false, ow, true, static_cast<std::int32_t>(oa), acc, false);
        return acc;
    };
    std::int32_t acc = 0;
    acc = step8(ev[0], od[0], a0.x, a0.y, acc);
    acc = step8(ev[1], od[1], a0.z, a0.w, acc);
    acc = step8(ev[2], od[2], a1.x, a1.y, acc);
    acc = step8(ev[3], od[3], a1.z, a1.w, acc);
    return acc;
}

__global__ void act_quant_q85_32_kernel(const std::uint16_t* __restrict__ x_bf16,
                                        std::int8_t* __restrict__ q_out,
                                        float* __restrict__ scale_out,
                                        std::int32_t* __restrict__ neg_ma12_out,
                                        std::uint32_t rows, std::uint32_t dim) {
    const std::uint32_t n_blocks = dim >> 5;
    const std::uint32_t global_wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (global_wave >= rows * n_blocks) return;

    const std::uint32_t r = global_wave / n_blocks;
    const std::uint32_t b = global_wave % n_blocks;
    const std::size_t idx = static_cast<std::size_t>(r) * dim + (static_cast<std::size_t>(b) << 5) + lane;
    const float v = bf16_to_f32(x_bf16[idx]);
    float amax = wave_max(fabsf(v));
    amax = __shfl(amax, 0, 32);
    const std::size_t m_idx = static_cast<std::size_t>(r) * n_blocks + b;
    if (!(amax > 0.0f)) {
        q_out[idx] = 0;
        if (lane == 0u) {
            scale_out[m_idx] = 0.0f;
            neg_ma12_out[m_idx] = 0;
        }
        return;
    }
    const float inv = 85.0f / amax;
    int q = __float2int_rn(v * inv);
    if (q > 85) q = 85;
    if (q < -85) q = -85;
    q_out[idx] = static_cast<std::int8_t>(q);
    const float s_q = wave_sum(static_cast<float>(q));
    if (lane == 0u) {
        scale_out[m_idx] = amax * (1.0f / 85.0f);
        neg_ma12_out[m_idx] = -12 * static_cast<std::int32_t>(s_q);
    }
}

template <std::uint32_t MaxT>
__global__ void __launch_bounds__(256)
mxfp4_gate_up_swiglu_q85_grouped_t_kernel(const std::int8_t* __restrict__ a_q85,
                                          const float* __restrict__ a_scale,
                                          const std::int32_t* __restrict__ a_neg_ma12,
                                          GpuExpertGroupBatch batch,
                                          std::int8_t* __restrict__ mid_q85,
                                          float* __restrict__ mid_scale,
                                          std::int32_t* __restrict__ mid_neg_ma12,
                                          std::uint32_t inter_size, std::uint32_t hidden_size,
                                          float limit) {
    __shared__ float mid_sh[MaxT][32];
    const std::uint32_t blk = blockIdx.x;
    const std::uint32_t gi = blockIdx.y;
    const std::uint32_t base_n = blk << 5;
    if (base_n >= inter_size || gi >= batch.group_count) return;

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t k_blocks = hidden_size >> 5;
    const std::size_t h_half = static_cast<std::size_t>(hidden_size >> 1);
    const std::uint32_t n0 = base_n + wid * 4u;

    float g[MaxT][4];
    float u[MaxT][4];
    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        g[m][0] = g[m][1] = g[m][2] = g[m][3] = 0.0f;
        u[m][0] = u[m][1] = u[m][2] = u[m][3] = 0.0f;
    }

    for (std::uint32_t kb = lane; kb < k_blocks; kb += 32u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        uint4 a0_m[MaxT];
        uint4 a1_m[MaxT];
        float sa_m[MaxT];
        std::int32_t neg_m[MaxT];
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t tok = grp.tok_idx[m];
                const std::int8_t* ap = a_q85 + static_cast<std::size_t>(tok) * hidden_size + a_off;
                a0_m[m] = *reinterpret_cast<const uint4*>(ap);
                a1_m[m] = *reinterpret_cast<const uint4*>(ap + 16);
                const std::size_t mi = static_cast<std::size_t>(tok) * k_blocks + kb;
                sa_m[m] = a_scale[mi];
                neg_m[m] = a_neg_ma12[mi];
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t n = n0 + static_cast<std::uint32_t>(k);
            const std::size_t row_c = static_cast<std::size_t>(n) * h_half + w_off;
            const std::size_t row_s = static_cast<std::size_t>(n) * k_blocks + kb;
            std::uint32_t ev[4], od[4];
            decode_mxfp4_32_u24(grp.w1_codes + row_c, ev, od);
            const float sw1 = 0.5f * decode_e8m0(grp.w1_scales[row_s]);
            #pragma unroll
            for (std::uint32_t m = 0u; m < MaxT; ++m) {
                if (m < tcnt) {
                    const std::int32_t p32 = dot32_u24_i8_decoded(ev, od, a0_m[m], a1_m[m]) + neg_m[m];
                    g[m][k] = __builtin_fmaf(static_cast<float>(p32), sa_m[m] * sw1, g[m][k]);
                }
            }
            decode_mxfp4_32_u24(grp.w3_codes + row_c, ev, od);
            const float sw3 = 0.5f * decode_e8m0(grp.w3_scales[row_s]);
            #pragma unroll
            for (std::uint32_t m = 0u; m < MaxT; ++m) {
                if (m < tcnt) {
                    const std::int32_t p32 = dot32_u24_i8_decoded(ev, od, a0_m[m], a1_m[m]) + neg_m[m];
                    u[m][k] = __builtin_fmaf(static_cast<float>(p32), sa_m[m] * sw3, u[m][k]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        if (m < tcnt) {
            const float rw = grp.weights[m];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g[m][k] = wave_sum(g[m][k]);
                u[m][k] = wave_sum(u[m][k]);
            }
            if (lane == 0u) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gv = bf16_to_f32(f32_to_bf16_rne(g[m][k]));
                    float uv = bf16_to_f32(f32_to_bf16_rne(u[m][k]));
                    if (limit > 0.0f) {
                        if (uv > limit) uv = limit;
                        if (uv < -limit) uv = -limit;
                        if (gv > limit) gv = limit;
                    }
                    const float sg = gv / (1.0f + expf(-gv));
                    mid_sh[m][wid * 4u + static_cast<std::uint32_t>(k)] =
                        bf16_to_f32(f32_to_bf16_rne((sg * uv) * rw));
                }
            }
        }
    }
    __syncthreads();

    if (wid < tcnt && wid < MaxT) {
        const std::uint32_t m = wid;
        const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
        const float v = mid_sh[m][lane];
        float amax = wave_max(fabsf(v));
        amax = __shfl(amax, 0, 32);
        const std::size_t q_idx = static_cast<std::size_t>(slot) * inter_size + base_n + lane;
        const std::size_t m_idx = static_cast<std::size_t>(slot) * (inter_size >> 5) + blk;
        if (!(amax > 0.0f)) {
            mid_q85[q_idx] = 0;
            if (lane == 0u) {
                mid_scale[m_idx] = 0.0f;
                mid_neg_ma12[m_idx] = 0;
            }
        } else {
            int q = __float2int_rn(v * (85.0f / amax));
            if (q > 85) q = 85;
            if (q < -85) q = -85;
            mid_q85[q_idx] = static_cast<std::int8_t>(q);
            const float s_q = wave_sum(static_cast<float>(q));
            if (lane == 0u) {
                mid_scale[m_idx] = amax * (1.0f / 85.0f);
                mid_neg_ma12[m_idx] = -12 * static_cast<std::int32_t>(s_q);
            }
        }
    }
}

template <std::uint32_t MaxT>
__global__ void __launch_bounds__(256)
mxfp4_w2_q85_grouped_t_kernel(const std::int8_t* __restrict__ mid_q85,
                              const float* __restrict__ mid_scale,
                              const std::int32_t* __restrict__ mid_neg_ma12,
                              GpuExpertGroupBatch batch,
                              float* __restrict__ tmp_route_out,
                              std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t n0 = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * 2u;
    const std::uint32_t gi = blockIdx.y;
    if (n0 >= out_dim || gi >= batch.group_count) return;
    const std::uint32_t n1 = n0 + 1u;
    const bool has1 = (n1 < out_dim);

    const auto& grp = batch.groups[gi];
    const std::uint32_t tcnt = grp.tok_cnt;
    const std::uint32_t sub = threadIdx.x & 15u;
    const std::uint32_t k_blocks = in_dim >> 5;
    const std::size_t in_half = static_cast<std::size_t>(in_dim >> 1);
    const std::uint8_t* bc0 = grp.w2_codes + static_cast<std::size_t>(n0) * in_half;
    const std::uint8_t* bs0 = grp.w2_scales + static_cast<std::size_t>(n0) * k_blocks;
    const std::uint8_t* bc1 = has1 ? (grp.w2_codes + static_cast<std::size_t>(n1) * in_half) : bc0;
    const std::uint8_t* bs1 = has1 ? (grp.w2_scales + static_cast<std::size_t>(n1) * k_blocks) : bs0;

    float t0[MaxT];
    float t1[MaxT];
    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        t0[m] = 0.0f;
        t1[m] = 0.0f;
    }

    for (std::uint32_t kb = sub; kb < k_blocks; kb += 16u) {
        const std::size_t a_off = static_cast<std::size_t>(kb) << 5;
        const std::size_t w_off = static_cast<std::size_t>(kb) << 4;
        std::uint32_t ev0[4], od0[4], ev1[4], od1[4];
        decode_mxfp4_32_u24(bc0 + w_off, ev0, od0);
        const float sw0 = 0.5f * decode_e8m0(bs0[kb]);
        float sw1 = 0.0f;
        if (has1) {
            decode_mxfp4_32_u24(bc1 + w_off, ev1, od1);
            sw1 = 0.5f * decode_e8m0(bs1[kb]);
        }
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
                const std::int8_t* ap = mid_q85 + static_cast<std::size_t>(slot) * in_dim + a_off;
                const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
                const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
                const std::size_t mi = static_cast<std::size_t>(slot) * k_blocks + kb;
                const float sa = mid_scale[mi];
                const std::int32_t neg = mid_neg_ma12[mi];
                const std::int32_t p0 = dot32_u24_i8_decoded(ev0, od0, a0, a1) + neg;
                t0[m] = __builtin_fmaf(static_cast<float>(p0), sa * sw0, t0[m]);
                if (has1) {
                    const std::int32_t p1 = dot32_u24_i8_decoded(ev1, od1, a0, a1) + neg;
                    t1[m] = __builtin_fmaf(static_cast<float>(p1), sa * sw1, t1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0u; m < MaxT; ++m) {
        if (m < tcnt) {
            t0[m] = half_wave_sum(t0[m]);
            if (has1) t1[m] = half_wave_sum(t1[m]);
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (std::uint32_t m = 0u; m < MaxT; ++m) {
            if (m < tcnt) {
                const std::uint32_t slot = static_cast<std::uint32_t>(grp.mid_base) + m;
                float* outp = tmp_route_out + static_cast<std::size_t>(slot) * out_dim;
                outp[n0] = t0[m];
                if (has1) outp[n1] = t1[m];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
reduce_route_outs_ordered_kernel(GpuRouteReduceOrder order,
                                 const float* __restrict__ tmp_route_out,
                                 float* __restrict__ out_f32_accum,
                                 std::uint32_t hidden_size) {
    const std::uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= hidden_size) return;
    for (std::uint32_t i = 0u; i < order.count; ++i) {
        const std::size_t dst = static_cast<std::size_t>(order.tok[i]) * hidden_size + n;
        const std::size_t src = static_cast<std::size_t>(order.slot[i]) * hidden_size + n;
        out_f32_accum[dst] += tmp_route_out[src];
    }
}

Status launch_mxfp4_experts_highprec_grouped(const GpuExpertGroupBatch& batch,
                                             const std::uint16_t* x_bf16,
                                             float* mid_f32, float* tmp_route_out,
                                             std::uint32_t hidden_size, std::uint32_t inter_size,
                                             float limit, hipStream_t stream) {
    if (batch.group_count == 0u) return Status::make_ok();
    std::uint32_t max_t = 0u;
    for (std::uint32_t i = 0u; i < batch.group_count; ++i) {
        if (batch.groups[i].tok_cnt > max_t) max_t = batch.groups[i].tok_cnt;
    }
    if (max_t == 0u) return Status::make_ok();
    const dim3 grid_gu((inter_size + 31u) / 32u, batch.group_count);
    const dim3 grid_w2((hidden_size + 31u) / 32u, batch.group_count);
    auto run_t = [&](auto tag) -> Status {
        constexpr std::uint32_t MaxT = decltype(tag)::value;
        mxfp4_gate_up_swiglu_highprec_grouped_t_kernel<MaxT><<<grid_gu, 256u, 0, stream>>>(
            x_bf16, batch, mid_f32, inter_size, hidden_size, limit);
        Status st = hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_highprec_grouped_t_kernel",
                              __FILE__, __LINE__);
        if (!st.ok()) return st;
        mxfp4_w2_highprec_grouped_t_kernel<MaxT><<<grid_w2, 256u, 0, stream>>>(
            mid_f32, batch, tmp_route_out, hidden_size, inter_size);
        return hip_check(hipGetLastError(), "mxfp4_w2_highprec_grouped_t_kernel",
                         __FILE__, __LINE__);
    };
    if (max_t == 1u) return run_t(std::integral_constant<std::uint32_t, 1u>{});
    if (max_t == 2u) return run_t(std::integral_constant<std::uint32_t, 2u>{});
    if (max_t <= 4u) return run_t(std::integral_constant<std::uint32_t, 4u>{});
    return run_t(std::integral_constant<std::uint32_t, 8u>{});
}

Status launch_act_quant_q85_32(const std::uint16_t* x_bf16, std::int8_t* q_out,
                               float* scale_out, std::int32_t* neg_ma12_out,
                               std::uint32_t rows, std::uint32_t dim, hipStream_t stream) {
    if (rows == 0u || dim == 0u) return Status::make_ok();
    const std::uint32_t waves = rows * (dim >> 5);
    const std::uint32_t blocks = (waves + 7u) / 8u;
    act_quant_q85_32_kernel<<<blocks, 256u, 0, stream>>>(
        x_bf16, q_out, scale_out, neg_ma12_out, rows, dim);
    return hip_check(hipGetLastError(), "act_quant_q85_32_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_experts_q85_grouped(const GpuExpertGroupBatch& batch,
                                        const std::int8_t* x_q85,
                                        const float* x_scale,
                                        const std::int32_t* x_neg_ma12,
                                        std::int8_t* mid_q85,
                                        float* mid_scale,
                                        std::int32_t* mid_neg_ma12,
                                        float* tmp_route_out,
                                        std::uint32_t hidden_size, std::uint32_t inter_size,
                                        float limit, hipStream_t stream) {
    if (batch.group_count == 0u) return Status::make_ok();
    std::uint32_t max_t = 0u;
    for (std::uint32_t i = 0u; i < batch.group_count; ++i) {
        if (batch.groups[i].tok_cnt > max_t) max_t = batch.groups[i].tok_cnt;
    }
    if (max_t == 0u) return Status::make_ok();
    const dim3 grid_gu((inter_size + 31u) / 32u, batch.group_count);
    const dim3 grid_w2((hidden_size + 31u) / 32u, batch.group_count);
    auto run_t = [&](auto tag) -> Status {
        constexpr std::uint32_t MaxT = decltype(tag)::value;
        mxfp4_gate_up_swiglu_q85_grouped_t_kernel<MaxT><<<grid_gu, 256u, 0, stream>>>(
            x_q85, x_scale, x_neg_ma12, batch, mid_q85, mid_scale, mid_neg_ma12,
            inter_size, hidden_size, limit);
        Status st = hip_check(hipGetLastError(), "mxfp4_gate_up_swiglu_q85_grouped_t_kernel",
                              __FILE__, __LINE__);
        if (!st.ok()) return st;
        mxfp4_w2_q85_grouped_t_kernel<MaxT><<<grid_w2, 256u, 0, stream>>>(
            mid_q85, mid_scale, mid_neg_ma12, batch, tmp_route_out,
            hidden_size, inter_size);
        return hip_check(hipGetLastError(), "mxfp4_w2_q85_grouped_t_kernel",
                         __FILE__, __LINE__);
    };
    if (max_t == 1u) return run_t(std::integral_constant<std::uint32_t, 1u>{});
    if (max_t == 2u) return run_t(std::integral_constant<std::uint32_t, 2u>{});
    if (max_t <= 4u) return run_t(std::integral_constant<std::uint32_t, 4u>{});
    return run_t(std::integral_constant<std::uint32_t, 8u>{});
}

Status launch_reduce_route_outs_ordered(const GpuRouteReduceOrder& order,
                                        const float* tmp_route_out,
                                        float* out_f32_accum,
                                        std::uint32_t hidden_size, hipStream_t stream) {
    if (order.count == 0u || hidden_size == 0u) return Status::make_ok();
    const std::uint32_t blocks = (hidden_size + 255u) / 256u;
    reduce_route_outs_ordered_kernel<<<blocks, 256u, 0, stream>>>(
        order, tmp_route_out, out_f32_accum, hidden_size);
    return hip_check(hipGetLastError(), "reduce_route_outs_ordered_kernel", __FILE__, __LINE__);
}

__device__ __forceinline__ void mxfp4_unpack32_u24(uint4 w, uint4& out0, uint4& out1) {
    auto unpack8 = [](std::uint32_t q4, std::uint32_t& s0, std::uint32_t& s1) {
        const std::uint32_t ev = unpack_e2m1_u24_4(q4 & 0x0F0F0F0Fu);
        const std::uint32_t od = unpack_e2m1_u24_4((q4 >> 4u) & 0x0F0F0F0Fu);
        s0 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
        s1 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
    };
    unpack8(w.x, out0.x, out0.y);
    unpack8(w.y, out0.z, out0.w);
    unpack8(w.z, out1.x, out1.y);
    unpack8(w.w, out1.z, out1.w);
}

template <bool WriteBf16, bool DirectTok, bool UseAtomic>
__device__ __forceinline__ void mxfp4_q85_wmma_tile_32x64(
    const std::int8_t* __restrict__ a_q85,
    const float* __restrict__ a_scale,
    const std::int32_t* __restrict__ a_neg,
    const std::uint32_t* __restrict__ tok_idx,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    void* __restrict__ out_ptr,
    std::uint32_t row_start,
    std::uint32_t row_end,
    std::uint32_t n_start,
    std::uint32_t N,
    std::uint32_t K) {
    constexpr std::uint32_t kLdsPitch = 144u;
    __shared__ __align__(16) std::int8_t lds_a[32u * kLdsPitch];
    __shared__ __align__(16) std::uint8_t lds_b[64u * kLdsPitch];
    __shared__ __align__(16) float lds_sa[128u];
    __shared__ __align__(16) std::int32_t lds_neg[128u];
    __shared__ __align__(16) std::uint8_t lds_sb[256u];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wid >> 2;
    const std::uint32_t wn = wid & 3u;
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4;

    const std::uint32_t k_blocks = K >> 5;
    const std::uint32_t k_tiles = K >> 7;
    const std::size_t k_half = static_cast<std::size_t>(K >> 1);

    const std::uint32_t a_r = tid >> 3;
    const std::uint32_t a_k8_idx = tid & 7u;
    const std::uint32_t a_koff = a_k8_idx << 4;
    const std::uint32_t a_row_abs = row_start + a_r;
    const bool a_valid = (a_row_abs < row_end);
    const std::uint32_t a_tok =
        a_valid ? (DirectTok ? tok_idx[a_row_abs] : a_row_abs) : 0u;
    const std::int8_t* a_base = a_q85 + static_cast<std::size_t>(a_tok) * K + a_koff;

    const std::uint32_t sa_r = tid & 31u;
    const std::uint32_t sa_kb = tid >> 5;
    const std::uint32_t sa_row_abs = row_start + sa_r;
    const bool sa_valid = (tid < 128u) && (sa_row_abs < row_end);
    const std::uint32_t sa_tok =
        sa_valid ? (DirectTok ? tok_idx[sa_row_abs] : sa_row_abs) : 0u;
    const std::size_t sa_idx0 = static_cast<std::size_t>(sa_tok) * k_blocks + sa_kb;

    const std::uint32_t b_r = tid >> 2;
    const std::uint32_t b_k4_idx = tid & 3u;
    const std::uint32_t b_koff = b_k4_idx << 4;
    const bool b_valid = (n_start + b_r) < N;
    const std::uint8_t* b_base = b_codes + static_cast<std::size_t>(n_start + b_r) * k_half + b_koff;
    const std::uint8_t* sb_base = b_scales + static_cast<std::size_t>(n_start + b_r) * k_blocks + b_k4_idx;

    uint4 cur_a = a_valid ? *reinterpret_cast<const uint4*>(a_base) : make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_b = b_valid ? *reinterpret_cast<const uint4*>(b_base) : make_uint4(0u, 0u, 0u, 0u);
    float cur_sa = sa_valid ? a_scale[sa_idx0] : 0.0f;
    std::int32_t cur_neg = sa_valid ? a_neg[sa_idx0] : 0;
    std::uint8_t cur_sb = b_valid ? *sb_base : 127u;

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    using int32x8_t = int32_t __attribute__((ext_vector_type(8)));

    for (std::uint32_t kt = 0u; kt < k_tiles; ++kt) {
        uint4 next_a = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_b = make_uint4(0u, 0u, 0u, 0u);
        float next_sa = 0.0f;
        std::int32_t next_neg = 0;
        std::uint8_t next_sb = 127u;
        if (kt + 1u < k_tiles) {
            const std::size_t off_k = static_cast<std::size_t>(kt + 1u) << 7;
            const std::size_t off_b = static_cast<std::size_t>(kt + 1u) << 6;
            const std::size_t off_s = static_cast<std::size_t>(kt + 1u) << 2;
            if (a_valid) next_a = *reinterpret_cast<const uint4*>(a_base + off_k);
            if (b_valid) next_b = *reinterpret_cast<const uint4*>(b_base + off_b);
            if (sa_valid) {
                next_sa = a_scale[sa_idx0 + off_s];
                next_neg = a_neg[sa_idx0 + off_s];
            }
            if (b_valid) next_sb = sb_base[off_s];
        }

        uint4 b_seq0, b_seq1;
        mxfp4_unpack32_u24(cur_b, b_seq0, b_seq1);

        if (kt > 0u) __syncthreads();
        store_u4_lds(reinterpret_cast<std::uint8_t*>(&lds_a[a_r * kLdsPitch + a_koff]), cur_a);
        std::uint8_t* b_dst = &lds_b[b_r * kLdsPitch + (b_k4_idx << 5)];
        store_u4_lds(b_dst, b_seq0);
        store_u4_lds(b_dst + 16u, b_seq1);
        if (tid < 128u) {
            lds_sa[(sa_kb << 5) + sa_r] = cur_sa;
            lds_neg[(sa_kb << 5) + sa_r] = cur_neg;
        }
        lds_sb[tid] = cur_sb;
        __syncthreads();

        const std::size_t a_lds_row = static_cast<std::size_t>((wm << 4) + m_lane) * kLdsPitch;
        const std::size_t b_lds_row = static_cast<std::size_t>((wn << 4) + m_lane) * kLdsPitch;
        const std::uint32_t sb_base_idx = ((wn << 4) + m_lane) << 2;

        #pragma unroll
        for (std::uint32_t kb = 0u; kb < 4u; ++kb) {
            const std::size_t k_sub0 = (static_cast<std::size_t>(kb) << 5) + (k_group << 3);
            const std::size_t k_sub1 = k_sub0 + 16u;
            const int32x2_t fa0 = *reinterpret_cast<const int32x2_t*>(&lds_a[a_lds_row + k_sub0]);
            const int32x2_t fb0 = *reinterpret_cast<const int32x2_t*>(&lds_b[b_lds_row + k_sub0]);
            const int32x2_t fa1 = *reinterpret_cast<const int32x2_t*>(&lds_a[a_lds_row + k_sub1]);
            const int32x2_t fb1 = *reinterpret_cast<const int32x2_t*>(&lds_b[b_lds_row + k_sub1]);
            int32x8_t step = {0, 0, 0, 0, 0, 0, 0, 0};
            step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, false, fb0, step, false);
            step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, false, fb1, step, false);
            const float sb = 0.5f * decode_e8m0(lds_sb[sb_base_idx + kb]);
            const std::uint32_t meta_base = (kb << 5) + (wm << 4) + (k_group << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sa = lds_sa[meta_base + static_cast<std::uint32_t>(i)];
                const std::int32_t neg = lds_neg[meta_base + static_cast<std::uint32_t>(i)];
                acc[i] = __builtin_fmaf(static_cast<float>(step[i] + neg), sa * sb, acc[i]);
            }
        }

        cur_a = next_a;
        cur_b = next_b;
        cur_sa = next_sa;
        cur_neg = next_neg;
        cur_sb = next_sb;
    }

    const std::uint32_t c_col = n_start + (wn << 4) + m_lane;
    if (c_col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t r = row_start + (wm << 4) + (k_group << 3) + static_cast<std::uint32_t>(i);
            if (r < row_end) {
                if constexpr (WriteBf16) {
                    std::uint16_t* dst = static_cast<std::uint16_t*>(out_ptr);
                    dst[static_cast<std::size_t>(r) * N + c_col] = f32_to_bf16_rne(acc[i]);
                } else {
                    const std::uint32_t tok = (tok_idx != nullptr) ? tok_idx[r] : r;
                    float* dst = static_cast<float*>(out_ptr) + static_cast<std::size_t>(tok) * N + c_col;
                    if constexpr (UseAtomic) {
                        atomicAdd(dst, acc[i]);
                    } else {
                        *dst += acc[i];
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
mxfp4_q85_wmma_multi_gate_up_kernel(const std::int8_t* __restrict__ x_q85,
                                    const float* __restrict__ x_scale,
                                    const std::int32_t* __restrict__ x_neg,
                                    const std::uint32_t* __restrict__ tok_idx,
                                    const GpuMxfp4ExpertDesc* __restrict__ experts,
                                    const GpuMxfp4Job* __restrict__ jobs,
                                    std::uint16_t* __restrict__ gate_bf16,
                                    std::uint16_t* __restrict__ up_bf16,
                                    std::uint32_t job_count,
                                    std::uint32_t inter_size,
                                    std::uint32_t hidden_size) {
    if (blockIdx.y >= job_count) return;
    const std::uint32_t n_start = blockIdx.x << 6;
    if (n_start >= inter_size) return;
    const GpuMxfp4Job job = jobs[blockIdx.y];
    const GpuMxfp4ExpertDesc desc = experts[job.expert_idx];
    const std::uint32_t row_start = desc.row_begin + job.m_offset;
    const bool is_up = (blockIdx.z != 0u);
    mxfp4_q85_wmma_tile_32x64<true, true, false>(
        x_q85, x_scale, x_neg, tok_idx,
        is_up ? desc.w3_codes : desc.w1_codes,
        is_up ? desc.w3_scales : desc.w1_scales,
        is_up ? up_bf16 : gate_bf16,
        row_start, desc.row_end, n_start, inter_size, hidden_size);
}

template <bool UseAtomic>
__global__ void __launch_bounds__(256)
mxfp4_q85_wmma_multi_down_kernel(const std::int8_t* __restrict__ mid_q85,
                                 const float* __restrict__ mid_scale,
                                 const std::int32_t* __restrict__ mid_neg,
                                 const std::uint32_t* __restrict__ tok_idx,
                                 const GpuMxfp4ExpertDesc* __restrict__ experts,
                                 const GpuMxfp4Job* __restrict__ jobs,
                                 float* __restrict__ y_f32_accum,
                                 std::uint32_t job_count,
                                 std::uint32_t hidden_size,
                                 std::uint32_t inter_size) {
    if (blockIdx.y >= job_count) return;
    const std::uint32_t n_start = blockIdx.x << 6;
    if (n_start >= hidden_size) return;
    const GpuMxfp4Job job = jobs[blockIdx.y];
    const GpuMxfp4ExpertDesc desc = experts[job.expert_idx];
    const std::uint32_t row_start = desc.row_begin + job.m_offset;
    mxfp4_q85_wmma_tile_32x64<false, false, UseAtomic>(
        mid_q85, mid_scale, mid_neg, tok_idx,
        desc.w2_codes, desc.w2_scales,
        y_f32_accum, row_start, desc.row_end, n_start, hidden_size, inter_size);
}

__global__ void __launch_bounds__(256)
swiglu_weighted_quant_q85_32_kernel(const std::uint16_t* __restrict__ gate_bf16,
                                    const std::uint16_t* __restrict__ up_bf16,
                                    const float* __restrict__ weights,
                                    std::int8_t* __restrict__ mid_q85,
                                    float* __restrict__ mid_scale,
                                    std::int32_t* __restrict__ mid_neg,
                                    std::uint32_t total_rows,
                                    std::uint32_t inter_size,
                                    float limit) {
    const std::uint32_t row = blockIdx.y;
    if (row >= total_rows) return;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t kb = (blockIdx.x << 3) + wid;
    const std::uint32_t k_blocks = inter_size >> 5;
    if (kb >= k_blocks) return;
    const std::size_t off = static_cast<std::size_t>(row) * inter_size + (static_cast<std::size_t>(kb) << 5) + lane;
    float gv = bf16_to_f32(gate_bf16[off]);
    float uv = bf16_to_f32(up_bf16[off]);
    if (limit > 0.0f) {
        if (uv > limit) uv = limit;
        if (uv < -limit) uv = -limit;
        if (gv > limit) gv = limit;
    }
    const float rw = (weights != nullptr) ? weights[row] : 1.0f;
    const float sg = gv / (1.0f + expf(-gv));
    const float v = bf16_to_f32(f32_to_bf16_rne((sg * uv) * rw));
    float amax = wave_max(fabsf(v));
    amax = __shfl(amax, 0, 32);
    const std::size_t m_idx = static_cast<std::size_t>(row) * k_blocks + kb;
    if (!(amax > 0.0f)) {
        mid_q85[off] = 0;
        if (lane == 0u) {
            mid_scale[m_idx] = 0.0f;
            mid_neg[m_idx] = 0;
        }
        return;
    }
    int q = __float2int_rn(v * (85.0f / amax));
    if (q > 85) q = 85;
    if (q < -85) q = -85;
    mid_q85[off] = static_cast<std::int8_t>(q);
    const float s_q = wave_sum(static_cast<float>(q));
    if (lane == 0u) {
        mid_scale[m_idx] = amax * (1.0f / 85.0f);
        mid_neg[m_idx] = -12 * static_cast<std::int32_t>(s_q);
    }
}

Status launch_mxfp4_multi_expert_q85_wmma(
    const GpuMxfp4ExpertDesc* d_experts, std::uint32_t expert_count,
    const GpuMxfp4Job* d_jobs, std::uint32_t job_count,
    const std::int8_t* x_q85, const float* x_scale, const std::int32_t* x_neg_ma12,
    const std::uint32_t* d_tok_idx, const float* d_weights,
    std::uint16_t* gate_bf16, std::uint16_t* up_bf16,
    std::int8_t* mid_q85, float* mid_scale, std::int32_t* mid_neg_ma12,
    float* y_f32_accum, std::uint32_t total_rows,
    std::uint32_t hidden_size, std::uint32_t inter_size,
    float limit, hipStream_t stream) {
    if (expert_count == 0u || job_count == 0u || total_rows == 0u) return Status::make_ok();
    if (hidden_size < 128u || (hidden_size & 127u) != 0u ||
        inter_size < 128u || (inter_size & 127u) != 0u) {
        return Status::unsupported("deepseek41: q85 wmma requires hidden and inter % 128 == 0",
                                   __FILE__, __LINE__);
    }
    const std::uint32_t n_tiles_gu = (inter_size + 63u) >> 6;
    const dim3 grid_gu(n_tiles_gu, job_count, 2u);
    mxfp4_q85_wmma_multi_gate_up_kernel<<<grid_gu, 256u, 0, stream>>>(
        x_q85, x_scale, x_neg_ma12, d_tok_idx, d_experts, d_jobs,
        gate_bf16, up_bf16, job_count, inter_size, hidden_size);
    Status st = hip_check(hipGetLastError(), "mxfp4_q85_wmma_multi_gate_up_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::uint32_t kb_wgs = ((inter_size >> 5) + 7u) >> 3;
    const dim3 grid_sq(kb_wgs, total_rows);
    swiglu_weighted_quant_q85_32_kernel<<<grid_sq, 256u, 0, stream>>>(
        gate_bf16, up_bf16, d_weights, mid_q85, mid_scale, mid_neg_ma12,
        total_rows, inter_size, limit);
    st = hip_check(hipGetLastError(), "swiglu_weighted_quant_q85_32_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::uint32_t n_tiles_d = (hidden_size + 63u) >> 6;
    const dim3 grid_d(n_tiles_d, job_count);
    if (expert_count == 1u) {
        mxfp4_q85_wmma_multi_down_kernel<false><<<grid_d, 256u, 0, stream>>>(
            mid_q85, mid_scale, mid_neg_ma12, d_tok_idx, d_experts, d_jobs,
            y_f32_accum, job_count, hidden_size, inter_size);
    } else {
        mxfp4_q85_wmma_multi_down_kernel<true><<<grid_d, 256u, 0, stream>>>(
            mid_q85, mid_scale, mid_neg_ma12, d_tok_idx, d_experts, d_jobs,
            y_f32_accum, job_count, hidden_size, inter_size);
    }
    return hip_check(hipGetLastError(), "mxfp4_q85_wmma_multi_down_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_single_expert_wmma(
    const DevMxfp4Matrix& w1, const DevMxfp4Matrix& w2, const DevMxfp4Matrix& w3,
    const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
    const std::uint32_t* d_tok_idx, const float* d_weights,
    std::uint16_t* gate_bf16, std::uint16_t* up_bf16,
    std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
    float* y_f32_accum, std::uint32_t rows,
    std::uint32_t hidden_size, std::uint32_t inter_size,
    float limit, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (hidden_size < 128u || (hidden_size & 127u) != 0u ||
        inter_size < 128u || (inter_size & 127u) != 0u) {
        return Status::unsupported("deepseek41: mxfp4 wmma requires hidden and inter % 128 == 0",
                                   __FILE__, __LINE__);
    }
    const std::uint32_t m_tiles = (rows + 31u) >> 5;
    const std::uint32_t n_tiles_gu = (inter_size + 63u) >> 6;
    const std::uint32_t gu_y = r4d_cliff_rows(m_tiles, n_tiles_gu * 2u, 8u);
    const dim3 grid_gu(n_tiles_gu, gu_y, 2u);
    mxfp4_wmma_single_gate_up_kernel<<<grid_gu, 256u, 0, stream>>>(
        x_fp8, x_scale, d_tok_idx,
        w1.codes, w1.scales, w3.codes, w3.scales,
        gate_bf16, up_bf16, rows, m_tiles, inter_size, hidden_size);
    Status st = hip_check(hipGetLastError(), "mxfp4_wmma_single_gate_up_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::uint32_t kb_wgs = ((inter_size >> 5) + 31u) >> 5;
    const std::uint32_t sq_y = r4d_cliff_rows(rows, kb_wgs, 8u);
    const dim3 grid_sq(kb_wgs, sq_y);
    swiglu_weighted_quant_fp8_32_kernel<<<grid_sq, 256u, 0, stream>>>(
        gate_bf16, up_bf16, d_weights, mid_fp8, mid_scale, rows, inter_size, limit);
    st = hip_check(hipGetLastError(), "swiglu_weighted_quant_fp8_32_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::uint32_t n_tiles_d = (hidden_size + 63u) >> 6;
    const std::uint32_t d_y = r4d_cliff_rows(m_tiles, n_tiles_d, 8u);
    const dim3 grid_d(n_tiles_d, d_y);
    mxfp4_wmma_single_down_kernel<<<grid_d, 256u, 0, stream>>>(
        mid_fp8, mid_scale, d_tok_idx, w2.codes, w2.scales,
        y_f32_accum, rows, m_tiles, hidden_size, inter_size);
    return hip_check(hipGetLastError(), "mxfp4_wmma_single_down_kernel", __FILE__, __LINE__);
}

Status launch_mxfp4_multi_expert_wmma(
    const GpuMxfp4ExpertDesc* d_experts, std::uint32_t expert_count,
    const GpuMxfp4Job* d_jobs, std::uint32_t job_count,
    const std::uint8_t* x_fp8, const std::uint8_t* x_scale,
    const std::uint32_t* d_tok_idx, const float* d_weights,
    std::uint16_t* gate_bf16, std::uint16_t* up_bf16,
    std::uint8_t* mid_fp8, std::uint8_t* mid_scale,
    float* y_f32_accum, std::uint32_t total_rows,
    std::uint32_t hidden_size, std::uint32_t inter_size,
    float limit, hipStream_t stream) {
    if (expert_count == 0u || job_count == 0u || total_rows == 0u) return Status::make_ok();
    if (hidden_size < 128u || (hidden_size & 127u) != 0u ||
        inter_size < 128u || (inter_size & 127u) != 0u) {
        return Status::unsupported("deepseek41: mxfp4 wmma requires hidden and inter % 128 == 0",
                                   __FILE__, __LINE__);
    }
    const std::uint32_t n_tiles_gu = (inter_size + 63u) >> 6;
    const std::uint32_t gu_y = r4d_cliff_rows(job_count, n_tiles_gu * 2u, 8u);
    const dim3 grid_gu(n_tiles_gu, gu_y, 2u);
    mxfp4_wmma_multi_gate_up_kernel<<<grid_gu, 256u, 0, stream>>>(
        x_fp8, x_scale, d_tok_idx, d_experts, d_jobs,
        gate_bf16, up_bf16, job_count, inter_size, hidden_size);
    Status st = hip_check(hipGetLastError(), "mxfp4_wmma_multi_gate_up_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::uint32_t kb_wgs = ((inter_size >> 5) + 31u) >> 5;
    const std::uint32_t sq_y = r4d_cliff_rows(total_rows, kb_wgs, 8u);
    const dim3 grid_sq(kb_wgs, sq_y);
    swiglu_weighted_quant_fp8_32_kernel<<<grid_sq, 256u, 0, stream>>>(
        gate_bf16, up_bf16, d_weights, mid_fp8, mid_scale, total_rows, inter_size, limit);
    st = hip_check(hipGetLastError(), "swiglu_weighted_quant_fp8_32_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const std::uint32_t n_tiles_d = (hidden_size + 63u) >> 6;
    const std::uint32_t d_y = r4d_cliff_rows(job_count, n_tiles_d, 8u);
    const dim3 grid_d(n_tiles_d, d_y);
    if (expert_count == 1u) {
        mxfp4_wmma_multi_down_kernel<false><<<grid_d, 256u, 0, stream>>>(
            mid_fp8, mid_scale, d_tok_idx, d_experts, d_jobs,
            y_f32_accum, job_count, hidden_size, inter_size);
    } else {
        mxfp4_wmma_multi_down_kernel<true><<<grid_d, 256u, 0, stream>>>(
            mid_fp8, mid_scale, d_tok_idx, d_experts, d_jobs,
            y_f32_accum, job_count, hidden_size, inter_size);
    }
    return hip_check(hipGetLastError(), "mxfp4_wmma_multi_down_kernel", __FILE__, __LINE__);
}

Status launch_f32_to_bf16(const float* src_f32, std::uint16_t* dst_bf16, std::uint32_t count,
                           hipStream_t stream) {
    if (count == 0u) return Status::make_ok();
    if ((count & 7u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(src_f32) |
          reinterpret_cast<std::uintptr_t>(dst_bf16)) & 15u) == 0u) {
        const std::uint32_t vec_n = count >> 3;
        const std::uint32_t blocks = (vec_n + 255u) / 256u;
        f32_to_bf16_vec_kernel<<<blocks, 256u, 0, stream>>>(src_f32, dst_bf16, vec_n);
        return hip_check(hipGetLastError(), "f32_to_bf16_vec_kernel", __FILE__, __LINE__);
    }
    const std::uint32_t blocks = (count + 255u) / 256u;
    f32_to_bf16_kernel<<<blocks, 256u, 0, stream>>>(src_f32, dst_bf16, count);
    return hip_check(hipGetLastError(), "f32_to_bf16_kernel", __FILE__, __LINE__);
}

Status launch_add_bf16_f32_to_bf16(const float* a_f32, const std::uint16_t* b_bf16,
                                   std::uint16_t* out_bf16, std::uint32_t count,
                                   hipStream_t stream) {
    const std::uint32_t blocks = (count + 255u) / 256u;
    add_bf16_f32_to_bf16_kernel<<<blocks, 256u, 0, stream>>>(a_f32, b_bf16, out_bf16, count);
    return hip_check(hipGetLastError(), "add_bf16_f32_to_bf16_kernel", __FILE__, __LINE__);
}

Status launch_add_moe_peer_and_mhc_post(const float* moe_f32, const void* peer_moe,
                                        bool peer_is_bf16, const std::uint16_t* sh_bf16,
                                        const std::uint16_t* residual, const float* post,
                                        const float* comb, std::uint16_t* h_out,
                                        std::uint32_t tokens, std::uint32_t hc_mult,
                                        std::uint32_t hidden_size, hipStream_t stream) {
    if (tokens == 0u || hidden_size == 0u) return Status::make_ok();
    if ((hidden_size & 7u) != 0u || hc_mult > 8u) {
        return Status::unsupported("deepseek41: fused add_moe_and_mhc_post requires hidden%8==0",
                                   __FILE__, __LINE__);
    }
    const std::uint32_t vec_n = hidden_size >> 3;
    const dim3 grid((vec_n + 255u) / 256u, tokens);
    const int peer_mode = (peer_moe == nullptr) ? 0 : (peer_is_bf16 ? 2 : 1);
    if (hc_mult == 4u) {
        if (peer_mode == 0) {
            add_moe_peer_and_mhc_post_vec_kernel<true, 0><<<grid, 256u, 0, stream>>>(
                moe_f32, nullptr, sh_bf16, residual, post, comb, h_out, tokens, 4u, hidden_size);
        } else if (peer_mode == 1) {
            add_moe_peer_and_mhc_post_vec_kernel<true, 1><<<grid, 256u, 0, stream>>>(
                moe_f32, peer_moe, sh_bf16, residual, post, comb, h_out, tokens, 4u, hidden_size);
        } else {
            add_moe_peer_and_mhc_post_vec_kernel<true, 2><<<grid, 256u, 0, stream>>>(
                moe_f32, peer_moe, sh_bf16, residual, post, comb, h_out, tokens, 4u, hidden_size);
        }
    } else {
        if (peer_mode == 0) {
            add_moe_peer_and_mhc_post_vec_kernel<false, 0><<<grid, 256u, 0, stream>>>(
                moe_f32, nullptr, sh_bf16, residual, post, comb, h_out, tokens, hc_mult, hidden_size);
        } else if (peer_mode == 1) {
            add_moe_peer_and_mhc_post_vec_kernel<false, 1><<<grid, 256u, 0, stream>>>(
                moe_f32, peer_moe, sh_bf16, residual, post, comb, h_out, tokens, hc_mult, hidden_size);
        } else {
            add_moe_peer_and_mhc_post_vec_kernel<false, 2><<<grid, 256u, 0, stream>>>(
                moe_f32, peer_moe, sh_bf16, residual, post, comb, h_out, tokens, hc_mult, hidden_size);
        }
    }
    return hip_check(hipGetLastError(), "add_moe_peer_and_mhc_post_vec_kernel", __FILE__, __LINE__);
}

Status launch_add_moe_and_mhc_post(const float* moe_f32, const std::uint16_t* sh_bf16,
                                   const std::uint16_t* residual, const float* post,
                                   const float* comb, std::uint16_t* h_out, std::uint32_t tokens,
                                   std::uint32_t hc_mult, std::uint32_t hidden_size,
                                   hipStream_t stream) {
    return launch_add_moe_peer_and_mhc_post(moe_f32, nullptr, false, sh_bf16, residual, post, comb,
                                            h_out, tokens, hc_mult, hidden_size, stream);
}

__global__ void h_mean_hc_kernel(const std::uint16_t* __restrict__ h,
                                 std::uint16_t* __restrict__ dst, std::uint32_t tokens,
                                 std::uint32_t hc_mult, std::uint32_t hidden_size,
                                 std::uint32_t dst_stride, std::uint32_t dst_col_offset) {
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (d >= hidden_size || t >= tokens) return;
    const std::uint16_t* base = h + static_cast<std::size_t>(t) * hc_mult * hidden_size + d;
    float acc = 0.0f;
    for (std::uint32_t c = 0u; c < hc_mult; ++c) {
        acc += bf16_to_f32(base[static_cast<std::size_t>(c) * hidden_size]);
    }
    dst[static_cast<std::size_t>(t) * dst_stride + dst_col_offset + d] =
        f32_to_bf16_rne(acc / static_cast<float>(hc_mult));
}

__global__ void gather_bf16_row_kernel(const std::uint16_t* __restrict__ table,
                                       std::uint32_t token_id, std::uint16_t* __restrict__ dst,
                                       std::uint32_t dim) {
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        dst[d] = table[static_cast<std::size_t>(token_id) * dim + d];
    }
}

__global__ void gather_bf16_row_from_ptr_kernel(const std::uint16_t* __restrict__ table,
                                                const std::uint32_t* __restrict__ d_token_id,
                                                std::uint16_t* __restrict__ dst,
                                                std::uint32_t dim) {
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        const std::uint32_t token_id = *d_token_id;
        dst[d] = table[static_cast<std::size_t>(token_id) * dim + d];
    }
}

__device__ inline void argmax_update(float& best_val, std::uint32_t& best_idx,
                                     float val, std::uint32_t idx) noexcept {
    if (isfinite(val) && (val > best_val || (val == best_val && idx < best_idx))) {
        best_val = val;
        best_idx = idx;
    }
}

__global__ __launch_bounds__(256) void argmax_rows_f32_kernel(
    const float* __restrict__ logits, std::uint32_t* __restrict__ out_ids,
    std::uint32_t rows, std::uint32_t cols) {
    __shared__ float smem_val[8];
    __shared__ std::uint32_t smem_idx[8];
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;
    if (cols == 0u) {
        if (threadIdx.x == 0u) out_ids[row] = 0u;
        return;
    }
    const float* row_ptr = logits + static_cast<std::size_t>(row) * cols;
    float best_val = -INFINITY;
    std::uint32_t best_idx = 0u;
    if ((cols & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u) {
        const std::uint32_t vec_n = cols >> 2;
        const float4* vp = reinterpret_cast<const float4*>(row_ptr);
        for (std::uint32_t vi = threadIdx.x; vi < vec_n; vi += 256u) {
            const float4 v = vp[vi];
            const std::uint32_t base = vi << 2;
            argmax_update(best_val, best_idx, v.x, base);
            argmax_update(best_val, best_idx, v.y, base + 1u);
            argmax_update(best_val, best_idx, v.z, base + 2u);
            argmax_update(best_val, best_idx, v.w, base + 3u);
        }
    } else {
        for (std::uint32_t i = threadIdx.x; i < cols; i += 256u) {
            argmax_update(best_val, best_idx, row_ptr[i], i);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_val, off, 32);
        const std::uint32_t oi = __shfl_xor(best_idx, off, 32);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0u) {
        best_val = (lane < 8u) ? smem_val[lane] : -INFINITY;
        best_idx = (lane < 8u) ? smem_idx[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_val, off, 32);
            const std::uint32_t oi = __shfl_xor(best_idx, off, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0u) {
            out_ids[row] = best_idx;
        }
    }
}

__global__ void add_bf16_matvec_to_f32_kernel(const std::uint16_t* __restrict__ x_bf16,
                                              const std::uint16_t* __restrict__ w_bf16,
                                              float* __restrict__ y_f32_inout,
                                              std::uint32_t out_dim, std::uint32_t in_dim) {
    __shared__ float x_sh[1024];
    for (std::uint32_t k = threadIdx.x; k < in_dim; k += blockDim.x) {
        x_sh[k] = bf16_to_f32(x_bf16[k]);
    }
    __syncthreads();
    const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_dim) return;
    const std::uint16_t* w_row = w_bf16 + static_cast<std::size_t>(row) * in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = 0u; k < in_dim; ++k) {
        acc = __builtin_fmaf(bf16_to_f32(w_row[k]), x_sh[k], acc);
    }
    y_f32_inout[row] += acc;
}

__global__ void dspark_confidence_kernel(const std::uint16_t* __restrict__ x_bf16,
                                         const std::uint16_t* __restrict__ markov_bf16,
                                         const float* __restrict__ proj_f32,
                                         float* __restrict__ out_f32, std::uint32_t rows,
                                         std::uint32_t hidden_size, std::uint32_t markov_rank) {
    __shared__ float smem[8];
    const std::uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const std::uint16_t* xr = x_bf16 + static_cast<std::size_t>(r) * hidden_size;
    const std::uint16_t* mr = markov_bf16 + static_cast<std::size_t>(r) * markov_rank;
    float acc = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        acc = __builtin_fmaf(bf16_to_f32(xr[d]), proj_f32[d], acc);
    }
    for (std::uint32_t d = threadIdx.x; d < markov_rank; d += blockDim.x) {
        acc = __builtin_fmaf(bf16_to_f32(mr[d]), proj_f32[hidden_size + d], acc);
    }
    const float sum = block_sum_256(acc, smem);
    if (threadIdx.x == 0u) {
        out_f32[r] = sum;
    }
}

Status launch_h_mean_hc(const std::uint16_t* h, std::uint16_t* dst, std::uint32_t tokens,
                        std::uint32_t hc_mult, std::uint32_t hidden_size, std::uint32_t dst_stride,
                        std::uint32_t dst_col_offset, hipStream_t stream) {
    const dim3 grid((hidden_size + 255u) / 256u, tokens);
    h_mean_hc_kernel<<<grid, 256u, 0, stream>>>(h, dst, tokens, hc_mult, hidden_size, dst_stride,
                                                dst_col_offset);
    return hip_check(hipGetLastError(), "h_mean_hc_kernel", __FILE__, __LINE__);
}

Status launch_gather_bf16_row(const std::uint16_t* table, std::uint32_t token_id,
                              std::uint16_t* dst, std::uint32_t dim, hipStream_t stream) {
    const std::uint32_t blocks = (dim + 255u) / 256u;
    gather_bf16_row_kernel<<<blocks, 256u, 0, stream>>>(table, token_id, dst, dim);
    return hip_check(hipGetLastError(), "gather_bf16_row_kernel", __FILE__, __LINE__);
}

Status launch_gather_bf16_row_from_ptr(const std::uint16_t* table, const std::uint32_t* d_token_id,
                                       std::uint16_t* dst, std::uint32_t dim, hipStream_t stream) {
    const std::uint32_t blocks = (dim + 255u) / 256u;
    gather_bf16_row_from_ptr_kernel<<<blocks, 256u, 0, stream>>>(table, d_token_id, dst, dim);
    return hip_check(hipGetLastError(), "gather_bf16_row_from_ptr_kernel", __FILE__, __LINE__);
}

Status launch_argmax_rows_f32(const float* logits, std::uint32_t* out_ids, std::uint32_t rows,
                              std::uint32_t cols, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    argmax_rows_f32_kernel<<<rows, 256u, 0, stream>>>(logits, out_ids, rows, cols);
    return hip_check(hipGetLastError(), "argmax_rows_f32_kernel", __FILE__, __LINE__);
}

Status launch_add_bf16_matvec_to_f32(const std::uint16_t* x_bf16, const std::uint16_t* w_bf16,
                                     float* y_f32_inout, std::uint32_t out_dim, std::uint32_t in_dim,
                                     hipStream_t stream) {
    if (in_dim > 1024u) {
        return Status::unsupported("deepseek41: markov_rank > 1024 unsupported", __FILE__, __LINE__);
    }
    const std::uint32_t blocks = (out_dim + 255u) / 256u;
    add_bf16_matvec_to_f32_kernel<<<blocks, 256u, 0, stream>>>(x_bf16, w_bf16, y_f32_inout, out_dim,
                                                               in_dim);
    return hip_check(hipGetLastError(), "add_bf16_matvec_to_f32_kernel", __FILE__, __LINE__);
}

Status launch_dspark_confidence(const std::uint16_t* x_bf16, const std::uint16_t* markov_bf16,
                                const float* proj_f32, float* out_f32, std::uint32_t rows,
                                std::uint32_t hidden_size, std::uint32_t markov_rank,
                                hipStream_t stream) {
    dspark_confidence_kernel<<<rows, 256u, 0, stream>>>(x_bf16, markov_bf16, proj_f32, out_f32,
                                                        rows, hidden_size, markov_rank);
    return hip_check(hipGetLastError(), "dspark_confidence_kernel", __FILE__, __LINE__);
}

Status launch_add_f32_inplace(float* dst, const float* src, std::uint32_t count,
                              hipStream_t stream) {
    if (count == 0u) return Status::make_ok();
    if ((count & 3u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(dst) |
          reinterpret_cast<std::uintptr_t>(src)) & 15u) == 0u) {
        const std::uint32_t vec_n = count >> 2;
        const std::uint32_t blocks = (vec_n + 255u) / 256u;
        add_f32_inplace_vec_kernel<<<blocks, 256u, 0, stream>>>(dst, src, vec_n);
        return hip_check(hipGetLastError(), "add_f32_inplace_vec_kernel", __FILE__, __LINE__);
    }
    const std::uint32_t blocks = (count + 255u) / 256u;
    add_f32_inplace_kernel<<<blocks, 256u, 0, stream>>>(dst, src, count);
    return hip_check(hipGetLastError(), "add_f32_inplace_kernel", __FILE__, __LINE__);
}

}
