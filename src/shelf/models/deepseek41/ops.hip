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

__device__ __forceinline__ std::uint32_t f32_to_sortable_u32(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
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
    const float sc = decode_e8m0(sc_u8);
    x_fp8[idx] = encode_e4m3(v / sc);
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
    const float q = decode_e4m3(encode_e4m3(v / sc)) * sc;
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
    const float sc = decode_e8m0(sc_u8);
    std::uint8_t* dst_row = dst + static_cast<std::size_t>(r) * row_bytes;
    dst_row[col] = encode_e4m3(v / sc);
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

__global__ void select_candidate_blocks_kernel(const float* scores, std::uint32_t* cand_bits_out,
                                               std::uint32_t cand_words_stride,
                                               std::uint32_t tokens, std::uint32_t start_pos,
                                               std::uint32_t ratio, std::uint32_t comp_len,
                                               std::uint32_t block_size, std::uint32_t topk_blocks,
                                               const std::uint32_t* d_pos) {
    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t prefix;
    __shared__ std::uint32_t thresh;
    __shared__ std::uint32_t eq_budget;

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
        if (comp_len == 0u) return;
    }
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    const std::uint32_t visible = (start_pos + t + 1u) / ratio;
    const std::uint32_t num_blocks = (comp_len + block_size - 1u) / block_size;
    const std::uint32_t used_words = (num_blocks + 31u) >> 5;
    const std::uint32_t last_blk = (visible > 0u) ? ((visible - 1u) / block_size) : 0xFFFFFFFFu;
    const float* s_row = scores + static_cast<std::size_t>(t) * comp_len;
    std::uint32_t* m_row = cand_bits_out + static_cast<std::size_t>(t) * cand_words_stride;

    for (std::uint32_t w = threadIdx.x; w < used_words; w += blockDim.x) {
        m_row[w] = 0u;
    }
    __syncthreads();

    if (num_blocks <= topk_blocks) {
        for (std::uint32_t b = threadIdx.x; b < num_blocks; b += blockDim.x) {
            const std::uint32_t b_lo = b * block_size;
            const std::uint32_t b_hi = (b_lo + block_size < comp_len) ? (b_lo + block_size) : comp_len;
            float bm = -INFINITY;
            if (b == last_blk) {
                bm = INFINITY;
            } else {
                for (std::uint32_t p = b_lo; p < b_hi; ++p) bm = fmaxf(bm, s_row[p]);
            }
            if (bm > -INFINITY) {
                atomicOr(&m_row[b >> 5], 1u << (b & 31u));
            }
        }
        return;
    }

    auto block_key = [&](std::uint32_t b) -> std::uint32_t {
        if (b == last_blk) return f32_to_sortable_u32(INFINITY);
        const std::uint32_t b_lo = b * block_size;
        const std::uint32_t b_hi = (b_lo + block_size < comp_len) ? (b_lo + block_size) : comp_len;
        float bm = -INFINITY;
        for (std::uint32_t p = b_lo; p < b_hi; ++p) bm = fmaxf(bm, s_row[p]);
        return f32_to_sortable_u32(bm);
    };

    if (threadIdx.x == 0) {
        prefix = 0u;
        thresh = 0u;
    }
    __syncthreads();

    std::uint32_t rem = topk_blocks;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0u;
        __syncthreads();
        const std::uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (std::uint32_t b = threadIdx.x; b < num_blocks; b += blockDim.x) {
            const std::uint32_t k = block_key(b);
            if ((k & mask) == prefix) {
                atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            std::uint32_t acc = 0u;
            std::uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                if (acc + hist[bin] >= rem) {
                    chosen = static_cast<std::uint32_t>(bin);
                    rem -= acc;
                    break;
                }
                acc += hist[bin];
            }
            prefix |= (chosen << shift);
            thresh = prefix;
            eq_budget = rem;
        }
        __syncthreads();
        rem = eq_budget;
    }

    const std::uint32_t neg_inf_key = f32_to_sortable_u32(-INFINITY);
    for (std::uint32_t b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        const std::uint32_t k = block_key(b);
        bool keep = false;
        if (k > neg_inf_key) {
            if (k > thresh) {
                keep = true;
            } else if (k == thresh) {
                const std::uint32_t prev = atomicSub(&eq_budget, 1u);
                keep = (prev > 0u && prev <= topk_blocks);
            }
        }
        if (keep) {
            atomicOr(&m_row[b >> 5], 1u << (b & 31u));
        }
    }
}

__global__ void index_topk_kernel(const float* scores, std::int32_t* topk_out, std::uint32_t tokens,
                                  std::uint32_t start_pos, std::uint32_t ratio,
                                  std::uint32_t comp_len, std::uint32_t topk, std::uint32_t offset,
                                  const std::uint32_t* d_pos) {
    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t prefix;
    __shared__ std::uint32_t thresh;
    __shared__ std::uint32_t eq_budget;
    __shared__ std::uint32_t write_pos;
    __shared__ std::int32_t selected[1024];

    if (d_pos != nullptr) {
        start_pos = *d_pos;
        comp_len = (start_pos + 1u) / ratio;
        if (comp_len == 0u) return;
    }
    const std::uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    const std::uint32_t visible = (start_pos + t + 1u) / ratio;
    const std::uint32_t k_out = (topk < comp_len) ? topk : comp_len;
    const float* s_row = scores + static_cast<std::size_t>(t) * comp_len;
    std::int32_t* dst = topk_out + static_cast<std::size_t>(t) * k_out;

    if (comp_len <= k_out) {
        for (std::uint32_t j = threadIdx.x; j < k_out; j += blockDim.x) {
            dst[j] = (j < visible && s_row[j] > -INFINITY) ? static_cast<std::int32_t>(j + offset) : -1;
        }
        return;
    }

    if (threadIdx.x == 0) {
        prefix = 0u;
        thresh = 0u;
        write_pos = 0u;
    }
    __syncthreads();

    std::uint32_t rem = k_out;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0u;
        __syncthreads();
        const std::uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (std::uint32_t j = threadIdx.x; j < comp_len; j += blockDim.x) {
            const std::uint32_t k = f32_to_sortable_u32(s_row[j]);
            if ((k & mask) == prefix) {
                atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            std::uint32_t acc = 0u;
            std::uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                if (acc + hist[bin] >= rem) {
                    chosen = static_cast<std::uint32_t>(bin);
                    rem -= acc;
                    break;
                }
                acc += hist[bin];
            }
            prefix |= (chosen << shift);
            thresh = prefix;
            eq_budget = rem;
        }
        __syncthreads();
        rem = eq_budget;
    }

    for (std::uint32_t j = threadIdx.x; j < comp_len; j += blockDim.x) {
        const std::uint32_t k = f32_to_sortable_u32(s_row[j]);
        if (k > thresh) {
            const std::uint32_t slot = atomicAdd(&write_pos, 1u);
            if (slot < k_out) selected[slot] = static_cast<std::int32_t>(j);
        }
    }
    __syncthreads();

    for (std::uint32_t j = threadIdx.x; j < comp_len; j += blockDim.x) {
        const std::uint32_t k = f32_to_sortable_u32(s_row[j]);
        if (k == thresh) {
            const std::uint32_t slot = atomicAdd(&write_pos, 1u);
            if (slot < k_out) selected[slot] = static_cast<std::int32_t>(j);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const std::uint32_t n_sel = (write_pos < k_out) ? write_pos : k_out;
        for (std::uint32_t i = 1u; i < n_sel; ++i) {
            const std::int32_t key = selected[i];
            std::int32_t p = static_cast<std::int32_t>(i) - 1;
            while (p >= 0 && selected[p] > key) {
                selected[p + 1] = selected[p];
                --p;
            }
            selected[p + 1] = key;
        }
        for (std::uint32_t i = 0u; i < k_out; ++i) {
            if (i < n_sel && selected[i] < static_cast<std::int32_t>(visible) &&
                s_row[selected[i]] > -INFINITY) {
                dst[i] = selected[i] + static_cast<std::int32_t>(offset);
            } else {
                dst[i] = -1;
            }
        }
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
        const float sc = decode_e8m0(sc_u8);
        mid_fp8[static_cast<std::size_t>(r) * inter_size + base_n + lane] = encode_e4m3(v / sc);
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
        const float sc = decode_e8m0(sc_u8);
        mid_fp8[static_cast<std::size_t>(slot) * inter_size + base_n + lane] = encode_e4m3(v / sc);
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
        const float sc = decode_e8m0(sc_u8);
        mid_fp8[static_cast<std::size_t>(bi) * inter_size + base_n + lane] = encode_e4m3(v / sc);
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

__global__ void __launch_bounds__(256)
add_moe_and_mhc_post_vec_kernel(const float* __restrict__ moe_f32,
                                const std::uint16_t* __restrict__ sh_bf16,
                                const std::uint16_t* __restrict__ residual,
                                const float* __restrict__ post, const float* __restrict__ comb,
                                std::uint16_t* __restrict__ h_out, std::uint32_t tokens,
                                std::uint32_t hc_mult, std::uint32_t hidden_size) {
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t vec_n = hidden_size >> 3;
    const std::uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || vi >= vec_n) return;

    const float* p = post + static_cast<std::size_t>(t) * hc_mult;
    const float* cm = comb + static_cast<std::size_t>(t) * hc_mult * hc_mult;
    const std::uint16_t* res_t = residual + static_cast<std::size_t>(t) * hc_mult * hidden_size;
    std::uint16_t* dst_t = h_out + static_cast<std::size_t>(t) * hc_mult * hidden_size;

    const float* m_ptr = moe_f32 + static_cast<std::size_t>(t) * hidden_size;
    const float4 m0 = reinterpret_cast<const float4*>(m_ptr)[vi * 2u];
    const float4 m1 = reinterpret_cast<const float4*>(m_ptr)[vi * 2u + 1u];
    const uint4 sv = reinterpret_cast<const uint4*>(
        sh_bf16 + static_cast<std::size_t>(t) * hidden_size)[vi];

    float x[8];
    x[0] = bf16_to_f32(f32_to_bf16_rne(m0.x + bf16_to_f32(static_cast<std::uint16_t>(sv.x & 0xFFFFu))));
    x[1] = bf16_to_f32(f32_to_bf16_rne(m0.y + bf16_to_f32(static_cast<std::uint16_t>(sv.x >> 16))));
    x[2] = bf16_to_f32(f32_to_bf16_rne(m0.z + bf16_to_f32(static_cast<std::uint16_t>(sv.y & 0xFFFFu))));
    x[3] = bf16_to_f32(f32_to_bf16_rne(m0.w + bf16_to_f32(static_cast<std::uint16_t>(sv.y >> 16))));
    x[4] = bf16_to_f32(f32_to_bf16_rne(m1.x + bf16_to_f32(static_cast<std::uint16_t>(sv.z & 0xFFFFu))));
    x[5] = bf16_to_f32(f32_to_bf16_rne(m1.y + bf16_to_f32(static_cast<std::uint16_t>(sv.z >> 16))));
    x[6] = bf16_to_f32(f32_to_bf16_rne(m1.z + bf16_to_f32(static_cast<std::uint16_t>(sv.w & 0xFFFFu))));
    x[7] = bf16_to_f32(f32_to_bf16_rne(m1.w + bf16_to_f32(static_cast<std::uint16_t>(sv.w >> 16))));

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

__global__ void add_bf16_f32_to_bf16_kernel(const float* a_f32, const std::uint16_t* b_bf16,
                                            std::uint16_t* out_bf16, std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out_bf16[i] = f32_to_bf16_rne(a_f32[i] + bf16_to_f32(b_bf16[i]));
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
    const std::uint32_t mix_hc = (2u + hc_mult) * hc_mult;
    const dim3 grid_dot(mix_hc + 1u, kMhcSplitK, tokens);
    mhc_mix_dot_kernel<<<grid_dot, 256u, 0, stream>>>(h, fn, scratch_partials, tokens, hc_mult,
                                                      hidden_size);
    Status st = hip_check(hipGetLastError(), "mhc_mix_dot_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;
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
    if (lin.dtype == TensorDType::F8_E4M3) {
        Status st = launch_act_quant_fp8_32(x_bf16, scratch_fp8, scratch_scale, rows, lin.in_dim, stream);
        if (!st.ok()) return st;
        return launch_linear_prequant(lin, scratch_fp8, scratch_scale, y_bf16, rows, stream);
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
    if (wo_a.dtype == TensorDType::F8_E4M3) {
        Status st = launch_act_quant_fp8_32(o_bf16, scratch_fp8, scratch_scale, rows,
                                            o_groups * group_in_dim, stream);
        if (!st.ok()) return st;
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
                          const std::uint32_t* d_pos) {
    if (tokens == 0u || comp_len == 0u) return Status::make_ok();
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
    select_candidate_blocks_kernel<<<tokens, 256u, 0, stream>>>(
        scores, cand_bits_out, cand_words_stride, tokens, start_pos, ratio, comp_len, block_size,
        topk_blocks, d_pos);
    return hip_check(hipGetLastError(), "select_candidate_blocks_kernel", __FILE__, __LINE__);
}

Status launch_index_topk(const float* scores, std::int32_t* topk_out, std::uint32_t tokens,
                         std::uint32_t start_pos, std::uint32_t ratio, std::uint32_t comp_len,
                         std::uint32_t topk, std::uint32_t offset, hipStream_t stream,
                         const std::uint32_t* d_pos) {
    if (tokens == 0u || comp_len == 0u) return Status::make_ok();
    index_topk_kernel<<<tokens, 256u, 0, stream>>>(scores, topk_out, tokens, start_pos, ratio,
                                                   comp_len, topk, offset, d_pos);
    return hip_check(hipGetLastError(), "index_topk_kernel", __FILE__, __LINE__);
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
                              const std::uint8_t* cur_kv, bool bidir_cur) {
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
    const bool is_f32 = (gate_dtype == TensorDType::F32);
    float* raw_out = scratch_scores;
    float* biased_out = scratch_scores + static_cast<std::size_t>(tokens) * n_experts;
    const dim3 grid((n_experts + 7u) / 8u, tokens);
    moe_router_scores_kernel<<<grid, 256u, 0, stream>>>(
        x, gate_w, is_f32, gate_bias, raw_out, biased_out, tokens, hidden_size, n_experts);
    Status st = hip_check(hipGetLastError(), "moe_router_scores_kernel", __FILE__, __LINE__);
    if (!st.ok()) return st;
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

Status launch_add_bf16_f32_to_bf16(const float* a_f32, const std::uint16_t* b_bf16,
                                   std::uint16_t* out_bf16, std::uint32_t count,
                                   hipStream_t stream) {
    const std::uint32_t blocks = (count + 255u) / 256u;
    add_bf16_f32_to_bf16_kernel<<<blocks, 256u, 0, stream>>>(a_f32, b_bf16, out_bf16, count);
    return hip_check(hipGetLastError(), "add_bf16_f32_to_bf16_kernel", __FILE__, __LINE__);
}

Status launch_add_moe_and_mhc_post(const float* moe_f32, const std::uint16_t* sh_bf16,
                                   const std::uint16_t* residual, const float* post,
                                   const float* comb, std::uint16_t* h_out, std::uint32_t tokens,
                                   std::uint32_t hc_mult, std::uint32_t hidden_size,
                                   hipStream_t stream) {
    if ((hidden_size & 7u) == 0u && hc_mult <= 8u) {
        const std::uint32_t vec_n = hidden_size >> 3;
        const dim3 grid((vec_n + 255u) / 256u, tokens);
        add_moe_and_mhc_post_vec_kernel<<<grid, 256u, 0, stream>>>(
            moe_f32, sh_bf16, residual, post, comb, h_out, tokens, hc_mult, hidden_size);
        return hip_check(hipGetLastError(), "add_moe_and_mhc_post_vec_kernel", __FILE__, __LINE__);
    }
    return Status::unsupported("deepseek41: fused add_moe_and_mhc_post requires hidden%8==0", __FILE__, __LINE__);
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
    const std::uint32_t blocks = (count + 255u) / 256u;
    add_f32_inplace_kernel<<<blocks, 256u, 0, stream>>>(dst, src, count);
    return hip_check(hipGetLastError(), "add_f32_inplace_kernel", __FILE__, __LINE__);
}

}
