#include <shelf/models/deepseek41/checkpoint.h>
#include <shelf/models/deepseek41/config.h>
#include <shelf/models/deepseek41/cpu_mxfp4_moe.h>
#include <shelf/models/deepseek41/engram.h>
#include <shelf/models/deepseek41/executor.h>
#include <shelf/models/deepseek41/online_ngram.h>
#include <shelf/models/deepseek41/ops.h>
#include <shelf/models/deepseek41/prefix_cache.h>
#include <shelf/models/deepseek41/safetensors_index.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace shelf::deepseek41;

std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

int test_cpu_mxfp4_moe() {
    constexpr std::uint32_t H = 64u;
    constexpr std::uint32_t I = 32u;
    std::vector<std::uint8_t> w1_codes(I * (H / 2u), 0x22u);
    std::vector<std::uint8_t> w1_scales(I * (H / 32u), 127u);
    std::vector<std::uint8_t> w3_codes(I * (H / 2u), 0x22u);
    std::vector<std::uint8_t> w3_scales(I * (H / 32u), 127u);
    std::vector<std::uint8_t> w2_codes(H * (I / 2u), 0x22u);
    std::vector<std::uint8_t> w2_scales(H * (I / 32u), 127u);

    HostMxfp4Expert ex{};
    ex.w1 = {w1_codes.data(), w1_scales.data(), I, H};
    ex.w2 = {w2_codes.data(), w2_scales.data(), H, I};
    ex.w3 = {w3_codes.data(), w3_scales.data(), I, H};

    std::vector<std::uint16_t> x_bf16(H, f32_to_bf16(0.125f));
    std::vector<float> out_1t(H, 0.0f);
    std::vector<float> out_4t(H, 0.0f);
    CpuMoeRoute route{0u, 0u, 1.5f};

    CpuMxfp4Moe eng1(1u);
    auto st = eng1.run(&ex, 1u, &route, 1u, x_bf16.data(), 1u, H, I, 10.0f, out_1t.data());
    if (!st.ok()) {
        std::fprintf(stderr, "cpu_mxfp4_moe 1t failed: %s\n", st.message().c_str());
        return 1;
    }

    CpuMxfp4Moe eng4(4u);
    st = eng4.run(&ex, 1u, &route, 1u, x_bf16.data(), 1u, H, I, 10.0f, out_4t.data());
    if (!st.ok()) {
        std::fprintf(stderr, "cpu_mxfp4_moe 4t failed: %s\n", st.message().c_str());
        return 1;
    }

    const float gate = 64.0f * 0.125f;
    const float expected_mid = (gate / (1.0f + std::exp(-gate))) * gate * 1.5f;
    const float expected_out = 32.0f * expected_mid;
    for (std::uint32_t i = 0; i < H; ++i) {
        if (std::fabs(out_1t[i] - out_4t[i]) > 1e-5f) {
            std::fprintf(stderr, "thread mismatch at %u: %f vs %f\n", i, out_1t[i], out_4t[i]);
            return 1;
        }
        if (std::fabs(out_1t[i] - expected_out) / std::fabs(expected_out) > 0.05f) {
            std::fprintf(stderr, "value mismatch at %u: got %f expected ~%f\n", i, out_1t[i], expected_out);
            return 1;
        }
    }

    auto next_u64 = [](std::uint64_t& st) -> std::uint64_t {
        st += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto bf16_to_f32_scalar = [](std::uint16_t b) -> float {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto e8m0_to_f32_scalar = [](std::uint8_t e) -> float {
        if (e == 0u) {
            const std::uint32_t u = 0x00400000u;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }
        const std::uint32_t u = static_cast<std::uint32_t>(e) << 23;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto oracle_moe = [&](const std::vector<HostMxfp4Expert>& experts,
                          const std::vector<CpuMoeRoute>& routes,
                          const std::vector<std::uint16_t>& x_bf16,
                          std::uint32_t tokens, std::uint32_t h_dim, std::uint32_t i_dim,
                          float lim) -> std::vector<float> {
        static constexpr float kE2m1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        auto gemv = [&](const HostMxfp4Matrix& m, const float* x_row, std::uint32_t row) -> float {
            const std::uint32_t kc = m.in_dim >> 1;
            const std::uint32_t ks = m.in_dim >> 5;
            const std::uint8_t* cr = m.codes + static_cast<std::size_t>(row) * kc;
            const std::uint8_t* sr = m.scales + static_cast<std::size_t>(row) * ks;
            float acc = 0.0f;
            for (std::uint32_t g = 0u; g < ks; ++g) {
                const float sc = e8m0_to_f32_scalar(sr[g]);
                float gsum = 0.0f;
                for (std::uint32_t j = 0u; j < 16u; ++j) {
                    const std::uint8_t b = cr[g * 16u + j];
                    const float w0 = kE2m1[b & 0x0Fu] * sc;
                    const float w1 = kE2m1[(b >> 4) & 0x0Fu] * sc;
                    gsum += w0 * x_row[g * 32u + j * 2u] + w1 * x_row[g * 32u + j * 2u + 1u];
                }
                acc += gsum;
            }
            return acc;
        };
        std::vector<float> out(static_cast<std::size_t>(tokens) * h_dim, 0.0f);
        std::vector<float> x_f32(h_dim);
        std::vector<float> mid(i_dim);
        for (const auto& rt : routes) {
            const auto& ex = experts[rt.expert];
            for (std::uint32_t d = 0u; d < h_dim; ++d) {
                x_f32[d] = bf16_to_f32_scalar(x_bf16[static_cast<std::size_t>(rt.token) * h_dim + d]);
            }
            for (std::uint32_t r = 0u; r < i_dim; ++r) {
                float g = gemv(ex.w1, x_f32.data(), r);
                float u = gemv(ex.w3, x_f32.data(), r);
                if (lim > 0.0f) {
                    u = std::clamp(u, -lim, lim);
                    g = std::min(g, lim);
                }
                mid[r] = (g / (1.0f + std::exp(-g))) * u * rt.weight;
            }
            float* dst = out.data() + static_cast<std::size_t>(rt.token) * h_dim;
            for (std::uint32_t r = 0u; r < h_dim; ++r) {
                dst[r] += gemv(ex.w2, mid.data(), r);
            }
        }
        return out;
    };

    {
        std::uint64_t rng_st = 20261216ULL;
        constexpr std::uint32_t kH = 2560u;
        constexpr std::uint32_t kI = 128u;
        constexpr std::uint32_t kE = 4u;
        std::vector<std::vector<std::uint8_t>> c_store(kE * 3u);
        std::vector<std::vector<std::uint8_t>> s_store(kE * 3u);
        std::vector<HostMxfp4Expert> rand_ex(kE);
        auto fill_mat = [&](std::size_t idx, std::uint32_t rows, std::uint32_t cols) -> HostMxfp4Matrix {
            c_store[idx].resize(rows * (cols / 2u));
            s_store[idx].resize(rows * (cols / 32u));
            for (auto& b : c_store[idx]) b = static_cast<std::uint8_t>(next_u64(rng_st) & 0xFFu);
            for (auto& s : s_store[idx]) s = static_cast<std::uint8_t>(120u + (next_u64(rng_st) % 7u));
            return HostMxfp4Matrix{c_store[idx].data(), s_store[idx].data(), rows, cols};
        };
        for (std::uint32_t e = 0u; e < kE; ++e) {
            rand_ex[e].w1 = fill_mat(e * 3u + 0u, kI, kH);
            rand_ex[e].w2 = fill_mat(e * 3u + 1u, kH, kI);
            rand_ex[e].w3 = fill_mat(e * 3u + 2u, kI, kH);
        }

        const std::vector<std::uint32_t> tok_cases = {1u, 3u, 7u, 13u};
        CpuMxfp4Moe eng_8(8u);
        for (std::uint32_t tc_toks : tok_cases) {
            std::vector<std::uint16_t> rx(static_cast<std::size_t>(tc_toks) * kH);
            for (auto& xv : rx) {
                const float fv = static_cast<float>(static_cast<int>(next_u64(rng_st) % 201u) - 100) * 0.01f;
                xv = f32_to_bf16(fv);
            }
            std::vector<CpuMoeRoute> rroutes;
            if (tc_toks == 1u) {
                rroutes.push_back(CpuMoeRoute{0u, 0u, 1.2f});
                rroutes.push_back(CpuMoeRoute{1u, 0u, 0.8f});
            } else if (tc_toks == 3u) {
                for (std::uint32_t t = 0u; t < 3u; ++t) {
                    rroutes.push_back(CpuMoeRoute{0u, t, 0.7f});
                    rroutes.push_back(CpuMoeRoute{2u, t, 0.5f});
                }
            } else if (tc_toks == 7u) {
                for (std::uint32_t t = 0u; t < 7u; ++t) {
                    rroutes.push_back(CpuMoeRoute{0u, t, 0.6f});
                }
                rroutes.push_back(CpuMoeRoute{1u, 2u, 0.9f});
                rroutes.push_back(CpuMoeRoute{1u, 5u, 0.4f});
            } else {
                rroutes.push_back(CpuMoeRoute{3u, 0u, 1.1f});
                for (std::uint32_t t = 0u; t < 3u; ++t) rroutes.push_back(CpuMoeRoute{2u, t, 0.5f});
                for (std::uint32_t t = 1u; t < 6u; ++t) rroutes.push_back(CpuMoeRoute{1u, t, 0.4f});
                for (std::uint32_t t = 2u; t < 11u; ++t) rroutes.push_back(CpuMoeRoute{0u, t, 0.3f});
            }

            std::vector<float> o1(static_cast<std::size_t>(tc_toks) * kH, 1234.5f);
            std::vector<float> o8(static_cast<std::size_t>(tc_toks) * kH, 1234.5f);
            st = eng1.run(rand_ex.data(), kE, rroutes.data(), static_cast<std::uint32_t>(rroutes.size()),
                          rx.data(), tc_toks, kH, kI, 10.0f, o1.data());
            if (!st.ok()) {
                std::fprintf(stderr, "rand cpu_mxfp4_moe 1t failed (%u): %s\n", tc_toks, st.message().c_str());
                return 1;
            }
            st = eng_8.run(rand_ex.data(), kE, rroutes.data(), static_cast<std::uint32_t>(rroutes.size()),
                           rx.data(), tc_toks, kH, kI, 10.0f, o8.data());
            if (!st.ok()) {
                std::fprintf(stderr, "rand cpu_mxfp4_moe 8t failed (%u): %s\n", tc_toks, st.message().c_str());
                return 1;
            }
            const auto oref = oracle_moe(rand_ex, rroutes, rx, tc_toks, kH, kI, 10.0f);

            double dot = 0.0, n_got = 0.0, n_ref = 0.0, diff2 = 0.0;
            float max_t_diff = 0.0f;
            for (std::size_t i = 0; i < o1.size(); ++i) {
                const float td = std::fabs(o1[i] - o8[i]);
                if (td > max_t_diff) max_t_diff = td;
                dot += static_cast<double>(o8[i]) * static_cast<double>(oref[i]);
                n_got += static_cast<double>(o8[i]) * static_cast<double>(o8[i]);
                n_ref += static_cast<double>(oref[i]) * static_cast<double>(oref[i]);
                const double d = static_cast<double>(o8[i]) - static_cast<double>(oref[i]);
                diff2 += d * d;
            }
            const double cos = (n_got > 0.0 && n_ref > 0.0) ? (dot / (std::sqrt(n_got) * std::sqrt(n_ref))) : 1.0;
            const double rel_err = (n_ref > 0.0) ? std::sqrt(diff2 / n_ref) : 0.0;
            if (max_t_diff > 1e-4f || cos <= 0.999 || rel_err >= 0.03) {
                std::fprintf(stderr,
                             "rand cpu_mxfp4_moe check failed (tokens=%u): max_t_diff=%g cos=%g rel_err=%g\n",
                             tc_toks, max_t_diff, cos, rel_err);
                return 1;
            }
        }

        std::vector<float> zero_dirty(4u * 5120u, 1234.5f);
        st = eng_8.run(rand_ex.data(), kE, nullptr, 0u, nullptr, 4u, 5120u, kI, 10.0f, zero_dirty.data());
        if (!st.ok()) {
            std::fprintf(stderr, "zero route cpu_mxfp4_moe failed: %s\n", st.message().c_str());
            return 1;
        }
        for (float v : zero_dirty) {
            if (v != 0.0f) {
                std::fprintf(stderr, "zero route dirty output not cleared: %g\n", v);
                return 1;
            }
        }
    }

    {
        std::uint64_t rng_st = 20261217ULL;
        constexpr std::uint32_t kH2 = 256u;
        constexpr std::uint32_t kI2 = 256u;
        constexpr std::uint32_t kE2 = 16u;
        std::vector<std::vector<std::uint8_t>> c_store2(kE2 * 3u);
        std::vector<std::vector<std::uint8_t>> s_store2(kE2 * 3u);
        std::vector<HostMxfp4Expert> ex2(kE2);
        auto fill_mat2 = [&](std::size_t idx, std::uint32_t rows, std::uint32_t cols) -> HostMxfp4Matrix {
            c_store2[idx].resize(rows * (cols / 2u));
            s_store2[idx].resize(rows * (cols / 32u));
            for (auto& b : c_store2[idx]) b = static_cast<std::uint8_t>(next_u64(rng_st) & 0xFFu);
            for (auto& s : s_store2[idx]) s = static_cast<std::uint8_t>(121u + (next_u64(rng_st) % 6u));
            return HostMxfp4Matrix{c_store2[idx].data(), s_store2[idx].data(), rows, cols};
        };
        for (std::uint32_t e = 0u; e < kE2; ++e) {
            ex2[e].w1 = fill_mat2(e * 3u + 0u, kI2, kH2);
            ex2[e].w2 = fill_mat2(e * 3u + 1u, kH2, kI2);
            ex2[e].w3 = fill_mat2(e * 3u + 2u, kI2, kH2);
        }

        const std::uint32_t counts[kE2] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 11u, 37u, 1u, 2u, 3u, 4u, 5u, 1u, 2u};
        auto run_fused_case = [&](std::uint32_t tc_toks, bool extreme_vals) -> int {
            std::vector<std::uint16_t> rx(static_cast<std::size_t>(tc_toks) * kH2, 0u);
            for (std::uint32_t t = 0u; t < tc_toks; ++t) {
                if (extreme_vals && t == 0u) continue;
                for (std::uint32_t d = 0u; d < kH2; ++d) {
                    float fv = static_cast<float>(static_cast<int>(next_u64(rng_st) % 201u) - 100) * 0.01f;
                    if (extreme_vals && (t == 1u || t == 2u)) {
                        fv = (t == 1u) ? -12.0f : 12.0f;
                    }
                    rx[static_cast<std::size_t>(t) * kH2 + d] = f32_to_bf16(fv);
                }
            }
            std::vector<CpuMoeRoute> rroutes;
            std::uint32_t tok_cur = 0u;
            for (std::uint32_t e = 0u; e < kE2; ++e) {
                for (std::uint32_t c = 0u; c < counts[e]; ++c) {
                    const std::uint32_t tok = (tok_cur++) % tc_toks;
                    const float wt = 0.25f + 0.05f * static_cast<float>((e + c) % 5u);
                    rroutes.push_back(CpuMoeRoute{e, tok, wt});
                }
            }

            CpuMxfp4Moe eng_f1(1u);
            CpuMxfp4Moe eng_f4(4u);
            std::vector<float> o1(static_cast<std::size_t>(tc_toks) * kH2, 1234.5f);
            std::vector<float> o4(static_cast<std::size_t>(tc_toks) * kH2, 1234.5f);
            auto st1 = eng_f1.run(ex2.data(), kE2, rroutes.data(), static_cast<std::uint32_t>(rroutes.size()),
                                  rx.data(), tc_toks, kH2, kI2, 7.0f, o1.data());
            auto st4 = eng_f4.run(ex2.data(), kE2, rroutes.data(), static_cast<std::uint32_t>(rroutes.size()),
                                  rx.data(), tc_toks, kH2, kI2, 7.0f, o4.data());
            if (!st1.ok() || !st4.ok()) {
                std::fprintf(stderr, "fused cpu_mxfp4_moe failed (toks=%u)\n", tc_toks);
                return 1;
            }
            const auto oref = oracle_moe(ex2, rroutes, rx, tc_toks, kH2, kI2, 7.0f);
            double dot = 0.0, n_got = 0.0, n_ref = 0.0, diff2 = 0.0;
            float max_t_diff = 0.0f;
            for (std::size_t i = 0; i < o1.size(); ++i) {
                if (!std::isfinite(o4[i])) {
                    std::fprintf(stderr, "non-finite output at %zu (toks=%u)\n", i, tc_toks);
                    return 1;
                }
                const float td = std::fabs(o1[i] - o4[i]);
                if (td > max_t_diff) max_t_diff = td;
                dot += static_cast<double>(o4[i]) * static_cast<double>(oref[i]);
                n_got += static_cast<double>(o4[i]) * static_cast<double>(o4[i]);
                n_ref += static_cast<double>(oref[i]) * static_cast<double>(oref[i]);
                const double d = static_cast<double>(o4[i]) - static_cast<double>(oref[i]);
                diff2 += d * d;
            }
            const double cos = (n_got > 0.0 && n_ref > 0.0) ? (dot / (std::sqrt(n_got) * std::sqrt(n_ref))) : 1.0;
            const double rel_err = (n_ref > 0.0) ? std::sqrt(diff2 / n_ref) : 0.0;
            if (max_t_diff > 1e-3f || cos <= 0.999 || rel_err >= 0.03) {
                std::fprintf(stderr,
                             "fused cpu_mxfp4_moe mismatch (toks=%u extreme=%d): max_t_diff=%g cos=%g rel_err=%g\n",
                             tc_toks, static_cast<int>(extreme_vals), max_t_diff, cos, rel_err);
                return 1;
            }
            return 0;
        };

        if (run_fused_case(100u, false) != 0) return 1;
        if (run_fused_case(40u, false) != 0) return 1;
        if (run_fused_case(48u, true) != 0) return 1;
    }
    return 0;
}

int test_config_and_engram_nvme() {
    const std::string dir = "/tmp/shelf_test_deepseek41_unit";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    {
        std::ofstream f(dir + "/config.json");
        f << R"({
            "model_type": "deepseek_v41",
            "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
            "quantization_config": {"weight_block_size": [32, 32], "expert_dtype": "fp4"},
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 32, "hidden_size": 64, "moe_intermediate_size": 32,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 1,
                "head_dim": 64, "qk_rope_head_dim": 32, "q_lora_rank": 32,
                "o_lora_rank": 16, "o_groups": 2, "sliding_window": 4,
                "max_position_embeddings": 64, "n_routed_experts": 4, "n_shared_experts": 1,
                "num_experts_per_tok": 2, "scoring_func": "sqrtsoftplus",
                "norm_topk_prob": true, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20, "rope_theta": 10000.0, "compress_rope_theta": 40000.0,
                "compress_ratios": [0, 0], "kv_source_layer_ids": [], "index_source_layer_ids": [],
                "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
                "engram_layer_ids": [1], "engram_num_embeddings": [36],
                "engram_max_ngram_size": 2, "engram_vocab_size": 17,
                "engram_n_heads": 2, "engram_head_dim": 32,
                "engram_pad_token_id": 2, "engram_compressed_vocab_size": 16
            }
        })";
    }

    auto cfg_res = load_config(dir);
    if (!cfg_res.ok()) {
        std::fprintf(stderr, "load_config failed: %s\n", cfg_res.status().message().c_str());
        return 1;
    }
    const auto& cfg = cfg_res.value();
    if (cfg.engram_index(1u) != 0 || cfg.engram_index(0u) != -1) {
        std::fprintf(stderr, "engram_index mismatch\n");
        return 1;
    }

    {
        std::vector<std::uint8_t> ew(36u * 32u);
        std::vector<std::uint8_t> es(36u * 1u);
        for (std::size_t row = 0u; row < 36u; ++row) {
            es[row] = static_cast<std::uint8_t>(126u + (row & 3u));
            for (std::size_t col = 0u; col < 32u; ++col) {
                ew[row * 32u + col] = static_cast<std::uint8_t>(0x28u + ((row * 3u + col) & 0x1Fu));
            }
        }
        const std::string hdr =
            R"({"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[36,32],"data_offsets":[0,1152]},)"
            R"("layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[36,1],"data_offsets":[1152,1188]}})";
        const std::uint64_t hlen = hdr.size();
        std::ofstream sf(dir + "/model.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        sf.write(reinterpret_cast<const char*>(ew.data()), static_cast<std::streamsize>(ew.size()));
        sf.write(reinterpret_cast<const char*>(es.data()), static_cast<std::streamsize>(es.size()));
    }

    {
        std::ofstream mf(dir + "/engram_token_map.bin", std::ios::binary);
        const std::uint32_t hdr[5] = {0x4D475344u, 1u, 32u, 16u, 1u};
        const std::uint32_t lhdr[2] = {1u, 2u};
        const std::int64_t mults[2] = {101, 203};
        mf.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        mf.write(reinterpret_cast<const char*>(lhdr), sizeof(lhdr));
        mf.write(reinterpret_cast<const char*>(mults), sizeof(mults));
        for (std::int32_t i = 0; i < 32; ++i) {
            const std::int32_t v = i % 16;
            mf.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
    }

    auto idx_res = SafetensorsIndex::open(dir);
    if (!idx_res.ok()) {
        std::fprintf(stderr, "SafetensorsIndex::open failed: %s\n", idx_res.status().message().c_str());
        return 1;
    }
    auto eng_res = NvmeEngram::create(cfg, idx_res.value(), dir + "/engram_token_map.bin", true);
    if (!eng_res.ok()) {
        std::fprintf(stderr, "NvmeEngram::create failed: %s\n", eng_res.status().message().c_str());
        return 1;
    }
    auto eng = eng_res.release();
    auto eng2_res = NvmeEngram::create(cfg, idx_res.value(), dir + "/engram_token_map.bin", true);
    if (!eng2_res.ok()) {
        std::fprintf(stderr, "NvmeEngram::create(2) failed: %s\n", eng2_res.status().message().c_str());
        return 1;
    }
    auto eng2 = eng2_res.release();

    const std::uint32_t rep_tids[6] = {3u, 5u, 7u, 3u, 5u, 7u};
    std::vector<std::uint64_t> hashes;
    eng.compute_hashes(rep_tids, 6u, hashes);
    std::vector<std::uint16_t> multi_out;
    auto st = eng.fetch_layer_bf16(0u, hashes.data(), 6u, idx_res.value(), multi_out);
    if (!st.ok() || multi_out.size() != 6u * 2u * 32u) {
        std::fprintf(stderr, "fetch_layer_bf16 failed\n");
        return 1;
    }

    std::vector<std::uint16_t> seq_out;
    seq_out.reserve(6u * 2u * 32u);
    for (std::size_t t = 0u; t < 6u; ++t) {
        std::vector<std::uint64_t> h1;
        eng2.compute_hashes(&rep_tids[t], 1u, h1);
        std::vector<std::uint16_t> o1;
        st = eng2.fetch_layer_bf16(0u, h1.data(), 1u, idx_res.value(), o1);
        if (!st.ok() || o1.size() != 2u * 32u) {
            std::fprintf(stderr, "sequential fetch_layer_bf16 failed\n");
            return 1;
        }
        seq_out.insert(seq_out.end(), o1.begin(), o1.end());
    }
    if (multi_out != seq_out) {
        std::fprintf(stderr, "engram multi-token dedup/sort mismatch against sequential lookup\n");
        return 1;
    }

    auto ram_res = NvmeEngram::create(cfg, idx_res.value(), dir + "/engram_token_map.bin", true,
                                      EngramScaleCacheMode::Ram, 0u);
    if (!ram_res.ok()) {
        std::fprintf(stderr, "NvmeEngram::create(ram) failed: %s\n", ram_res.status().message().c_str());
        return 1;
    }
    auto eng_ram = ram_res.release();
    if (!eng_ram.scale_ram_enabled() || eng_ram.scale_ram_bytes() != 36u) {
        std::fprintf(stderr, "engram scale ram metadata mismatch\n");
        return 1;
    }
    std::vector<std::uint64_t> hashes_ram;
    eng_ram.compute_hashes(rep_tids, 6u, hashes_ram);
    std::vector<std::uint16_t> ram_out;
    eng_ram.start_prefetch(0u, hashes_ram.data(), 6u, idx_res.value(), ram_out);
    st = eng_ram.wait_prefetch();
    if (!st.ok() || ram_out != multi_out) {
        std::fprintf(stderr, "engram scale ram bf16 mismatch against off mode\n");
        return 1;
    }
    const auto ram_stats = eng_ram.io_stats();
    if (ram_stats.scale_reqs != 0u || ram_stats.scale_bytes != 0u || ram_stats.weight_reqs == 0u) {
        std::fprintf(stderr, "engram scale ram performed unexpected scale I/O: s_reqs=%llu w_reqs=%llu\n",
                     static_cast<unsigned long long>(ram_stats.scale_reqs),
                     static_cast<unsigned long long>(ram_stats.weight_reqs));
        return 1;
    }
    const auto off_stats = eng.io_stats();
    if (off_stats.scale_reqs == 0u) {
        std::fprintf(stderr, "engram off mode expected non-zero scale_reqs\n");
        return 1;
    }

    auto oom_res = NvmeEngram::create(cfg, idx_res.value(), dir + "/engram_token_map.bin", true,
                                      EngramScaleCacheMode::Ram, UINT64_MAX - 1u);
    if (!oom_res.ok() || oom_res.value().scale_ram_enabled()) {
        std::fprintf(stderr, "engram scale ram OOM fallback failed\n");
        return 1;
    }
    auto oom_eng = oom_res.release();
    std::vector<std::uint64_t> hashes_oom;
    oom_eng.compute_hashes(rep_tids, 6u, hashes_oom);
    std::vector<std::uint16_t> oom_out;
    if (!oom_eng.fetch_layer_bf16(0u, hashes_oom.data(), 6u, idx_res.value(), oom_out).ok() ||
        oom_out != multi_out) {
        std::fprintf(stderr, "engram scale ram OOM fallback lookup mismatch\n");
        return 1;
    }

    bool has_distinct = false;
    for (std::size_t i = 64u; i < multi_out.size(); ++i) {
        if (multi_out[i] != multi_out[i % 64u]) {
            has_distinct = true;
            break;
        }
    }
    if (!has_distinct) {
        std::fprintf(stderr, "engram test rows unexpectedly identical\n");
        return 1;
    }
    eng.restore_history(rep_tids, 1u);
    if (eng.history_size() != 1u) {
        std::fprintf(stderr, "restore_history failed\n");
        return 1;
    }
    if (v41_win_row_bytes(512u) != 528u || v41_win_row_bytes(64u) != 80u ||
        v41_comp_row_bytes(512u) != 288u || v41_comp_row_bytes(64u) != 48u ||
        v41_idx_k_row_bytes(128u) != 68u || v41_idx_k_row_bytes(32u) != 20u) {
        std::fprintf(stderr, "v41 kv row bytes mismatch\n");
        return 1;
    }

    Config lc{};
    lc.vocab_size = 129280u;
    lc.hidden_size = 5120u;
    lc.moe_intermediate_size = 2304u;
    lc.num_hidden_layers = 40u;
    lc.num_attention_heads = 64u;
    lc.head_dim = 512u;
    lc.q_lora_rank = 1280u;
    lc.o_lora_rank = 1024u;
    lc.o_groups = 8u;
    lc.sliding_window = 128u;
    lc.n_routed_experts = 384u;
    lc.num_experts_per_tok = 6u;
    lc.compress_ratios.assign(40u, 1u);
    for (std::uint32_t i = 0u; i < 20u; ++i) lc.compress_ratios[i] = 2u;
    lc.kv_source_layer_ids = {2u, 8u, 14u, 20u};
    lc.index_source_layer_ids = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    lc.index_n_heads = 32u;
    lc.index_head_dim = 128u;
    lc.index_topk = 512u;
    lc.candidate_topk_blocks = 2048u;
    lc.candidate_block_size = 8u;
    lc.hc_mult = 4u;
    lc.engram_head_dim = 256u;
    lc.num_nextn_predict_layers = 3u;
    lc.dspark_block_size = 5u;
    lc.dspark_target_layer_ids = {37u, 38u, 39u};
    lc.dspark_markov_rank = 256u;
    lc.dspark_n_routed_experts = 128u;
    lc.dspark_num_experts_per_tok = 3u;

    ExecutorOptions eo128{};
    eo128.max_seq_len = 131072u;
    eo128.max_prefill_tokens = 1024u;
    eo128.kv_cache_v41 = true;
    const std::size_t est128 = Executor::estimate_primary_vram_bytes(lc, 40u, true, true, 24u, eo128);
    ExecutorOptions eo1m = eo128;
    eo1m.max_seq_len = 1048576u;
    const std::size_t est1m = Executor::estimate_primary_vram_bytes(lc, 40u, true, true, 24u, eo1m);
    if (est128 >= (std::size_t{1} << 30) || est1m >= (std::size_t{1800} << 20) || est1m <= est128) {
        std::fprintf(stderr, "estimate_primary_vram_bytes out of bounds: 128k=%zu 1m=%zu\n", est128, est1m);
        return 1;
    }

    std::filesystem::remove_all(dir);
    return 0;
}

int test_prefix_cache() {
    PrefixCache cache;
    cache.configure(true, 2u, 1024u);
    if (!cache.enabled()) return 1;

    auto make_cp = [](std::initializer_list<std::uint32_t> toks, bool has_ds, std::size_t kv_len) {
        PrefixCheckpoint cp{};
        cp.tokens.assign(toks);
        cp.has_dspark_kv = has_ds;
        cp.win_kv.assign(kv_len, 1u);
        return cp;
    };

    cache.put(make_cp({1u, 2u, 3u, 4u}, true, 16u));
    cache.put(make_cp({1u, 2u, 3u, 4u, 5u, 6u}, false, 16u));

    const std::vector<std::uint32_t> q1 = {1u, 2u, 3u, 4u, 5u, 6u, 7u};
    const auto* best_ds = cache.find_best_strict_prefix(q1.data(), q1.size(), true);
    if (best_ds == nullptr || best_ds->tokens.size() != 4u) {
        std::fprintf(stderr, "prefix_cache dspark filter mismatch\n");
        return 1;
    }
    const auto* best_any = cache.find_best_strict_prefix(q1.data(), q1.size(), false);
    if (best_any == nullptr || best_any->tokens.size() != 6u) {
        std::fprintf(stderr, "prefix_cache longest strict prefix mismatch\n");
        return 1;
    }

    const std::vector<std::uint32_t> exact_q = {1u, 2u, 3u, 4u};
    const auto* no_strict = cache.find_best_strict_prefix(exact_q.data(), exact_q.size(), false);
    if (no_strict != nullptr) {
        std::fprintf(stderr, "prefix_cache should not return exact match as strict prefix\n");
        return 1;
    }

    cache.put(make_cp({1u, 2u, 3u, 4u, 5u, 6u}, true, 16u));
    if (cache.size() != 2u) {
        std::fprintf(stderr, "prefix_cache exact dedup/upgrade failed: size=%zu\n", cache.size());
        return 1;
    }
    (void)cache.has_exact(exact_q.data(), exact_q.size(), true);
    cache.put(make_cp({9u, 10u, 11u}, true, 16u));
    if (cache.size() != 2u || !cache.has_exact(exact_q.data(), exact_q.size(), true)) {
        std::fprintf(stderr, "prefix_cache LRU eviction failed\n");
        return 1;
    }
    if (cache.has_exact(q1.data(), 6u, false)) {
        std::fprintf(stderr, "prefix_cache failed to evict LRU entry\n");
        return 1;
    }
    return 0;
}

int test_online_ngram() {
    OnlineNgram ng;
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.max_drafts = 7u;
    ng.configure(cfg);
    ng.reset();

    const std::vector<std::uint32_t> seq = {
        10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u,
        99u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
    };
    ng.ingest_span(seq.data(), seq.size());

    auto prep = ng.prepare_direct(7u, false, true);
    if (!prep.skip_drafter || prep.match_len != 8u || prep.tokens.size() != 7u ||
        prep.tokens[0] != 18u || prep.tokens[4] != 22u) {
        std::fprintf(stderr, "online_ngram direct skip failed\n");
        return 1;
    }

    ng.reset();
    const std::vector<std::uint32_t> seq_med = {
        30u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 39u,
        88u, 30u, 31u, 32u, 33u,
    };
    ng.ingest_span(seq_med.data(), seq_med.size());
    auto prep_med = ng.prepare_direct(7u, false, true);
    if (prep_med.skip_drafter || !prep_med.has_medium || prep_med.match_len != 4u) {
        std::fprintf(stderr, "online_ngram medium prepare failed\n");
        return 1;
    }
    std::vector<std::uint32_t> drafts = {34u, 35u};
    std::vector<std::uint8_t> is_ng = {0u, 0u};
    if (!ng.extend_drafts(prep_med, drafts, is_ng, 7u, false, true) ||
        drafts.size() != 7u || drafts[2] != 36u || drafts[5] != 39u ||
        is_ng[0] != 0u || is_ng[2] != 1u) {
        std::fprintf(stderr, "online_ngram agreement tail extension failed\n");
        return 1;
    }

    ng.reset();
    const std::vector<std::uint32_t> seq_tail = {
        40u, 41u, 42u, 43u, 44u, 45u, 46u, 47u, 48u, 49u, 50u,
        77u, 78u, 40u, 41u,
    };
    ng.ingest_span(seq_tail.data(), seq_tail.size());
    auto prep_t = ng.prepare_direct(7u, false, true);
    std::vector<std::uint32_t> t_drafts = {42u, 43u, 44u};
    std::vector<std::uint8_t> t_ng = {0u, 0u, 0u};
    if (!ng.extend_drafts(prep_t, t_drafts, t_ng, 7u, false, true) ||
        t_drafts.size() != 7u || t_drafts[3] != 45u || t_drafts[6] != 48u) {
        std::fprintf(stderr, "online_ngram suffix tail extension failed\n");
        return 1;
    }

    const std::vector<std::uint32_t> committed = {42u, 43u, 44u, 999u};
    ng.ingest_span(committed.data(), committed.size());
    auto prep_res = ng.prepare_direct(7u, false, true);
    std::vector<std::uint32_t> r_drafts = {46u, 47u, 48u};
    std::vector<std::uint8_t> r_ng = {0u, 0u, 0u};
    if (!ng.extend_drafts(prep_res, r_drafts, r_ng, 7u, false, true) ||
        r_drafts.size() != 7u || r_drafts[3] != 49u || r_drafts[4] != 50u ||
        r_drafts[5] != 77u || r_drafts[6] != 78u) {
        std::fprintf(stderr, "online_ngram cursor resume failed\n");
        return 1;
    }

    ng.record_ngram_outcome(0u);
    ng.record_ngram_outcome(0u);
    auto prep_cool = ng.prepare_direct(7u, false, true);
    if (!prep_cool.cooling) {
        std::fprintf(stderr, "online_ngram cooldown failed\n");
        return 1;
    }

    auto prep_st = ng.prepare_direct(7u, true, true);
    if (!prep_st.cooling || prep_st.skip_drafter) {
        std::fprintf(stderr, "online_ngram stochastic cooling check failed\n");
        return 1;
    }
    return 0;
}

int test_expert_profile_and_keep_map() {
    for (std::size_t n = 0u; n <= 120u; ++n) {
        const std::size_t expected = (n >= 4u) ? (n / 3u) : 0u;
        const std::size_t got = compute_gpu_protect_count(n, 1.0f / 3.0f);
        if (got != expected) {
            std::fprintf(stderr, "protect_count mismatch at n=%zu: got %zu expected %zu\n", n, got, expected);
            return 1;
        }
    }
    if (compute_gpu_protect_count(10u, 0.0f) != 0u ||
        compute_gpu_protect_count(10u, 0.5f) != 5u ||
        compute_gpu_protect_count(10u, 1.0f) != 10u ||
        compute_gpu_protect_count(3u, 0.5f) != 0u) {
        std::fprintf(stderr, "protect_count boundary mismatch\n");
        return 1;
    }

    const std::string dir = "/tmp/shelf_test_deepseek41_profile_keep";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    Config cfg{};
    cfg.n_routed_experts = 4u;
    cfg.num_experts_per_tok = 2u;

    const std::string json_path = dir + "/prof.json";
    {
        std::ofstream f(json_path);
        f << R"({"format":"shelf-expert-stats/1","counts":{"decode":[[0,0,0,0],[0,0,0,0]],"prefill":[[10,20,30,40],[4,0,6,0]]}})";
    }
    const std::string txt_path = dir + "/counts.txt";
    {
        std::ofstream f(txt_path);
        f << "# comment line\n\n0 10 20 30 40\n1 4 0 6 0\n2 1 1 1 1\n";
    }

    auto pj = load_expert_priors(cfg, 2u, json_path);
    auto pt = load_expert_priors(cfg, 2u, txt_path);
    if (!pj.ok() || !pt.ok()) {
        std::fprintf(stderr, "load_expert_priors failed: json=%s txt=%s\n",
                     pj.ok() ? "ok" : pj.status().message().c_str(),
                     pt.ok() ? "ok" : pt.status().message().c_str());
        return 1;
    }
    for (std::size_t l = 0u; l < 2u; ++l) {
        for (std::size_t e = 0u; e < 4u; ++e) {
            if (std::fabs(pj.value()[l][e] - pt.value()[l][e]) > 1e-6f) {
                std::fprintf(stderr, "priors json vs txt mismatch at (%zu,%zu)\n", l, e);
                return 1;
            }
        }
    }
    if (std::fabs(pt.value()[0][2] - 0.30f) > 1e-5f || std::fabs(pt.value()[1][2] - 0.60f) > 1e-5f) {
        std::fprintf(stderr, "priors normalized values unexpected\n");
        return 1;
    }

    const std::string flat_keep = dir + "/keep_flat.json";
    {
        std::ofstream f(flat_keep);
        f << R"({"0":[3,1],"1":[0,2,2]})";
    }
    const std::string wrap_keep = dir + "/keep_wrap.json";
    {
        std::ofstream f(wrap_keep);
        f << R"({"meta":1,"keep":{"0":[1,3],"1":[0,2]}})";
    }
    auto kf = load_expert_keep_mask(cfg, 2u, flat_keep);
    auto kw = load_expert_keep_mask(cfg, 2u, wrap_keep);
    if (!kf.ok() || !kw.ok() || kf.value() != kw.value()) {
        std::fprintf(stderr, "load_expert_keep_mask valid load failed\n");
        return 1;
    }
    if (kf.value()[0][0] != 0u || kf.value()[0][1] != 1u || kf.value()[0][2] != 0u || kf.value()[0][3] != 1u ||
        kf.value()[1][0] != 1u || kf.value()[1][1] != 0u || kf.value()[1][2] != 1u || kf.value()[1][3] != 0u) {
        std::fprintf(stderr, "keep mask bit layout mismatch\n");
        return 1;
    }

    const std::string bad_missing = dir + "/bad_missing.json";
    {
        std::ofstream f(bad_missing);
        f << R"({"0":[0,1]})";
    }
    const std::string bad_range = dir + "/bad_range.json";
    {
        std::ofstream f(bad_range);
        f << R"({"0":[0,4],"1":[1,2]})";
    }
    const std::string bad_few = dir + "/bad_few.json";
    {
        std::ofstream f(bad_few);
        f << R"({"0":[1,1],"1":[0,2]})";
    }
    if (load_expert_keep_mask(cfg, 2u, bad_missing).ok() ||
        load_expert_keep_mask(cfg, 2u, bad_range).ok() ||
        load_expert_keep_mask(cfg, 2u, bad_few).ok()) {
        std::fprintf(stderr, "keep mask validation should reject invalid inputs\n");
        return 1;
    }

    if (v41_win_row_bytes(512u) != 528u || v41_win_row_bytes(64u) != 80u ||
        v41_comp_row_bytes(512u) != 288u || v41_comp_row_bytes(64u) != 48u ||
        v41_idx_k_row_bytes(128u) != 68u || v41_idx_k_row_bytes(32u) != 20u) {
        std::fprintf(stderr, "v41 kv row bytes mismatch\n");
        return 1;
    }

    Config lc{};
    lc.vocab_size = 129280u;
    lc.hidden_size = 5120u;
    lc.moe_intermediate_size = 2304u;
    lc.num_hidden_layers = 40u;
    lc.num_attention_heads = 64u;
    lc.head_dim = 512u;
    lc.q_lora_rank = 1280u;
    lc.o_lora_rank = 1024u;
    lc.o_groups = 8u;
    lc.sliding_window = 128u;
    lc.n_routed_experts = 384u;
    lc.num_experts_per_tok = 6u;
    lc.compress_ratios.assign(40u, 1u);
    for (std::uint32_t i = 0u; i < 20u; ++i) lc.compress_ratios[i] = 2u;
    lc.kv_source_layer_ids = {2u, 8u, 14u, 20u};
    lc.index_source_layer_ids = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    lc.index_n_heads = 32u;
    lc.index_head_dim = 128u;
    lc.index_topk = 512u;
    lc.candidate_topk_blocks = 2048u;
    lc.candidate_block_size = 8u;
    lc.hc_mult = 4u;
    lc.engram_head_dim = 256u;
    lc.num_nextn_predict_layers = 3u;
    lc.dspark_block_size = 5u;
    lc.dspark_target_layer_ids = {37u, 38u, 39u};
    lc.dspark_markov_rank = 256u;
    lc.dspark_n_routed_experts = 128u;
    lc.dspark_num_experts_per_tok = 3u;

    ExecutorOptions eo128{};
    eo128.max_seq_len = 131072u;
    eo128.max_prefill_tokens = 1024u;
    eo128.kv_cache_v41 = true;
    const std::size_t est128 = Executor::estimate_primary_vram_bytes(lc, 40u, true, true, 24u, eo128);
    ExecutorOptions eo1m = eo128;
    eo1m.max_seq_len = 1048576u;
    const std::size_t est1m = Executor::estimate_primary_vram_bytes(lc, 40u, true, true, 24u, eo1m);
    if (est128 >= (std::size_t{1} << 30) || est1m >= (std::size_t{1800} << 20) || est1m <= est128) {
        std::fprintf(stderr, "estimate_primary_vram_bytes out of bounds: 128k=%zu 1m=%zu\n", est128, est1m);
        return 1;
    }

    const std::size_t est_peer_1024 = Executor::estimate_peer_vram_bytes(lc, eo128);
    ExecutorOptions eo2048 = eo128;
    eo2048.max_prefill_tokens = 2048u;
    const std::size_t est_peer_2048 = Executor::estimate_peer_vram_bytes(lc, eo2048);
    if (est_peer_1024 <= (std::size_t{256} << 20) ||
        est_peer_2048 <= est_peer_1024 ||
        est_peer_2048 >= (std::size_t{1} << 30)) {
        std::fprintf(stderr, "estimate_peer_vram_bytes out of bounds: p1024=%zu p2048=%zu\n",
                     est_peer_1024, est_peer_2048);
        return 1;
    }

    std::filesystem::remove_all(dir);
    return 0;
}

int test_cpu_add_f32_inplace() {
    CpuMxfp4Moe eng(8u);
    {
        constexpr std::size_t n1 = 1003u;
        std::vector<float> dst(n1);
        std::vector<float> src(n1);
        std::vector<float> exp(n1);
        for (std::size_t i = 0; i < n1; ++i) {
            dst[i] = std::sin(0.13f * static_cast<float>(i));
            src[i] = std::cos(0.29f * static_cast<float>(i));
            exp[i] = dst[i] + src[i];
        }
        auto st = eng.add_f32_inplace(dst.data(), src.data(), n1);
        if (!st.ok()) {
            std::fprintf(stderr, "add_f32_inplace small failed: %s\n", st.message().c_str());
            return 1;
        }
        for (std::size_t i = 0; i < n1; ++i) {
            if (std::fabs(dst[i] - exp[i]) > 1e-6f) {
                std::fprintf(stderr, "add_f32_inplace small mismatch at %zu: got=%f exp=%f\n",
                             i, dst[i], exp[i]);
                return 1;
            }
        }
    }
    {
        constexpr std::size_t n2 = 200013u;
        std::vector<float> dst(n2);
        std::vector<float> src(n2);
        std::vector<float> exp(n2);
        for (std::size_t i = 0; i < n2; ++i) {
            dst[i] = -0.5f + 0.001f * static_cast<float>(i % 997u);
            src[i] = 1.25f - 0.002f * static_cast<float>(i % 509u);
            exp[i] = dst[i] + src[i];
        }
        auto st = eng.add_f32_inplace(dst.data(), src.data(), n2);
        if (!st.ok()) {
            std::fprintf(stderr, "add_f32_inplace large failed: %s\n", st.message().c_str());
            return 1;
        }
        for (std::size_t i = 0; i < n2; ++i) {
            if (std::fabs(dst[i] - exp[i]) > 1e-6f) {
                std::fprintf(stderr, "add_f32_inplace large mismatch at %zu: got=%f exp=%f\n",
                             i, dst[i], exp[i]);
                return 1;
            }
        }
    }
    for (std::size_t n : {std::size_t{1003u}, std::size_t{200013u}}) {
        std::vector<float> a(n);
        std::vector<float> b(n);
        std::vector<float> c(n);
        std::vector<float> dst(n, 0.0f);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = std::sin(0.11f * static_cast<float>(i));
            b[i] = std::cos(0.23f * static_cast<float>(i));
            c[i] = -0.35f + 0.001f * static_cast<float>(i % 733u);
        }
        auto st = eng.sum2_f32(dst.data(), a.data(), b.data(), n);
        if (!st.ok()) {
            std::fprintf(stderr, "sum2_f32 failed (n=%zu): %s\n", n, st.message().c_str());
            return 1;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const float ref = a[i] + b[i];
            if (std::fabs(dst[i] - ref) > 1e-6f) {
                std::fprintf(stderr, "sum2_f32 mismatch (n=%zu) at %zu: got=%f exp=%f\n",
                             n, i, dst[i], ref);
                return 1;
            }
        }
        st = eng.add2_f32_inplace(dst.data(), b.data(), c.data(), n);
        if (!st.ok()) {
            std::fprintf(stderr, "add2_f32_inplace failed (n=%zu): %s\n", n, st.message().c_str());
            return 1;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const float ref = (a[i] + b[i]) + b[i] + c[i];
            if (std::fabs(dst[i] - ref) > 1e-5f) {
                std::fprintf(stderr, "add2_f32_inplace mismatch (n=%zu) at %zu: got=%f exp=%f\n",
                             n, i, dst[i], ref);
                return 1;
            }
        }
    }
    return 0;
}

int test_mxfp4_wmma_parity() {
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev <= 0) {
        return 0;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;

    constexpr std::uint32_t H = 256u;
    constexpr std::uint32_t I = 128u;
    constexpr std::uint32_t tokens = 40u;
    constexpr std::uint32_t n_exp = 4u;
    constexpr float swiglu_limit = 7.0f;

    std::vector<std::uint16_t> h_x_bf16(static_cast<std::size_t>(tokens) * H);
    for (std::size_t i = 0; i < h_x_bf16.size(); ++i) {
        const float v = std::sin(0.031f * static_cast<float>(i + 1u)) * 1.1f;
        h_x_bf16[i] = f32_to_bf16(v);
    }

    const std::size_t w13_c_bytes = static_cast<std::size_t>(I) * (H >> 1);
    const std::size_t w13_s_bytes = static_cast<std::size_t>(I) * (H >> 5);
    const std::size_t w2_c_bytes = static_cast<std::size_t>(H) * (I >> 1);
    const std::size_t w2_s_bytes = static_cast<std::size_t>(H) * (I >> 5);

    struct DevExpBufs {
        std::uint8_t* w1_c = nullptr;
        std::uint8_t* w1_s = nullptr;
        std::uint8_t* w2_c = nullptr;
        std::uint8_t* w2_s = nullptr;
        std::uint8_t* w3_c = nullptr;
        std::uint8_t* w3_s = nullptr;
        DevMxfp4Matrix m1{};
        DevMxfp4Matrix m2{};
        DevMxfp4Matrix m3{};
    };
    std::vector<DevExpBufs> exps(n_exp);

    auto alloc_upload_u8 = [](std::uint8_t*& d_ptr, const std::vector<std::uint8_t>& h) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, h.size()) != hipSuccess) return false;
        if (hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice) != hipSuccess) return false;
        d_ptr = static_cast<std::uint8_t*>(p);
        return true;
    };

    std::uint32_t seed = 0x12345678u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };

    for (std::uint32_t e = 0u; e < n_exp; ++e) {
        std::vector<std::uint8_t> w1c(w13_c_bytes), w1s(w13_s_bytes);
        std::vector<std::uint8_t> w3c(w13_c_bytes), w3s(w13_s_bytes);
        std::vector<std::uint8_t> w2c(w2_c_bytes), w2s(w2_s_bytes);
        auto fill_codes = [&](std::vector<std::uint8_t>& buf) {
            for (auto& b : buf) {
                const std::uint8_t lo = static_cast<std::uint8_t>(next_u32() & 15u);
                const std::uint8_t hi = static_cast<std::uint8_t>((next_u32() & 15u) << 4);
                b = static_cast<std::uint8_t>(lo | hi);
            }
        };
        auto fill_scales = [&](std::vector<std::uint8_t>& buf) {
            for (auto& s : buf) {
                s = static_cast<std::uint8_t>(124u + (next_u32() % 5u));
            }
        };
        fill_codes(w1c);
        fill_scales(w1s);
        fill_codes(w3c);
        fill_scales(w3s);
        fill_codes(w2c);
        fill_scales(w2s);
        if (!alloc_upload_u8(exps[e].w1_c, w1c) || !alloc_upload_u8(exps[e].w1_s, w1s) ||
            !alloc_upload_u8(exps[e].w3_c, w3c) || !alloc_upload_u8(exps[e].w3_s, w3s) ||
            !alloc_upload_u8(exps[e].w2_c, w2c) || !alloc_upload_u8(exps[e].w2_s, w2s)) {
            return 1;
        }
        exps[e].m1 = {exps[e].w1_c, exps[e].w1_s, I, H};
        exps[e].m2 = {exps[e].w2_c, exps[e].w2_s, H, I};
        exps[e].m3 = {exps[e].w3_c, exps[e].w3_s, I, H};
    }

    constexpr std::uint32_t max_rows = 128u;
    std::uint16_t* d_x_bf16 = nullptr;
    std::uint8_t* d_x_fp8 = nullptr;
    std::uint8_t* d_x_sc = nullptr;
    std::uint16_t* d_gate = nullptr;
    std::uint16_t* d_up = nullptr;
    std::uint8_t* d_mid_fp8 = nullptr;
    std::uint8_t* d_mid_sc = nullptr;
    float* d_out_wmma = nullptr;
    float* d_out_ref = nullptr;
    std::uint32_t* d_tok_idx = nullptr;
    float* d_weights = nullptr;
    GpuMxfp4ExpertDesc* d_descs = nullptr;
    GpuMxfp4Job* d_jobs = nullptr;

    auto hip_alloc = [](auto*& ptr, std::size_t count) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, count * sizeof(*ptr)) != hipSuccess) return false;
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(p);
        return true;
    };
    if (!hip_alloc(d_x_bf16, static_cast<std::size_t>(tokens) * H) ||
        !hip_alloc(d_x_fp8, static_cast<std::size_t>(tokens) * H) ||
        !hip_alloc(d_x_sc, static_cast<std::size_t>(tokens) * (H >> 5)) ||
        !hip_alloc(d_gate, static_cast<std::size_t>(max_rows) * I) ||
        !hip_alloc(d_up, static_cast<std::size_t>(max_rows) * I) ||
        !hip_alloc(d_mid_fp8, static_cast<std::size_t>(max_rows) * I) ||
        !hip_alloc(d_mid_sc, static_cast<std::size_t>(max_rows) * (I >> 5)) ||
        !hip_alloc(d_out_wmma, static_cast<std::size_t>(tokens) * H) ||
        !hip_alloc(d_out_ref, static_cast<std::size_t>(tokens) * H) ||
        !hip_alloc(d_tok_idx, max_rows) ||
        !hip_alloc(d_weights, max_rows) ||
        !hip_alloc(d_descs, n_exp) ||
        !hip_alloc(d_jobs, max_rows)) {
        return 1;
    }

    if (hipMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) != hipSuccess) {
        return 1;
    }

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;
    auto st = launch_act_quant_fp8_32(d_x_bf16, d_x_fp8, d_x_sc, tokens, H, strm);
    if (!st.ok()) return 1;

    auto check_parity = [&](const char* label) -> bool {
        if (hipStreamSynchronize(strm) != hipSuccess) return false;
        std::vector<float> h_wmma(static_cast<std::size_t>(tokens) * H);
        std::vector<float> h_ref(static_cast<std::size_t>(tokens) * H);
        if (hipMemcpy(h_wmma.data(), d_out_wmma, h_wmma.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        float max_abs = 0.0f;
        float max_ref_abs = 0.0f;
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            if (!std::isfinite(h_wmma[i]) || !std::isfinite(h_ref[i])) {
                std::fprintf(stderr, "%s non-finite output at %zu\n", label, i);
                return false;
            }
            const float diff = std::fabs(h_wmma[i] - h_ref[i]);
            if (diff > max_abs) max_abs = diff;
            const float ar = std::fabs(h_ref[i]);
            if (ar > max_ref_abs) max_ref_abs = ar;
        }
        if (max_ref_abs < 0.05f || max_abs > 5e-2f) {
            std::fprintf(stderr, "%s parity failed: max_abs=%g max_ref=%g\n",
                         label, max_abs, max_ref_abs);
            return false;
        }
        return true;
    };

    auto run_dot4_routes = [&](const std::vector<GpuMoeRoute>& routes) -> bool {
        GpuExpertGroupBatch gb{};
        std::uint8_t mid_cur = 0u;
        for (std::size_t i = 0u; i < routes.size();) {
            std::size_t j = i + 1u;
            while (j < routes.size() && routes[j].local_expert == routes[i].local_expert &&
                   (j - i) < GpuExpertGroup::kMaxTokens) {
                ++j;
            }
            const std::uint8_t cnt = static_cast<std::uint8_t>(j - i);
            if (gb.group_count == GpuExpertGroupBatch::kMaxGroups ||
                static_cast<std::uint32_t>(mid_cur) + cnt > GpuExpertGroupBatch::kMaxRoutes) {
                if (!launch_mxfp4_experts_grouped(gb, d_x_fp8, d_x_sc, d_mid_fp8, d_mid_sc,
                                                 d_out_ref, H, I, swiglu_limit, strm).ok()) {
                    return false;
                }
                gb.group_count = 0u;
                mid_cur = 0u;
            }
            auto& g = gb.groups[gb.group_count++];
            const auto& ebuf = exps[routes[i].local_expert];
            g.w1_codes = ebuf.w1_c;
            g.w1_scales = ebuf.w1_s;
            g.w2_codes = ebuf.w2_c;
            g.w2_scales = ebuf.w2_s;
            g.w3_codes = ebuf.w3_c;
            g.w3_scales = ebuf.w3_s;
            g.mid_base = mid_cur;
            g.tok_cnt = cnt;
            for (std::uint8_t k = 0u; k < cnt; ++k) {
                g.tok_idx[k] = static_cast<std::uint16_t>(routes[i + k].token);
                g.weights[k] = routes[i + k].weight;
            }
            mid_cur = static_cast<std::uint8_t>(mid_cur + cnt);
            i = j;
        }
        if (gb.group_count > 0u) {
            if (!launch_mxfp4_experts_grouped(gb, d_x_fp8, d_x_sc, d_mid_fp8, d_mid_sc,
                                             d_out_ref, H, I, swiglu_limit, strm).ok()) {
                return false;
            }
        }
        return true;
    };

    {
        constexpr std::uint32_t s_cnt = 37u;
        std::vector<GpuMoeRoute> s_routes;
        std::vector<std::uint32_t> h_tok(s_cnt);
        std::vector<float> h_wt(s_cnt);
        for (std::uint32_t k = 0u; k < s_cnt; ++k) {
            h_tok[k] = k;
            h_wt[k] = 0.25f + 0.02f * static_cast<float>(k);
            s_routes.push_back(GpuMoeRoute{0u, h_tok[k], h_wt[k]});
        }
        if (hipMemsetAsync(d_out_wmma, 0, static_cast<std::size_t>(tokens) * H * sizeof(float), strm) != hipSuccess ||
            hipMemsetAsync(d_out_ref, 0, static_cast<std::size_t>(tokens) * H * sizeof(float), strm) != hipSuccess ||
            hipMemcpyAsync(d_tok_idx, h_tok.data(), s_cnt * sizeof(std::uint32_t), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_weights, h_wt.data(), s_cnt * sizeof(float), hipMemcpyHostToDevice, strm) != hipSuccess) {
            return 1;
        }
        if (!run_dot4_routes(s_routes)) return 1;
        if (!launch_mxfp4_single_expert_wmma(
                exps[0].m1, exps[0].m2, exps[0].m3, d_x_fp8, d_x_sc, d_tok_idx, d_weights,
                d_gate, d_up, d_mid_fp8, d_mid_sc, d_out_wmma, s_cnt, H, I, swiglu_limit, strm).ok()) {
            return 1;
        }
        if (!check_parity("single_expert_wmma")) return 1;
    }

    {
        const std::uint32_t counts[n_exp] = {35u, 11u, 29u, 1u};
        std::vector<GpuMoeRoute> m_routes;
        std::vector<std::uint32_t> h_tok;
        std::vector<float> h_wt;
        std::vector<GpuMxfp4ExpertDesc> h_descs(n_exp);
        std::vector<GpuMxfp4Job> h_jobs;
        std::uint32_t off = 0u;
        for (std::uint32_t e = 0u; e < n_exp; ++e) {
            auto& d = h_descs[e];
            d.w1_codes = exps[e].w1_c;
            d.w1_scales = exps[e].w1_s;
            d.w2_codes = exps[e].w2_c;
            d.w2_scales = exps[e].w2_s;
            d.w3_codes = exps[e].w3_c;
            d.w3_scales = exps[e].w3_s;
            d.row_begin = off;
            d.row_end = off + counts[e];
            for (std::uint32_t k = 0u; k < counts[e]; ++k) {
                const std::uint32_t tok = (k * 3u + e * 7u) % tokens;
                const float wt = 0.15f + 0.01f * static_cast<float>((k + e) % 13u);
                h_tok.push_back(tok);
                h_wt.push_back(wt);
                m_routes.push_back(GpuMoeRoute{e, tok, wt});
            }
            for (std::uint32_t m_off = 0u; m_off < counts[e]; m_off += 32u) {
                h_jobs.push_back(GpuMxfp4Job{e, m_off});
            }
            off += counts[e];
        }
        if (hipMemsetAsync(d_out_wmma, 0, static_cast<std::size_t>(tokens) * H * sizeof(float), strm) != hipSuccess ||
            hipMemsetAsync(d_out_ref, 0, static_cast<std::size_t>(tokens) * H * sizeof(float), strm) != hipSuccess ||
            hipMemcpyAsync(d_tok_idx, h_tok.data(), h_tok.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_weights, h_wt.data(), h_wt.size() * sizeof(float), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_descs, h_descs.data(), h_descs.size() * sizeof(GpuMxfp4ExpertDesc), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_jobs, h_jobs.data(), h_jobs.size() * sizeof(GpuMxfp4Job), hipMemcpyHostToDevice, strm) != hipSuccess) {
            return 1;
        }
        if (!run_dot4_routes(m_routes)) return 1;
        if (!launch_mxfp4_multi_expert_wmma(
                d_descs, n_exp, d_jobs, static_cast<std::uint32_t>(h_jobs.size()),
                d_x_fp8, d_x_sc, d_tok_idx, d_weights,
                d_gate, d_up, d_mid_fp8, d_mid_sc, d_out_wmma, off, H, I, swiglu_limit, strm).ok()) {
            return 1;
        }
        if (!check_parity("multi_expert_wmma")) return 1;
    }

    (void)hipStreamDestroy(strm);
    (void)hipFree(d_x_bf16);
    (void)hipFree(d_x_fp8);
    (void)hipFree(d_x_sc);
    (void)hipFree(d_gate);
    (void)hipFree(d_up);
    (void)hipFree(d_mid_fp8);
    (void)hipFree(d_mid_sc);
    (void)hipFree(d_out_wmma);
    (void)hipFree(d_out_ref);
    (void)hipFree(d_tok_idx);
    (void)hipFree(d_weights);
    (void)hipFree(d_descs);
    (void)hipFree(d_jobs);
    for (auto& eb : exps) {
        (void)hipFree(eb.w1_c);
        (void)hipFree(eb.w1_s);
        (void)hipFree(eb.w2_c);
        (void)hipFree(eb.w2_s);
        (void)hipFree(eb.w3_c);
        (void)hipFree(eb.w3_s);
    }
    return 0;
}

float h_bf16_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float h_e8m0_to_f32(std::uint8_t e) {
    const std::uint32_t u = (e == 0u) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float h_e4m3_to_f32(std::uint8_t b) {
    const std::uint32_t sign = (b >> 7) & 1u;
    const std::uint32_t ex = (b >> 3) & 0x0Fu;
    const std::uint32_t mn = b & 0x07u;
    float v = 0.0f;
    if (ex == 0u) {
        v = static_cast<float>(mn) * (1.0f / 512.0f);
    } else if (ex == 15u && mn == 7u) {
        v = std::nanf("");
    } else {
        v = std::ldexp(1.0f + static_cast<float>(mn) / 8.0f, static_cast<int>(ex) - 7);
    }
    return sign ? -v : v;
}

float h_e2m1_to_f32(std::uint8_t nib) {
    static constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kTab[nib & 7u];
    return (nib & 8u) ? -v : v;
}

bool check_rel_and_abs(const char* label, const std::vector<float>& got,
                       const std::vector<float>& ref, float max_abs_tol, float rel_l2_tol) {
    if (got.size() != ref.size()) return false;
    double err2 = 0.0;
    double ref2 = 0.0;
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    for (std::size_t i = 0u; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "%s non-finite at %zu: got=%g ref=%g\n", label, i, got[i], ref[i]);
            return false;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        const float ar = std::fabs(ref[i]);
        if (ar > max_ref) max_ref = ar;
        const double dd = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err2 += dd * dd;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : err2;
    if (max_ref < 1e-2f || max_abs > max_abs_tol || rel > static_cast<double>(rel_l2_tol)) {
        std::fprintf(stderr, "%s parity failed: max_abs=%g rel_l2=%g max_ref=%g\n",
                     label, max_abs, rel, max_ref);
        return false;
    }
    return true;
}

int test_fp8_wmma_tiled_parity() {
    std::uint32_t seed = 0x20260401u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto gen_fp8_mat = [&](std::uint32_t out_dim, std::uint32_t in_dim,
                           std::vector<std::uint8_t>& w, std::vector<std::uint8_t>& ws) {
        w.resize(static_cast<std::size_t>(out_dim) * in_dim);
        const std::uint32_t s_rows = (out_dim + 31u) >> 5;
        const std::uint32_t k_blk = in_dim >> 5;
        ws.resize(static_cast<std::size_t>(s_rows) * k_blk);
        for (auto& b : w) {
            const std::uint8_t sign = static_cast<std::uint8_t>((next_u32() & 1u) << 7);
            std::uint8_t mag = static_cast<std::uint8_t>(0x18u + (next_u32() % 0x2Cu));
            if ((mag & 0x78u) == 0x78u) mag = 0x38u;
            b = static_cast<std::uint8_t>(sign | mag);
        }
        for (auto& s : ws) s = static_cast<std::uint8_t>(125u + (next_u32() % 4u));
    };

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    auto run_linear_case = [&](const char* label, std::uint32_t rows, std::uint32_t out_dim,
                               std::uint32_t in_dim) -> bool {
        std::vector<std::uint16_t> h_a(static_cast<std::size_t>(rows) * in_dim);
        for (auto& v : h_a) {
            const float f = static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.005f;
            v = f32_to_bf16(f);
        }
        std::vector<std::uint8_t> h_w, h_ws;
        gen_fp8_mat(out_dim, in_dim, h_w, h_ws);

        const std::uint32_t k_blk = in_dim >> 5;
        std::uint16_t* d_a = nullptr;
        std::uint8_t* d_afp8 = nullptr;
        std::uint8_t* d_asc = nullptr;
        std::uint8_t* d_w = nullptr;
        std::uint8_t* d_ws = nullptr;
        std::uint16_t* d_y = nullptr;
        if (hipMalloc(&d_a, h_a.size() * sizeof(std::uint16_t)) != hipSuccess ||
            hipMalloc(&d_afp8, h_a.size()) != hipSuccess ||
            hipMalloc(&d_asc, static_cast<std::size_t>(rows) * k_blk) != hipSuccess ||
            hipMalloc(&d_w, h_w.size()) != hipSuccess ||
            hipMalloc(&d_ws, h_ws.size()) != hipSuccess ||
            hipMalloc(&d_y, static_cast<std::size_t>(rows) * out_dim * sizeof(std::uint16_t)) != hipSuccess) {
            return false;
        }
        if (hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_ws, h_ws.data(), h_ws.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        DevLinear lin{d_w, d_ws, out_dim, in_dim, TensorDType::F8_E4M3};
        if (!launch_act_quant_fp8_32(d_a, d_afp8, d_asc, rows, in_dim, strm).ok() ||
            !launch_linear_prequant(lin, d_afp8, d_asc, d_y, rows, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return false;
        }
        std::vector<std::uint8_t> h_afp8(h_a.size());
        std::vector<std::uint8_t> h_asc(static_cast<std::size_t>(rows) * k_blk);
        std::vector<std::uint16_t> h_y(static_cast<std::size_t>(rows) * out_dim);
        if (hipMemcpy(h_afp8.data(), d_afp8, h_afp8.size(), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_asc.data(), d_asc, h_asc.size(), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }

        std::vector<float> got(h_y.size());
        std::vector<float> ref(h_y.size());
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t n = 0u; n < out_dim; ++n) {
                float acc = 0.0f;
                const std::uint8_t* ws_row = h_ws.data() + static_cast<std::size_t>(n >> 5) * k_blk;
                for (std::uint32_t kb = 0u; kb < k_blk; ++kb) {
                    const float sa = h_e8m0_to_f32(h_asc[static_cast<std::size_t>(r) * k_blk + kb]);
                    const float sw = h_e8m0_to_f32(ws_row[kb]);
                    float step = 0.0f;
                    for (std::uint32_t kk = 0u; kk < 32u; ++kk) {
                        const std::size_t col = static_cast<std::size_t>(kb) * 32u + kk;
                        const float av = h_e4m3_to_f32(h_afp8[static_cast<std::size_t>(r) * in_dim + col]);
                        const float bv = h_e4m3_to_f32(h_w[static_cast<std::size_t>(n) * in_dim + col]);
                        step += av * bv;
                    }
                    acc += step * (sa * sw);
                }
                got[static_cast<std::size_t>(r) * out_dim + n] =
                    h_bf16_to_f32(h_y[static_cast<std::size_t>(r) * out_dim + n]);
                ref[static_cast<std::size_t>(r) * out_dim + n] = h_bf16_to_f32(f32_to_bf16(acc));
            }
        }
        (void)hipFree(d_a);
        (void)hipFree(d_afp8);
        (void)hipFree(d_asc);
        (void)hipFree(d_w);
        (void)hipFree(d_ws);
        (void)hipFree(d_y);
        return check_rel_and_abs(label, got, ref, 5e-2f, 5e-3f);
    };

    auto run_grouped_case = [&](const char* label, std::uint32_t rows, std::uint32_t o_groups,
                                std::uint32_t o_lora_rank, std::uint32_t group_in_dim) -> bool {
        const std::uint32_t in_total = o_groups * group_in_dim;
        const std::uint32_t out_total = o_groups * o_lora_rank;
        const std::uint32_t k_blk = group_in_dim >> 5;
        std::vector<std::uint16_t> h_o(static_cast<std::size_t>(rows) * in_total);
        for (auto& v : h_o) {
            const float f = static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.005f;
            v = f32_to_bf16(f);
        }
        std::vector<std::uint8_t> h_w, h_ws;
        gen_fp8_mat(out_total, group_in_dim, h_w, h_ws);

        std::uint16_t* d_o = nullptr;
        std::uint8_t* d_sfp8 = nullptr;
        std::uint8_t* d_ssc = nullptr;
        std::uint8_t* d_w = nullptr;
        std::uint8_t* d_ws = nullptr;
        std::uint16_t* d_y = nullptr;
        if (hipMalloc(&d_o, h_o.size() * sizeof(std::uint16_t)) != hipSuccess ||
            hipMalloc(&d_sfp8, h_o.size()) != hipSuccess ||
            hipMalloc(&d_ssc, static_cast<std::size_t>(rows) * o_groups * k_blk) != hipSuccess ||
            hipMalloc(&d_w, h_w.size()) != hipSuccess ||
            hipMalloc(&d_ws, h_ws.size()) != hipSuccess ||
            hipMalloc(&d_y, static_cast<std::size_t>(rows) * out_total * sizeof(std::uint16_t)) != hipSuccess) {
            return false;
        }
        if (hipMemcpy(d_o, h_o.data(), h_o.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_ws, h_ws.data(), h_ws.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        DevLinear wo_a{d_w, d_ws, out_total, group_in_dim, TensorDType::F8_E4M3};
        if (!launch_grouped_wo_a(wo_a, d_o, d_sfp8, d_ssc, d_y, rows, o_groups, o_lora_rank,
                                 group_in_dim, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return false;
        }
        std::vector<std::uint8_t> h_sfp8(h_o.size());
        std::vector<std::uint8_t> h_ssc(static_cast<std::size_t>(rows) * o_groups * k_blk);
        std::vector<std::uint16_t> h_y(static_cast<std::size_t>(rows) * out_total);
        if (hipMemcpy(h_sfp8.data(), d_sfp8, h_sfp8.size(), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_ssc.data(), d_ssc, h_ssc.size(), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        std::vector<float> got(h_y.size());
        std::vector<float> ref(h_y.size());
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t n = 0u; n < out_total; ++n) {
                const std::uint32_t g = n / o_lora_rank;
                float acc = 0.0f;
                const std::uint8_t* ws_row = h_ws.data() + static_cast<std::size_t>(n >> 5) * k_blk;
                for (std::uint32_t kb = 0u; kb < k_blk; ++kb) {
                    const float sa = h_e8m0_to_f32(
                        h_ssc[static_cast<std::size_t>(r) * o_groups * k_blk + g * k_blk + kb]);
                    const float sw = h_e8m0_to_f32(ws_row[kb]);
                    float step = 0.0f;
                    for (std::uint32_t kk = 0u; kk < 32u; ++kk) {
                        const std::size_t col = static_cast<std::size_t>(kb) * 32u + kk;
                        const float av = h_e4m3_to_f32(
                            h_sfp8[static_cast<std::size_t>(r) * in_total + g * group_in_dim + col]);
                        const float bv = h_e4m3_to_f32(h_w[static_cast<std::size_t>(n) * group_in_dim + col]);
                        step += av * bv;
                    }
                    acc += step * (sa * sw);
                }
                got[static_cast<std::size_t>(r) * out_total + n] =
                    h_bf16_to_f32(h_y[static_cast<std::size_t>(r) * out_total + n]);
                ref[static_cast<std::size_t>(r) * out_total + n] = h_bf16_to_f32(f32_to_bf16(acc));
            }
        }
        (void)hipFree(d_o);
        (void)hipFree(d_sfp8);
        (void)hipFree(d_ssc);
        (void)hipFree(d_w);
        (void)hipFree(d_ws);
        (void)hipFree(d_y);
        return check_rel_and_abs(label, got, ref, 5e-2f, 5e-3f);
    };

    const bool ok = run_linear_case("fp8_tiled_128", 149u, 2048u, 256u) &&
                    run_linear_case("fp8_tiled_64", 73u, 160u, 192u) &&
                    run_grouped_case("grouped_wo_a_128", 149u, 4u, 128u, 256u) &&
                    run_grouped_case("grouped_wo_a_64", 73u, 4u, 64u, 192u);
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_bf16_wmma_tiled_parity() {
    std::uint32_t seed = 0x20260402u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    {
        constexpr std::uint32_t rows = 73u, out = 96u, in = 192u;
        std::vector<std::uint16_t> h_a(rows * in), h_w(out * in);
        for (auto& v : h_a) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.005f);
        }
        for (auto& v : h_w) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.005f);
        }
        std::uint16_t *d_a = nullptr, *d_w = nullptr, *d_yb = nullptr;
        float* d_yf = nullptr;
        if (hipMalloc(&d_a, h_a.size() * 2u) != hipSuccess ||
            hipMalloc(&d_w, h_w.size() * 2u) != hipSuccess ||
            hipMalloc(&d_yb, rows * out * 2u) != hipSuccess ||
            hipMalloc(&d_yf, rows * out * 4u) != hipSuccess) {
            return 1;
        }
        if (hipMemcpy(d_a, h_a.data(), h_a.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_w, h_w.data(), h_w.size() * 2u, hipMemcpyHostToDevice) != hipSuccess) {
            return 1;
        }
        DevLinear lin{d_w, nullptr, out, in, TensorDType::BF16};
        if (!launch_linear(lin, d_a, nullptr, nullptr, d_yb, rows, strm).ok() ||
            !launch_linear_bf16_to_f32(d_a, d_w, d_yf, rows, out, in, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return 1;
        }
        std::vector<std::uint16_t> h_yb(rows * out);
        std::vector<float> h_yf(rows * out);
        if (hipMemcpy(h_yb.data(), d_yb, rows * out * 2u, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_yf.data(), d_yf, rows * out * 4u, hipMemcpyDeviceToHost) != hipSuccess) {
            return 1;
        }
        std::vector<float> got_b(rows * out), ref_b(rows * out), ref_f(rows * out);
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t n = 0u; n < out; ++n) {
                float acc = 0.0f;
                for (std::uint32_t k = 0u; k < in; ++k) {
                    acc += h_bf16_to_f32(h_a[r * in + k]) * h_bf16_to_f32(h_w[n * in + k]);
                }
                const std::size_t idx = static_cast<std::size_t>(r) * out + n;
                got_b[idx] = h_bf16_to_f32(h_yb[idx]);
                ref_b[idx] = h_bf16_to_f32(f32_to_bf16(acc));
                ref_f[idx] = acc;
            }
        }
        (void)hipFree(d_a);
        (void)hipFree(d_w);
        (void)hipFree(d_yb);
        (void)hipFree(d_yf);
        if (!check_rel_and_abs("linear_bf16_wmma", got_b, ref_b, 2e-2f, 1e-3f) ||
            !check_rel_and_abs("linear_bf16_to_f32_wmma", h_yf, ref_f, 1e-3f, 1e-3f)) {
            return 1;
        }
    }

    {
        constexpr std::uint32_t rows = 73u, out = 128u, in = 256u;
        std::vector<std::uint16_t> h_a(rows * in);
        std::vector<float> h_w(out * in);
        for (auto& v : h_a) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.01f);
        }
        for (auto& v : h_w) {
            v = static_cast<float>(static_cast<int>(next_u32() % 2001u) - 1000) * 0.001f;
        }
        std::uint16_t* d_a = nullptr;
        float *d_w = nullptr, *d_y = nullptr;
        if (hipMalloc(&d_a, h_a.size() * 2u) != hipSuccess ||
            hipMalloc(&d_w, h_w.size() * 4u) != hipSuccess ||
            hipMalloc(&d_y, rows * out * 4u) != hipSuccess) {
            return 1;
        }
        if (hipMemcpy(d_a, h_a.data(), h_a.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_w, h_w.data(), h_w.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) {
            return 1;
        }
        if (!launch_linear_bf16_w_f32_to_f32(d_a, d_w, d_y, rows, out, in, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return 1;
        }
        std::vector<float> h_y(rows * out), ref(rows * out);
        if (hipMemcpy(h_y.data(), d_y, rows * out * 4u, hipMemcpyDeviceToHost) != hipSuccess) return 1;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t n = 0u; n < out; ++n) {
                float acc = 0.0f;
                for (std::uint32_t k = 0u; k < in; ++k) {
                    acc += h_bf16_to_f32(h_a[r * in + k]) * h_w[n * in + k];
                }
                ref[static_cast<std::size_t>(r) * out + n] = acc;
            }
        }
        (void)hipFree(d_a);
        (void)hipFree(d_w);
        (void)hipFree(d_y);
        if (!check_rel_and_abs("linear_bf16_w_f32_wmma", h_y, ref, 5e-3f, 1e-3f)) return 1;
    }

    auto test_router = [&](bool is_f32) -> bool {
        constexpr std::uint32_t rows = 73u, H = 256u, E = 64u, top_k = 6u;
        constexpr float route_scale = 1.5f;
        std::vector<std::uint16_t> h_x(rows * H), h_w16(E * H);
        std::vector<float> h_w32(E * H), h_bias(E);
        for (auto& v : h_x) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.01f);
        }
        for (std::size_t i = 0u; i < E * H; ++i) {
            const float f = static_cast<float>(static_cast<int>(next_u32() % 2001u) - 1000) * 0.001f;
            h_w32[i] = f;
            h_w16[i] = f32_to_bf16(f);
        }
        for (std::uint32_t e = 0u; e < E; ++e) {
            h_bias[e] = static_cast<float>(e) * 0.02f - 0.6f;
        }

        std::uint16_t* d_x = nullptr;
        void* d_gw = nullptr;
        float *d_bias = nullptr, *d_scratch = nullptr, *d_kw = nullptr;
        std::int32_t* d_kids = nullptr;
        if (hipMalloc(&d_x, h_x.size() * 2u) != hipSuccess ||
            hipMalloc(&d_gw, is_f32 ? h_w32.size() * 4u : h_w16.size() * 2u) != hipSuccess ||
            hipMalloc(&d_bias, h_bias.size() * 4u) != hipSuccess ||
            hipMalloc(&d_scratch, 2u * rows * E * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_kids, rows * top_k * sizeof(std::int32_t)) != hipSuccess ||
            hipMalloc(&d_kw, rows * top_k * sizeof(float)) != hipSuccess) {
            return false;
        }
        if (hipMemcpy(d_x, h_x.data(), h_x.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_gw, is_f32 ? static_cast<const void*>(h_w32.data()) : h_w16.data(),
                      is_f32 ? h_w32.size() * 4u : h_w16.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_bias, h_bias.data(), h_bias.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        if (!launch_moe_router(d_x, d_gw, is_f32 ? TensorDType::F32 : TensorDType::BF16,
                               d_bias, d_scratch, d_kids, d_kw, rows, H, E, top_k, true,
                               route_scale, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return false;
        }
        std::vector<float> h_sc(2u * rows * E), h_kw(rows * top_k);
        std::vector<std::int32_t> h_kids(rows * top_k);
        if (hipMemcpy(h_sc.data(), d_scratch, h_sc.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_kids.data(), d_kids, h_kids.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_kw.data(), d_kw, h_kw.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        std::vector<float> ref_sc(2u * rows * E);
        for (std::uint32_t t = 0u; t < rows; ++t) {
            for (std::uint32_t e = 0u; e < E; ++e) {
                float acc = 0.0f;
                for (std::uint32_t k = 0u; k < H; ++k) {
                    const float wv = is_f32 ? h_w32[e * H + k] : h_bf16_to_f32(h_w16[e * H + k]);
                    acc += h_bf16_to_f32(h_x[t * H + k]) * wv;
                }
                const float sp = (acc > 20.0f) ? acc : std::log1p(std::exp(acc));
                const float sc = std::sqrt(sp);
                ref_sc[t * E + e] = sc;
                ref_sc[rows * E + t * E + e] = sc + h_bias[e];
            }
            std::vector<std::pair<float, std::uint32_t>> items;
            for (std::uint32_t e = 0u; e < E; ++e) {
                items.push_back({ref_sc[rows * E + t * E + e], e});
            }
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            float wsum = 0.0f;
            for (std::uint32_t k = 0u; k < top_k; ++k) {
                wsum += ref_sc[t * E + items[k].second];
            }
            for (std::uint32_t k = 0u; k < top_k; ++k) {
                if (h_kids[t * top_k + k] != static_cast<std::int32_t>(items[k].second)) {
                    std::fprintf(stderr, "moe_router(%s) topk id mismatch at row=%u k=%u: %d vs %u\n",
                                 is_f32 ? "F32" : "BF16", t, k, h_kids[t * top_k + k], items[k].second);
                    return false;
                }
                const float exp_w = (ref_sc[t * E + items[k].second] / wsum) * route_scale;
                if (std::fabs(h_kw[t * top_k + k] - exp_w) > 1e-3f) {
                    std::fprintf(stderr, "moe_router(%s) weight mismatch\n", is_f32 ? "F32" : "BF16");
                    return false;
                }
            }
        }
        (void)hipFree(d_x);
        (void)hipFree(d_gw);
        (void)hipFree(d_bias);
        (void)hipFree(d_scratch);
        (void)hipFree(d_kids);
        (void)hipFree(d_kw);
        return check_rel_and_abs(is_f32 ? "moe_router_f32_wmma" : "moe_router_bf16_wmma",
                                 h_sc, ref_sc, 5e-3f, 1e-3f);
    };

    const bool ok = test_router(true) && test_router(false);
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_index_score_and_topk_parity() {
    std::uint32_t seed = 0x20260403u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    auto run_idx_score = [&](bool k_is_fp4, bool use_cand) -> bool {
        constexpr std::uint32_t tokens = 32u, comp_len = 300u, ratio = 2u, start_pos = 550u;
        constexpr std::uint32_t H = 32u, D = 128u, cand_blk = 8u;
        const std::uint32_t k_row_bytes = k_is_fp4 ? v41_idx_k_row_bytes(D) : (D * 2u);
        const std::uint32_t n_blocks = (comp_len + cand_blk - 1u) / cand_blk;
        const std::uint32_t cand_stride = (n_blocks + 31u) >> 5;

        std::vector<std::uint16_t> h_q(tokens * H * D), h_w(tokens * H), h_k16(comp_len * D);
        for (auto& v : h_q) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f);
        }
        for (auto& v : h_w) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f);
        }
        for (auto& v : h_k16) {
            v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f);
        }
        std::vector<std::uint32_t> h_cand(tokens * cand_stride, 0u);
        if (use_cand) {
            for (std::uint32_t t = 0u; t < tokens; ++t) {
                for (std::uint32_t b = 0u; b < n_blocks; ++b) {
                    if (b >= 2u && b <= 7u) continue;
                    if (b % 3u == 0u || ((t + b) % 5u == 0u)) {
                        h_cand[t * cand_stride + (b >> 5)] |= (1u << (b & 31u));
                    }
                }
            }
        }

        std::uint16_t *d_q = nullptr, *d_w = nullptr, *d_k16 = nullptr;
        std::uint8_t* d_kfp4 = nullptr;
        std::uint32_t* d_cand = nullptr;
        float* d_out = nullptr;
        if (hipMalloc(&d_q, h_q.size() * 2u) != hipSuccess ||
            hipMalloc(&d_w, h_w.size() * 2u) != hipSuccess ||
            hipMalloc(&d_k16, h_k16.size() * 2u) != hipSuccess ||
            hipMalloc(&d_kfp4, comp_len * k_row_bytes) != hipSuccess ||
            hipMalloc(&d_cand, h_cand.size() * 4u) != hipSuccess ||
            hipMalloc(&d_out, tokens * comp_len * 4u) != hipSuccess) {
            return false;
        }
        if (hipMemcpy(d_q, h_q.data(), h_q.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_w, h_w.data(), h_w.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_k16, h_k16.data(), h_k16.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_cand, h_cand.data(), h_cand.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        std::vector<std::uint8_t> h_kfp4(comp_len * k_row_bytes);
        if (k_is_fp4) {
            if (!launch_kv_quant_fp4_pack(d_k16, d_kfp4, comp_len, D, k_row_bytes, 32u, false, strm).ok() ||
                hipStreamSynchronize(strm) != hipSuccess ||
                hipMemcpy(h_kfp4.data(), d_kfp4, h_kfp4.size(), hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
        }
        const void* k_ptr = k_is_fp4 ? static_cast<const void*>(d_kfp4) : static_cast<const void*>(d_k16);
        if (!launch_index_score(d_q, k_ptr, k_is_fp4, k_row_bytes, d_w,
                                use_cand ? d_cand : nullptr, cand_blk, cand_stride, d_out,
                                tokens, start_pos, ratio, comp_len, H, D, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return false;
        }
        std::vector<float> h_out(tokens * comp_len);
        if (hipMemcpy(h_out.data(), d_out, h_out.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess) return false;

        const float w_scale = 1.0f / (std::sqrt(static_cast<float>(D)) * std::sqrt(static_cast<float>(H)));
        std::vector<float> ref_fin;
        std::vector<float> got_fin;
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            const std::uint32_t visible = (start_pos + t + 1u) / ratio;
            for (std::uint32_t j = 0u; j < comp_len; ++j) {
                bool valid = (j < visible);
                if (valid && use_cand) {
                    const std::uint32_t b = j / cand_blk;
                    if (((h_cand[t * cand_stride + (b >> 5)] >> (b & 31u)) & 1u) == 0u) valid = false;
                }
                const float g = h_out[t * comp_len + j];
                if (!valid) {
                    if (g != -INFINITY) {
                        std::fprintf(stderr, "index_score expected -inf at t=%u j=%u got=%g\n", t, j, g);
                        return false;
                    }
                    continue;
                }
                float kv[D];
                if (k_is_fp4) {
                    const std::uint8_t* kr = h_kfp4.data() + static_cast<std::size_t>(j) * k_row_bytes;
                    for (std::uint32_t d = 0u; d < D; ++d) {
                        const std::uint8_t pb = kr[d >> 1];
                        const std::uint8_t nib = (d & 1u) ? (pb >> 4) : (pb & 0x0Fu);
                        kv[d] = h_e2m1_to_f32(nib) * h_e8m0_to_f32(kr[64u + (d >> 5)]);
                    }
                } else {
                    for (std::uint32_t d = 0u; d < D; ++d) {
                        kv[d] = h_bf16_to_f32(h_k16[static_cast<std::size_t>(j) * D + d]);
                    }
                }
                float total = 0.0f;
                for (std::uint32_t h = 0u; h < H; ++h) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0u; d < D; ++d) {
                        dot += h_bf16_to_f32(h_q[(static_cast<std::size_t>(t) * H + h) * D + d]) * kv[d];
                    }
                    if (dot > 0.0f) {
                        total += dot * (h_bf16_to_f32(h_w[static_cast<std::size_t>(t) * H + h]) * w_scale);
                    }
                }
                got_fin.push_back(g);
                ref_fin.push_back(total);
            }
        }
        (void)hipFree(d_q);
        (void)hipFree(d_w);
        (void)hipFree(d_k16);
        (void)hipFree(d_kfp4);
        (void)hipFree(d_cand);
        (void)hipFree(d_out);
        return check_rel_and_abs(k_is_fp4 ? "index_score_fp4_wmma" : "index_score_bf16_wmma",
                                 got_fin, ref_fin, 5e-2f, 5e-3f);
    };

    if (!run_idx_score(true, false) || !run_idx_score(true, true) ||
        !run_idx_score(false, false) || !run_idx_score(false, true)) {
        return 1;
    }

    {
        constexpr std::uint32_t tokens = 20u, comp_len = 200u, start_pos = 370u, ratio = 2u;
        constexpr std::uint32_t blk_sz = 8u, topk_blks = 10u;
        const std::uint32_t n_blocks = (comp_len + blk_sz - 1u) / blk_sz;
        const std::uint32_t stride = (n_blocks + 31u) >> 5;
        std::vector<float> h_sc(tokens * comp_len, -INFINITY);
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            const std::uint32_t vis = (start_pos + t + 1u) / ratio;
            for (std::uint32_t j = 0u; j < vis; ++j) {
                h_sc[t * comp_len + j] =
                    static_cast<float>(static_cast<int>(next_u32() % 401u) - 200) * 0.05f;
            }
        }
        float* d_sc = nullptr;
        std::uint32_t* d_bits = nullptr;
        if (hipMalloc(&d_sc, h_sc.size() * 4u) != hipSuccess ||
            hipMalloc(&d_bits, tokens * stride * 4u) != hipSuccess) {
            return 1;
        }
        if (hipMemcpy(d_sc, h_sc.data(), h_sc.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) return 1;
        if (!launch_select_candidate_blocks(d_sc, d_bits, stride, tokens, start_pos, ratio, comp_len,
                                            blk_sz, topk_blks, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return 1;
        }
        std::vector<std::uint32_t> h_bits(tokens * stride, 0u);
        if (hipMemcpy(h_bits.data(), d_bits, h_bits.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess) {
            return 1;
        }
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            const std::uint32_t vis = (start_pos + t + 1u) / ratio;
            const std::uint32_t last_blk = (vis > 0u) ? ((vis - 1u) / blk_sz) : 0xFFFFFFFFu;
            std::vector<std::pair<float, std::uint32_t>> blks;
            for (std::uint32_t b = 0u; b < n_blocks; ++b) {
                float bm = -INFINITY;
                if (b == last_blk) {
                    bm = INFINITY;
                } else {
                    const std::uint32_t hi = std::min(comp_len, (b + 1u) * blk_sz);
                    for (std::uint32_t j = b * blk_sz; j < hi; ++j) {
                        bm = std::max(bm, h_sc[t * comp_len + j]);
                    }
                }
                if (bm > -INFINITY) blks.push_back({bm, b});
            }
            std::sort(blks.begin(), blks.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            std::vector<std::uint32_t> ref_bits(stride, 0u);
            const std::uint32_t keep_n = std::min<std::uint32_t>(topk_blks, static_cast<std::uint32_t>(blks.size()));
            for (std::uint32_t i = 0u; i < keep_n; ++i) {
                const std::uint32_t b = blks[i].second;
                ref_bits[b >> 5] |= (1u << (b & 31u));
            }
            for (std::uint32_t w = 0u; w < stride; ++w) {
                if (h_bits[t * stride + w] != ref_bits[w]) {
                    std::fprintf(stderr, "select_candidate_blocks mismatch t=%u w=%u got=%08x ref=%08x\n",
                                 t, w, h_bits[t * stride + w], ref_bits[w]);
                    return 1;
                }
            }
        }
        (void)hipFree(d_sc);
        (void)hipFree(d_bits);
    }

    auto run_topk = [&](std::uint32_t tokens, std::uint32_t comp_len, std::uint32_t start_pos,
                        std::uint32_t topk, std::uint32_t offset) -> bool {
        constexpr std::uint32_t ratio = 2u;
        std::vector<float> h_sc(tokens * comp_len, -INFINITY);
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            const std::uint32_t vis = std::min(comp_len, (start_pos + t + 1u) / ratio);
            for (std::uint32_t j = 0u; j < vis; ++j) {
                if ((j % 17u) == 0u) {
                    h_sc[t * comp_len + j] = -INFINITY;
                } else if ((j % 9u) == 0u) {
                    h_sc[t * comp_len + j] = 0.25f;
                } else {
                    h_sc[t * comp_len + j] =
                        static_cast<float>(static_cast<int>(next_u32() % 500u) - 250) * 0.01f;
                }
            }
        }
        const std::uint32_t k_out = std::min(topk, comp_len);
        float* d_sc = nullptr;
        std::int32_t* d_out = nullptr;
        if (hipMalloc(&d_sc, h_sc.size() * 4u) != hipSuccess ||
            hipMalloc(&d_out, tokens * k_out * sizeof(std::int32_t)) != hipSuccess) {
            return false;
        }
        if (hipMemcpy(d_sc, h_sc.data(), h_sc.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) return false;
        if (!launch_index_topk(d_sc, d_out, tokens, start_pos, ratio, comp_len, topk, offset, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return false;
        }
        std::vector<std::int32_t> h_out(tokens * k_out);
        if (hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            const std::uint32_t vis = std::min(comp_len, (start_pos + t + 1u) / ratio);
            std::vector<std::pair<float, std::uint32_t>> items;
            for (std::uint32_t j = 0u; j < vis; ++j) {
                const float v = h_sc[t * comp_len + j];
                if (v > -INFINITY) items.push_back({v, j});
            }
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            const std::uint32_t take_n = std::min<std::uint32_t>(k_out, static_cast<std::uint32_t>(items.size()));
            std::vector<std::uint32_t> ref_ids;
            ref_ids.reserve(take_n);
            for (std::uint32_t i = 0u; i < take_n; ++i) ref_ids.push_back(items[i].second);
            std::sort(ref_ids.begin(), ref_ids.end());
            for (std::uint32_t i = 0u; i < k_out; ++i) {
                const std::int32_t exp_id =
                    (i < take_n) ? static_cast<std::int32_t>(ref_ids[i] + offset) : -1;
                if (h_out[t * k_out + i] != exp_id) {
                    std::fprintf(stderr, "index_topk(C=%u) mismatch t=%u i=%u got=%d ref=%d\n",
                                 comp_len, t, i, h_out[t * k_out + i], exp_id);
                    return false;
                }
            }
        }
        (void)hipFree(d_sc);
        (void)hipFree(d_out);
        return true;
    };

    const bool ok = run_topk(24u, 1500u, 2960u, 512u, 128u) && run_topk(8u, 9000u, 18000u, 512u, 64u);
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_sparse_attn_v41_wmma_parity() {
    std::uint32_t seed = 0x20260404u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };

    constexpr std::uint32_t tokens = 24u, n_heads = 64u, head_dim = 512u;
    constexpr std::uint32_t window_size = 64u, comp_topk = 48u, comp_offset = 16u;
    constexpr std::uint32_t n_comp_pool = 64u;
    const std::uint32_t win_rb = v41_win_row_bytes(head_dim);
    const std::uint32_t comp_rb = v41_comp_row_bytes(head_dim);

    std::vector<std::uint16_t> h_q(tokens * n_heads * head_dim);
    std::vector<std::uint16_t> h_w16(window_size * head_dim), h_cur16(tokens * head_dim);
    std::vector<std::uint16_t> h_c16(n_comp_pool * head_dim);
    std::vector<float> h_sink(n_heads);
    std::vector<std::int32_t> h_topk(tokens * comp_topk, -1);

    for (auto& v : h_q) {
        v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.01f);
    }
    for (auto& v : h_w16) {
        v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.01f);
    }
    for (auto& v : h_cur16) {
        v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.01f);
    }
    for (auto& v : h_c16) {
        v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.01f);
    }
    for (std::uint32_t h = 0u; h < n_heads; ++h) {
        h_sink[h] = -0.5f + 0.02f * static_cast<float>(h);
    }
    for (std::uint32_t t = 0u; t < tokens; ++t) {
        for (std::uint32_t i = 0u; i < comp_topk; ++i) {
            if (t == 3u && i >= 16u && i < 32u) {
                h_topk[t * comp_topk + i] = -1;
            } else if ((i % 7u) == 0u) {
                h_topk[t * comp_topk + i] = -1;
            } else {
                h_topk[t * comp_topk + i] = static_cast<std::int32_t>(comp_offset + ((t * 5u + i) % n_comp_pool));
            }
        }
    }

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    std::uint16_t *d_q = nullptr, *d_w16 = nullptr, *d_cur16 = nullptr, *d_c16 = nullptr;
    std::uint16_t *d_out_batched = nullptr, *d_out_ref = nullptr;
    std::uint8_t *d_wfp8 = nullptr, *d_curfp8 = nullptr, *d_cfp4 = nullptr;
    float* d_sink = nullptr;
    std::int32_t* d_topk = nullptr;
    if (hipMalloc(&d_q, h_q.size() * 2u) != hipSuccess ||
        hipMalloc(&d_w16, h_w16.size() * 2u) != hipSuccess ||
        hipMalloc(&d_cur16, h_cur16.size() * 2u) != hipSuccess ||
        hipMalloc(&d_c16, h_c16.size() * 2u) != hipSuccess ||
        hipMalloc(&d_wfp8, window_size * win_rb) != hipSuccess ||
        hipMalloc(&d_curfp8, tokens * win_rb) != hipSuccess ||
        hipMalloc(&d_cfp4, n_comp_pool * comp_rb) != hipSuccess ||
        hipMalloc(&d_sink, h_sink.size() * 4u) != hipSuccess ||
        hipMalloc(&d_topk, h_topk.size() * 4u) != hipSuccess ||
        hipMalloc(&d_out_batched, h_q.size() * 2u) != hipSuccess ||
        hipMalloc(&d_out_ref, h_q.size() * 2u) != hipSuccess) {
        return 1;
    }
    if (hipMemcpy(d_q, h_q.data(), h_q.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_w16, h_w16.data(), h_w16.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_cur16, h_cur16.data(), h_cur16.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_c16, h_c16.data(), h_c16.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_sink, h_sink.data(), h_sink.size() * 4u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_topk, h_topk.data(), h_topk.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) {
        return 1;
    }

    if (!launch_kv_quant_fp8_32_pack(d_w16, d_wfp8, window_size, head_dim, win_rb, strm).ok() ||
        !launch_kv_quant_fp8_32_pack(d_cur16, d_curfp8, tokens, head_dim, win_rb, strm).ok() ||
        !launch_kv_quant_fp4_pack(d_c16, d_cfp4, n_comp_pool, head_dim, comp_rb, 16u, true, strm).ok() ||
        hipStreamSynchronize(strm) != hipSuccess) {
        return 1;
    }

    std::vector<std::uint8_t> h_wfp8(window_size * win_rb);
    std::vector<std::uint8_t> h_curfp8(tokens * win_rb);
    std::vector<std::uint8_t> h_cfp4(n_comp_pool * comp_rb);
    if (hipMemcpy(h_wfp8.data(), d_wfp8, h_wfp8.size(), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_curfp8.data(), d_curfp8, h_curfp8.size(), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_cfp4.data(), d_cfp4, h_cfp4.size(), hipMemcpyDeviceToHost) != hipSuccess) {
        return 1;
    }

    auto decode_win_row = [&](const std::uint8_t* row, std::vector<float>& out) {
        out.resize(head_dim);
        for (std::uint32_t d = 0u; d < head_dim; ++d) {
            out[d] = h_e4m3_to_f32(row[d]) * h_e8m0_to_f32(row[512u + (d >> 5)]);
        }
    };
    auto decode_comp_row = [&](const std::uint8_t* row, std::vector<float>& out) {
        out.resize(head_dim);
        for (std::uint32_t d = 0u; d < head_dim; ++d) {
            const std::uint8_t pb = row[d >> 1];
            const std::uint8_t nib = (d & 1u) ? (pb >> 4) : (pb & 0x0Fu);
            out[d] = h_e2m1_to_f32(nib) * h_e4m3_to_f32(row[256u + (d >> 4)]);
        }
    };

    auto check_attn_parity = [&](const char* label, const std::vector<float>& got,
                                 const std::vector<float>& ref) -> bool {
        double dot = 0.0, ng = 0.0, nr = 0.0;
        float max_abs = 0.0f;
        for (std::size_t i = 0u; i < ref.size(); ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
                std::fprintf(stderr, "%s non-finite at %zu\n", label, i);
                return false;
            }
            const float d = std::fabs(got[i] - ref[i]);
            if (d > max_abs) max_abs = d;
            dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
            ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
            nr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        const double cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
        if (max_abs > 1.5e-2f || cos <= 0.9999) {
            std::fprintf(stderr, "%s parity failed: max_abs=%g cos=%g\n", label, max_abs, cos);
            return false;
        }
        return true;
    };

    {
        constexpr std::uint32_t sp = 20u;
        if (!launch_sparse_attn_v41(d_q, d_wfp8, win_rb, d_cfp4, comp_rb, d_sink, d_topk,
                                    d_out_batched, tokens, sp, window_size, window_size, false,
                                    comp_topk, comp_offset, n_heads, head_dim, strm).ok()) {
            return 1;
        }
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            if (!launch_sparse_attn_v41(d_q + static_cast<std::size_t>(t) * n_heads * head_dim,
                                        d_wfp8, win_rb, d_cfp4, comp_rb, d_sink,
                                        d_topk + static_cast<std::size_t>(t) * comp_topk,
                                        d_out_ref + static_cast<std::size_t>(t) * n_heads * head_dim,
                                        1u, sp + t, window_size, window_size, false, comp_topk,
                                        comp_offset, n_heads, head_dim, strm).ok()) {
                return 1;
            }
        }
        if (hipStreamSynchronize(strm) != hipSuccess) return 1;
        std::vector<std::uint16_t> h_gb(h_q.size()), h_gr(h_q.size());
        if (hipMemcpy(h_gb.data(), d_out_batched, h_gb.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_gr.data(), d_out_ref, h_gr.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
            return 1;
        }
        std::vector<float> fb(h_gb.size()), fr(h_gr.size());
        for (std::size_t i = 0u; i < h_gb.size(); ++i) {
            fb[i] = h_bf16_to_f32(h_gb[i]);
            fr[i] = h_bf16_to_f32(h_gr[i]);
        }
        if (!check_attn_parity("sparse_attn_v41_wmma_vs_wave512", fb, fr)) return 1;
    }

    auto verify_against_cpu = [&](const char* label, bool prefill_direct,
                                  std::uint32_t sp, bool use_cur) -> bool {
        if (!launch_sparse_attn_v41(d_q, d_wfp8, win_rb, d_cfp4, comp_rb, d_sink, d_topk,
                                    d_out_batched, tokens, sp, window_size, window_size, prefill_direct,
                                    comp_topk, comp_offset, n_heads, head_dim, strm, nullptr, 0u,
                                    use_cur ? d_curfp8 : nullptr, false).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return false;
        }
        std::vector<std::uint16_t> h_gb(h_q.size());
        if (hipMemcpy(h_gb.data(), d_out_batched, h_gb.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        std::vector<float> got(h_q.size()), ref(h_q.size());
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> kv(head_dim);
        for (std::uint32_t t = 0u; t < tokens; ++t) {
            std::vector<std::vector<float>> keys;
            if (use_cur) {
                const std::uint32_t abs_pos = sp + t;
                const std::uint32_t w_lo = (abs_pos + 1u > window_size) ? (abs_pos + 1u - window_size) : 0u;
                for (std::uint32_t p = w_lo; p <= abs_pos; ++p) {
                    const std::uint8_t* ptr = (p < sp)
                                                  ? (h_wfp8.data() + static_cast<std::size_t>(p % window_size) * win_rb)
                                                  : (h_curfp8.data() + static_cast<std::size_t>(p - sp) * win_rb);
                    decode_win_row(ptr, kv);
                    keys.push_back(kv);
                }
            } else if (prefill_direct) {
                const std::uint32_t w_lo = (t + 1u > window_size) ? (t + 1u - window_size) : 0u;
                for (std::uint32_t j = w_lo; j <= t; ++j) {
                    decode_win_row(h_wfp8.data() + static_cast<std::size_t>(j) * win_rb, kv);
                    keys.push_back(kv);
                }
            }
            for (std::uint32_t i = 0u; i < comp_topk; ++i) {
                const std::int32_t raw_idx = h_topk[t * comp_topk + i];
                if (raw_idx >= static_cast<std::int32_t>(comp_offset)) {
                    const std::uint32_t ci = static_cast<std::uint32_t>(raw_idx) - comp_offset;
                    decode_comp_row(h_cfp4.data() + static_cast<std::size_t>(ci) * comp_rb, kv);
                    keys.push_back(kv);
                }
            }
            for (std::uint32_t h = 0u; h < n_heads; ++h) {
                const std::uint16_t* qr = h_q.data() + (static_cast<std::size_t>(t) * n_heads + h) * head_dim;
                float mx = h_sink[h];
                std::vector<float> logits(keys.size());
                for (std::size_t k = 0u; k < keys.size(); ++k) {
                    float d = 0.0f;
                    for (std::uint32_t dim = 0u; dim < head_dim; ++dim) {
                        d += h_bf16_to_f32(qr[dim]) * keys[k][dim];
                    }
                    logits[k] = d * scale;
                    if (logits[k] > mx) mx = logits[k];
                }
                float den = std::exp(h_sink[h] - mx);
                std::vector<float> acc(head_dim, 0.0f);
                for (std::size_t k = 0u; k < keys.size(); ++k) {
                    const float p = std::exp(logits[k] - mx);
                    den += p;
                    for (std::uint32_t dim = 0u; dim < head_dim; ++dim) acc[dim] += p * keys[k][dim];
                }
                for (std::uint32_t dim = 0u; dim < head_dim; ++dim) {
                    const std::size_t idx = (static_cast<std::size_t>(t) * n_heads + h) * head_dim + dim;
                    got[idx] = h_bf16_to_f32(h_gb[idx]);
                    ref[idx] = acc[dim] / den;
                }
            }
        }
        return check_attn_parity(label, got, ref);
    };

    const bool ok = verify_against_cpu("sparse_attn_v41_wmma_direct", true, 0u, false) &&
                    verify_against_cpu("sparse_attn_v41_wmma_split_cur", false, 40u, true);

    (void)hipStreamDestroy(strm);
    (void)hipFree(d_q);
    (void)hipFree(d_w16);
    (void)hipFree(d_cur16);
    (void)hipFree(d_c16);
    (void)hipFree(d_wfp8);
    (void)hipFree(d_curfp8);
    (void)hipFree(d_cfp4);
    (void)hipFree(d_sink);
    (void)hipFree(d_topk);
    (void)hipFree(d_out_batched);
    (void)hipFree(d_out_ref);
    return ok ? 0 : 1;
}

int test_mhc_mix_prefill_and_fused_post() {
    auto bf_to_f32 = [](std::uint16_t b) -> float {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f32_to_bf_rne = [](float f) -> std::uint16_t {
        std::uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) {
            return (u & 0x007FFFFFu) != 0u ? static_cast<std::uint16_t>(0x7FC0u)
                                           : static_cast<std::uint16_t>(u >> 16);
        }
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<std::uint16_t>(u >> 16);
    };
    auto next_u64 = [](std::uint64_t& s) -> std::uint64_t {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto rand_f = [&](std::uint64_t& s, float amp) -> float {
        const float u = static_cast<float>(static_cast<double>(next_u64(s) >> 40) /
                                           static_cast<double>(1ULL << 24));
        return (u * 2.0f - 1.0f) * amp;
    };

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    constexpr std::uint32_t HC = 4u;
    constexpr std::uint32_t H_MIX = 512u;
    constexpr std::uint32_t HC_DIM = HC * H_MIX;
    constexpr std::uint32_t MIX_HC = (2u + HC) * HC;
    constexpr std::uint32_t SINK_ITERS = 20u;
    constexpr float NORM_EPS = 1e-6f;
    constexpr float HC_EPS = 1e-6f;

    std::vector<float> h_fn(static_cast<std::size_t>(MIX_HC) * HC_DIM);
    for (float& v : h_fn) v = rand_f(rng, 0.05f);
    float h_scale[3] = {0.15f, 0.25f, 0.35f};
    std::vector<float> h_base(MIX_HC);
    for (float& v : h_base) v = rand_f(rng, 0.2f);

    float* d_fn = nullptr;
    float* d_scale = nullptr;
    float* d_base = nullptr;
    if (hipMalloc(&d_fn, h_fn.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_scale, sizeof(h_scale)) != hipSuccess ||
        hipMalloc(&d_base, h_base.size() * sizeof(float)) != hipSuccess ||
        hipMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_scale, h_scale, sizeof(h_scale), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        return 1;
    }

    const std::uint32_t tok_cases[] = {1u, 15u, 16u, 17u, 64u, 130u};
    for (std::uint32_t toks : tok_cases) {
        std::vector<std::uint16_t> h_in(static_cast<std::size_t>(toks) * HC_DIM);
        for (auto& v : h_in) v = f32_to_bf_rne(rand_f(rng, 2.0f));
        std::uint16_t* d_in = nullptr;
        float* d_pre = nullptr;
        float* d_post = nullptr;
        float* d_comb = nullptr;
        float* d_part = nullptr;
        if (hipMalloc(&d_in, h_in.size() * 2u) != hipSuccess ||
            hipMalloc(&d_pre, static_cast<std::size_t>(toks) * HC * 4u) != hipSuccess ||
            hipMalloc(&d_post, static_cast<std::size_t>(toks) * HC * 4u) != hipSuccess ||
            hipMalloc(&d_comb, static_cast<std::size_t>(toks) * HC * HC * 4u) != hipSuccess ||
            hipMalloc(&d_part, static_cast<std::size_t>(toks) * (MIX_HC + 1u) * 4u * 4u) != hipSuccess ||
            hipMemcpy(d_in, h_in.data(), h_in.size() * 2u, hipMemcpyHostToDevice) != hipSuccess) {
            return 1;
        }
        if (!launch_mhc_mix(d_in, d_fn, d_scale, d_base, d_pre, d_post, d_comb, d_part,
                            toks, HC, H_MIX, SINK_ITERS, NORM_EPS, HC_EPS, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return 1;
        }
        std::vector<float> g_pre(static_cast<std::size_t>(toks) * HC);
        std::vector<float> g_post(static_cast<std::size_t>(toks) * HC);
        std::vector<float> g_comb(static_cast<std::size_t>(toks) * HC * HC);
        if (hipMemcpy(g_pre.data(), d_pre, g_pre.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(g_post.data(), d_post, g_post.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(g_comb.data(), d_comb, g_comb.size() * 4u, hipMemcpyDeviceToHost) != hipSuccess) {
            return 1;
        }
        float max_err = 0.0f;
        for (std::uint32_t t = 0u; t < toks; ++t) {
            const std::uint16_t* h_row = h_in.data() + static_cast<std::size_t>(t) * HC_DIM;
            double sum_sq = 0.0;
            double dots[MIX_HC]{};
            for (std::uint32_t k = 0u; k < HC_DIM; ++k) {
                const double hv = bf_to_f32(h_row[k]);
                sum_sq += hv * hv;
            }
            for (std::uint32_t m = 0u; m < MIX_HC; ++m) {
                double d = 0.0;
                const float* fr = h_fn.data() + static_cast<std::size_t>(m) * HC_DIM;
                for (std::uint32_t k = 0u; k < HC_DIM; ++k) d += static_cast<double>(bf_to_f32(h_row[k])) * fr[k];
                dots[m] = d;
            }
            const double rstd = 1.0 / std::sqrt(sum_sq / static_cast<double>(HC_DIM) + NORM_EPS);
            for (std::uint32_t j = 0u; j < HC; ++j) {
                const double vp = (dots[j] * rstd) * h_scale[0] + h_base[j];
                const double rp = 1.0 / (1.0 + std::exp(-vp)) + HC_EPS;
                const double vq = (dots[HC + j] * rstd) * h_scale[1] + h_base[HC + j];
                const double rq = 2.0 / (1.0 + std::exp(-vq));
                max_err = std::max(max_err, static_cast<float>(std::fabs(g_pre[t * HC + j] - rp)));
                max_err = std::max(max_err, static_cast<float>(std::fabs(g_post[t * HC + j] - rq)));
            }
            double cm[16];
            for (std::uint32_t j = 0u; j < HC; ++j) {
                double mx = -1e30;
                for (std::uint32_t k = 0u; k < HC; ++k) {
                    const double v = (dots[8u + j * HC + k] * rstd) * h_scale[2] + h_base[8u + j * HC + k];
                    cm[j * HC + k] = v;
                    mx = std::max(mx, v);
                }
                double sm = 0.0;
                for (std::uint32_t k = 0u; k < HC; ++k) {
                    cm[j * HC + k] = std::exp(cm[j * HC + k] - mx);
                    sm += cm[j * HC + k];
                }
                for (std::uint32_t k = 0u; k < HC; ++k) cm[j * HC + k] = cm[j * HC + k] / sm + HC_EPS;
            }
            for (std::uint32_t k = 0u; k < HC; ++k) {
                double sm = 0.0;
                for (std::uint32_t j = 0u; j < HC; ++j) sm += cm[j * HC + k];
                for (std::uint32_t j = 0u; j < HC; ++j) cm[j * HC + k] /= (sm + HC_EPS);
            }
            for (std::uint32_t it = 1u; it < SINK_ITERS; ++it) {
                for (std::uint32_t j = 0u; j < HC; ++j) {
                    double sm = 0.0;
                    for (std::uint32_t k = 0u; k < HC; ++k) sm += cm[j * HC + k];
                    for (std::uint32_t k = 0u; k < HC; ++k) cm[j * HC + k] /= (sm + HC_EPS);
                }
                for (std::uint32_t k = 0u; k < HC; ++k) {
                    double sm = 0.0;
                    for (std::uint32_t j = 0u; j < HC; ++j) sm += cm[j * HC + k];
                    for (std::uint32_t j = 0u; j < HC; ++j) cm[j * HC + k] /= (sm + HC_EPS);
                }
            }
            for (std::uint32_t i = 0u; i < 16u; ++i) {
                max_err = std::max(max_err, static_cast<float>(std::fabs(g_comb[t * 16u + i] - cm[i])));
            }
        }
        (void)hipFree(d_in);
        (void)hipFree(d_pre);
        (void)hipFree(d_post);
        (void)hipFree(d_comb);
        (void)hipFree(d_part);
        if (max_err > 1e-4f) {
            std::fprintf(stderr, "mhc_mix parity failed toks=%u max_err=%g\n", toks, max_err);
            return 1;
        }
    }
    (void)hipFree(d_fn);
    (void)hipFree(d_scale);
    (void)hipFree(d_base);

    constexpr std::uint32_t T = 33u;
    constexpr std::uint32_t H = 5120u;
    std::vector<std::uint16_t> h_res(static_cast<std::size_t>(T) * HC * H);
    std::vector<std::uint16_t> h_sub(static_cast<std::size_t>(T) * H);
    std::vector<std::uint16_t> h_nw(H);
    std::vector<float> h_pm(static_cast<std::size_t>(T) * HC);
    std::vector<float> h_po(static_cast<std::size_t>(T) * HC);
    std::vector<float> h_cm(static_cast<std::size_t>(T) * HC * HC);
    std::vector<float> h_moe(static_cast<std::size_t>(T) * H);
    std::vector<float> h_peer_f32(static_cast<std::size_t>(T) * H);
    std::vector<std::uint16_t> h_peer_bf16(static_cast<std::size_t>(T) * H);
    for (auto& v : h_res) v = f32_to_bf_rne(rand_f(rng, 2.0f));
    for (auto& v : h_sub) v = f32_to_bf_rne(rand_f(rng, 2.0f));
    for (auto& v : h_nw) v = f32_to_bf_rne(rand_f(rng, 1.5f));
    for (auto& v : h_pm) v = rand_f(rng, 1.0f);
    for (auto& v : h_po) v = rand_f(rng, 1.5f);
    for (auto& v : h_cm) v = rand_f(rng, 0.5f);
    for (auto& v : h_moe) v = rand_f(rng, 2.0f);
    for (auto& v : h_peer_f32) v = rand_f(rng, 2.0f);
    for (std::size_t i = 0u; i < h_peer_bf16.size(); ++i) h_peer_bf16[i] = f32_to_bf_rne(h_peer_f32[i]);

    std::uint16_t* d_res = nullptr;
    std::uint16_t* d_sub = nullptr;
    std::uint16_t* d_nw = nullptr;
    std::uint16_t* d_out16 = nullptr;
    std::uint16_t* d_raw16 = nullptr;
    std::uint16_t* d_hout = nullptr;
    std::uint16_t* d_peer16 = nullptr;
    float* d_pm = nullptr;
    float* d_po = nullptr;
    float* d_cm = nullptr;
    float* d_moe = nullptr;
    float* d_peer32 = nullptr;
    if (hipMalloc(&d_res, h_res.size() * 2u) != hipSuccess ||
        hipMalloc(&d_sub, h_sub.size() * 2u) != hipSuccess ||
        hipMalloc(&d_nw, h_nw.size() * 2u) != hipSuccess ||
        hipMalloc(&d_out16, h_sub.size() * 2u) != hipSuccess ||
        hipMalloc(&d_raw16, h_sub.size() * 2u) != hipSuccess ||
        hipMalloc(&d_hout, h_res.size() * 2u) != hipSuccess ||
        hipMalloc(&d_peer16, h_peer_bf16.size() * 2u) != hipSuccess ||
        hipMalloc(&d_pm, h_pm.size() * 4u) != hipSuccess ||
        hipMalloc(&d_po, h_po.size() * 4u) != hipSuccess ||
        hipMalloc(&d_cm, h_cm.size() * 4u) != hipSuccess ||
        hipMalloc(&d_moe, h_moe.size() * 4u) != hipSuccess ||
        hipMalloc(&d_peer32, h_peer_f32.size() * 4u) != hipSuccess ||
        hipMemcpy(d_res, h_res.data(), h_res.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_sub, h_sub.data(), h_sub.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_pm, h_pm.data(), h_pm.size() * 4u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_po, h_po.data(), h_po.size() * 4u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_cm, h_cm.data(), h_cm.size() * 4u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_moe, h_moe.data(), h_moe.size() * 4u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_peer32, h_peer_f32.data(), h_peer_f32.size() * 4u, hipMemcpyHostToDevice) != hipSuccess) {
        return 1;
    }

    if (!launch_mhc_pre_norm(d_res, d_pm, d_nw, d_out16, T, HC, H, NORM_EPS, strm, d_raw16).ok() ||
        hipStreamSynchronize(strm) != hipSuccess) {
        return 1;
    }
    std::vector<std::uint16_t> g_pre_out(h_sub.size()), g_pre_raw(h_sub.size());
    if (hipMemcpy(g_pre_out.data(), d_out16, h_sub.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(g_pre_raw.data(), d_raw16, h_sub.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
        return 1;
    }
    for (std::uint32_t t = 0u; t < T; ++t) {
        std::vector<float> tmp(H);
        double ss = 0.0;
        for (std::uint32_t i = 0u; i < H; ++i) {
            float acc = 0.0f;
            for (std::uint32_t c = 0u; c < HC; ++c) {
                acc = std::fmaf(h_pm[t * HC + c],
                                bf_to_f32(h_res[(static_cast<std::size_t>(t) * HC + c) * H + i]),
                                acc);
            }
            const std::uint16_t raw_b = f32_to_bf_rne(acc);
            const std::uint16_t got_raw = g_pre_raw[static_cast<std::size_t>(t) * H + i];
            const float raw_ref_f = bf_to_f32(raw_b);
            const float raw_got_f = bf_to_f32(got_raw);
            if (got_raw != raw_b) {
                if (std::fabs(raw_got_f - raw_ref_f) > 1e-5f + 0.01f * std::fabs(raw_ref_f)) {
                    std::fprintf(stderr, "mhc_pre_norm raw mismatch at t=%u i=%u got=0x%04x(%g) ref=0x%04x(%g)\n",
                                 t, i, got_raw, raw_got_f, raw_b, raw_ref_f);
                    return 1;
                }
            }
            const float v = raw_ref_f;
            tmp[i] = v;
            ss += static_cast<double>(v) * v;
        }
        const float rstd = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(H) + NORM_EPS));
        for (std::uint32_t i = 0u; i < H; ++i) {
            const float ref_v = tmp[i] * rstd * bf_to_f32(h_nw[i]);
            const float got_v = bf_to_f32(g_pre_out[static_cast<std::size_t>(t) * H + i]);
            if (std::fabs(got_v - ref_v) > 0.02f * std::max(1.0f, std::fabs(ref_v))) {
                std::fprintf(stderr, "mhc_pre_norm out mismatch at t=%u i=%u got=%g ref=%g\n",
                             t, i, got_v, ref_v);
                return 1;
            }
        }
    }

    if (!launch_mhc_post(d_sub, d_res, d_po, d_cm, d_hout, T, HC, H, strm).ok() ||
        hipStreamSynchronize(strm) != hipSuccess) {
        return 1;
    }
    std::vector<std::uint16_t> g_hout(h_res.size());
    if (hipMemcpy(g_hout.data(), d_hout, g_hout.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
        return 1;
    }
    for (std::uint32_t t = 0u; t < T; ++t) {
        for (std::uint32_t oc = 0u; oc < HC; ++oc) {
            for (std::uint32_t i = 0u; i < H; ++i) {
                float a = h_po[t * HC + oc] * bf_to_f32(h_sub[static_cast<std::size_t>(t) * H + i]);
                for (std::uint32_t ic = 0u; ic < HC; ++ic) {
                    a += h_cm[t * 16u + ic * HC + oc] *
                         bf_to_f32(h_res[(static_cast<std::size_t>(t) * HC + ic) * H + i]);
                }
                const float ref_v = bf_to_f32(f32_to_bf_rne(a));
                const float got_v = bf_to_f32(g_hout[(static_cast<std::size_t>(t) * HC + oc) * H + i]);
                if (std::fabs(got_v - ref_v) > 0.02f * std::max(1.0f, std::fabs(ref_v))) {
                    std::fprintf(stderr, "mhc_post mismatch at t=%u oc=%u i=%u got=%g ref=%g\n",
                                 t, oc, i, got_v, ref_v);
                    return 1;
                }
            }
        }
    }

    if (!launch_f32_to_bf16(d_peer32, d_peer16, static_cast<std::uint32_t>(h_peer_f32.size()), strm).ok() ||
        hipStreamSynchronize(strm) != hipSuccess) {
        return 1;
    }
    std::vector<std::uint16_t> g_p16(h_peer_bf16.size());
    if (hipMemcpy(g_p16.data(), d_peer16, g_p16.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
        return 1;
    }
    if (g_p16 != h_peer_bf16) {
        std::fprintf(stderr, "launch_f32_to_bf16 exact mismatch\n");
        return 1;
    }

    for (int pm = 0; pm < 3; ++pm) {
        const void* p_ptr = (pm == 0) ? nullptr : (pm == 1 ? static_cast<const void*>(d_peer32)
                                                           : static_cast<const void*>(d_peer16));
        if (!launch_add_moe_peer_and_mhc_post(d_moe, p_ptr, pm == 2, d_sub, d_res, d_po, d_cm,
                                              d_hout, T, HC, H, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return 1;
        }
        if (hipMemcpy(g_hout.data(), d_hout, g_hout.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
            return 1;
        }
        for (std::uint32_t t = 0u; t < T; ++t) {
            for (std::uint32_t i = 0u; i < H; ++i) {
                const std::size_t idx = static_cast<std::size_t>(t) * H + i;
                float m = h_moe[idx];
                if (pm == 1) m += h_peer_f32[idx];
                else if (pm == 2) m += bf_to_f32(h_peer_bf16[idx]);
                const float x = bf_to_f32(f32_to_bf_rne(m + bf_to_f32(h_sub[idx])));
                for (std::uint32_t oc = 0u; oc < HC; ++oc) {
                    float a = h_po[t * HC + oc] * x;
                    for (std::uint32_t ic = 0u; ic < HC; ++ic) {
                        a += h_cm[t * 16u + ic * HC + oc] *
                             bf_to_f32(h_res[(static_cast<std::size_t>(t) * HC + ic) * H + i]);
                    }
                    const float ref_v = bf_to_f32(f32_to_bf_rne(a));
                    const float got_v = bf_to_f32(g_hout[(static_cast<std::size_t>(t) * HC + oc) * H + i]);
                    if (std::fabs(got_v - ref_v) > 0.02f * std::max(1.0f, std::fabs(ref_v))) {
                        std::fprintf(stderr, "add_moe_peer pm=%d mismatch t=%u oc=%u i=%u got=%g ref=%g\n",
                                     pm, t, oc, i, got_v, ref_v);
                        return 1;
                    }
                }
            }
        }
    }

    (void)hipStreamDestroy(strm);
    (void)hipFree(d_res);
    (void)hipFree(d_sub);
    (void)hipFree(d_nw);
    (void)hipFree(d_out16);
    (void)hipFree(d_raw16);
    (void)hipFree(d_hout);
    (void)hipFree(d_peer16);
    (void)hipFree(d_pm);
    (void)hipFree(d_po);
    (void)hipFree(d_cm);
    (void)hipFree(d_moe);
    (void)hipFree(d_peer32);
    return 0;
}

int test_act_quant_and_cpu_bf16_merge() {
    auto bf_to_f32 = [](std::uint16_t b) -> float {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f32_to_bf_rne = [](float f) -> std::uint16_t {
        std::uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) {
            return (u & 0x007FFFFFu) != 0u ? static_cast<std::uint16_t>(0x7FC0u)
                                           : static_cast<std::uint16_t>(u >> 16);
        }
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<std::uint16_t>(u >> 16);
    };
    auto decode_e8m0_h = [](std::uint8_t e) -> float {
        const std::uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    auto encode_e8m0_ceil_h = [](float amax, float max_inv) -> std::uint8_t {
        const float x = amax * max_inv;
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &x, sizeof(bits));
        const int exp_x = static_cast<int>((bits >> 23) & 0xFFu);
        const std::uint32_t man = bits & 0x7FFFFFu;
        int e = exp_x + (man != 0u ? 1 : 0);
        if (e < 1) e = 1;
        if (e > 254) e = 254;
        return static_cast<std::uint8_t>(e);
    };
    auto decode_e4m3_h = [](std::uint8_t b) -> float {
        const float sign = (b & 0x80u) ? -1.0f : 1.0f;
        const int e = (b >> 3) & 0xFu;
        const int m = b & 0x7u;
        if (e == 0) return sign * std::ldexp(static_cast<float>(m), -9);
        return sign * std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    };
    auto next_u64 = [](std::uint64_t& s) -> std::uint64_t {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    std::uint64_t rng = 0xFEDCBA9876543210ULL;
    const std::pair<std::uint32_t, std::uint32_t> shapes[] = {{33u, 5120u}, {1u, 32768u}};
    for (auto [rows, k] : shapes) {
        const std::size_t n = static_cast<std::size_t>(rows) * k;
        const std::uint32_t nb = k >> 5;
        std::vector<std::uint16_t> h_x(n);
        for (std::size_t i = 0u; i < n; ++i) {
            const std::uint64_t r = next_u64(rng);
            float v = 0.0f;
            if ((i % 97u) == 0u) v = 0.0f;
            else if ((i % 101u) == 0u) v = 1e-6f;
            else if ((i % 103u) == 0u) v = -1e-6f;
            else if ((i % 257u) == 0u) v = (i & 1u) ? 1e4f : -1e4f;
            else {
                const float u = static_cast<float>(static_cast<double>(r >> 40) /
                                                   static_cast<double>(1ULL << 24));
                v = (u * 2.0f - 1.0f) * 8.0f;
            }
            h_x[i] = f32_to_bf_rne(v);
        }
        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_q = nullptr;
        std::uint8_t* d_s = nullptr;
        if (hipMalloc(&d_x, n * 2u) != hipSuccess ||
            hipMalloc(&d_q, n) != hipSuccess ||
            hipMalloc(&d_s, static_cast<std::size_t>(rows) * nb) != hipSuccess ||
            hipMemcpy(d_x, h_x.data(), n * 2u, hipMemcpyHostToDevice) != hipSuccess) {
            return 1;
        }
        if (!launch_act_quant_fp8_32(d_x, d_q, d_s, rows, k, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) {
            return 1;
        }
        std::vector<std::uint8_t> g_q(n);
        std::vector<std::uint8_t> g_s(static_cast<std::size_t>(rows) * nb);
        if (hipMemcpy(g_q.data(), d_q, n, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(g_s.data(), d_s, g_s.size(), hipMemcpyDeviceToHost) != hipSuccess) {
            return 1;
        }
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t b = 0u; b < nb; ++b) {
                const std::size_t base = static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u;
                float amax = 0.0f;
                for (std::uint32_t j = 0u; j < 32u; ++j) {
                    amax = std::max(amax, std::fabs(bf_to_f32(h_x[base + j])));
                }
                amax = std::max(amax, 1e-4f);
                const std::uint8_t ref_s = encode_e8m0_ceil_h(amax, 1.0f / 448.0f);
                if (g_s[static_cast<std::size_t>(r) * nb + b] != ref_s) {
                    std::fprintf(stderr, "act_quant scale mismatch r=%u b=%u got=%u ref=%u\n",
                                 r, b, g_s[static_cast<std::size_t>(r) * nb + b], ref_s);
                    return 1;
                }
                const float sc = decode_e8m0_h(ref_s);
                for (std::uint32_t j = 0u; j < 32u; ++j) {
                    const std::uint8_t code = g_q[base + j];
                    if ((code & 0x7Fu) == 0x7Fu) {
                        std::fprintf(stderr, "act_quant produced NaN code at r=%u b=%u j=%u\n", r, b, j);
                        return 1;
                    }
                    const float ref_v = bf_to_f32(h_x[base + j]);
                    const float dq = decode_e4m3_h(code) * sc;
                    const float tol = std::max(sc * 0.01f, 0.14f * std::fabs(ref_v));
                    if (std::fabs(dq - ref_v) > tol) {
                        std::fprintf(stderr, "act_quant val mismatch r=%u b=%u j=%u ref=%g dq=%g sc=%g\n",
                                     r, b, j, ref_v, dq, sc);
                        return 1;
                    }
                }
            }
        }
        (void)hipFree(d_x);
        (void)hipFree(d_q);
        (void)hipFree(d_s);
    }
    (void)hipStreamDestroy(strm);

    CpuMxfp4Moe eng(4u);
    const std::size_t counts[] = {37u, 65536u + 13u};
    for (std::size_t n : counts) {
        std::vector<float> a(n);
        std::vector<std::uint16_t> b16(n);
        for (std::size_t i = 0u; i < n; ++i) {
            const float u = static_cast<float>(static_cast<double>(next_u64(rng) >> 40) /
                                               static_cast<double>(1ULL << 24));
            a[i] = (u * 2.0f - 1.0f) * 100.0f;
            b16[i] = f32_to_bf_rne(((u * 2.0f - 1.0f) * 50.0f));
        }
        a[0] = 0.0f;
        a[1] = -0.0f;
        a[2] = std::numeric_limits<float>::infinity();
        a[3] = -std::numeric_limits<float>::infinity();
        a[4] = std::numeric_limits<float>::quiet_NaN();
        if (n > 20u) {
            a[19] = std::numeric_limits<float>::signaling_NaN();
            b16[19] = f32_to_bf_rne(1.0f);
            b16[2] = f32_to_bf_rne(5.0f);
            b16[4] = f32_to_bf_rne(3.0f);
        }

        std::vector<std::uint16_t> got_c(n, 0u);
        if (!eng.convert_f32_to_bf16(got_c.data(), a.data(), n).ok()) return 1;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::uint16_t ref_c = f32_to_bf_rne(a[i]);
            if (got_c[i] != ref_c) {
                std::fprintf(stderr, "convert_f32_to_bf16 mismatch n=%zu i=%zu got=0x%04x ref=0x%04x\n",
                             n, i, got_c[i], ref_c);
                return 1;
            }
        }

        std::vector<float> got_add = a;
        if (!eng.add_bf16_to_f32_inplace(got_add.data(), b16.data(), n).ok()) return 1;
        for (std::size_t i = 0u; i < n; ++i) {
            const float ref_v = a[i] + bf_to_f32(b16[i]);
            std::uint32_t gu = 0u, ru = 0u;
            std::memcpy(&gu, &got_add[i], 4u);
            std::memcpy(&ru, &ref_v, 4u);
            if (std::isnan(ref_v) ? !std::isnan(got_add[i]) : (gu != ru)) {
                std::fprintf(stderr, "add_bf16_to_f32_inplace mismatch n=%zu i=%zu got=%g ref=%g\n",
                             n, i, got_add[i], ref_v);
                return 1;
            }
        }

        std::vector<std::uint16_t> got_m(n, 0u);
        if (!eng.merge_f32_bf16_to_bf16(got_m.data(), a.data(), b16.data(), n).ok()) return 1;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::uint16_t ref_m = f32_to_bf_rne(a[i] + bf_to_f32(b16[i]));
            if (got_m[i] != ref_m) {
                std::fprintf(stderr, "merge_f32_bf16_to_bf16 mismatch n=%zu i=%zu got=0x%04x ref=0x%04x\n",
                             n, i, got_m[i], ref_m);
                return 1;
            }
        }
    }
    return 0;
}

int test_gpu_argmax_and_gather_from_ptr() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) return 0;
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    auto cpu_argmax = [](const float* v, std::uint32_t n) -> std::uint32_t {
        std::uint32_t best = 0u;
        float best_val = -INFINITY;
        for (std::uint32_t i = 0u; i < n; ++i) {
            if (std::isfinite(v[i]) && v[i] > best_val) {
                best_val = v[i];
                best = i;
            }
        }
        return best;
    };

    const std::uint32_t cols_list[] = {1u, 3u, 5u, 17u, 255u, 257u, 1023u, 129280u};
    const std::uint32_t rows = 8u;
    std::uint64_t rng = 0xD09F1A2B3C4D5E6Full;
    auto next_u64 = [](std::uint64_t& s) -> std::uint64_t {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    for (std::uint32_t cols : cols_list) {
        std::vector<float> h_in(static_cast<std::size_t>(rows) * cols, 0.0f);
        for (std::uint32_t r = 0u; r < rows; ++r) {
            float* row = h_in.data() + static_cast<std::size_t>(r) * cols;
            if (r == 0u) {
                for (std::uint32_t j = 0u; j < cols; ++j) {
                    row[j] = (j % 3u == 0u) ? std::numeric_limits<float>::infinity()
                           : (j % 3u == 1u) ? -std::numeric_limits<float>::infinity()
                                            : std::numeric_limits<float>::quiet_NaN();
                }
            } else if (r == 1u) {
                for (std::uint32_t j = 0u; j < cols; ++j) {
                    row[j] = -1000.0f - static_cast<float>(j % 71u);
                }
                row[cols - 1u] = -5.5f;
            } else if (r == 2u) {
                for (std::uint32_t j = 0u; j < cols; ++j) {
                    row[j] = (j % 2u == 0u) ? -0.0f : 0.0f;
                }
                if (cols > 3u) row[cols - 2u] = 0.0f;
                if (cols > 1u) row[0] = std::numeric_limits<float>::quiet_NaN();
            } else if (r == 3u) {
                for (std::uint32_t j = 0u; j < cols; ++j) row[j] = -1.0f;
                if (cols > 2u) {
                    row[cols / 2u] = 7.25f;
                    row[cols - 1u] = 7.25f;
                }
                if (cols > 4u) row[1u] = std::numeric_limits<float>::signaling_NaN();
            } else {
                for (std::uint32_t j = 0u; j < cols; ++j) {
                    const float u = static_cast<float>(static_cast<double>(next_u64(rng) >> 40) /
                                                       static_cast<double>(1ULL << 24));
                    row[j] = (u * 2.0f - 1.0f) * 50.0f;
                }
                if (r == 4u) row[cols - 1u] = 123.5f;
                if (r == 5u && cols > 1u) {
                    row[0] = std::numeric_limits<float>::infinity();
                    row[cols - 1u] = 999.0f;
                }
                if (r == 6u) {
                    for (std::uint32_t j = 0u; j < cols; ++j) row[j] = -std::numeric_limits<float>::max();
                    row[cols - 1u] = -std::numeric_limits<float>::max() * 0.5f;
                }
                if (r == 7u && cols > 5u) {
                    row[2] = 42.0f;
                    row[3] = 42.0f;
                    row[cols - 1u] = 42.0f;
                }
            }
        }
        float* d_in = nullptr;
        std::uint32_t* d_out = nullptr;
        if (hipMalloc(&d_in, h_in.size() * sizeof(float)) != hipSuccess) return 1;
        if (hipMalloc(&d_out, rows * sizeof(std::uint32_t)) != hipSuccess) return 1;
        if (hipMemcpyAsync(d_in, h_in.data(), h_in.size() * sizeof(float), hipMemcpyHostToDevice, strm) != hipSuccess) {
            return 1;
        }
        if (!launch_argmax_rows_f32(d_in, d_out, rows, cols, strm).ok()) return 1;
        std::vector<std::uint32_t> h_out(rows, 0xDEADBEEFu);
        if (hipMemcpyAsync(h_out.data(), d_out, rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, strm) != hipSuccess) {
            return 1;
        }
        if (hipStreamSynchronize(strm) != hipSuccess) return 1;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::uint32_t ref = cpu_argmax(h_in.data() + static_cast<std::size_t>(r) * cols, cols);
            if (h_out[r] != ref) {
                std::fprintf(stderr, "argmax mismatch cols=%u r=%u got=%u ref=%u\n", cols, r, h_out[r], ref);
                return 1;
            }
        }
        if (cols == 257u) {
            std::vector<std::uint32_t> h_un(1u, 99u);
            if (!launch_argmax_rows_f32(d_in + 1u, d_out, 1u, 256u, strm).ok()) return 1;
            if (hipMemcpyAsync(h_un.data(), d_out, sizeof(std::uint32_t), hipMemcpyDeviceToHost, strm) != hipSuccess) {
                return 1;
            }
            if (hipStreamSynchronize(strm) != hipSuccess) return 1;
            const std::uint32_t ref_un = cpu_argmax(h_in.data() + 1u, 256u);
            if (h_un[0] != ref_un) {
                std::fprintf(stderr, "argmax unaligned mismatch got=%u ref=%u\n", h_un[0], ref_un);
                return 1;
            }
        }
        (void)hipFree(d_in);
        (void)hipFree(d_out);
    }

    const std::uint32_t vocab = 37u;
    const std::uint32_t dim = 19u;
    std::vector<std::uint16_t> h_tab(vocab * dim);
    for (std::size_t i = 0u; i < h_tab.size(); ++i) h_tab[i] = static_cast<std::uint16_t>(0x3C00u + (i & 0x3FFu));
    std::uint16_t* d_tab = nullptr;
    std::uint16_t* d_row = nullptr;
    std::uint32_t* d_id = nullptr;
    if (hipMalloc(&d_tab, h_tab.size() * sizeof(std::uint16_t)) != hipSuccess) return 1;
    if (hipMalloc(&d_row, dim * sizeof(std::uint16_t)) != hipSuccess) return 1;
    if (hipMalloc(&d_id, sizeof(std::uint32_t)) != hipSuccess) return 1;
    const std::uint32_t pick = 23u;
    if (hipMemcpyAsync(d_tab, h_tab.data(), h_tab.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice, strm) != hipSuccess) return 1;
    if (hipMemcpyAsync(d_id, &pick, sizeof(std::uint32_t), hipMemcpyHostToDevice, strm) != hipSuccess) return 1;
    if (!launch_gather_bf16_row_from_ptr(d_tab, d_id, d_row, dim, strm).ok()) return 1;
    std::vector<std::uint16_t> got_row(dim, 0u);
    if (hipMemcpyAsync(got_row.data(), d_row, dim * sizeof(std::uint16_t), hipMemcpyDeviceToHost, strm) != hipSuccess) return 1;
    if (hipStreamSynchronize(strm) != hipSuccess) return 1;
    for (std::uint32_t d = 0u; d < dim; ++d) {
        if (got_row[d] != h_tab[pick * dim + d]) {
            std::fprintf(stderr, "gather_from_ptr mismatch d=%u\n", d);
            return 1;
        }
    }
    (void)hipFree(d_tab);
    (void)hipFree(d_row);
    (void)hipFree(d_id);
    (void)hipStreamDestroy(strm);
    return 0;
}

int test_expert_profile_alpha_and_validation() {
    Config cfg{};
    cfg.n_routed_experts = 4u;
    const std::string p_path = "/tmp/shelf_test_ds41_profile_alpha.json";
    {
        std::ofstream f(p_path);
        f << R"({
  "format": "shelf-expert-stats/1",
  "counts": {
    "prefill": [[90, 10, 0, 0], [0, 0, 0, 0], [1, 3, 0, 0]],
    "decode":  [[0, 1, 3, 0],  [2, 2, 0, 0], [0, 0, 0, 0]]
  }
})";
    }
    auto near = [](float a, float b) { return std::fabs(a - b) < 1e-5f; };

    auto raw = load_expert_priors(cfg, 3u, p_path, -1.0f);
    if (!raw.ok()) return 1;
    if (!near(raw.value()[0][0], 90.0f / 104.0f) || !near(raw.value()[0][1], 11.0f / 104.0f)) return 1;

    auto a03 = load_expert_priors(cfg, 3u, p_path, 0.3f);
    if (!a03.ok()) return 1;
    if (!near(a03.value()[0][0], 0.7f * 0.9f)) return 1;
    if (!near(a03.value()[0][1], 0.3f * 0.25f + 0.7f * 0.1f)) return 1;
    if (!near(a03.value()[0][2], 0.3f * 0.75f)) return 1;
    if (!near(a03.value()[1][0], 0.5f) || !near(a03.value()[1][1], 0.5f)) return 1;
    if (!near(a03.value()[2][0], 0.25f) || !near(a03.value()[2][1], 0.75f)) return 1;

    auto a00 = load_expert_priors(cfg, 3u, p_path, 0.0f);
    auto a10 = load_expert_priors(cfg, 3u, p_path, 1.0f);
    if (!a00.ok() || !a10.ok()) return 1;
    if (!near(a00.value()[0][0], 0.9f) || !near(a10.value()[0][2], 0.75f)) return 1;

    if (load_expert_priors(cfg, 3u, p_path, -0.01f).ok()) return 1;
    if (load_expert_priors(cfg, 3u, p_path, 1.01f).ok()) return 1;
    if (load_expert_priors(cfg, 3u, p_path, std::numeric_limits<float>::quiet_NaN()).ok()) return 1;
    if (load_expert_priors(cfg, 3u, p_path, std::numeric_limits<float>::infinity()).ok()) return 1;

    const std::string empty_l_path = "/tmp/shelf_test_ds41_profile_empty.json";
    {
        std::ofstream f(empty_l_path);
        f << R"({"format":"shelf-expert-stats/1","counts":{"prefill":[[0,0,0,0]],"decode":[[0,0,0,0]]}})";
    }
    auto emp = load_expert_priors(cfg, 1u, empty_l_path, 0.5f);
    if (!emp.ok()) return 1;
    for (float v : emp.value()[0]) {
        if (!near(v, 0.25f)) return 1;
    }

    const std::string neg_path = "/tmp/shelf_test_ds41_profile_neg.json";
    {
        std::ofstream f(neg_path);
        f << R"({"format":"shelf-expert-stats/1","counts":{"prefill":[[-1,2,0,0]],"decode":[[1,0,0,0]]}})";
    }
    if (load_expert_priors(cfg, 1u, neg_path, 0.5f).ok()) return 1;
    if (load_expert_priors(cfg, 1u, neg_path, -1.0f).ok()) return 1;

    std::remove(p_path.c_str());
    std::remove(empty_l_path.c_str());
    std::remove(neg_path.c_str());
    return 0;
}

int test_dspark_expert_order_and_validation() {
    Config cfg{};
    cfg.num_nextn_predict_layers = 3u;
    cfg.dspark_n_routed_experts = 6u;
    cfg.dspark_num_experts_per_tok = 3u;

    auto def_res = load_dspark_expert_order(cfg, "");
    if (!def_res.ok() || def_res.value().size() != 3u) return 1;
    for (std::uint32_t e = 0u; e < 6u; ++e) {
        if (def_res.value()[0][e] != e) return 1;
    }

    const std::string ok_path = "/tmp/shelf_test_ds41_dspark_ok.json";
    {
        std::ofstream f(ok_path);
        f << R"({
  "format": "shelf-dspark-expert-stats/1",
  "model": "deepseek41",
  "n_layers": 3,
  "n_experts": 6,
  "top_k": 3,
  "rows": [5, 0, 2],
  "counts": [
    [0, 5, 2, 5, 0, 3],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 3, 0, 1, 2]
  ]
})";
    }
    auto ok_res = load_dspark_expert_order(cfg, ok_path);
    if (!ok_res.ok()) {
        std::fprintf(stderr, "dspark order ok failed: %s\n", ok_res.status().message().c_str());
        return 1;
    }
    const std::uint32_t exp0[6] = {1u, 3u, 5u, 2u, 0u, 4u};
    const std::uint32_t exp1[6] = {0u, 1u, 2u, 3u, 4u, 5u};
    const std::uint32_t exp2[6] = {2u, 5u, 4u, 0u, 1u, 3u};
    for (std::uint32_t i = 0u; i < 6u; ++i) {
        if (ok_res.value()[0][i] != exp0[i]) return 1;
        if (ok_res.value()[1][i] != exp1[i]) return 1;
        if (ok_res.value()[2][i] != exp2[i]) return 1;
    }

    const std::string bad_fmt = "/tmp/shelf_test_ds41_dspark_bad_fmt.json";
    {
        std::ofstream f(bad_fmt);
        f << R"({"format":"wrong/1","model":"deepseek41","n_layers":3,"n_experts":6,"top_k":3,"rows":[0,0,0],"counts":[[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0]]})";
    }
    if (load_dspark_expert_order(cfg, bad_fmt).ok()) return 1;

    const std::string bad_dim = "/tmp/shelf_test_ds41_dspark_bad_dim.json";
    {
        std::ofstream f(bad_dim);
        f << R"({"format":"shelf-dspark-expert-stats/1","model":"deepseek41","n_layers":2,"n_experts":6,"top_k":3,"rows":[0,0],"counts":[[0,0,0,0,0,0],[0,0,0,0,0,0]]})";
    }
    if (load_dspark_expert_order(cfg, bad_dim).ok()) return 1;

    const std::string bad_neg = "/tmp/shelf_test_ds41_dspark_bad_neg.json";
    {
        std::ofstream f(bad_neg);
        f << R"({"format":"shelf-dspark-expert-stats/1","model":"deepseek41","n_layers":3,"n_experts":6,"top_k":3,"rows":[0,0,0],"counts":[[-1,1,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0]]})";
    }
    if (load_dspark_expert_order(cfg, bad_neg).ok()) return 1;

    const std::string bad_sum = "/tmp/shelf_test_ds41_dspark_bad_sum.json";
    {
        std::ofstream f(bad_sum);
        f << R"({"format":"shelf-dspark-expert-stats/1","model":"deepseek41","n_layers":3,"n_experts":6,"top_k":3,"rows":[2,0,0],"counts":[[1,1,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0]]})";
    }
    if (load_dspark_expert_order(cfg, bad_sum).ok()) return 1;

    std::remove(ok_path.c_str());
    std::remove(bad_fmt.c_str());
    std::remove(bad_dim.c_str());
    std::remove(bad_neg.c_str());
    std::remove(bad_sum.c_str());
    return 0;
}

int test_mxfp4_grouped_small_parity() {
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev <= 0) {
        return 0;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;

    constexpr std::uint32_t H = 256u;
    constexpr std::uint32_t I = 128u;
    constexpr std::uint32_t tokens = 12u;
    constexpr std::uint32_t n_exp = 8u;
    constexpr float swiglu_limit = 7.0f;

    std::vector<std::uint16_t> h_x_bf16(static_cast<std::size_t>(tokens) * H);
    for (std::size_t i = 0; i < h_x_bf16.size(); ++i) {
        const float v = std::sin(0.053f * static_cast<float>(i + 1u)) * 1.25f;
        h_x_bf16[i] = f32_to_bf16(v);
    }

    const std::size_t w13_c_bytes = static_cast<std::size_t>(I) * (H >> 1);
    const std::size_t w13_s_bytes = static_cast<std::size_t>(I) * (H >> 5);
    const std::size_t w2_c_bytes = static_cast<std::size_t>(H) * (I >> 1);
    const std::size_t w2_s_bytes = static_cast<std::size_t>(H) * (I >> 5);

    struct DevExpBufs {
        std::uint8_t* w1_c = nullptr;
        std::uint8_t* w1_s = nullptr;
        std::uint8_t* w2_c = nullptr;
        std::uint8_t* w2_s = nullptr;
        std::uint8_t* w3_c = nullptr;
        std::uint8_t* w3_s = nullptr;
    };
    std::vector<DevExpBufs> exps(n_exp);
    std::uint32_t seed = 0x51A7C0DEu;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto alloc_up = [](std::uint8_t*& d_ptr, const std::vector<std::uint8_t>& h) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, h.size()) != hipSuccess) return false;
        if (hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice) != hipSuccess) return false;
        d_ptr = static_cast<std::uint8_t*>(p);
        return true;
    };
    for (std::uint32_t e = 0u; e < n_exp; ++e) {
        std::vector<std::uint8_t> w1c(w13_c_bytes), w1s(w13_s_bytes);
        std::vector<std::uint8_t> w3c(w13_c_bytes), w3s(w13_s_bytes);
        std::vector<std::uint8_t> w2c(w2_c_bytes), w2s(w2_s_bytes);
        auto fill_c = [&](std::vector<std::uint8_t>& b) {
            for (auto& x : b) {
                x = static_cast<std::uint8_t>((next_u32() & 15u) | ((next_u32() & 15u) << 4));
            }
        };
        auto fill_s = [&](std::vector<std::uint8_t>& b) {
            for (auto& x : b) x = static_cast<std::uint8_t>(124u + (next_u32() % 5u));
        };
        fill_c(w1c); fill_s(w1s);
        fill_c(w3c); fill_s(w3s);
        fill_c(w2c); fill_s(w2s);
        if (!alloc_up(exps[e].w1_c, w1c) || !alloc_up(exps[e].w1_s, w1s) ||
            !alloc_up(exps[e].w3_c, w3c) || !alloc_up(exps[e].w3_s, w3s) ||
            !alloc_up(exps[e].w2_c, w2c) || !alloc_up(exps[e].w2_s, w2s)) {
            return 1;
        }
    }

    std::uint16_t* d_x_bf16 = nullptr;
    std::uint8_t* d_x_fp8 = nullptr;
    std::uint8_t* d_x_sc = nullptr;
    std::uint8_t* d_mid_fp8 = nullptr;
    std::uint8_t* d_mid_sc = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_new = nullptr;
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess ||
        hipMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(std::uint16_t)) != hipSuccess ||
        hipMalloc(&d_x_fp8, static_cast<std::size_t>(tokens) * H) != hipSuccess ||
        hipMalloc(&d_x_sc, static_cast<std::size_t>(tokens) * (H >> 5)) != hipSuccess ||
        hipMalloc(&d_mid_fp8, static_cast<std::size_t>(64u) * I) != hipSuccess ||
        hipMalloc(&d_mid_sc, static_cast<std::size_t>(64u) * (I >> 5)) != hipSuccess ||
        hipMalloc(&d_out_ref, static_cast<std::size_t>(tokens) * H * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out_new, static_cast<std::size_t>(tokens) * H * sizeof(float)) != hipSuccess ||
        hipMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) != hipSuccess) {
        return 1;
    }
    if (!launch_act_quant_fp8_32(d_x_bf16, d_x_fp8, d_x_sc, tokens, H, strm).ok()) return 1;

    auto check_batch = [&](const char* label, const GpuExpertGroupBatch& gb) -> bool {
        const std::size_t bytes = static_cast<std::size_t>(tokens) * H * sizeof(float);
        if (hipMemsetAsync(d_out_ref, 0, bytes, strm) != hipSuccess ||
            hipMemsetAsync(d_out_new, 0, bytes, strm) != hipSuccess) return false;
        if (!launch_mxfp4_experts_grouped(gb, d_x_fp8, d_x_sc, d_mid_fp8, d_mid_sc,
                                          d_out_ref, H, I, swiglu_limit, strm).ok()) return false;
        if (!launch_mxfp4_experts_grouped_small(gb, d_x_fp8, d_x_sc, d_mid_fp8, d_mid_sc,
                                                d_out_new, H, I, swiglu_limit, strm).ok()) return false;
        if (hipStreamSynchronize(strm) != hipSuccess) return false;
        std::vector<float> href(static_cast<std::size_t>(tokens) * H);
        std::vector<float> hnew(static_cast<std::size_t>(tokens) * H);
        if (hipMemcpy(href.data(), d_out_ref, bytes, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(hnew.data(), d_out_new, bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < href.size(); ++i) {
            if (!std::isfinite(href[i]) || !std::isfinite(hnew[i])) {
                std::fprintf(stderr, "%s non-finite at %zu\n", label, i);
                return false;
            }
            max_abs = std::max(max_abs, std::fabs(href[i] - hnew[i]));
        }
        if (max_abs > 1e-4f) {
            std::fprintf(stderr, "%s diff=%g\n", label, max_abs);
            return false;
        }
        return true;
    };

    auto set_grp = [&](GpuExpertGroupBatch& gb, std::uint32_t exp_id, std::uint8_t mid_base,
                       const std::vector<std::uint16_t>& toks, const std::vector<float>& wts) {
        auto& g = gb.groups[gb.group_count++];
        g.w1_codes = exps[exp_id].w1_c;
        g.w1_scales = exps[exp_id].w1_s;
        g.w2_codes = exps[exp_id].w2_c;
        g.w2_scales = exps[exp_id].w2_s;
        g.w3_codes = exps[exp_id].w3_c;
        g.w3_scales = exps[exp_id].w3_s;
        g.mid_base = mid_base;
        g.tok_cnt = static_cast<std::uint8_t>(toks.size());
        for (std::size_t i = 0; i < toks.size(); ++i) {
            g.tok_idx[i] = toks[i];
            g.weights[i] = wts[i];
        }
    };

    bool ok = true;
    {
        GpuExpertGroupBatch empty_gb{};
        ok = ok && check_batch("empty", empty_gb);
    }
    for (std::uint32_t w = 1u; w <= 8u; ++w) {
        GpuExpertGroupBatch gb{};
        std::vector<std::uint16_t> toks;
        std::vector<float> wts;
        for (std::uint32_t m = 0u; m < w; ++m) {
            toks.push_back(static_cast<std::uint16_t>((m * 3u + w) % tokens));
            wts.push_back(0.15f + 0.07f * static_cast<float>(m));
        }
        set_grp(gb, w % n_exp, 0u, toks, wts);
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "single_w%u", w);
        ok = ok && check_batch(lbl, gb);
    }
    {
        GpuExpertGroupBatch gb{};
        std::uint8_t mb = 0u;
        set_grp(gb, 0u, mb, {0u}, {0.31f}); mb += 1u;
        set_grp(gb, 1u, mb, {1u}, {0.22f}); mb += 1u;
        set_grp(gb, 2u, mb, {2u, 5u}, {0.41f, 0.19f}); mb += 2u;
        set_grp(gb, 3u, mb, {0u, 3u, 6u, 11u}, {0.25f, 0.17f, 0.33f, 0.11f}); mb += 4u;
        set_grp(gb, 4u, mb, {1u, 2u, 4u, 7u, 8u, 10u, 11u}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.2f, 0.15f});
        ok = ok && check_batch("mixed_1_2_4_7", gb);
    }
    {
        GpuExpertGroupBatch gb{};
        std::uint8_t mb = 0u;
        for (std::uint32_t e = 0u; e < n_exp; ++e) {
            set_grp(gb, e, mb, {static_cast<std::uint16_t>(e)}, {0.125f + 0.05f * static_cast<float>(e)});
            ++mb;
        }
        ok = ok && check_batch("dispersed_8x1", gb);
    }

    (void)hipFree(d_x_bf16);
    (void)hipFree(d_x_fp8);
    (void)hipFree(d_x_sc);
    (void)hipFree(d_mid_fp8);
    (void)hipFree(d_mid_sc);
    (void)hipFree(d_out_ref);
    (void)hipFree(d_out_new);
    (void)hipStreamDestroy(strm);
    for (auto& e : exps) {
        (void)hipFree(e.w1_c); (void)hipFree(e.w1_s);
        (void)hipFree(e.w2_c); (void)hipFree(e.w2_s);
        (void)hipFree(e.w3_c); (void)hipFree(e.w3_s);
    }
    return ok ? 0 : 1;
}

int test_mxfp4_cpu_gpu_stage_parity() {
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev <= 0) {
        return 0;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;

    constexpr std::uint32_t H = 256u;
    constexpr std::uint32_t I = 128u;
    constexpr std::uint32_t rows = 6u;
    constexpr std::uint32_t n_exp = 4u;
    constexpr float swiglu_limit = 7.0f;

    auto bf16_to_f32_h = [](std::uint16_t b) {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto e8m0_to_f32 = [](std::uint8_t e) {
        if (e == 255u) return std::numeric_limits<float>::quiet_NaN();
        const std::uint32_t u = (e == 0u) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto e2m1_to_f32 = [](std::uint8_t q) {
        static constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float v = mag[q & 7u];
        return (q & 8u) ? -v : v;
    };
    auto fp8_e4m3_decode = [](std::uint8_t b) {
        const float sign = (b & 0x80u) ? -1.0f : 1.0f;
        const int exp = (b >> 3) & 0x0Fu;
        const int man = b & 0x07u;
        if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
        if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
        return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    };
    auto fp8_e4m3_encode = [](float v) -> std::uint8_t {
        const std::uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
        float av = std::fabs(v);
        if (av > 448.0f) av = 448.0f;
        if (av == 0.0f) return sign;
        if (av < 0.015625f) {
            int q = static_cast<int>(std::nearbyint(av * 512.0f));
            if (q >= 8) return static_cast<std::uint8_t>(sign | 0x08u);
            return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(std::max(0, q)));
        }
        int e = 0;
        const float m = std::frexp(av, &e);
        int exp = e - 1;
        int man = static_cast<int>(std::nearbyint((m * 2.0f - 1.0f) * 8.0f));
        if (man >= 8) { man = 0; ++exp; }
        int biased = exp + 7;
        if (biased <= 0) {
            int q = std::min(7, std::max(0, static_cast<int>(std::nearbyint(av * 512.0f))));
            return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(q));
        }
        if (biased > 15 || (biased == 15 && man > 6)) { biased = 15; man = 6; }
        return static_cast<std::uint8_t>(sign | (biased << 3) | man);
    };
    auto e8m0_ceil = [](float amax) -> std::uint8_t {
        const float x = std::max(amax, 1e-4f) * (1.0f / 448.0f);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &x, sizeof(bits));
        const int exp_x = static_cast<int>((bits >> 23) & 0xFFu);
        const std::uint32_t man = bits & 0x7FFFFFu;
        int e = exp_x + (man != 0u ? 1 : 0);
        return static_cast<std::uint8_t>(std::clamp(e, 1, 254));
    };

    struct ErrStat {
        double max_abs = 0.0;
        double sum_abs = 0.0;
        double sum_sq = 0.0;
        double ref_sq = 0.0;
        std::size_t n = 0u;
        std::size_t non_finite = 0u;
        void add(float ref, float got) {
            if (!std::isfinite(ref) || !std::isfinite(got)) {
                ++non_finite;
                return;
            }
            const double d = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            sum_sq += d * d;
            ref_sq += static_cast<double>(ref) * static_cast<double>(ref);
            ++n;
        }
        void print(const char* name) const {
            const double mean = n ? (sum_abs / static_cast<double>(n)) : 0.0;
            const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(sum_sq / ref_sq) : 0.0;
            std::fprintf(stderr,
                         "p13_stage %-22s max_abs=%.6g mean_abs=%.6g rel_l2=%.6g non_finite=%zu\n",
                         name, max_abs, mean, rel_l2, non_finite);
        }
    };

    std::vector<std::uint16_t> h_x_bf16(static_cast<std::size_t>(rows) * H, 0u);
    for (std::uint32_t c = 0u; c < H; ++c) {
        h_x_bf16[0u * H + c] = f32_to_bf16(std::sin(0.037f * static_cast<float>(c + 1u)) * 1.5f);
        h_x_bf16[1u * H + c] = f32_to_bf16(0.0f);
        h_x_bf16[2u * H + c] = f32_to_bf16(-std::sin(0.037f * static_cast<float>(c + 1u)) * 1.5f);
        h_x_bf16[3u * H + c] = f32_to_bf16((c % 32u == 0u) ? 50.0f : (std::cos(0.071f * static_cast<float>(c)) * 0.25f));
        h_x_bf16[4u * H + c] = f32_to_bf16((c & 1u ? -1.0f : 1.0f) * (0.001f + 0.013f * static_cast<float>(c % 32u)));
        h_x_bf16[5u * H + c] = f32_to_bf16((c & 1u ? 1.0f : -1.0f) * 448.0f);
    }

    auto quant_cpu_int8_block32 = [](const float* src, float* dst) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
        if (!(amax > 0.0f)) {
            for (int i = 0; i < 32; ++i) dst[i] = 0.0f;
            return;
        }
        const float sc = amax / 85.0f;
        const float inv = 85.0f / amax;
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::nearbyint(src[i] * inv));
            q = std::clamp(q, -85, 85);
            dst[i] = static_cast<float>(q) * sc;
        }
    };
    auto quant_gpu_fp8_block32 = [&](const float* src, float* dst) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
        const std::uint8_t sc_u8 = e8m0_ceil(amax);
        const float sc = e8m0_to_f32(sc_u8);
        const float inv = e8m0_to_f32(static_cast<std::uint8_t>(254u - sc_u8));
        for (int i = 0; i < 32; ++i) {
            dst[i] = fp8_e4m3_decode(fp8_e4m3_encode(src[i] * inv)) * sc;
        }
    };

    const std::size_t w13_c_bytes = static_cast<std::size_t>(I) * (H >> 1);
    const std::size_t w13_s_bytes = static_cast<std::size_t>(I) * (H >> 5);
    const std::size_t w2_c_bytes = static_cast<std::size_t>(H) * (I >> 1);
    const std::size_t w2_s_bytes = static_cast<std::size_t>(H) * (I >> 5);

    std::uint32_t seed = 0x9E3779B9u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto fill_c = [&](std::vector<std::uint8_t>& b) {
        for (auto& x : b) x = static_cast<std::uint8_t>((next_u32() & 15u) | ((next_u32() & 15u) << 4));
    };
    auto fill_s = [&](std::vector<std::uint8_t>& b) {
        for (auto& x : b) x = static_cast<std::uint8_t>(124u + (next_u32() % 5u));
    };

    struct HostExp {
        std::vector<std::uint8_t> w1c, w1s, w2c, w2s, w3c, w3s;
    };
    std::vector<HostExp> hexps(n_exp);
    std::vector<HostMxfp4Expert> hviews(n_exp);
    for (std::uint32_t e = 0u; e < n_exp; ++e) {
        auto& he = hexps[e];
        he.w1c.resize(w13_c_bytes); he.w1s.resize(w13_s_bytes);
        he.w3c.resize(w13_c_bytes); he.w3s.resize(w13_s_bytes);
        he.w2c.resize(w2_c_bytes); he.w2s.resize(w2_s_bytes);
        fill_c(he.w1c); fill_s(he.w1s);
        fill_c(he.w3c); fill_s(he.w3s);
        fill_c(he.w2c); fill_s(he.w2s);
        hviews[e].w1.codes = he.w1c.data(); hviews[e].w1.scales = he.w1s.data();
        hviews[e].w1.out_dim = I; hviews[e].w1.in_dim = H;
        hviews[e].w3.codes = he.w3c.data(); hviews[e].w3.scales = he.w3s.data();
        hviews[e].w3.out_dim = I; hviews[e].w3.in_dim = H;
        hviews[e].w2.codes = he.w2c.data(); hviews[e].w2.scales = he.w2s.data();
        hviews[e].w2.out_dim = H; hviews[e].w2.in_dim = I;
    }

    auto dequant_row = [&](const std::uint8_t* codes, const std::uint8_t* scales,
                           std::uint32_t in_dim, std::vector<float>& out) {
        out.resize(in_dim);
        for (std::uint32_t b = 0u; b < (in_dim >> 5); ++b) {
            const float sc = e8m0_to_f32(scales[b]);
            for (std::uint32_t i = 0u; i < 16u; ++i) {
                const std::uint8_t byte = codes[(b << 4) + i];
                out[(b << 5) + i * 2u] = e2m1_to_f32(byte & 0x0Fu) * sc;
                out[(b << 5) + i * 2u + 1u] = e2m1_to_f32(byte >> 4) * sc;
            }
        }
    };

    ErrStat st_s1_cpu, st_s1_gpu;
    ErrStat st_s2_scale;
    ErrStat st_s3_cpu, st_s3_gpu;
    ErrStat st_s4_cpu, st_s4_gpu;
    ErrStat st_s5_cpu, st_s5_gpu;
    ErrStat st_s6_cpu, st_s6_gpu;

    for (std::uint32_t e = 0u; e < 255u; ++e) {
        const float f_ref = e8m0_to_f32(static_cast<std::uint8_t>(e));
        const float f_cpu = (e == 0u) ? (0.5f * std::ldexp(1.0f, -126))
                                      : (0.5f * std::ldexp(1.0f, static_cast<int>(e) - 127));
        st_s2_scale.add(f_ref, 2.0f * f_cpu);
    }

    std::vector<float> xf(static_cast<std::size_t>(rows) * H);
    std::vector<float> x_cpu(xf.size()), x_gpu(xf.size());
    for (std::uint32_t r = 0u; r < rows; ++r) {
        for (std::uint32_t c = 0u; c < H; ++c) {
            xf[r * H + c] = bf16_to_f32_h(h_x_bf16[r * H + c]);
        }
        for (std::uint32_t b = 0u; b < (H >> 5); ++b) {
            const std::size_t off = static_cast<std::size_t>(r) * H + (b << 5);
            quant_cpu_int8_block32(xf.data() + off, x_cpu.data() + off);
            quant_gpu_fp8_block32(xf.data() + off, x_gpu.data() + off);
            for (std::uint32_t i = 0u; i < 32u; ++i) {
                st_s1_cpu.add(xf[off + i], x_cpu[off + i]);
                st_s1_gpu.add(xf[off + i], x_gpu[off + i]);
            }
        }
    }

    std::vector<float> mid_ref(static_cast<std::size_t>(rows) * I);
    std::vector<float> mid_cpu_q(mid_ref.size()), mid_gpu_q(mid_ref.size());
    std::vector<float> wrow;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float rw = 0.35f;
        for (std::uint32_t o = 0u; o < I; ++o) {
            dequant_row(hexps[0].w1c.data() + o * (H >> 1), hexps[0].w1s.data() + o * (H >> 5), H, wrow);
            float g_ref = 0.0f, g_cpu = 0.0f, g_gpu = 0.0f;
            for (std::uint32_t c = 0u; c < H; ++c) {
                g_ref += xf[r * H + c] * wrow[c];
                g_cpu += x_cpu[r * H + c] * wrow[c];
                g_gpu += x_gpu[r * H + c] * wrow[c];
            }
            dequant_row(hexps[0].w3c.data() + o * (H >> 1), hexps[0].w3s.data() + o * (H >> 5), H, wrow);
            float u_ref = 0.0f, u_cpu = 0.0f, u_gpu = 0.0f;
            for (std::uint32_t c = 0u; c < H; ++c) {
                u_ref += xf[r * H + c] * wrow[c];
                u_cpu += x_cpu[r * H + c] * wrow[c];
                u_gpu += x_gpu[r * H + c] * wrow[c];
            }
            st_s3_cpu.add(g_ref, g_cpu); st_s3_gpu.add(g_ref, g_gpu);
            st_s3_cpu.add(u_ref, u_cpu); st_s3_gpu.add(u_ref, u_gpu);

            auto swiglu_f32 = [&](float g, float u) {
                if (swiglu_limit > 0.0f) {
                    u = std::clamp(u, -swiglu_limit, swiglu_limit);
                    g = std::min(g, swiglu_limit);
                }
                return (g / (1.0f + std::exp(-g))) * u * rw;
            };
            auto swiglu_bf16 = [&](float g, float u) {
                g = bf16_to_f32_h(f32_to_bf16(g));
                u = bf16_to_f32_h(f32_to_bf16(u));
                if (swiglu_limit > 0.0f) {
                    u = std::clamp(u, -swiglu_limit, swiglu_limit);
                    g = std::min(g, swiglu_limit);
                }
                const float sg = g / (1.0f + std::exp(-g));
                return bf16_to_f32_h(f32_to_bf16((sg * u) * rw));
            };
            const float m_ref = swiglu_f32(g_ref, u_ref);
            st_s4_cpu.add(m_ref, swiglu_bf16(g_ref, u_ref));
            st_s4_gpu.add(m_ref, swiglu_bf16(g_ref, u_ref));
            mid_ref[r * I + o] = m_ref;
        }
        for (std::uint32_t b = 0u; b < (I >> 5); ++b) {
            const std::size_t off = static_cast<std::size_t>(r) * I + (b << 5);
            quant_cpu_int8_block32(mid_ref.data() + off, mid_cpu_q.data() + off);
            quant_gpu_fp8_block32(mid_ref.data() + off, mid_gpu_q.data() + off);
            for (std::uint32_t i = 0u; i < 32u; ++i) {
                st_s5_cpu.add(mid_ref[off + i], mid_cpu_q[off + i]);
                st_s5_gpu.add(mid_ref[off + i], mid_gpu_q[off + i]);
            }
        }
        for (std::uint32_t o = 0u; o < H; ++o) {
            dequant_row(hexps[0].w2c.data() + o * (I >> 1), hexps[0].w2s.data() + o * (I >> 5), I, wrow);
            float d_ref = 0.0f, d_cpu = 0.0f, d_gpu = 0.0f;
            for (std::uint32_t c = 0u; c < I; ++c) {
                d_ref += mid_ref[r * I + c] * wrow[c];
                d_cpu += mid_cpu_q[r * I + c] * wrow[c];
                d_gpu += mid_gpu_q[r * I + c] * wrow[c];
            }
            st_s6_cpu.add(d_ref, d_cpu);
            st_s6_gpu.add(d_ref, d_gpu);
        }
    }

    auto ref_e2e = [&](const std::vector<CpuMoeRoute>& rts, std::vector<float>& out) {
        out.assign(static_cast<std::size_t>(rows) * H, 0.0f);
        std::vector<float> mid(I), wr;
        for (const auto& rt : rts) {
            const auto& he = hexps[rt.expert];
            for (std::uint32_t o = 0u; o < I; ++o) {
                dequant_row(he.w1c.data() + o * (H >> 1), he.w1s.data() + o * (H >> 5), H, wr);
                float g = 0.0f;
                for (std::uint32_t c = 0u; c < H; ++c) g += xf[rt.token * H + c] * wr[c];
                dequant_row(he.w3c.data() + o * (H >> 1), he.w3s.data() + o * (H >> 5), H, wr);
                float u = 0.0f;
                for (std::uint32_t c = 0u; c < H; ++c) u += xf[rt.token * H + c] * wr[c];
                u = std::clamp(u, -swiglu_limit, swiglu_limit);
                g = std::min(g, swiglu_limit);
                mid[o] = (g / (1.0f + std::exp(-g))) * u * rt.weight;
            }
            for (std::uint32_t o = 0u; o < H; ++o) {
                dequant_row(he.w2c.data() + o * (I >> 1), he.w2s.data() + o * (I >> 5), I, wr);
                float s = 0.0f;
                for (std::uint32_t c = 0u; c < I; ++c) s += mid[c] * wr[c];
                out[rt.token * H + o] += s;
            }
        }
    };

    auto alloc_up = [](std::uint8_t*& d_ptr, const std::vector<std::uint8_t>& h) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, h.size()) != hipSuccess) return false;
        if (hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice) != hipSuccess) return false;
        d_ptr = static_cast<std::uint8_t*>(p);
        return true;
    };
    struct DevExp { std::uint8_t *w1c, *w1s, *w2c, *w2s, *w3c, *w3s; };
    std::vector<DevExp> dexps(n_exp);
    for (std::uint32_t e = 0u; e < n_exp; ++e) {
        if (!alloc_up(dexps[e].w1c, hexps[e].w1c) || !alloc_up(dexps[e].w1s, hexps[e].w1s) ||
            !alloc_up(dexps[e].w2c, hexps[e].w2c) || !alloc_up(dexps[e].w2s, hexps[e].w2s) ||
            !alloc_up(dexps[e].w3c, hexps[e].w3c) || !alloc_up(dexps[e].w3s, hexps[e].w3s)) return 1;
    }
    std::uint16_t* d_x_bf16 = nullptr;
    std::uint8_t *d_x_fp8 = nullptr, *d_x_sc = nullptr, *d_mid_fp8 = nullptr, *d_mid_sc = nullptr;
    float* d_out = nullptr;
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess ||
        hipMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(std::uint16_t)) != hipSuccess ||
        hipMalloc(&d_x_fp8, static_cast<std::size_t>(rows) * H) != hipSuccess ||
        hipMalloc(&d_x_sc, static_cast<std::size_t>(rows) * (H >> 5)) != hipSuccess ||
        hipMalloc(&d_mid_fp8, static_cast<std::size_t>(64u) * I) != hipSuccess ||
        hipMalloc(&d_mid_sc, static_cast<std::size_t>(64u) * (I >> 5)) != hipSuccess ||
        hipMalloc(&d_out, static_cast<std::size_t>(rows) * H * sizeof(float)) != hipSuccess ||
        hipMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) != hipSuccess ||
        !launch_act_quant_fp8_32(d_x_bf16, d_x_fp8, d_x_sc, rows, H, strm).ok()) return 1;

    CpuMxfp4Moe cpu_moe(1u);

    auto run_e2e_case = [&](const char* lbl_cpu, const char* lbl_gpu, const char* lbl_cg,
                            const std::vector<CpuMoeRoute>& rts) -> bool {
        std::vector<float> out_ref, out_cpu(static_cast<std::size_t>(rows) * H, 0.0f),
            out_gpu(static_cast<std::size_t>(rows) * H, 0.0f);
        ref_e2e(rts, out_ref);
        if (!cpu_moe.run(hviews.data(), n_exp, rts.data(), static_cast<std::uint32_t>(rts.size()),
                         h_x_bf16.data(), rows, H, I, swiglu_limit, out_cpu.data()).ok()) return false;
        GpuExpertGroupBatch gb{};
        std::uint8_t mb = 0u;
        for (const auto& rt : rts) {
            auto& g = gb.groups[gb.group_count++];
            g.w1_codes = dexps[rt.expert].w1c; g.w1_scales = dexps[rt.expert].w1s;
            g.w2_codes = dexps[rt.expert].w2c; g.w2_scales = dexps[rt.expert].w2s;
            g.w3_codes = dexps[rt.expert].w3c; g.w3_scales = dexps[rt.expert].w3s;
            g.mid_base = mb++;
            g.tok_cnt = 1u;
            g.tok_idx[0] = static_cast<std::uint16_t>(rt.token);
            g.weights[0] = rt.weight;
        }
        if (hipMemsetAsync(d_out, 0, out_gpu.size() * sizeof(float), strm) != hipSuccess ||
            !launch_mxfp4_experts_grouped(gb, d_x_fp8, d_x_sc, d_mid_fp8, d_mid_sc,
                                          d_out, H, I, swiglu_limit, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess ||
            hipMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) return false;
        ErrStat ec, eg, ecg;
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            ec.add(out_ref[i], out_cpu[i]);
            eg.add(out_ref[i], out_gpu[i]);
            ecg.add(out_cpu[i], out_gpu[i]);
        }
        ec.print(lbl_cpu);
        eg.print(lbl_gpu);
        ecg.print(lbl_cg);
        return ec.non_finite == 0u && eg.non_finite == 0u;
    };

    st_s1_cpu.print("s1_x_quant_cpu");
    st_s1_gpu.print("s1_x_quant_gpu");
    st_s2_scale.print("s2_e8m0_cpu_vs_gpu");
    st_s3_cpu.print("s3_gate_up_cpu");
    st_s3_gpu.print("s3_gate_up_gpu");
    st_s4_cpu.print("s4_swiglu_cpu");
    st_s4_gpu.print("s4_swiglu_gpu");
    st_s5_cpu.print("s5_mid_quant_cpu");
    st_s5_gpu.print("s5_mid_quant_gpu");
    st_s6_cpu.print("s6_down_cpu");
    st_s6_gpu.print("s6_down_gpu");

    std::vector<CpuMoeRoute> r1;
    for (std::uint32_t r = 0u; r < rows; ++r) r1.push_back(CpuMoeRoute{0u, r, 0.35f});
    bool ok = run_e2e_case("s7_single_cpu_vs_ref", "s7_single_gpu_vs_ref", "s7_single_cpu_vs_gpu", r1);

    std::vector<CpuMoeRoute> r4;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        r4.push_back(CpuMoeRoute{0u, r, 0.40f});
        r4.push_back(CpuMoeRoute{1u, r, 0.25f});
        r4.push_back(CpuMoeRoute{2u, r, 0.20f});
        r4.push_back(CpuMoeRoute{3u, r, 0.15f});
    }
    ok = ok && run_e2e_case("s8_4rt_cpu_vs_ref", "s8_4rt_gpu_vs_ref", "s8_4rt_cpu_vs_gpu", r4);

    (void)hipFree(d_x_bf16); (void)hipFree(d_x_fp8); (void)hipFree(d_x_sc);
    (void)hipFree(d_mid_fp8); (void)hipFree(d_mid_sc); (void)hipFree(d_out);
    (void)hipStreamDestroy(strm);
    for (auto& e : dexps) {
        (void)hipFree(e.w1c); (void)hipFree(e.w1s);
        (void)hipFree(e.w2c); (void)hipFree(e.w2s);
        (void)hipFree(e.w3c); (void)hipFree(e.w3s);
    }
    return ok ? 0 : 1;
}

int test_p14_p15_highprec_and_q85_parity() {
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev <= 0) return 0;
    if (hipSetDevice(0) != hipSuccess) return 1;

    constexpr std::uint32_t H = 256u;
    constexpr std::uint32_t I = 128u;
    constexpr std::uint32_t rows = 8u;
    constexpr std::uint32_t n_exp = 4u;
    constexpr float swiglu_limit = 7.0f;

    auto bf16_to_f32_h = [](std::uint16_t b) {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto e8m0_to_f32 = [](std::uint8_t e) {
        if (e == 255u) return std::numeric_limits<float>::quiet_NaN();
        const std::uint32_t u = (e == 0u) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto e2m1_to_f32 = [](std::uint8_t q) {
        static constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float v = mag[q & 7u];
        return (q & 8u) ? -v : v;
    };

    std::vector<std::uint16_t> h_x_bf16(static_cast<std::size_t>(rows) * H, 0u);
    for (std::uint32_t c = 0u; c < H; ++c) {
        h_x_bf16[0u * H + c] = f32_to_bf16(std::sin(0.037f * static_cast<float>(c + 1u)) * 1.5f);
        h_x_bf16[1u * H + c] = f32_to_bf16(0.0f);
        h_x_bf16[2u * H + c] = f32_to_bf16(-std::sin(0.037f * static_cast<float>(c + 1u)) * 1.5f);
        h_x_bf16[3u * H + c] = f32_to_bf16((c % 32u == 0u) ? 50.0f : (std::cos(0.071f * static_cast<float>(c)) * 0.25f));
        h_x_bf16[4u * H + c] = f32_to_bf16((c & 1u ? -1.0f : 1.0f) * (0.001f + 0.013f * static_cast<float>(c % 32u)));
        h_x_bf16[5u * H + c] = f32_to_bf16((c & 1u ? 1.0f : -1.0f) * 448.0f);
        h_x_bf16[6u * H + c] = f32_to_bf16((c & 1u ? 1.0f : -1.0f) * (static_cast<float>(c % 17u) + 0.5f) * 0.125f);
        h_x_bf16[7u * H + c] = f32_to_bf16(std::cos(0.091f * static_cast<float>(c + 3u)) * 2.25f);
    }

    const std::size_t w13_c_bytes = static_cast<std::size_t>(I) * (H >> 1);
    const std::size_t w13_s_bytes = static_cast<std::size_t>(I) * (H >> 5);
    const std::size_t w2_c_bytes = static_cast<std::size_t>(H) * (I >> 1);
    const std::size_t w2_s_bytes = static_cast<std::size_t>(H) * (I >> 5);

    std::uint32_t seed = 0xD1415167u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto fill_c = [&](std::vector<std::uint8_t>& b) {
        for (auto& x : b) x = static_cast<std::uint8_t>((next_u32() & 15u) | ((next_u32() & 15u) << 4));
    };
    auto fill_s = [&](std::vector<std::uint8_t>& b) {
        for (auto& x : b) x = static_cast<std::uint8_t>(124u + (next_u32() % 5u));
    };

    struct HostExp { std::vector<std::uint8_t> w1c, w1s, w2c, w2s, w3c, w3s; };
    struct DevExp {
        std::uint8_t *w1c, *w1s, *w2c, *w2s, *w3c, *w3s;
        DevMxfp4Matrix m1{}, m2{}, m3{};
    };
    std::vector<HostExp> hexps(n_exp);
    std::vector<HostMxfp4Expert> hviews(n_exp);
    std::vector<DevExp> dexps(n_exp);
    auto alloc_up = [](std::uint8_t*& d_ptr, const std::vector<std::uint8_t>& h) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, h.size()) != hipSuccess) return false;
        if (hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice) != hipSuccess) return false;
        d_ptr = static_cast<std::uint8_t*>(p);
        return true;
    };
    for (std::uint32_t e = 0u; e < n_exp; ++e) {
        auto& he = hexps[e];
        he.w1c.resize(w13_c_bytes); he.w1s.resize(w13_s_bytes);
        he.w3c.resize(w13_c_bytes); he.w3s.resize(w13_s_bytes);
        he.w2c.resize(w2_c_bytes); he.w2s.resize(w2_s_bytes);
        fill_c(he.w1c); fill_s(he.w1s);
        fill_c(he.w3c); fill_s(he.w3s);
        fill_c(he.w2c); fill_s(he.w2s);
        hviews[e].w1 = {he.w1c.data(), he.w1s.data(), I, H};
        hviews[e].w3 = {he.w3c.data(), he.w3s.data(), I, H};
        hviews[e].w2 = {he.w2c.data(), he.w2s.data(), H, I};
        if (!alloc_up(dexps[e].w1c, he.w1c) || !alloc_up(dexps[e].w1s, he.w1s) ||
            !alloc_up(dexps[e].w3c, he.w3c) || !alloc_up(dexps[e].w3s, he.w3s) ||
            !alloc_up(dexps[e].w2c, he.w2c) || !alloc_up(dexps[e].w2s, he.w2s)) return 1;
        dexps[e].m1 = {dexps[e].w1c, dexps[e].w1s, I, H};
        dexps[e].m3 = {dexps[e].w3c, dexps[e].w3s, I, H};
        dexps[e].m2 = {dexps[e].w2c, dexps[e].w2s, H, I};
    }

    std::uint16_t* d_x_bf16 = nullptr;
    std::uint8_t *d_x_fp8 = nullptr, *d_x_sc = nullptr, *d_mid_fp8 = nullptr, *d_mid_sc = nullptr;
    std::int8_t *d_x_q85 = nullptr, *d_mid_q85 = nullptr;
    float *d_x_qsc = nullptr, *d_mid_qsc = nullptr, *d_mid_f32 = nullptr, *d_tmp_out = nullptr;
    std::int32_t *d_x_qneg = nullptr, *d_mid_qneg = nullptr;
    float *d_out_seq = nullptr, *d_out_grp = nullptr, *d_out_q85 = nullptr, *d_out_fp8 = nullptr;
    hipStream_t strm = nullptr;
    const std::size_t out_bytes = static_cast<std::size_t>(rows) * H * sizeof(float);
    if (hipStreamCreate(&strm) != hipSuccess ||
        hipMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(std::uint16_t)) != hipSuccess ||
        hipMalloc(&d_x_fp8, static_cast<std::size_t>(rows) * H) != hipSuccess ||
        hipMalloc(&d_x_sc, static_cast<std::size_t>(rows) * (H >> 5)) != hipSuccess ||
        hipMalloc(&d_mid_fp8, static_cast<std::size_t>(64u) * I) != hipSuccess ||
        hipMalloc(&d_mid_sc, static_cast<std::size_t>(64u) * (I >> 5)) != hipSuccess ||
        hipMalloc(&d_x_q85, static_cast<std::size_t>(rows) * H) != hipSuccess ||
        hipMalloc(&d_x_qsc, static_cast<std::size_t>(rows) * (H >> 5) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_x_qneg, static_cast<std::size_t>(rows) * (H >> 5) * sizeof(std::int32_t)) != hipSuccess ||
        hipMalloc(&d_mid_q85, static_cast<std::size_t>(64u) * I) != hipSuccess ||
        hipMalloc(&d_mid_qsc, static_cast<std::size_t>(64u) * (I >> 5) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_mid_qneg, static_cast<std::size_t>(64u) * (I >> 5) * sizeof(std::int32_t)) != hipSuccess ||
        hipMalloc(&d_mid_f32, static_cast<std::size_t>(64u) * I * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_tmp_out, static_cast<std::size_t>(64u) * H * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out_seq, out_bytes) != hipSuccess ||
        hipMalloc(&d_out_grp, out_bytes) != hipSuccess ||
        hipMalloc(&d_out_q85, out_bytes) != hipSuccess ||
        hipMalloc(&d_out_fp8, out_bytes) != hipSuccess ||
        hipMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) != hipSuccess ||
        !launch_act_quant_fp8_32(d_x_bf16, d_x_fp8, d_x_sc, rows, H, strm).ok() ||
        !launch_act_quant_q85_32(d_x_bf16, d_x_q85, d_x_qsc, d_x_qneg, rows, H, strm).ok() ||
        hipStreamSynchronize(strm) != hipSuccess) return 1;

    std::vector<std::int8_t> h_xq(static_cast<std::size_t>(rows) * H);
    std::vector<float> h_xsc(static_cast<std::size_t>(rows) * (H >> 5));
    std::vector<std::int32_t> h_xneg(static_cast<std::size_t>(rows) * (H >> 5));
    if (hipMemcpy(h_xq.data(), d_x_q85, h_xq.size(), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_xsc.data(), d_x_qsc, h_xsc.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_xneg.data(), d_x_qneg, h_xneg.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
        return 1;
    }
    int q_mismatch = 0;
    float sc_max_err = 0.0f;
    int neg_mismatch = 0;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        for (std::uint32_t b = 0u; b < (H >> 5); ++b) {
            const std::size_t off = static_cast<std::size_t>(r) * H + (b << 5);
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bf16_to_f32_h(h_x_bf16[off + i])));
            const std::size_t mi = static_cast<std::size_t>(r) * (H >> 5) + b;
            if (!(amax > 0.0f)) {
                if (h_xsc[mi] != 0.0f) sc_max_err = std::max(sc_max_err, std::fabs(h_xsc[mi]));
                if (h_xneg[mi] != 0) ++neg_mismatch;
                for (int i = 0; i < 32; ++i) if (h_xq[off + i] != 0) ++q_mismatch;
            } else {
                const float ref_sc = amax * (1.0f / 85.0f);
                sc_max_err = std::max(sc_max_err, std::fabs(h_xsc[mi] - ref_sc));
                const float inv = 85.0f / amax;
                int s = 0;
                for (int i = 0; i < 32; ++i) {
                    const float v = bf16_to_f32_h(h_x_bf16[off + i]);
                    int rq = static_cast<int>(std::rintf(v * inv));
                    rq = std::clamp(rq, -85, 85);
                    if (std::abs(static_cast<int>(h_xq[off + i]) - rq) > 0) ++q_mismatch;
                    s += rq;
                }
                if (h_xneg[mi] != -12 * s) ++neg_mismatch;
            }
        }
    }
    std::fprintf(stderr, "p15_quant q_mismatch=%d sc_max_err=%.6g neg_mismatch=%d\n",
                 q_mismatch, sc_max_err, neg_mismatch);
    if (q_mismatch > 2 || sc_max_err > 1e-6f || neg_mismatch > 2) return 1;

    std::vector<CpuMoeRoute> rts;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        rts.push_back(CpuMoeRoute{0u, r, 0.40f});
        rts.push_back(CpuMoeRoute{1u, r, 0.25f});
        rts.push_back(CpuMoeRoute{2u, r, 0.20f});
        rts.push_back(CpuMoeRoute{3u, r, 0.15f});
    }

    std::vector<float> init_buf(static_cast<std::size_t>(rows) * H);
    for (std::size_t i = 0; i < init_buf.size(); ++i) init_buf[i] = 0.25f * std::sin(0.011f * static_cast<float>(i));
    if (hipMemcpy(d_out_seq, init_buf.data(), out_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_out_grp, init_buf.data(), out_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_out_q85, init_buf.data(), out_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_out_fp8, init_buf.data(), out_bytes, hipMemcpyHostToDevice) != hipSuccess) return 1;

    for (const auto& rt : rts) {
        if (!launch_mxfp4_expert_highprec_route(
                dexps[rt.expert].m1, dexps[rt.expert].m2, dexps[rt.expert].m3,
                d_x_bf16 + static_cast<std::size_t>(rt.token) * H,
                d_x_fp8 + static_cast<std::size_t>(rt.token) * H,
                d_x_sc + static_cast<std::size_t>(rt.token) * (H >> 5),
                d_mid_f32, d_mid_fp8, d_mid_sc,
                d_out_seq + static_cast<std::size_t>(rt.token) * H,
                H, I, swiglu_limit, rt.weight, 1u, strm).ok()) return 1;
    }

    std::vector<std::uint16_t> orig_to_slot(rts.size(), 0u);
    GpuExpertGroupBatch gb_hp4{};
    std::uint8_t mb = 0u;
    for (std::uint32_t e = 0u; e < n_exp; ++e) {
        for (std::uint32_t chunk = 0u; chunk < rows; chunk += 4u) {
            const std::uint32_t cnt = std::min(4u, rows - chunk);
            auto& g = gb_hp4.groups[gb_hp4.group_count++];
            g.w1_codes = dexps[e].w1c; g.w1_scales = dexps[e].w1s;
            g.w2_codes = dexps[e].w2c; g.w2_scales = dexps[e].w2s;
            g.w3_codes = dexps[e].w3c; g.w3_scales = dexps[e].w3s;
            g.mid_base = mb;
            g.tok_cnt = static_cast<std::uint8_t>(cnt);
            for (std::uint32_t m = 0u; m < cnt; ++m) {
                const std::uint32_t tok = chunk + m;
                const std::size_t orig_idx = static_cast<std::size_t>(tok) * n_exp + e;
                g.tok_idx[m] = static_cast<std::uint16_t>(tok);
                g.weights[m] = rts[orig_idx].weight;
                orig_to_slot[orig_idx] = static_cast<std::uint16_t>(mb + m);
            }
            mb = static_cast<std::uint8_t>(mb + cnt);
        }
    }
    GpuRouteReduceOrder order{};
    order.count = static_cast<std::uint32_t>(rts.size());
    for (std::size_t i = 0; i < rts.size(); ++i) {
        order.tok[i] = static_cast<std::uint16_t>(rts[i].token);
        order.slot[i] = orig_to_slot[i];
    }
    if (!launch_mxfp4_experts_highprec_grouped(gb_hp4, d_x_bf16, d_mid_f32, d_tmp_out,
                                               H, I, swiglu_limit, strm).ok() ||
        !launch_reduce_route_outs_ordered(order, d_tmp_out, d_out_grp, H, strm).ok() ||
        !launch_mxfp4_experts_q85_grouped(gb_hp4, d_x_q85, d_x_qsc, d_x_qneg,
                                          d_mid_q85, d_mid_qsc, d_mid_qneg,
                                          d_tmp_out, H, I, swiglu_limit, strm).ok() ||
        !launch_reduce_route_outs_ordered(order, d_tmp_out, d_out_q85, H, strm).ok() ||
        !launch_mxfp4_experts_grouped_small(gb_hp4, d_x_fp8, d_x_sc, d_mid_fp8, d_mid_sc,
                                            d_out_fp8, H, I, swiglu_limit, strm).ok() ||
        hipStreamSynchronize(strm) != hipSuccess) return 1;

    std::vector<float> h_seq(init_buf.size()), h_grp(init_buf.size()), h_q85(init_buf.size()),
        h_fp8(init_buf.size()), h_cpu = init_buf;
    if (hipMemcpy(h_seq.data(), d_out_seq, out_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_grp.data(), d_out_grp, out_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_q85.data(), d_out_q85, out_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_fp8.data(), d_out_fp8, out_bytes, hipMemcpyDeviceToHost) != hipSuccess) return 1;

    CpuMxfp4Moe cpu_moe(1u);
    if (!cpu_moe.run(hviews.data(), n_exp, rts.data(), static_cast<std::uint32_t>(rts.size()),
                     h_x_bf16.data(), rows, H, I, swiglu_limit, h_cpu.data()).ok()) return 1;
    for (std::size_t i = 0; i < init_buf.size(); ++i) h_cpu[i] += init_buf[i];

    auto dequant_row = [&](const std::uint8_t* codes, const std::uint8_t* scales,
                           std::uint32_t in_dim, std::vector<float>& out) {
        out.resize(in_dim);
        for (std::uint32_t b = 0u; b < (in_dim >> 5); ++b) {
            const float sc = e8m0_to_f32(scales[b]);
            for (std::uint32_t i = 0u; i < 16u; ++i) {
                const std::uint8_t byte = codes[(b << 4) + i];
                out[(b << 5) + i * 2u] = e2m1_to_f32(byte & 0x0Fu) * sc;
                out[(b << 5) + i * 2u + 1u] = e2m1_to_f32(byte >> 4) * sc;
            }
        }
    };
    std::vector<float> h_ref = init_buf, mid(I), wr;
    for (const auto& rt : rts) {
        const auto& he = hexps[rt.expert];
        for (std::uint32_t o = 0u; o < I; ++o) {
            dequant_row(he.w1c.data() + o * (H >> 1), he.w1s.data() + o * (H >> 5), H, wr);
            float g = 0.0f;
            for (std::uint32_t c = 0u; c < H; ++c) g += bf16_to_f32_h(h_x_bf16[rt.token * H + c]) * wr[c];
            dequant_row(he.w3c.data() + o * (H >> 1), he.w3s.data() + o * (H >> 5), H, wr);
            float u = 0.0f;
            for (std::uint32_t c = 0u; c < H; ++c) u += bf16_to_f32_h(h_x_bf16[rt.token * H + c]) * wr[c];
            u = std::clamp(u, -swiglu_limit, swiglu_limit);
            g = std::min(g, swiglu_limit);
            mid[o] = (g / (1.0f + std::exp(-g))) * u * rt.weight;
        }
        for (std::uint32_t o = 0u; o < H; ++o) {
            dequant_row(he.w2c.data() + o * (I >> 1), he.w2s.data() + o * (I >> 5), I, wr);
            float s = 0.0f;
            for (std::uint32_t c = 0u; c < I; ++c) s += mid[c] * wr[c];
            h_ref[rt.token * H + o] += s;
        }
    }

    auto report = [](const char* name, const std::vector<float>& ref, const std::vector<float>& got) {
        double mx = 0.0, sum = 0.0, sq = 0.0, rsq = 0.0;
        std::size_t nf = 0u;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++nf; continue; }
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            mx = std::max(mx, d);
            sum += d;
            sq += d * d;
            rsq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        std::fprintf(stderr, "p14_15 %-22s max_abs=%.6g mean_abs=%.6g rel_l2=%.6g nf=%zu\n",
                     name, mx, sum / static_cast<double>(ref.size()), rsq > 0.0 ? std::sqrt(sq / rsq) : 0.0, nf);
        return std::pair<double, std::size_t>{mx, nf};
    };

    auto [d14_mx, d14_nf] = report("hp4_vs_hp1_exact", h_seq, h_grp);
    report("fp8_vs_cpu", h_cpu, h_fp8);
    report("hp1_vs_cpu", h_cpu, h_seq);
    report("hp4_vs_cpu", h_cpu, h_grp);
    auto [d15_mx, d15_nf] = report("q85_gpu_vs_cpu", h_cpu, h_q85);
    report("fp8_vs_fp32ref", h_ref, h_fp8);
    report("hp4_vs_fp32ref", h_ref, h_grp);
    report("q85_gpu_vs_fp32ref", h_ref, h_q85);
    report("cpu_vs_fp32ref", h_ref, h_cpu);

    (void)hipFree(d_x_bf16); (void)hipFree(d_x_fp8); (void)hipFree(d_x_sc);
    (void)hipFree(d_mid_fp8); (void)hipFree(d_mid_sc);
    (void)hipFree(d_x_q85); (void)hipFree(d_x_qsc); (void)hipFree(d_x_qneg);
    (void)hipFree(d_mid_q85); (void)hipFree(d_mid_qsc); (void)hipFree(d_mid_qneg);
    (void)hipFree(d_mid_f32); (void)hipFree(d_tmp_out);
    (void)hipFree(d_out_seq); (void)hipFree(d_out_grp);
    (void)hipFree(d_out_q85); (void)hipFree(d_out_fp8);
    (void)hipStreamDestroy(strm);
    for (auto& e : dexps) {
        (void)hipFree(e.w1c); (void)hipFree(e.w1s);
        (void)hipFree(e.w2c); (void)hipFree(e.w2s);
        (void)hipFree(e.w3c); (void)hipFree(e.w3s);
    }
    if (d14_nf != 0u || d15_nf != 0u) return 1;
    if (d14_mx > 1e-4) {
        std::fprintf(stderr, "p14 hp4_vs_hp1 max_abs too large: %.6g\n", d14_mx);
        return 1;
    }
    if (d15_mx > 1e-1) {
        std::fprintf(stderr, "p15 q85_gpu_vs_cpu max_abs too large: %.6g\n", d15_mx);
        return 1;
    }
    return 0;
}

int test_p18_q85_wmma_parity() {
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev <= 0) return 0;
    if (hipSetDevice(0) != hipSuccess) return 1;

    constexpr std::uint32_t H = 256u;
    constexpr std::uint32_t I = 128u;
    constexpr std::uint32_t max_rows = 64u;
    constexpr float swiglu_limit = 7.0f;

    std::vector<std::uint16_t> h_x_bf16(static_cast<std::size_t>(max_rows) * H);
    for (std::size_t i = 0; i < h_x_bf16.size(); ++i) {
        const float v = std::sin(0.041f * static_cast<float>(i + 1u)) * 1.4f;
        h_x_bf16[i] = f32_to_bf16(v);
    }
    const std::size_t w13_c_bytes = static_cast<std::size_t>(I) * (H >> 1);
    const std::size_t w13_s_bytes = static_cast<std::size_t>(I) * (H >> 5);
    const std::size_t w2_c_bytes = static_cast<std::size_t>(H) * (I >> 1);
    const std::size_t w2_s_bytes = static_cast<std::size_t>(H) * (I >> 5);

    std::uint32_t seed = 0x181818A5u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto fill_c = [&](std::vector<std::uint8_t>& b) {
        for (auto& x : b) x = static_cast<std::uint8_t>((next_u32() & 15u) | ((next_u32() & 15u) << 4));
    };
    auto fill_s = [&](std::vector<std::uint8_t>& b) {
        for (auto& x : b) x = static_cast<std::uint8_t>(124u + (next_u32() % 5u));
    };

    std::vector<std::uint8_t> hw1c(w13_c_bytes), hw1s(w13_s_bytes), hw3c(w13_c_bytes),
        hw3s(w13_s_bytes), hw2c(w2_c_bytes), hw2s(w2_s_bytes);
    fill_c(hw1c); fill_s(hw1s); fill_c(hw3c); fill_s(hw3s); fill_c(hw2c); fill_s(hw2s);
    auto alloc_up = [](std::uint8_t*& d_ptr, const std::vector<std::uint8_t>& h) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, h.size()) != hipSuccess) return false;
        if (hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice) != hipSuccess) return false;
        d_ptr = static_cast<std::uint8_t*>(p);
        return true;
    };
    std::uint8_t *dw1c, *dw1s, *dw3c, *dw3s, *dw2c, *dw2s;
    if (!alloc_up(dw1c, hw1c) || !alloc_up(dw1s, hw1s) ||
        !alloc_up(dw3c, hw3c) || !alloc_up(dw3s, hw3s) ||
        !alloc_up(dw2c, hw2c) || !alloc_up(dw2s, hw2s)) return 1;

    std::uint16_t *d_x_bf16 = nullptr, *d_gate = nullptr, *d_up = nullptr;
    std::int8_t *d_xq = nullptr, *d_mq = nullptr;
    float *d_xsc = nullptr, *d_msc = nullptr, *d_wts = nullptr, *d_out_w = nullptr, *d_out_c = nullptr;
    std::int32_t *d_xneg = nullptr, *d_mneg = nullptr;
    std::uint32_t* d_tok = nullptr;
    GpuMxfp4ExpertDesc* d_exp = nullptr;
    GpuMxfp4Job* d_jobs = nullptr;
    hipStream_t strm = nullptr;
    const std::size_t out_bytes = static_cast<std::size_t>(max_rows) * H * sizeof(float);
    if (hipStreamCreate(&strm) != hipSuccess ||
        hipMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(std::uint16_t)) != hipSuccess ||
        hipMalloc(&d_gate, static_cast<std::size_t>(max_rows) * I * sizeof(std::uint16_t)) != hipSuccess ||
        hipMalloc(&d_up, static_cast<std::size_t>(max_rows) * I * sizeof(std::uint16_t)) != hipSuccess ||
        hipMalloc(&d_xq, static_cast<std::size_t>(max_rows) * H) != hipSuccess ||
        hipMalloc(&d_xsc, static_cast<std::size_t>(max_rows) * (H >> 5) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_xneg, static_cast<std::size_t>(max_rows) * (H >> 5) * sizeof(std::int32_t)) != hipSuccess ||
        hipMalloc(&d_mq, static_cast<std::size_t>(max_rows) * I) != hipSuccess ||
        hipMalloc(&d_msc, static_cast<std::size_t>(max_rows) * (I >> 5) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_mneg, static_cast<std::size_t>(max_rows) * (I >> 5) * sizeof(std::int32_t)) != hipSuccess ||
        hipMalloc(&d_tok, max_rows * sizeof(std::uint32_t)) != hipSuccess ||
        hipMalloc(&d_wts, max_rows * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_exp, sizeof(GpuMxfp4ExpertDesc)) != hipSuccess ||
        hipMalloc(&d_jobs, 4u * sizeof(GpuMxfp4Job)) != hipSuccess ||
        hipMalloc(&d_out_w, out_bytes) != hipSuccess ||
        hipMalloc(&d_out_c, out_bytes) != hipSuccess ||
        hipMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) != hipSuccess ||
        !launch_act_quant_q85_32(d_x_bf16, d_xq, d_xsc, d_xneg, max_rows, H, strm).ok()) return 1;

    HostMxfp4Expert hv{};
    hv.w1 = {hw1c.data(), hw1s.data(), I, H};
    hv.w3 = {hw3c.data(), hw3s.data(), I, H};
    hv.w2 = {hw2c.data(), hw2s.data(), H, I};
    CpuMxfp4Moe cpu_moe(1u);

    bool ok = true;
    for (std::uint32_t rows : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u}) {
        std::vector<std::uint32_t> htok(rows);
        std::vector<float> hwts(rows);
        std::vector<CpuMoeRoute> rts;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            htok[r] = r;
            hwts[r] = 0.2f + 0.01f * static_cast<float>(r);
            rts.push_back(CpuMoeRoute{0u, r, hwts[r]});
        }
        GpuMxfp4ExpertDesc ed{dw1c, dw1s, dw2c, dw2s, dw3c, dw3s, 0u, rows, 0u, 0u};
        std::vector<GpuMxfp4Job> jobs;
        for (std::uint32_t mo = 0u; mo < rows; mo += 32u) jobs.push_back(GpuMxfp4Job{0u, mo});
        if (hipMemcpyAsync(d_tok, htok.data(), rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_wts, hwts.data(), rows * sizeof(float), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_exp, &ed, sizeof(ed), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemcpyAsync(d_jobs, jobs.data(), jobs.size() * sizeof(GpuMxfp4Job), hipMemcpyHostToDevice, strm) != hipSuccess ||
            hipMemsetAsync(d_out_w, 0, static_cast<std::size_t>(rows) * H * sizeof(float), strm) != hipSuccess ||
            !launch_mxfp4_multi_expert_q85_wmma(
                d_exp, 1u, d_jobs, static_cast<std::uint32_t>(jobs.size()),
                d_xq, d_xsc, d_xneg, d_tok, d_wts,
                d_gate, d_up, d_mq, d_msc, d_mneg, d_out_w,
                rows, H, I, swiglu_limit, strm).ok() ||
            hipStreamSynchronize(strm) != hipSuccess) return 1;
        std::vector<float> hw(static_cast<std::size_t>(rows) * H, 0.0f);
        std::vector<float> hc(static_cast<std::size_t>(rows) * H, 0.0f);
        if (hipMemcpy(hw.data(), d_out_w, hw.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 1;
        if (!cpu_moe.run(&hv, 1u, rts.data(), rows, h_x_bf16.data(), rows, H, I, swiglu_limit, hc.data()).ok()) return 1;
        double mx = 0.0, sq = 0.0, rsq = 0.0;
        for (std::size_t i = 0; i < hw.size(); ++i) {
            if (!std::isfinite(hw[i]) || !std::isfinite(hc[i])) { ok = false; break; }
            const double d = std::fabs(static_cast<double>(hw[i]) - static_cast<double>(hc[i]));
            mx = std::max(mx, d);
            sq += d * d;
            rsq += static_cast<double>(hc[i]) * static_cast<double>(hc[i]);
        }
        const double rl2 = rsq > 0.0 ? std::sqrt(sq / rsq) : 0.0;
        if (rl2 > 1e-4) {
            std::fprintf(stderr, "p18_q85_wmma rows=%u FAIL max_abs=%.6g rel_l2=%.6g\n", rows, mx, rl2);
            ok = false;
        }
    }
    std::fprintf(stderr, "p18_q85_wmma_parity: %s\n", ok ? "PASS" : "FAIL");

    (void)hipFree(dw1c); (void)hipFree(dw1s); (void)hipFree(dw3c); (void)hipFree(dw3s);
    (void)hipFree(dw2c); (void)hipFree(dw2s);
    (void)hipFree(d_x_bf16); (void)hipFree(d_gate); (void)hipFree(d_up);
    (void)hipFree(d_xq); (void)hipFree(d_xsc); (void)hipFree(d_xneg);
    (void)hipFree(d_mq); (void)hipFree(d_msc); (void)hipFree(d_mneg);
    (void)hipFree(d_tok); (void)hipFree(d_wts); (void)hipFree(d_exp); (void)hipFree(d_jobs);
    (void)hipFree(d_out_w); (void)hipFree(d_out_c);
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_p20_prefix_cache_paged() {
    PrefixCache cache;
    const std::size_t pg_bytes = 256u;
    cache.configure(true, 2u, 4096u);

    auto p0 = std::make_shared<KvPage>();
    p0->data.assign(pg_bytes, 0x11u);
    auto p1 = std::make_shared<KvPage>();
    p1->data.assign(pg_bytes, 0x22u);
    auto p2 = std::make_shared<KvPage>();
    p2->data.assign(pg_bytes, 0x33u);

    auto make_cp = [&](std::uint32_t tok_end, std::uint32_t extra_tok,
                       const std::vector<std::shared_ptr<const KvPage>>& pgs) {
        PrefixCheckpoint cp;
        cp.tokens.resize(tok_end);
        for (std::uint32_t i = 0; i < tok_end; ++i) cp.tokens[i] = i + 1u;
        if (extra_tok != 0u) cp.tokens.push_back(extra_tok);
        cp.n_layers = 1u;
        cp.sliding_window = 512u;
        cp.head_dim = 512u;
        cp.index_head_dim = 128u;
        cp.kv_packed_v41 = true;
        cp.paged = true;
        KvSourceCheckpoint src;
        src.layer_id = 0u;
        src.ratio = 2u;
        src.page_rows = 256u;
        src.comp_row_bytes = 1u;
        src.comp_rows = static_cast<std::uint32_t>(pgs.size()) * 256u;
        src.comp_kv_pages = pgs;
        cp.kv_sources.push_back(std::move(src));
        return cp;
    };

    cache.put(make_cp(10u, 0u, {p0}));
    const std::size_t used_after_parent = cache.used_bytes();
    cache.put(make_cp(10u, 100u, {p0, p1}));
    const std::size_t used_after_child = cache.used_bytes();
    if (cache.page_count() != 2u || used_after_child >= cache.logical_bytes()) {
        std::fprintf(stderr, "p20 paged sharing failed\n");
        return 1;
    }
    const PrefixCheckpoint* hold_child =
        cache.find_best_prefix_for_save(std::vector<std::uint32_t>{1,2,3,4,5,6,7,8,9,10,100}.data(),
                                         11u, 1u, 512u, 512u, 128u, true);
    if (hold_child == nullptr) {
        std::fprintf(stderr, "p20 find_best_prefix_for_save failed\n");
        return 1;
    }
    cache.put(make_cp(10u, 200u, {p0, p2}));
    if (cache.size() != 2u || cache.evictions() != 1u || cache.page_count() != 3u) {
        std::fprintf(stderr, "p20 parent eviction accounting failed size=%zu ev=%llu pages=%zu\n",
                     cache.size(), static_cast<unsigned long long>(cache.evictions()), cache.page_count());
        return 1;
    }
    if (hold_child->kv_sources[0].comp_kv_pages[0]->data[0] != 0x11u ||
        hold_child->kv_sources[0].comp_kv_pages[1]->data[0] != 0x22u) {
        std::fprintf(stderr, "p20 evicted parent corrupted child page\n");
        return 1;
    }
    PrefixCheckpoint huge = make_cp(10u, 300u, {p0});
    huge.win_kv.assign(8192u, 0x55u);
    const std::size_t before_huge = cache.used_bytes();
    cache.put(std::move(huge));
    if (cache.used_bytes() != before_huge) {
        std::fprintf(stderr, "p20 oversized entry altered used_bytes\n");
        return 1;
    }
    cache.put(make_cp(10u, 200u, {p0, p2}));
    if (cache.page_count() != 3u) {
        std::fprintf(stderr, "p20 overwrite refcount failed\n");
        return 1;
    }
    const PrefixCheckpoint* mismatch =
        cache.find_best_prefix_for_save(std::vector<std::uint32_t>{1,2,3,4,5,6,7,8,9,10,200}.data(),
                                         11u, 1u, 256u, 512u, 128u, true);
    if (mismatch != nullptr) {
        std::fprintf(stderr, "p20 geometry mismatch should not match\n");
        return 1;
    }
    if (used_after_parent == 0u) return 1;
    cache.clear();
    if (cache.used_bytes() != 0u || cache.logical_bytes() != 0u || cache.page_count() != 0u) {
        std::fprintf(stderr, "p20 clear failed\n");
        return 1;
    }
    std::fprintf(stderr, "p20_prefix_cache_paged: PASS\n");
    return 0;
}

int test_p21_sparse_opt_parity() {
    std::uint32_t seed = 0x20261223u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;

    bool ok = true;
    auto check_score = [&](bool is_fp4, bool use_cand) {
        constexpr std::uint32_t tokens = 32u, comp_len = 300u, ratio = 2u, start_pos = 550u;
        constexpr std::uint32_t H = 32u, D = 128u, cand_blk = 8u;
        const std::uint32_t k_rb = is_fp4 ? v41_idx_k_row_bytes(D) : (D * 2u);
        const std::uint32_t n_blk = (comp_len + cand_blk - 1u) / cand_blk;
        const std::uint32_t stride = (n_blk + 31u) >> 5;
        std::vector<std::uint16_t> hq(tokens * H * D), hw(tokens * H), hk(comp_len * D);
        for (auto& v : hq) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f);
        for (auto& v : hw) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f);
        for (auto& v : hk) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f);
        std::vector<std::uint32_t> hc(tokens * stride, 0u);
        if (use_cand) {
            for (std::uint32_t t = 0u; t < tokens; ++t) {
                for (std::uint32_t b = 0u; b < n_blk; ++b) {
                    if ((b % 3u == 0u || ((t + b) % 5u == 0u)) && !(b >= 2u && b <= 7u)) {
                        hc[t * stride + (b >> 5)] |= (1u << (b & 31u));
                    }
                }
            }
        }
        std::uint16_t *dq = nullptr, *dw = nullptr, *dk16 = nullptr;
        std::uint8_t* dk4 = nullptr;
        std::uint32_t* dc = nullptr;
        float *ds0 = nullptr, *ds1 = nullptr;
        const std::size_t out_n = static_cast<std::size_t>(tokens) * comp_len;
        (void)hipMalloc(&dq, hq.size() * 2u);
        (void)hipMalloc(&dw, hw.size() * 2u);
        (void)hipMalloc(&dk16, hk.size() * 2u);
        (void)hipMalloc(&dc, hc.size() * 4u);
        (void)hipMalloc(&ds0, out_n * 4u);
        (void)hipMalloc(&ds1, out_n * 4u);
        (void)hipMemcpy(dq, hq.data(), hq.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dw, hw.data(), hw.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dk16, hk.data(), hk.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dc, hc.data(), hc.size() * 4u, hipMemcpyHostToDevice);
        const void* kptr = dk16;
        if (is_fp4) {
            (void)hipMalloc(&dk4, static_cast<std::size_t>(comp_len) * k_rb);
            if (!launch_kv_quant_fp4_pack(dk16, dk4, comp_len, D, k_rb, 32u, false, strm).ok()) ok = false;
            kptr = dk4;
        }
        if (!launch_index_score(dq, kptr, is_fp4, k_rb, dw, use_cand ? dc : nullptr, cand_blk, stride,
                                ds0, tokens, start_pos, ratio, comp_len, H, D, strm, nullptr, false).ok()) ok = false;
        if (!launch_index_score(dq, kptr, is_fp4, k_rb, dw, use_cand ? dc : nullptr, cand_blk, stride,
                                ds1, tokens, start_pos, ratio, comp_len, H, D, strm, nullptr, true).ok()) ok = false;
        (void)hipStreamSynchronize(strm);
        std::vector<float> s0(out_n), s1(out_n);
        (void)hipMemcpy(s0.data(), ds0, out_n * 4u, hipMemcpyDeviceToHost);
        (void)hipMemcpy(s1.data(), ds1, out_n * 4u, hipMemcpyDeviceToHost);
        for (std::size_t i = 0u; i < out_n; ++i) {
            if (std::memcmp(&s0[i], &s1[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "p21 score mismatch fp4=%d cand=%d i=%zu %.8g vs %.8g\n",
                             is_fp4 ? 1 : 0, use_cand ? 1 : 0, i, s0[i], s1[i]);
                ok = false;
                break;
            }
        }
        (void)hipFree(dq); (void)hipFree(dw); (void)hipFree(dk16);
        if (dk4) (void)hipFree(dk4);
        (void)hipFree(dc); (void)hipFree(ds0); (void)hipFree(ds1);
    };
    check_score(true, true);
    check_score(true, false);
    check_score(false, true);

    const std::uint32_t K = 2048u;
    for (std::uint32_t clen : {K - 1u, K, K + 1u, 8191u, 8192u, 8193u, 16387u, 32768u}) {
        const std::uint32_t toks = 2u;
        const std::uint32_t k_out = std::min(K, clen);
        const std::uint32_t start_pos = clen * 2u + 1u;
        std::vector<float> hs(static_cast<std::size_t>(toks) * clen);
        for (std::uint32_t t = 0u; t < toks; ++t) {
            for (std::uint32_t i = 0u; i < clen; ++i) {
                const std::uint32_t r = next_u32();
                if (t == 1u && i % 7u != 0u) hs[t * clen + i] = -INFINITY;
                else if (r % 19u == 0u) hs[t * clen + i] = 0.5f;
                else hs[t * clen + i] = static_cast<float>(static_cast<int>(r % 10000u) - 5000) * 0.001f;
            }
        }
        float* ds = nullptr;
        std::int32_t *di0 = nullptr, *di1 = nullptr;
        const std::size_t on = static_cast<std::size_t>(toks) * k_out;
        (void)hipMalloc(&ds, hs.size() * 4u);
        (void)hipMalloc(&di0, on * 4u);
        (void)hipMalloc(&di1, on * 4u);
        (void)hipMemcpy(ds, hs.data(), hs.size() * 4u, hipMemcpyHostToDevice);
        if (!launch_index_topk(ds, di0, toks, start_pos, 2u, clen, k_out, 512u, strm, nullptr, false).ok()) ok = false;
        if (!launch_index_topk(ds, di1, toks, start_pos, 2u, clen, k_out, 512u, strm, nullptr, true).ok()) ok = false;
        (void)hipStreamSynchronize(strm);
        std::vector<std::int32_t> i0(on), i1(on);
        (void)hipMemcpy(i0.data(), di0, on * 4u, hipMemcpyDeviceToHost);
        (void)hipMemcpy(i1.data(), di1, on * 4u, hipMemcpyDeviceToHost);
        if (i0 != i1) {
            std::fprintf(stderr, "p21 topk mismatch clen=%u\n", clen);
            ok = false;
        }
        (void)hipFree(ds); (void)hipFree(di0); (void)hipFree(di1);
    }
    std::fprintf(stderr, "p21_sparse_opt_parity: %s\n", ok ? "PASS" : "FAIL");
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_p22_sampling_opt_parity() {
    SamplingScratch scratch;
    SparseDist p_dist, q_dist;
    const std::vector<float> p_logits = {2.0f, 1.5f, 0.5f, -1.0f, 1.5f, -INFINITY, 0.2f, 2.2f};
    const std::vector<float> q_logits = {1.8f, 1.7f, 0.2f, 0.9f, 0.4f, 0.1f, -2.0f, 1.6f};
    bool ok = true;
    auto dense_probs = [](const std::vector<float>& logits, float temp, float top_p, float min_p, std::uint32_t top_k) {
        const std::size_t V = logits.size();
        std::vector<float> out(V, 0.0f);
        std::uint32_t best = 0u;
        float mx = -INFINITY;
        for (std::size_t i = 0; i < V; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > mx) {
                mx = logits[i];
                best = static_cast<std::uint32_t>(i);
            }
        }
        if (!std::isfinite(mx) || temp <= 0.0f) {
            out[best] = 1.0f;
            return out;
        }
        const float inv_t = 1.0f / temp;
        struct C { float v; std::uint32_t i; };
        std::vector<C> cs;
        if (top_k > 0u && top_k < V) {
            for (std::size_t i = 0; i < V; ++i) cs.push_back({std::isfinite(logits[i]) ? logits[i] : -INFINITY, static_cast<std::uint32_t>(i)});
            std::nth_element(cs.begin(), cs.begin() + top_k, cs.end(), [](const C& a, const C& b) {
                return a.v > b.v || (a.v == b.v && a.i < b.i);
            });
            cs.resize(top_k);
            for (auto& c : cs) c.v = std::isfinite(c.v) ? std::exp((c.v - mx) * inv_t) : 0.0f;
            if (min_p > 0.0f) cs.erase(std::remove_if(cs.begin(), cs.end(), [min_p](const C& c) { return c.v < min_p; }), cs.end());
        } else {
            const float ml = (min_p > 0.0f) ? (mx + temp * std::log(min_p)) : (mx - 24.0f * temp);
            for (std::size_t i = 0; i < V; ++i) {
                if (!std::isfinite(logits[i]) || logits[i] < ml) continue;
                const float p = std::exp((logits[i] - mx) * inv_t);
                if (p > 0.0f) cs.push_back({p, static_cast<std::uint32_t>(i)});
            }
        }
        if (cs.empty()) {
            out[best] = 1.0f;
            return out;
        }
        if (top_p < 1.0f && cs.size() > 1u) {
            std::sort(cs.begin(), cs.end(), [](const C& a, const C& b) { return a.v > b.v || (a.v == b.v && a.i < b.i); });
            double tot = 0.0;
            for (const auto& c : cs) tot += static_cast<double>(c.v);
            const double cut = static_cast<double>(top_p) * tot;
            double acc = 0.0;
            std::size_t keep = 0u;
            for (std::size_t i = 0; i < cs.size(); ++i) {
                acc += static_cast<double>(cs[i].v);
                keep = i + 1u;
                if (acc >= cut) break;
            }
            cs.resize(keep);
        }
        double tot = 0.0;
        for (const auto& c : cs) tot += static_cast<double>(c.v);
        if (!(tot > 0.0)) {
            out[best] = 1.0f;
            return out;
        }
        for (const auto& c : cs) out[c.i] = static_cast<float>(static_cast<double>(c.v) / tot);
        return out;
    };

    for (float t : {0.0f, 0.2f, 0.7f, 1.0f}) {
        for (float tp : {1.0f, 0.9f}) {
            for (std::uint32_t tk : {0u, 1u, 4u}) {
                for (float mp : {0.0f, 0.05f}) {
                    const auto ref = dense_probs(p_logits, t, tp, mp, tk);
                    build_filtered_sparse_dist(p_logits.data(), p_logits.size(), t, tp, mp, tk, scratch, p_dist);
                    std::vector<float> got(p_logits.size(), 0.0f);
                    for (const auto& kv : p_dist.probs) got[kv.first] = kv.second;
                    for (std::size_t i = 0; i < ref.size(); ++i) {
                        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                            std::fprintf(stderr, "p22 prob mismatch t=%.2f tp=%.2f tk=%u mp=%.2f i=%zu\n",
                                         t, tp, tk, mp, i);
                            ok = false;
                        }
                    }
                    build_filtered_sparse_dist(q_logits.data(), q_logits.size(), t, 1.0f, 0.0f, 0u, scratch, q_dist);
                    const auto qref = dense_probs(q_logits, t, 1.0f, 0.0f, 0u);
                    double rsum_ref = 0.0;
                    std::vector<float> rref(ref.size(), 0.0f);
                    for (std::size_t i = 0; i < ref.size(); ++i) {
                        rref[i] = ref[i] > qref[i] ? (ref[i] - qref[i]) : 0.0f;
                        rsum_ref += static_cast<double>(rref[i]);
                    }
                    double rsum_got = 0.0;
                    build_sparse_residual_dist(p_dist, q_dist, scratch, rsum_got);
                    if (std::fabs(rsum_ref - rsum_got) > 1e-12) {
                        std::fprintf(stderr, "p22 resid sum mismatch %.12g vs %.12g\n", rsum_ref, rsum_got);
                        ok = false;
                    }
                    std::mt19937_64 r1(12345u), r2(12345u);
                    for (int s = 0; s < 50; ++s) {
                        const std::uint32_t d1 = sample_from_sparse_probs(p_dist.probs, p_dist.best_idx, r1);
                        double tot = 0.0;
                        for (float v : ref) tot += static_cast<double>(v);
                        std::uniform_real_distribution<double> dist(0.0, tot);
                        double x = dist(r2);
                        std::uint32_t d2 = static_cast<std::uint32_t>(ref.size() - 1u);
                        for (std::size_t i = 0; i < ref.size(); ++i) {
                            x -= static_cast<double>(ref[i]);
                            if (x <= 0.0) { d2 = static_cast<std::uint32_t>(i); break; }
                        }
                        if (d1 != d2) {
                            std::fprintf(stderr, "p22 draw mismatch\n");
                            ok = false;
                            break;
                        }
                    }
                }
            }
        }
    }
    build_filtered_sparse_dist(p_logits.data(), p_logits.size(), 0.7f, 1.0f, 0.0f, 0u, scratch, p_dist);
    build_filtered_sparse_dist(q_logits.data(), q_logits.size(), 0.7f, 1.0f, 0.0f, 0u, scratch, q_dist);
    std::vector<double> counts(p_logits.size(), 0.0);
    std::mt19937_64 rng(777u);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    constexpr int N = 20000;
    for (int it = 0; it < N; ++it) {
        const std::uint32_t d = sample_from_sparse_probs(q_dist.probs, q_dist.best_idx, rng);
        float qd = 0.0f, pd = 0.0f;
        for (const auto& kv : q_dist.probs) if (kv.first == d) qd = kv.second;
        for (const auto& kv : p_dist.probs) if (kv.first == d) pd = kv.second;
        const double u = u01(rng);
        std::uint32_t tok = d;
        if (!(qd > 0.0f && u * static_cast<double>(qd) <= static_cast<double>(pd))) {
            double rsum = 0.0;
            if (build_sparse_residual_dist(p_dist, q_dist, scratch, rsum)) {
                tok = sample_from_sparse_probs(scratch.resid, p_dist.best_idx, rng);
            } else {
                tok = sample_from_sparse_probs(p_dist.probs, p_dist.best_idx, rng);
            }
        }
        counts[tok] += 1.0;
    }
    double max_tv = 0.0;
    for (const auto& kv : p_dist.probs) {
        const double emp = counts[kv.first] / static_cast<double>(N);
        max_tv = std::max(max_tv, std::fabs(emp - static_cast<double>(kv.second)));
    }
    if (max_tv > 0.015) {
        std::fprintf(stderr, "p22 empirical dist mismatch max_err=%.6f\n", max_tv);
        ok = false;
    }
    std::fprintf(stderr, "p22_sampling_opt_parity: %s (max_emp_err=%.5f)\n", ok ? "PASS" : "FAIL", max_tv);
    return ok ? 0 : 1;
}

}

int test_p23_index_small_opt_parity() {
    std::uint32_t seed = 0x20261224u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;
    bool ok = true;
    constexpr std::uint32_t H = 32u, D = 128u, cand_blk = 8u;

    auto run_case = [&](std::uint32_t tokens, std::uint32_t clen, std::uint32_t ratio,
                        std::uint32_t start_pos, bool is_fp4, bool use_cand, bool all_masked,
                        bool use_dpos, bool unaligned_k, bool ties) {
        const std::uint32_t max_clen = std::max(clen, 1u);
        const std::uint32_t k_rb = is_fp4 ? v41_idx_k_row_bytes(D) : (D * 2u);
        const std::uint32_t n_blk = (max_clen + cand_blk - 1u) / cand_blk;
        const std::uint32_t stride = std::max(1u, (n_blk + 31u) >> 5);
        std::vector<std::uint16_t> hq(static_cast<std::size_t>(tokens) * H * D);
        std::vector<std::uint16_t> hw(static_cast<std::size_t>(tokens) * H);
        std::vector<std::uint16_t> hk(static_cast<std::size_t>(max_clen) * D);
        for (auto& v : hq) v = f32_to_bf16(ties ? 0.25f : (static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f));
        for (auto& v : hw) v = f32_to_bf16(ties ? 0.5f : (static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f));
        for (auto& v : hk) v = f32_to_bf16(ties ? 0.25f : (static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.02f));
        std::vector<std::uint32_t> hc(static_cast<std::size_t>(tokens) * stride, 0u);
        if (use_cand && !all_masked) {
            for (std::uint32_t t = 0u; t < tokens; ++t) {
                for (std::uint32_t b = 0u; b < n_blk; ++b) {
                    if ((b % 3u == 0u) || ((t + b) % 7u == 0u)) {
                        hc[t * stride + (b >> 5)] |= (1u << (b & 31u));
                    }
                }
            }
        }
        std::uint16_t *dq = nullptr, *dw = nullptr, *dk16 = nullptr;
        std::uint8_t* dk4 = nullptr;
        std::uint32_t *dc = nullptr, *dpos = nullptr;
        float *ds0 = nullptr, *ds1 = nullptr;
        std::int32_t *di0 = nullptr, *di1 = nullptr;
        const std::uint32_t eff_clen = use_dpos ? ((start_pos + 1u) / ratio) : clen;
        const std::uint32_t k_out = std::min(512u, eff_clen);
        const std::size_t out_n = static_cast<std::size_t>(tokens) * std::max(clen, 1u);
        (void)hipMalloc(&dq, hq.size() * 2u);
        (void)hipMalloc(&dw, hw.size() * 2u);
        (void)hipMalloc(&dk16, hk.size() * 2u + 16u);
        (void)hipMalloc(&dc, hc.size() * 4u);
        (void)hipMalloc(&dpos, 4u);
        (void)hipMalloc(&ds0, out_n * 4u);
        (void)hipMalloc(&ds1, out_n * 4u);
        (void)hipMemset(ds0, 0x7f, out_n * 4u);
        (void)hipMemset(ds1, 0x7f, out_n * 4u);
        (void)hipMemcpy(dq, hq.data(), hq.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dw, hw.data(), hw.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dk16, hk.data(), hk.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dc, hc.data(), hc.size() * 4u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dpos, &start_pos, 4u, hipMemcpyHostToDevice);
        const void* kptr = unaligned_k ? static_cast<const void*>(reinterpret_cast<const std::uint8_t*>(dk16) + 2u)
                                       : static_cast<const void*>(dk16);
        if (is_fp4) {
            (void)hipMalloc(&dk4, static_cast<std::size_t>(max_clen) * k_rb + 16u);
            auto stq = launch_kv_quant_fp4_pack(dk16, dk4, max_clen, D, k_rb, 32u, false, strm);
            if (!stq.ok()) {
                std::fprintf(stderr, "p23 kv_quant fail tok=%u clen=%u: %s\n", tokens, clen, stq.message().c_str());
                ok = false;
            }
            kptr = unaligned_k ? static_cast<const void*>(dk4 + 1u) : static_cast<const void*>(dk4);
        }
        const std::uint32_t s_pos_arg = use_dpos ? 0u : start_pos;
        const std::uint32_t* dpos_arg = use_dpos ? dpos : nullptr;
        auto st0 = launch_index_score(dq, kptr, is_fp4, k_rb, dw, use_cand ? dc : nullptr, cand_blk, stride,
                                      ds0, tokens, s_pos_arg, ratio, clen, H, D, strm, dpos_arg, true, false);
        auto st1 = launch_index_score(dq, kptr, is_fp4, k_rb, dw, use_cand ? dc : nullptr, cand_blk, stride,
                                      ds1, tokens, s_pos_arg, ratio, clen, H, D, strm, dpos_arg, true, true);
        if (!st0.ok() || !st1.ok()) {
            std::fprintf(stderr, "p23 launch fail tok=%u clen=%u st0=%s st1=%s\n",
                         tokens, clen, st0.message().c_str(), st1.message().c_str());
            ok = false;
        }
        if (eff_clen > 0u) {
            const std::size_t in_n = static_cast<std::size_t>(tokens) * k_out;
            (void)hipMalloc(&di0, in_n * 4u);
            (void)hipMalloc(&di1, in_n * 4u);
            auto tk0 = launch_index_topk(ds0, di0, tokens, s_pos_arg, ratio, clen, k_out, 128u, strm, dpos_arg, false);
            auto tk1 = launch_index_topk(ds1, di1, tokens, s_pos_arg, ratio, clen, k_out, 128u, strm, dpos_arg, true);
            if (!tk0.ok() || !tk1.ok()) {
                std::fprintf(stderr, "p23 topk launch fail tok=%u clen=%u\n", tokens, clen);
                ok = false;
            }
        }
        (void)hipStreamSynchronize(strm);
        if (eff_clen > 0u) {
            const std::size_t chk_n = static_cast<std::size_t>(tokens) * eff_clen;
            std::vector<float> s0(chk_n), s1(chk_n);
            (void)hipMemcpy(s0.data(), ds0, chk_n * 4u, hipMemcpyDeviceToHost);
            (void)hipMemcpy(s1.data(), ds1, chk_n * 4u, hipMemcpyDeviceToHost);
            double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0;
            for (std::size_t i = 0u; i < chk_n; ++i) {
                if (std::isinf(s0[i]) != std::isinf(s1[i])) {
                    std::fprintf(stderr, "p23 mask mismatch tok=%u clen=%u i=%zu %.6g vs %.6g\n",
                                 tokens, clen, i, s0[i], s1[i]);
                    ok = false;
                    break;
                }
                if (std::isinf(s0[i])) continue;
                const double d = static_cast<double>(s0[i]) - static_cast<double>(s1[i]);
                max_abs = std::max(max_abs, std::abs(d));
                diff2 += d * d;
                ref2 += static_cast<double>(s0[i]) * static_cast<double>(s0[i]);
            }
            const double rel_l2 = std::sqrt(diff2 / std::max(ref2, 1e-30));
            if (max_abs > 1e-4 && rel_l2 > 1e-4) {
                std::fprintf(stderr, "p23 score err tok=%u clen=%u fp4=%d max_abs=%.3e rel_l2=%.3e\n",
                             tokens, clen, is_fp4 ? 1 : 0, max_abs, rel_l2);
                ok = false;
            }
            const std::size_t in_n = static_cast<std::size_t>(tokens) * k_out;
            std::vector<std::int32_t> i0(in_n), i1(in_n);
            (void)hipMemcpy(i0.data(), di0, in_n * 4u, hipMemcpyDeviceToHost);
            (void)hipMemcpy(i1.data(), di1, in_n * 4u, hipMemcpyDeviceToHost);
            if (!ties && i0 != i1) {
                std::size_t first = 0u;
                while (first < in_n && i0[first] == i1[first]) ++first;
                std::fprintf(stderr, "p23 topk diff tok=%u clen=%u fp4=%d cand=%d first=%zu (%d vs %d)\n",
                             tokens, clen, is_fp4 ? 1 : 0, use_cand ? 1 : 0, first, i0[first], i1[first]);
                ok = false;
            }
        }
        (void)hipFree(dq); (void)hipFree(dw); (void)hipFree(dk16);
        if (dk4) (void)hipFree(dk4);
        (void)hipFree(dc); (void)hipFree(dpos); (void)hipFree(ds0); (void)hipFree(ds1);
        if (di0) (void)hipFree(di0);
        if (di1) (void)hipFree(di1);
    };

    for (std::uint32_t tok : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 15u, 16u}) {
        run_case(tok, 513u, 2u, 1020u, true, true, false, false, false, false);
        run_case(tok, 512u, 1u, 511u, false, false, false, false, false, false);
    }
    for (std::uint32_t clen : {0u, 1u, 15u, 17u, 127u, 511u, 512u, 513u}) {
        run_case(1u, clen, 1u, clen > 0u ? clen - 1u : 0u, true, false, false, false, false, false);
    }
    run_case(1u, 514u, 2u, 1025u, true, true, false, true, false, false);
    run_case(1u, 514u, 2u, 1026u, true, true, false, true, false, false);
    run_case(1u, 514u, 2u, 1027u, false, true, false, true, false, false);
    run_case(4u, 513u, 1u, 512u, true, true, true, false, false, false);
    run_case(1u, 513u, 1u, 512u, true, true, true, true, false, false);
    run_case(1u, 129u, 1u, 128u, true, false, false, false, true, false);
    run_case(4u, 129u, 1u, 128u, true, false, false, false, false, true);

    std::fprintf(stderr, "p23_index_small_opt_parity: %s\n", ok ? "PASS" : "FAIL");
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_p24_attn_kv_share_parity() {
    std::uint32_t seed = 0x20261225u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;
    bool ok = true;
    constexpr std::uint32_t NH = 64u, HD = 512u, WIN = 128u;
    const std::uint32_t win_rb = v41_win_row_bytes(HD);
    const std::uint32_t comp_rb = v41_comp_row_bytes(HD);

    auto run_case = [&](std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t comp_len,
                        std::uint32_t comp_topk, bool use_cur_kv, bool use_dpos, bool use_split,
                        bool bidir_cur, bool has_invalid_idx) {
        const std::uint32_t max_tok = std::max(tokens, 1u);
        const std::uint32_t max_comp = std::max(comp_len, 1u);
        std::vector<std::uint16_t> hq(static_cast<std::size_t>(max_tok) * NH * HD);
        std::vector<std::uint16_t> hwin16(static_cast<std::size_t>(WIN) * HD);
        std::vector<std::uint16_t> hcur16(static_cast<std::size_t>(max_tok) * HD);
        std::vector<std::uint16_t> hcomp16(static_cast<std::size_t>(max_comp) * HD);
        std::vector<float> hsink(NH);
        for (auto& v : hq) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.015f);
        for (auto& v : hwin16) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.015f);
        for (auto& v : hcur16) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.015f);
        for (auto& v : hcomp16) v = f32_to_bf16(static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.015f);
        for (auto& v : hsink) v = static_cast<float>(static_cast<int>(next_u32() % 101u) - 50) * 0.02f;
        std::vector<std::int32_t> htopk(static_cast<std::size_t>(max_tok) * std::max(comp_topk, 1u), -1);
        if (comp_topk > 0u && comp_len > 0u) {
            for (std::uint32_t t = 0u; t < tokens; ++t) {
                for (std::uint32_t i = 0u; i < comp_topk; ++i) {
                    if (has_invalid_idx && (i % 7u == 3u)) {
                        htopk[t * comp_topk + i] = -1;
                    } else {
                        htopk[t * comp_topk + i] = static_cast<std::int32_t>(WIN + (i * 17u + t * 5u) % comp_len);
                    }
                }
            }
        }
        std::uint16_t *dq = nullptr, *dw16 = nullptr, *dcu16 = nullptr, *dco16 = nullptr;
        std::uint16_t *do0 = nullptr, *do1 = nullptr;
        std::uint8_t *dw8 = nullptr, *dcu8 = nullptr, *dco4 = nullptr;
        float *dsink = nullptr, *d_so = nullptr, *d_sm = nullptr;
        std::int32_t* dtopk = nullptr;
        std::uint32_t* dpos = nullptr;
        const std::size_t on = static_cast<std::size_t>(tokens) * NH * HD;
        (void)hipMalloc(&dq, hq.size() * 2u);
        (void)hipMalloc(&dw16, hwin16.size() * 2u);
        (void)hipMalloc(&dcu16, hcur16.size() * 2u);
        (void)hipMalloc(&dco16, hcomp16.size() * 2u);
        (void)hipMalloc(&dw8, static_cast<std::size_t>(WIN) * win_rb);
        (void)hipMalloc(&dcu8, static_cast<std::size_t>(max_tok) * win_rb);
        (void)hipMalloc(&dco4, static_cast<std::size_t>(max_comp) * comp_rb);
        (void)hipMalloc(&do0, on * 2u);
        (void)hipMalloc(&do1, on * 2u);
        (void)hipMalloc(&dsink, NH * 4u);
        (void)hipMalloc(&dtopk, htopk.size() * 4u);
        (void)hipMalloc(&dpos, 4u);
        (void)hipMalloc(&d_so, static_cast<std::size_t>(16u) * NH * HD * 4u);
        (void)hipMalloc(&d_sm, static_cast<std::size_t>(16u) * NH * 2u * 4u);
        (void)hipMemcpy(dq, hq.data(), hq.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dw16, hwin16.data(), hwin16.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dcu16, hcur16.data(), hcur16.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dco16, hcomp16.data(), hcomp16.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dsink, hsink.data(), NH * 4u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dtopk, htopk.data(), htopk.size() * 4u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dpos, &start_pos, 4u, hipMemcpyHostToDevice);
        if (!launch_kv_quant_fp8_32_pack(dw16, dw8, WIN, HD, win_rb, strm).ok() ||
            !launch_kv_quant_fp8_32_pack(dcu16, dcu8, max_tok, HD, win_rb, strm).ok() ||
            !launch_kv_quant_fp4_pack(dco16, dco4, max_comp, HD, comp_rb, 16u, true, strm).ok()) {
            std::fprintf(stderr, "p24 pack failed\n");
            ok = false;
        }
        const std::uint8_t* c_ptr = (comp_len > 0u && comp_topk > 0u) ? dco4 : nullptr;
        const std::int32_t* tk_ptr = (comp_len > 0u && comp_topk > 0u) ? dtopk : nullptr;
        const std::uint8_t* cur_ptr = use_cur_kv ? dcu8 : nullptr;
        const std::uint32_t sp_arg = use_dpos ? 0u : start_pos;
        const std::uint32_t* dp_arg = use_dpos ? dpos : nullptr;
        if (!launch_sparse_attn_v41(dq, dw8, win_rb, c_ptr, comp_rb, dsink, tk_ptr, do0,
                                    tokens, sp_arg, WIN, WIN, false, comp_topk, WIN, NH, HD,
                                    strm, dp_arg, 1u, cur_ptr, bidir_cur, false, nullptr, nullptr).ok() ||
            !launch_sparse_attn_v41(dq, dw8, win_rb, c_ptr, comp_rb, dsink, tk_ptr, do1,
                                    tokens, sp_arg, WIN, WIN, false, comp_topk, WIN, NH, HD,
                                    strm, dp_arg, 1u, cur_ptr, bidir_cur, true,
                                    use_split ? d_so : nullptr, use_split ? d_sm : nullptr).ok()) {
            std::fprintf(stderr, "p24 launch failed\n");
            ok = false;
        }
        (void)hipStreamSynchronize(strm);
        std::vector<std::uint16_t> ho0(on), ho1(on);
        (void)hipMemcpy(ho0.data(), do0, on * 2u, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ho1.data(), do1, on * 2u, hipMemcpyDeviceToHost);
        double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0;
        for (std::size_t i = 0u; i < on; ++i) {
            const float a = h_bf16_to_f32(ho0[i]);
            const float b = h_bf16_to_f32(ho1[i]);
            const double d = static_cast<double>(a) - static_cast<double>(b);
            max_abs = std::max(max_abs, std::abs(d));
            diff2 += d * d;
            ref2 += static_cast<double>(a) * static_cast<double>(a);
        }
        const double rel_l2 = std::sqrt(diff2 / std::max(ref2, 1e-30));
        if (rel_l2 > 2e-3) {
            std::fprintf(stderr, "p24 mismatch tok=%u sp=%u cl=%u tk=%u cur=%d dpos=%d spl=%d max_abs=%.4g rel_l2=%.4g\n",
                         tokens, start_pos, comp_len, comp_topk, use_cur_kv ? 1 : 0, use_dpos ? 1 : 0,
                         use_split ? 1 : 0, max_abs, rel_l2);
            ok = false;
        }
        (void)hipFree(dq); (void)hipFree(dw16); (void)hipFree(dcu16); (void)hipFree(dco16);
        (void)hipFree(dw8); (void)hipFree(dcu8); (void)hipFree(dco4);
        (void)hipFree(do0); (void)hipFree(do1); (void)hipFree(dsink);
        (void)hipFree(dtopk); (void)hipFree(dpos); (void)hipFree(d_so); (void)hipFree(d_sm);
    };

    run_case(1u, 300u, 256u, 130u, false, true, true, false, true);
    run_case(1u, 300u, 256u, 130u, false, true, false, false, true);
    run_case(1u, 17u, 0u, 0u, false, true, true, false, false);
    run_case(1u, 5u, 4u, 4u, false, true, true, false, false);
    run_case(2u, 200u, 256u, 67u, true, false, true, false, true);
    run_case(4u, 200u, 256u, 65u, true, false, true, false, false);
    run_case(5u, 200u, 256u, 67u, true, false, false, false, true);
    run_case(8u, 200u, 256u, 129u, true, false, false, false, true);
    run_case(4u, 120u, 64u, 32u, true, false, true, true, false);
    run_case(1u, 120u, 64u, 32u, false, false, true, false, false);

    std::fprintf(stderr, "p24_attn_kv_share_parity: %s\n", ok ? "PASS" : "FAIL");
    (void)hipStreamDestroy(strm);
    return ok ? 0 : 1;
}

int test_p25_cache_policy_invariants() {
    bool ok = true;
    constexpr std::uint32_t L = 2u, E = 16u;
    constexpr std::size_t D = 3u;
    std::vector<std::vector<ExpertLocation>> init_loc(L, std::vector<ExpertLocation>(E, ExpertLocation{-1, 0u}));
    std::vector<std::vector<std::size_t>> dev_slots(L, {2u, 2u, 2u});
    std::vector<std::vector<std::size_t>> prot(L, {1u, 1u, 1u});
    std::vector<std::vector<float>> priors(L, std::vector<float>(E, 0.0f));
    for (std::uint32_t l = 0u; l < L; ++l) {
        for (std::size_t d = 0u; d < D; ++d) {
            for (std::uint32_t s = 0u; s < 2u; ++s) {
                const std::uint32_t e = static_cast<std::uint32_t>(d * 2u + s);
                init_loc[l][e] = ExpertLocation{static_cast<std::int32_t>(d), s};
                priors[l][e] = (s == 0u) ? 0.5f : 0.01f;
            }
        }
    }

    for (ExpertCachePolicy pol : {ExpertCachePolicy::Legacy, ExpertCachePolicy::Phase, ExpertCachePolicy::Cost}) {
        CachePolicyState st{};
        st.init(L, E, D, init_loc, dev_slots, prot, priors);
        if (!st.check_invariants()) {
            std::fprintf(stderr, "p25 init invariant fail pol=%u\n", static_cast<unsigned>(pol));
            ok = false;
        }
        std::vector<bool> dev_free(D, true);
        bool injected_fail = false;
        for (std::uint32_t step = 0u; step < 80u; ++step) {
            const bool is_pf = (step < 10u);
            const std::uint32_t toks = is_pf ? 2048u : 1u;
            for (std::uint32_t l = 0u; l < L; ++l) {
                st.on_step_start(l, is_pf, pol);
                const std::uint32_t hot_cpu = is_pf ? 7u : (9u + (step / 20u));
                std::vector<std::uint32_t> cands;
                for (std::uint32_t r = 0u; r < (is_pf ? 16u : 4u); ++r) {
                    const std::uint32_t e = (r == 0u) ? hot_cpu : (r % 3u == 0u ? (10u + (step % 4u)) : (r % 6u));
                    st.record_route(l, e, is_pf, !is_pf && (step % 2u == 0u), toks, pol);
                    if (st.expert_loc[l][e].device_slot < 0) cands.push_back(e);
                }
                const auto dec = st.select_promote(l, is_pf, cands, dev_free, 13000000u, pol);
                if (dec.valid) {
                    st.reserve_promote(l, dec, 13000000u);
                    if (st.expert_loc[l][dec.new_expert].device_slot >= 0 ||
                        st.expert_promoting[l][dec.new_expert] != 1u) {
                        std::fprintf(stderr, "p25 pre-publish invariant fail\n");
                        ok = false;
                    }
                    if (!injected_fail) {
                        st.fail_promote(dec.dev, l, dec.slot, dec.new_expert, dec.victim_expert);
                        injected_fail = true;
                    } else {
                        st.complete_promote(dec.dev, l, dec.slot, dec.new_expert, 13000000u, 800.0);
                    }
                }
                if (!st.check_invariants()) {
                    std::fprintf(stderr, "p25 step invariant fail pol=%u step=%u l=%u\n",
                                 static_cast<unsigned>(pol), step, l);
                    ok = false;
                }
            }
        }
        if (st.stats.promotes_fail == 0u && pol == ExpertCachePolicy::Legacy) {
            std::fprintf(stderr, "p25 expected fail rollback coverage pol=%u\n", static_cast<unsigned>(pol));
            ok = false;
        }
        {
            const std::uint32_t vic = st.slot_expert[0][0][1];
            if (vic != CachePolicyState::kEmptySlot) {
                PromoteDecision fdec{true, 0u, 1u, vic, 15u, 100.0};
                st.reserve_promote(0u, fdec, 13000000u);
                st.fail_promote(0u, 0u, 1u, 15u, vic);
                if (!st.check_invariants() || st.expert_loc[0][vic].device_slot != 0 ||
                    st.expert_promoting[0][15] != 0u) {
                    std::fprintf(stderr, "p25 explicit rollback fail pol=%u\n", static_cast<unsigned>(pol));
                    ok = false;
                }
            }
        }
        st.reset_stats();
        if (st.stats.promotes_req != 0u || !st.check_invariants()) {
            std::fprintf(stderr, "p25 reset_stats invariant fail\n");
            ok = false;
        }
    }

    {
        CachePolicyState st{};
        st.init(1u, E, D, init_loc, dev_slots, prot, priors);
        st.on_step_start(0u, true, ExpertCachePolicy::Phase);
        st.record_route(0u, 12u, true, false, 2048u, ExpertCachePolicy::Phase);
        if (st.score_pf[0][12] > 0.01f || st.score_gen[0][12] != 0.0f) {
            std::fprintf(stderr, "p25 phase normalization fail pf=%.6f gen=%.6f\n",
                         st.score_pf[0][12], st.score_gen[0][12]);
            ok = false;
        }
    }

    {
        CachePolicyState st{};
        st.init(1u, E, D, init_loc, dev_slots, prot, priors);
        st.est_xfer_us = 10000.0;
        st.est_cpu_save_us = 50.0;
        st.on_step_start(0u, false, ExpertCachePolicy::Cost);
        st.record_route(0u, 12u, false, false, 1u, ExpertCachePolicy::Cost);
        std::vector<bool> dev_free(D, true);
        const auto dec = st.select_promote(0u, false, {12u}, dev_free, 13000000u, ExpertCachePolicy::Cost);
        if (dec.valid) {
            std::fprintf(stderr, "p25 cost gate failed to suppress negative-gain swap\n");
            ok = false;
        }
    }

    {
        CachePolicyState st{};
        st.init(1u, E, D, init_loc, dev_slots, prot, priors);
        st.est_xfer_us = 200.0;
        st.est_cpu_save_us = 500.0;
        st.score_gen[0][1] = 10.0f;
        st.score_gen[0][3] = 10.0f;
        st.score_gen[0][5] = 10.0f;
        st.score_gen[0][1] = 0.0f;
        st.step_clock = 20u;
        st.record_route(0u, 12u, false, false, 1u, ExpertCachePolicy::Cost);
        st.score_gen[0][12] = 5.0f;
        std::vector<bool> dev_free(D, true);
        const auto dec = st.select_promote(0u, false, {12u}, dev_free, 13000000u, ExpertCachePolicy::Cost);
        if (!dec.valid || dec.dev != 0u || dec.victim_expert != 1u) {
            std::fprintf(stderr, "p25 cost cross-gpu pick fail valid=%d dev=%zu vic=%u\n",
                         dec.valid ? 1 : 0, dec.dev, dec.victim_expert);
            ok = false;
        }
    }

    std::fprintf(stderr, "p25_cache_policy_invariants: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_p30_cache_policy_auto() {
    bool ok = true;
    constexpr std::uint32_t L = 2u;
    constexpr std::uint32_t E = 16u;
    constexpr std::size_t D = 2u;
    std::vector<std::vector<ExpertLocation>> init_loc(L, std::vector<ExpertLocation>(E, {-1, 0u}));
    std::vector<std::vector<std::size_t>> dev_slots(L, std::vector<std::size_t>(D, 2u));
    std::vector<std::vector<std::size_t>> prot(L, std::vector<std::size_t>(D, 1u));
    std::vector<std::vector<float>> priors(L, std::vector<float>(E, 0.0f));
    for (std::uint32_t l = 0u; l < L; ++l) {
        for (std::size_t d = 0u; d < D; ++d) {
            for (std::uint32_t s = 0u; s < 2u; ++s) {
                const std::uint32_t e = static_cast<std::uint32_t>(d * 2u + s);
                init_loc[l][e] = ExpertLocation{static_cast<std::int32_t>(d), s};
                priors[l][e] = (s == 0u) ? 0.5f : 0.01f;
            }
        }
    }

    CachePolicyState st{};
    st.init(L, E, D, init_loc, dev_slots, prot, priors);
    st.configure_policy(ExpertCachePolicy::Auto);
    if (st.active_policy() != ExpertCachePolicy::Legacy || !st.track_both) {
        std::fprintf(stderr, "p30 init auto failed\n");
        ok = false;
    }
    st.begin_request(256u);
    st.on_step_start(0u, false, st.active_policy());
    if (st.step_clock != 1u || st.gen_clock != 1u) {
        std::fprintf(stderr, "p30 step_clock/gen_clock bad step=%llu gen=%llu\n",
                     static_cast<unsigned long long>(st.step_clock),
                     static_cast<unsigned long long>(st.gen_clock));
        ok = false;
    }
    st.record_route(0u, 10u, false, false, 1u, st.active_policy());
    if (st.expert_score[0][10] <= 0.0f || st.score_gen[0][10] <= 0.0f) {
        std::fprintf(stderr, "p30 dual tracking failed\n");
        ok = false;
    }

    st.stats.promotes_done = 500u;
    st.stats.unused_evictions = 90u;
    st.stats.re_promotions = 140u;
    st.end_request(700u, 300u, 256u);
    st.reset_stats();
    st.begin_request(256u);
    if (st.active_policy() != ExpertCachePolicy::Cost || st.auto_stats.switches != 1u) {
        std::fprintf(stderr, "p30 churn switch to cost failed eff=%u sw=%llu\n",
                     static_cast<unsigned>(st.active_policy()),
                     static_cast<unsigned long long>(st.auto_stats.switches));
        ok = false;
    }
    st.begin_request(65536u);
    if (st.active_policy() != ExpertCachePolicy::Legacy || st.auto_stats.switches != 2u) {
        std::fprintf(stderr, "p30 long prefill switch to legacy failed\n");
        ok = false;
    }
    if (!st.check_invariants()) {
        std::fprintf(stderr, "p30 invariants failed\n");
        ok = false;
    }
    std::fprintf(stderr, "p30_cache_policy_auto: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_p31_spec_policy() {
    bool ok = true;
    SpecPolicyState st{};
    st.init(SpecPolicy::Auto, true, true);
    if (st.mode != SpecMode::DsparkNgram || !st.use_dspark() || !st.use_ngram()) {
        std::fprintf(stderr, "p31 init failed\n");
        ok = false;
    }
    for (int i = 0; i < 6; ++i) {
        st.on_round_done(SpecRoundObs{st.mode, 50.0, 2u, false, false, 0u, 0u, 4u, 1u});
    }
    if (st.mode != SpecMode::DsparkNgram || st.stats.switches != 0u) {
        std::fprintf(stderr, "p31 short warmup should not switch\n");
        ok = false;
    }
    for (int i = 0; i < 6; ++i) {
        st.on_round_done(SpecRoundObs{st.mode, 50.0, 2u, false, false, 0u, 0u, 4u, 1u});
    }
    if (st.mode != SpecMode::DsparkOnly || st.use_ngram()) {
        std::fprintf(stderr, "p31 ng_idle should switch to DsparkOnly got=%s\n", spec_mode_name(st.mode));
        ok = false;
    }
    for (int i = 0; i < 12; ++i) {
        st.on_round_done(SpecRoundObs{st.mode, 50.0, 1u, false, false, 0u, 0u, 4u, 0u});
    }
    if (st.mode != SpecMode::PauseSingle || !st.is_paused()) {
        std::fprintf(stderr, "p31 ds_zero_acc should pause got=%s\n", spec_mode_name(st.mode));
        ok = false;
    }
    for (int i = 0; i < 16; ++i) {
        st.on_round_done(SpecRoundObs{st.mode, 30.0, 1u, false, false, 0u, 0u, 0u, 0u});
    }
    if (st.mode != SpecMode::DsparkNgram || st.stats.ds_probes == 0u) {
        std::fprintf(stderr, "p31 pause_reprobe failed got=%s\n", spec_mode_name(st.mode));
        ok = false;
    }
    for (int i = 0; i < 12; ++i) {
        st.on_round_done(SpecRoundObs{st.mode, 50.0, 2u, false, false, 0u, 0u, 4u, 1u});
    }
    if (st.mode != SpecMode::DsparkOnly) {
        std::fprintf(stderr, "p31 re-enter DsparkOnly failed got=%s\n", spec_mode_name(st.mode));
        ok = false;
    }
    for (int i = 0; i < 36; ++i) {
        st.on_round_done(SpecRoundObs{st.mode, 50.0, 2u, false, false, 0u, 0u, 4u, 1u});
    }
    if (st.mode != SpecMode::DsparkNgram || st.stats.ng_probes == 0u) {
        std::fprintf(stderr, "p31 ng_reprobe failed got=%s\n", spec_mode_name(st.mode));
        ok = false;
    }

    st.init(SpecPolicy::Auto, true, false);
    st.switch_to(SpecMode::DsparkNgram, "force_ng");
    if (st.mode != SpecMode::DsparkOnly || st.use_ngram()) {
        std::fprintf(stderr, "p31 hard no_ngram violated\n");
        ok = false;
    }
    st.init(SpecPolicy::Auto, false, true);
    st.switch_to(SpecMode::DsparkOnly, "force_ds");
    if (st.mode != SpecMode::NgramOnly || st.use_dspark()) {
        std::fprintf(stderr, "p31 hard no_dspark violated\n");
        ok = false;
    }
    st.init(SpecPolicy::Single, true, true);
    if (!st.is_paused() || st.use_dspark() || st.use_ngram()) {
        std::fprintf(stderr, "p31 single control failed\n");
        ok = false;
    }
    st.init(SpecPolicy::Auto, true, true);
    st.has_spec_sample = true;
    st.last_spec_ms_per_tok = 40.0;
    st.on_round_done(SpecRoundObs{st.mode, 500.0, 2u, false, false, 0u, 0u, 4u, 1u}, true);
    if (st.stats.graph_excluded_rounds != 1u || st.win_rounds != 0u) {
        std::fprintf(stderr, "p33 graph exclusion failed\n");
        ok = false;
    }
    st.on_cache_policy_changed("churn");
    if (st.has_spec_sample || st.stats.coord_resets != 1u || st.rounds_in_mode != 0u) {
        std::fprintf(stderr, "p33 coord reset failed\n");
        ok = false;
    }
    std::fprintf(stderr, "p31_spec_policy: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_p36_index_prefill_wmma_parity() {
    bool ok = true;
    constexpr std::uint32_t H = 32u;
    constexpr std::uint32_t D = 128u;
    constexpr std::uint32_t cand_blk = 8u;
    hipStream_t strm = nullptr;
    if (hipStreamCreate(&strm) != hipSuccess) return 1;
    std::mt19937 rng(3636u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto run_case = [&](std::uint32_t tokens, std::uint32_t clen, std::uint32_t ratio,
                        bool is_fp4, bool use_cand, bool unaligned_k) {
        const std::uint32_t start_pos = (clen > 0u) ? (clen * ratio - 1u) : 0u;
        const std::uint32_t max_clen = std::max(clen, 1u);
        const std::uint32_t n_blk = (max_clen + cand_blk - 1u) / cand_blk;
        const std::uint32_t stride = std::max(1u, (n_blk + 31u) >> 5);
        const std::uint32_t k_rb = v41_idx_k_row_bytes(D);

        std::vector<std::uint16_t> hq(static_cast<std::size_t>(tokens) * H * D);
        std::vector<std::uint16_t> hw(static_cast<std::size_t>(tokens) * H);
        std::vector<std::uint16_t> hk(static_cast<std::size_t>(max_clen) * D);
        std::vector<std::uint32_t> hc(static_cast<std::size_t>(tokens) * stride, 0xFFFFFFFFu);
        for (auto& v : hq) v = f32_to_bf16(dist(rng));
        for (auto& v : hw) v = f32_to_bf16(dist(rng));
        for (auto& v : hk) v = f32_to_bf16(dist(rng));
        if (use_cand) {
            for (std::uint32_t t = 0u; t < tokens; ++t) {
                for (std::uint32_t w = 0u; w < stride; ++w) {
                    hc[static_cast<std::size_t>(t) * stride + w] = (w & 1u) ? 0x0F0F0F0Fu : 0xAAAA5555u;
                }
            }
        }
        std::uint16_t *dq = nullptr, *dw = nullptr, *dk16 = nullptr;
        std::uint8_t* dk4 = nullptr;
        std::uint32_t* dc = nullptr;
        float *ds0 = nullptr, *ds1 = nullptr;
        std::int32_t *di0 = nullptr, *di1 = nullptr;
        const std::size_t out_n = static_cast<std::size_t>(tokens) * max_clen;
        (void)hipMalloc(&dq, hq.size() * 2u);
        (void)hipMalloc(&dw, hw.size() * 2u);
        (void)hipMalloc(&dk16, hk.size() * 2u + 16u);
        (void)hipMalloc(&dc, hc.size() * 4u);
        (void)hipMalloc(&ds0, out_n * 4u);
        (void)hipMalloc(&ds1, out_n * 4u);
        (void)hipMemset(ds0, 0x7f, out_n * 4u);
        (void)hipMemset(ds1, 0x7f, out_n * 4u);
        (void)hipMemcpy(dq, hq.data(), hq.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dw, hw.data(), hw.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dk16, hk.data(), hk.size() * 2u, hipMemcpyHostToDevice);
        (void)hipMemcpy(dc, hc.data(), hc.size() * 4u, hipMemcpyHostToDevice);
        const void* kptr = unaligned_k ? static_cast<const void*>(reinterpret_cast<const std::uint8_t*>(dk16) + 2u)
                                       : static_cast<const void*>(dk16);
        if (is_fp4) {
            (void)hipMalloc(&dk4, static_cast<std::size_t>(max_clen) * k_rb + 16u);
            auto stq = launch_kv_quant_fp4_pack(dk16, dk4, max_clen, D, k_rb, 32u, false, strm);
            if (!stq.ok()) ok = false;
            kptr = unaligned_k ? static_cast<const void*>(dk4 + 1u) : static_cast<const void*>(dk4);
        }
        auto st0 = launch_index_score(dq, kptr, is_fp4, k_rb, dw, use_cand ? dc : nullptr, cand_blk, stride,
                                      ds0, tokens, start_pos, ratio, clen, H, D, strm, nullptr, true, false, false);
        auto st1 = launch_index_score(dq, kptr, is_fp4, k_rb, dw, use_cand ? dc : nullptr, cand_blk, stride,
                                      ds1, tokens, start_pos, ratio, clen, H, D, strm, nullptr, true, false, true);
        if (!st0.ok() || !st1.ok()) {
            std::fprintf(stderr, "p36 launch fail tok=%u clen=%u\n", tokens, clen);
            ok = false;
        }
        const std::uint32_t k_out = std::min(512u, clen);
        if (clen > 0u) {
            (void)hipMalloc(&di0, static_cast<std::size_t>(tokens) * k_out * 4u);
            (void)hipMalloc(&di1, static_cast<std::size_t>(tokens) * k_out * 4u);
            if (!launch_index_topk(ds0, di0, tokens, start_pos, ratio, clen, k_out, 128u, strm, nullptr, true).ok() ||
                !launch_index_topk(ds1, di1, tokens, start_pos, ratio, clen, k_out, 128u, strm, nullptr, true).ok()) {
                ok = false;
            }
        }
        (void)hipStreamSynchronize(strm);
        if (clen > 0u) {
            const std::size_t chk_n = static_cast<std::size_t>(tokens) * clen;
            std::vector<float> s0(chk_n), s1(chk_n);
            (void)hipMemcpy(s0.data(), ds0, chk_n * 4u, hipMemcpyDeviceToHost);
            (void)hipMemcpy(s1.data(), ds1, chk_n * 4u, hipMemcpyDeviceToHost);
            double diff2 = 0.0, ref2 = 0.0;
            for (std::size_t i = 0u; i < chk_n; ++i) {
                if (std::isinf(s0[i]) != std::isinf(s1[i])) {
                    std::fprintf(stderr, "p36 mask mismatch tok=%u clen=%u fp4=%d cand=%d i=%zu\n",
                                 tokens, clen, is_fp4 ? 1 : 0, use_cand ? 1 : 0, i);
                    ok = false;
                    break;
                }
                if (std::isinf(s0[i])) continue;
                const double d = static_cast<double>(s0[i]) - static_cast<double>(s1[i]);
                diff2 += d * d;
                ref2 += static_cast<double>(s0[i]) * static_cast<double>(s0[i]);
            }
            const double rel_l2 = (ref2 > 0.0) ? std::sqrt(diff2 / ref2) : 0.0;
            if (rel_l2 > 1e-4) {
                std::fprintf(stderr, "p36 score rel_l2=%.6g tok=%u clen=%u fp4=%d cand=%d\n",
                             rel_l2, tokens, clen, is_fp4 ? 1 : 0, use_cand ? 1 : 0);
                ok = false;
            }
        }
        (void)hipFree(dq);
        (void)hipFree(dw);
        (void)hipFree(dk16);
        if (dk4) (void)hipFree(dk4);
        (void)hipFree(dc);
        (void)hipFree(ds0);
        (void)hipFree(ds1);
        if (di0) (void)hipFree(di0);
        if (di1) (void)hipFree(di1);
    };

    for (std::uint32_t tok : {1u, 7u, 8u, 9u, 12u, 15u, 16u, 17u, 31u, 32u, 33u}) {
        run_case(tok, 513u, 1u, true, true, false);
    }
    for (std::uint32_t clen : {0u, 1u, 511u, 512u, 513u}) {
        run_case(12u, clen, 2u, true, false, false);
        run_case(9u, clen, 1u, false, true, false);
    }
    run_case(12u, 513u, 1u, true, false, true);
    (void)hipStreamDestroy(strm);
    std::fprintf(stderr, "p36_index_prefill_wmma_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    if (test_cpu_mxfp4_moe() != 0) return 1;
    if (test_config_and_engram_nvme() != 0) return 1;
    if (test_prefix_cache() != 0) return 1;
    if (test_online_ngram() != 0) return 1;
    if (test_expert_profile_and_keep_map() != 0) return 1;
    if (test_cpu_add_f32_inplace() != 0) return 1;
    if (test_mxfp4_wmma_parity() != 0) return 1;
    if (test_fp8_wmma_tiled_parity() != 0) return 1;
    if (test_bf16_wmma_tiled_parity() != 0) return 1;
    if (test_index_score_and_topk_parity() != 0) return 1;
    if (test_sparse_attn_v41_wmma_parity() != 0) return 1;
    if (test_mhc_mix_prefill_and_fused_post() != 0) return 1;
    if (test_act_quant_and_cpu_bf16_merge() != 0) return 1;
    if (test_gpu_argmax_and_gather_from_ptr() != 0) return 1;
    if (test_expert_profile_alpha_and_validation() != 0) return 1;
    if (test_dspark_expert_order_and_validation() != 0) return 1;
    if (test_mxfp4_grouped_small_parity() != 0) return 1;
    if (test_mxfp4_cpu_gpu_stage_parity() != 0) return 1;
    if (test_p14_p15_highprec_and_q85_parity() != 0) return 1;
    if (test_p18_q85_wmma_parity() != 0) return 1;
    if (test_p20_prefix_cache_paged() != 0) return 1;
    if (test_p21_sparse_opt_parity() != 0) return 1;
    if (test_p22_sampling_opt_parity() != 0) return 1;
    if (test_p23_index_small_opt_parity() != 0) return 1;
    if (test_p24_attn_kv_share_parity() != 0) return 1;
    if (test_p25_cache_policy_invariants() != 0) return 1;
    if (test_p30_cache_policy_auto() != 0) return 1;
    if (test_p31_spec_policy() != 0) return 1;
    if (test_p36_index_prefill_wmma_parity() != 0) return 1;
    return 0;
}
