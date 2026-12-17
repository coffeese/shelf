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

            std::vector<float> o1(static_cast<std::size_t>(tc_toks) * kH, 0.0f);
            std::vector<float> o8(static_cast<std::size_t>(tc_toks) * kH, 0.0f);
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

    std::filesystem::remove_all(dir);
    return 0;
}

}

int main() {
    if (test_cpu_mxfp4_moe() != 0) return 1;
    if (test_config_and_engram_nvme() != 0) return 1;
    if (test_prefix_cache() != 0) return 1;
    if (test_online_ngram() != 0) return 1;
    if (test_expert_profile_and_keep_map() != 0) return 1;
    return 0;
}
