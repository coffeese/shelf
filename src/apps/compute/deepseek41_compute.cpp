#include <shelf/io/token_ids.h>
#include <shelf/models/deepseek41/checkpoint.h>
#include <shelf/models/deepseek41/cli.h>
#include <shelf/models/deepseek41/executor.h>

#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace shelf::deepseek41 {
namespace {

bool parse_u32(std::string_view s, std::uint32_t& out) {
    const auto res = std::from_chars(s.data(), s.data() + s.size(), out);
    return res.ec == std::errc{} && res.ptr == s.data() + s.size();
}

bool parse_int_list(std::string_view s, std::vector<int>& out) {
    out.clear();
    while (!s.empty()) {
        const std::size_t comma = s.find(',');
        const std::string_view part = (comma == std::string_view::npos) ? s : s.substr(0, comma);
        int v = 0;
        const auto res = std::from_chars(part.data(), part.data() + part.size(), v);
        if (res.ec != std::errc{} || res.ptr != part.data() + part.size() || v < 0) {
            return false;
        }
        out.push_back(v);
        if (comma == std::string_view::npos) break;
        s.remove_prefix(comma + 1u);
    }
    return !out.empty();
}

bool parse_u32_list(std::string_view s, std::vector<std::uint32_t>& out) {
    out.clear();
    while (!s.empty()) {
        const std::size_t comma = s.find(',');
        const std::string_view part = (comma == std::string_view::npos) ? s : s.substr(0, comma);
        std::uint32_t v = 0;
        if (!parse_u32(part, v)) return false;
        out.push_back(v);
        if (comma == std::string_view::npos) break;
        s.remove_prefix(comma + 1u);
    }
    return !out.empty();
}

void print_usage(FILE* fp) {
    std::fprintf(
        fp,
        "usage: shelf-compute deepseek41 [generate|serve] --model-dir DIR [options]\n"
        "options:\n"
        "  --serve-stdio\n"
        "  --input-ids-file FILE\n"
        "  --device 0[,1,...]\n"
        "  --gpu-experts N[,M,...]\n"
        "  --max-new-tokens N (default 32)\n"
        "  --max-seq-len N|auto (default 4096, serve auto=131072)\n"
        "  --max-prefill-tokens N / --prefill-chunk N (default 512, serve default 1024)\n"
        "  --kv-cache-dtype auto|v41|bf16 (default v41)\n"
        "  --cpu-threads N (default 32)\n"
        "  --max-layers N (default all)\n"
        "  --engram-token-map FILE\n"
        "  --engram-scale-cache off|ram (default off)\n"
        "  --no-engram\n"
        "  --expert-profile FILE\n"
        "  --expert-profile-alpha F (optional decode weight 0..1)\n"
        "  --expert-keep-map FILE\n"
        "  --gpu-protect-ratio F (default 0.333)\n"
        "  --dump-expert-profile FILE\n"
        "  --no-dynamic-cache\n"
        "  --no-hip-graph\n"
        "  --no-dspark\n"
        "  --dspark-drafts N\n"
        "  --dspark-conf-threshold F\n"
        "  --dspark-gpu-experts N\n"
        "  --dspark-expert-profile FILE\n"
        "  --dump-dspark-profile FILE\n"
        "  --dspark-head-trim 0|1 (default 0)\n"
        "  --dspark-adaptive 0|1 (default 0)\n"
        "  --gpu-argmax 0|1|2 (default 0)\n"
        "  --gpu-moe-small-mode 0|1|2 (default 0)\n"
        "  --gpu-moe-highprec 0|1|2|3|4|5 (default 0)\n"
        "  --gpu-moe-decode 0|4|5 (default inherit highprec)\n"
        "  --gpu-moe-verify 0|4|5 (default inherit highprec)\n"
        "  --gpu-moe-q85-prefill 0|1|2 (default 0)\n"
        "  --verify-async-d2h 0|1 (default 0)\n"
        "  --peer-sync-mode 0|1|2|3 (default 0)\n"
        "  --lm-head-int8 0|1 (default 1)\n"
        "  --embed-on-host 0|1 (default 1)\n"
        "  --stream-prefill 0|1 (default 1)\n"
        "  --prefix-cache 0|1 (default 1)\n"
        "  --prefix-cache-mode 0|1 (default 0)\n"
        "  --sparse-opt 0|1 (default 0)\n"
        "  --sampling-opt 0|1 (default 0)\n"
        "  --index-small-opt 0|1 (default 0)\n"
        "  --index-prefill-wmma 0|1 (default 0)\n"
        "  --host-expert-advise off|seq|willneed (default off)\n"
        "  --host-expert-willneed-mib M (default 4096)\n"
        "  --attn-kv-share 0|1 (default 0)\n"
        "  --expert-cache-policy legacy|phase|cost|auto (default legacy)\n"
        "  --spec-policy fixed|auto|single (default fixed)\n"
        "  --policy-coordination 0|1 (default 0)\n"
        "  --expert-vram-margin-mib M (default 0)\n"
        "  --hip-graph-ext 0|1 (default 0)\n"
        "  --cpu-moe-pin seq|l3 (default seq)\n"
        "  --cpu-moe-thp 0|1 (default 0)\n"
        "  --prefix-cache-checkpoints N|auto (default auto)\n"
        "  --ngram / --no-ngram (default on)\n"
        "  --ngram-drafts N (default 7)\n"
        "  --ngram-min-match N\n"
        "  --dump-logits FILE\n"
        "  --eval-nll-json FILE\n"
        "  --eval-nll-out FILE\n"
        "  --eval-nll-tail-mode prefill|decode|verify\n"
        "  --eval-nll-prefix-tokens N\n"
        "  --eval-nll-verify-width N (default 4)\n"
        "  --profile\n");
}

using Json = nlohmann::json;

void emit_json(const Json& value) {
    const std::string line = value.dump();
    if (std::fwrite(line.data(), 1, line.size(), stdout) != line.size() ||
        std::fputc('\n', stdout) == EOF || std::fflush(stdout) != 0) {
        std::perror("deepseek41 serve stdout");
    }
}

void emit_error(std::int64_t request_id, const char* code, const std::string& message) {
    Json ev = {{"event", "error"}, {"message", message}};
    if (request_id >= 0) ev["request_id"] = request_id;
    if (code != nullptr && code[0] != '\0') ev["code"] = code;
    emit_json(ev);
}

void emit_stats(const Executor& exec, bool active) {
    const std::uint32_t cap = exec.max_seq_len();
    const std::uint32_t used = active ? 1u : 0u;
    const std::uint32_t free_pages = active ? 0u : 1u;
    emit_json(Json{
        {"event", "stats"},
        {"max_concurrent_requests", 1},
        {"active_requests", used},
        {"queued_requests", 0},
        {"kv",
         {{"page_tokens", cap},
          {"total_pages", 1},
          {"used_pages", used},
          {"free_pages", free_pages},
          {"capacity_tokens", cap},
          {"free_tokens", active ? 0u : cap},
          {"active_requests", used},
          {"queued_requests", 0},
          {"banker_safe", true},
          {"overcommit_pages", 0}}},
        {"deepseek41",
         {{"gpu_expert_routes", exec.total_gpu_expert_routes()},
          {"cpu_expert_routes", exec.total_cpu_expert_routes()},
          {"cache_promotes", exec.total_cache_promotes()}}},
    });
}

struct StdinLineReader {
    std::string pending;
    std::deque<std::string> ready;
    bool eof = false;

    void poll_read(bool block) {
        while (!eof) {
            if (!ready.empty() && !block) return;
            pollfd pfd{STDIN_FILENO, POLLIN, 0};
            const int rc = ::poll(&pfd, 1, block && ready.empty() ? -1 : 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                eof = true;
                return;
            }
            if (rc == 0) return;
            if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0) return;
            char buf[16384];
            const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return;
                eof = true;
                return;
            }
            if (n == 0) {
                eof = true;
                if (!pending.empty()) {
                    if (pending.back() == '\r') pending.pop_back();
                    if (!pending.empty()) ready.push_back(std::move(pending));
                    pending.clear();
                }
                return;
            }
            pending.append(buf, static_cast<std::size_t>(n));
            std::size_t nl = 0;
            while ((nl = pending.find('\n')) != std::string::npos) {
                std::string line = pending.substr(0, nl);
                pending.erase(0, nl + 1u);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) ready.push_back(std::move(line));
            }
            if (!ready.empty()) return;
            block = false;
        }
    }

    bool take(std::string& out) {
        if (ready.empty()) return false;
        out = std::move(ready.front());
        ready.pop_front();
        return true;
    }
};

bool parse_sampling_fields(const Json& req, std::uint32_t vocab_size, SamplingParams& out,
                           std::string& err) {
    if (req.value("grammar", false)) {
        err = "deepseek41 does not support grammar constrained decoding";
        return false;
    }
    if (req.contains("prefix_cache_checkpoint_position")) {
        const auto& cp = req.at("prefix_cache_checkpoint_position");
        if (!cp.is_number_integer() || cp.get<std::int64_t>() != 0) {
            err = "prefix_cache_checkpoint_position must be 0";
            return false;
        }
    }

    out = SamplingParams{};
    out.temperature = req.value("temperature", 0.0f);
    out.top_p = req.value("top_p", 1.0f);
    out.min_p = req.value("min_p", 0.0f);
    const std::int64_t top_k_raw = req.value("top_k", static_cast<std::int64_t>(0));
    out.presence_penalty = req.value("presence_penalty", 0.0f);
    out.seed = req.value("seed", static_cast<std::uint64_t>(0));
    out.ignore_eos = req.value("ignore_eos", false);

    if (!std::isfinite(out.temperature) || out.temperature < 0.0f) {
        err = "temperature must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(out.top_p) || out.top_p <= 0.0f || out.top_p > 1.0f) {
        err = "top_p must be in (0, 1]";
        return false;
    }
    if (!std::isfinite(out.min_p) || out.min_p < 0.0f || out.min_p > 1.0f) {
        err = "min_p must be in [0, 1]";
        return false;
    }
    if (top_k_raw < 0) {
        err = "top_k must be >= 0";
        return false;
    }
    out.top_k = static_cast<std::uint32_t>(top_k_raw);
    if (!std::isfinite(out.presence_penalty) || std::fabs(out.presence_penalty) > 2.0f) {
        err = "presence_penalty must be in [-2, 2]";
        return false;
    }

    if (req.contains("reasoning_budget_tokens") && !req.at("reasoning_budget_tokens").is_null()) {
        const std::int64_t rb = req.at("reasoning_budget_tokens").get<std::int64_t>();
        if (rb < 0) {
            err = "reasoning_budget_tokens must be >= 0";
            return false;
        }
        out.reasoning_budget_tokens = static_cast<std::uint32_t>(rb);
    }
    if (req.contains("reasoning_open_token") && !req.at("reasoning_open_token").is_null()) {
        out.reasoning_open_token = req.at("reasoning_open_token").get<std::int32_t>();
    }
    if (req.contains("reasoning_close_token") && !req.at("reasoning_close_token").is_null()) {
        out.reasoning_close_token = req.at("reasoning_close_token").get<std::int32_t>();
    }
    if (req.contains("reasoning_soft_close_tokens") && !req.at("reasoning_soft_close_tokens").is_null()) {
        const auto& arr = req.at("reasoning_soft_close_tokens");
        if (!arr.is_array()) {
            err = "reasoning_soft_close_tokens must be an array";
            return false;
        }
        out.reasoning_soft_close_tokens.reserve(arr.size());
        for (const auto& item : arr) {
            const std::int64_t tid = item.get<std::int64_t>();
            if (tid < 0 || static_cast<std::uint64_t>(tid) >= vocab_size) {
                err = "reasoning_soft_close_tokens entry out of range";
                return false;
            }
            out.reasoning_soft_close_tokens.push_back(static_cast<std::uint32_t>(tid));
        }
    }
    if (req.contains("post_thinking") && !req.at("post_thinking").is_null()) {
        const auto& pt = req.at("post_thinking");
        if (!pt.is_object()) {
            err = "post_thinking must be an object";
            return false;
        }
        out.has_post_thinking = true;
        out.post_temperature = pt.value("temperature", out.temperature);
        out.post_top_p = pt.value("top_p", out.top_p);
        out.post_min_p = pt.value("min_p", out.min_p);
        const std::int64_t ptk = pt.value("top_k", static_cast<std::int64_t>(out.top_k));
        out.post_presence_penalty = pt.value("presence_penalty", out.presence_penalty);
        if (!std::isfinite(out.post_temperature) || out.post_temperature < 0.0f ||
            !std::isfinite(out.post_top_p) || out.post_top_p <= 0.0f || out.post_top_p > 1.0f ||
            !std::isfinite(out.post_min_p) || out.post_min_p < 0.0f || out.post_min_p > 1.0f ||
            ptk < 0 || !std::isfinite(out.post_presence_penalty) ||
            std::fabs(out.post_presence_penalty) > 2.0f) {
            err = "invalid post_thinking sampling fields";
            return false;
        }
        out.post_top_k = static_cast<std::uint32_t>(ptk);
    }
    return true;
}

int run_serve_stdio(Executor& exec, const Checkpoint& ckpt, bool prefix_cache_auto) {
    const auto prior_sigpipe = std::signal(SIGPIPE, SIG_IGN);
    std::fprintf(stderr, "SHELF_SERVE_READY\n");
    std::fflush(stderr);

    const std::uint32_t vocab_size = ckpt.config().vocab_size;
    StdinLineReader reader{};
    bool stopping = false;

    auto handle_control = [&](const Json& req, std::int64_t active_id, bool& cancel_active) -> bool {
        if (!req.is_object() || !req.contains("op") || !req.at("op").is_string()) {
            return false;
        }
        const std::string op = req.at("op").get<std::string>();
        if (op == "ping") {
            emit_json(Json{
                {"event", "pong"},
                {"protocol_version", 1},
                {"capabilities",
                 {{"prefix_cache", exec.prefix_cache_enabled()},
                  {"prefix_cache_checkpoints", exec.prefix_cache_max_checkpoints()},
                  {"prefix_cache_checkpoints_auto", prefix_cache_auto},
                  {"prefix_cache_policy", "lru"},
                  {"prefix_cache_host_bytes", exec.prefix_cache_max_bytes()},
                  {"max_seq_len", exec.max_seq_len()},
                  {"batch_frames", false}}},
            });
            return true;
        }
        if (op == "stats") {
            emit_stats(exec, active_id >= 0);
            return true;
        }
        if (op == "shutdown") {
            stopping = true;
            cancel_active = true;
            emit_json(Json{{"event", "shutdown"}});
            return true;
        }
        if (op == "cancel") {
            if (active_id >= 0 && req.contains("request_id") &&
                req.at("request_id").is_number_integer() &&
                req.at("request_id").get<std::int64_t>() == active_id) {
                cancel_active = true;
            }
            return true;
        }
        return false;
    };

    while (!stopping && !std::ferror(stdout)) {
        reader.poll_read(true);
        std::string line;
        if (!reader.take(line)) {
            if (reader.eof) break;
            continue;
        }

        std::int64_t req_id = -1;
        try {
            const Json req = Json::parse(line);
            bool dummy_cancel = false;
            if (handle_control(req, -1, dummy_cancel)) {
                continue;
            }
            if (!req.is_object() || req.value("op", std::string{}) != "generate") {
                emit_error(-1, "invalid_argument", "unsupported op");
                continue;
            }
            if (!req.contains("request_id") || !req.at("request_id").is_number_integer()) {
                emit_error(-1, "invalid_argument", "missing or invalid request_id");
                continue;
            }
            req_id = req.at("request_id").get<std::int64_t>();
            if (!req.contains("input_ids") || !req.at("input_ids").is_array()) {
                emit_error(req_id, "invalid_argument", "input_ids must be an array");
                continue;
            }
            const auto& raw_ids = req.at("input_ids");
            if (raw_ids.empty()) {
                emit_error(req_id, "invalid_argument", "input_ids must not be empty");
                continue;
            }
            std::vector<std::uint32_t> prompt_ids;
            prompt_ids.reserve(raw_ids.size());
            bool bad_tok = false;
            for (const auto& item : raw_ids) {
                if (!item.is_number_integer()) {
                    bad_tok = true;
                    break;
                }
                const std::int64_t tid = item.get<std::int64_t>();
                if (tid < 0 || static_cast<std::uint64_t>(tid) >= vocab_size) {
                    bad_tok = true;
                    break;
                }
                prompt_ids.push_back(static_cast<std::uint32_t>(tid));
            }
            if (bad_tok) {
                emit_error(req_id, "invalid_argument", "token id out of range");
                continue;
            }
            if (!req.contains("max_new_tokens") || !req.at("max_new_tokens").is_number_integer()) {
                emit_error(req_id, "invalid_argument", "max_new_tokens must be an integer");
                continue;
            }
            const std::int64_t max_new_raw = req.at("max_new_tokens").get<std::int64_t>();
            if (max_new_raw <= 0) {
                emit_error(req_id, "invalid_argument", "max_new_tokens must be > 0");
                continue;
            }
            const std::uint64_t total_len =
                static_cast<std::uint64_t>(prompt_ids.size()) + static_cast<std::uint64_t>(max_new_raw);
            if (total_len > exec.max_seq_len()) {
                emit_error(req_id, "context_length_exceeded",
                           "prompt + max_new_tokens exceeds max_seq_len");
                continue;
            }

            SamplingParams sampling{};
            std::string parse_err;
            if (!parse_sampling_fields(req, vocab_size, sampling, parse_err)) {
                emit_error(req_id, "invalid_argument", parse_err);
                continue;
            }
            std::uint32_t save_hint = 0u;
            if (req.contains("prefix_cache_save_hint") && !req.at("prefix_cache_save_hint").is_null()) {
                if (!req.at("prefix_cache_save_hint").is_number_integer()) {
                    emit_error(req_id, "invalid_argument", "prefix_cache_save_hint must be an integer");
                    continue;
                }
                const std::int64_t sh = req.at("prefix_cache_save_hint").get<std::int64_t>();
                if (sh < 0 || static_cast<std::uint64_t>(sh) >= prompt_ids.size()) {
                    emit_error(req_id, "invalid_argument", "prefix_cache_save_hint out of range");
                    continue;
                }
                save_hint = static_cast<std::uint32_t>(sh);
            }

            bool cancel_active = false;
            auto poll_control_during_gen = [&]() {
                reader.poll_read(false);
                std::string cmd_line;
                while (reader.take(cmd_line)) {
                    try {
                        const Json cmd = Json::parse(cmd_line);
                        if (!handle_control(cmd, req_id, cancel_active)) {
                            const std::int64_t cid = cmd.value("request_id", static_cast<std::int64_t>(-1));
                            emit_error(cid, "invalid_argument",
                                       "deepseek41 processes one request at a time");
                        }
                    } catch (const std::exception&) {
                        emit_error(-1, "invalid_argument", "malformed json");
                    }
                }
                if (reader.eof) {
                    stopping = true;
                    cancel_active = true;
                }
            };

            auto on_token = [&](std::uint32_t tok) -> bool {
                poll_control_during_gen();
                if (cancel_active || stopping || std::ferror(stdout)) {
                    return false;
                }
                emit_json(Json{
                    {"event", "token"},
                    {"request_id", req_id},
                    {"token_id", tok},
                });
                return !std::ferror(stdout);
            };

            auto should_cancel = [&]() -> bool {
                poll_control_during_gen();
                return cancel_active || stopping || std::ferror(stdout);
            };

            auto gen_res = exec.generate(prompt_ids, static_cast<std::uint32_t>(max_new_raw),
                                         sampling, on_token, should_cancel, nullptr, save_hint);
            if (!gen_res.ok()) {
                emit_error(req_id, "internal", gen_res.status().message());
                continue;
            }
            const auto& out = gen_res.value();
            const double total_routes =
                static_cast<double>(out.stats.gpu_expert_routes + out.stats.cpu_expert_routes);
            const double gpu_hit =
                total_routes > 0.0
                    ? (100.0 * static_cast<double>(out.stats.gpu_expert_routes) / total_routes)
                    : 0.0;
            const double decode_tps =
                (out.stats.generated_tokens > 1u && out.stats.decode_ms > 0.0)
                    ? (static_cast<double>(out.stats.generated_tokens - 1u) * 1000.0 / out.stats.decode_ms)
                    : 0.0;
            std::fprintf(stderr,
                         "deepseek41_req=%lld prompt=%u gen=%u prefill=%.1fms decode=%.1fms (%.2f tok/s) "
                         "gpu_hit=%.1f%% promotes=%llu engram_io=%.1fms finish=%s",
                         static_cast<long long>(req_id), out.stats.prompt_tokens,
                         out.stats.generated_tokens, out.stats.prefill_ms, out.stats.decode_ms,
                         decode_tps, gpu_hit,
                         static_cast<unsigned long long>(out.stats.cache_promotes),
                         out.stats.engram_io_ms, out.finish_reason.c_str());
            if (out.stats.stream_expert_routes > 0u) {
                std::fprintf(stderr, " stream=%llu",
                             static_cast<unsigned long long>(out.stats.stream_expert_routes));
            }
            if (out.stats.restored_tokens > 0u) {
                std::fprintf(stderr, " cached=%u", out.stats.restored_tokens);
            }
            if (out.stats.spec_rounds > 0u) {
                const double acc_per_rnd =
                    static_cast<double>(out.stats.spec_accepted) / static_cast<double>(out.stats.spec_rounds);
                const double acc_rate =
                    out.stats.spec_proposed > 0u
                        ? (100.0 * static_cast<double>(out.stats.spec_accepted) /
                           static_cast<double>(out.stats.spec_proposed))
                        : 0.0;
                std::fprintf(stderr, " dspark=%.2f/rnd(%.1f%%,%.1fms)", acc_per_rnd, acc_rate,
                             out.stats.prof_dspark_ms);
            }
            if (out.stats.ngram_proposed > 0u) {
                std::fprintf(stderr, " ngram=skip:%llu,tail:%llu(%llu/%llu)",
                             static_cast<unsigned long long>(out.stats.ngram_dspark_skipped),
                             static_cast<unsigned long long>(out.stats.ngram_tail_hits),
                             static_cast<unsigned long long>(out.stats.ngram_accepted),
                             static_cast<unsigned long long>(out.stats.ngram_proposed));
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);

            Json done_ev = {
                {"event", "done"},
                {"request_id", req_id},
                {"generated_ids", out.tokens},
                {"prompt_tokens", prompt_ids.size()},
                {"restored_tokens", out.stats.restored_tokens},
                {"prefill_tokens", out.stats.prefill_tokens},
                {"cache_checkpoint_tokens", out.stats.saved_checkpoint_tokens},
                {"finish_reason", out.finish_reason},
            };
            if (out.stats.spec_rounds > 0u) {
                done_ev["speculative_stats"] = {
                    {"final_k", exec.dspark_draft_tokens()},
                    {"k_switches", 0},
                    {"adaptive_samples", 0},
                    {"draft_rounds", out.stats.spec_rounds},
                    {"proposed_drafts", out.stats.spec_proposed},
                    {"accepted_drafts", out.stats.spec_accepted},
                    {"verify_rows", out.stats.spec_proposed + out.stats.spec_rounds},
                    {"ngram_hits", out.stats.ngram_direct_hits + out.stats.ngram_tail_hits},
                    {"ngram_direct_hits", out.stats.ngram_direct_hits},
                    {"ngram_tail_hits", out.stats.ngram_tail_hits},
                    {"ngram_dspark_skipped", out.stats.ngram_dspark_skipped},
                    {"ngram_proposed", out.stats.ngram_proposed},
                    {"ngram_accepted", out.stats.ngram_accepted},
                };
            }
            if (exec.prefix_cache_enabled()) {
                done_ev["prefix_cache_stats"] = {
                    {"mode", exec.prefix_cache_mode()},
                    {"search_ms", out.stats.prefix_search_ms},
                    {"restore_ms", out.stats.prefix_restore_ms},
                    {"save_hint_ms", out.stats.prefix_save_hint_ms},
                    {"save_prompt_ms", out.stats.prefix_save_prompt_ms},
                    {"save_final_ms", out.stats.prefix_save_final_ms},
                    {"d2h_bytes", out.stats.prefix_d2h_bytes},
                    {"h2d_bytes", out.stats.prefix_h2d_bytes},
                    {"reused_rows", out.stats.prefix_reused_rows},
                    {"saved_rows", out.stats.prefix_saved_rows},
                    {"gpu_reused_rows", out.stats.prefix_gpu_reused_rows},
                    {"save_count", out.stats.prefix_save_count},
                    {"used_bytes", out.stats.prefix_used_bytes},
                    {"logical_bytes", out.stats.prefix_logical_bytes},
                    {"evictions", out.stats.prefix_evictions},
                    {"entries", out.stats.prefix_entries},
                    {"pages", out.stats.prefix_pages},
                };
            }
            if (out.stats.sampling_cpu_ms > 0.0 || out.stats.sampling_q_reused > 0u ||
                out.stats.sampling_rejects > 0u) {
                done_ev["sampling_stats"] = {
                    {"opt", exec.sampling_opt()},
                    {"cpu_ms", out.stats.sampling_cpu_ms},
                    {"q_reused", out.stats.sampling_q_reused},
                    {"draft_logits_saved_bytes", out.stats.sampling_draft_logits_saved_bytes},
                    {"reject_ops", out.stats.sampling_reject_ops},
                    {"rejects", out.stats.sampling_rejects},
                };
            }
            if (out.stats.cache_stats.promotes_req > 0u || out.stats.cache_stats.promotes_done > 0u ||
                out.stats.cache_stats.promotes_fail > 0u) {
                const auto& cs = out.stats.cache_stats;
                done_ev["cache_stats"] = {
                    {"policy", expert_cache_policy_name(exec.expert_cache_policy())},
                    {"effective_policy", expert_cache_policy_name(out.stats.cache_policy_auto.effective)},
                    {"promotes_req", cs.promotes_req},
                    {"promotes_done", cs.promotes_done},
                    {"promotes_fail", cs.promotes_fail},
                    {"promotes_used", cs.promotes_used},
                    {"unused_evictions", cs.unused_evictions},
                    {"re_promotions", cs.re_promotions},
                    {"xfer_bytes", cs.xfer_bytes},
                    {"xfer_ms", cs.xfer_ms},
                    {"dist_to_use_sum", cs.dist_to_use_sum},
                    {"dist_to_use_cnt", cs.dist_to_use_cnt},
                    {"dev_routes", out.stats.gpu_dev_routes},
                };
            }
            if (exec.expert_cache_policy() == ExpertCachePolicy::Auto) {
                const auto& ap = out.stats.cache_policy_auto;
                done_ev["cache_policy_stats"] = {
                    {"requested", expert_cache_policy_name(ap.requested)},
                    {"effective", expert_cache_policy_name(ap.effective)},
                    {"switches", ap.switches},
                    {"dwell_reqs", ap.dwell_reqs},
                    {"reason", ap.last_reason != nullptr ? ap.last_reason : ""},
                    {"obs_cpu_ratio", ap.obs_cpu_ratio},
                    {"obs_unused_rate", ap.obs_unused_rate},
                    {"obs_repromo_rate", ap.obs_repromo_rate},
                    {"obs_prefill_tokens", ap.obs_prefill_tokens},
                    {"obs_promotes_done", ap.obs_promotes_done},
                };
            }
            if (out.stats.spec_rounds > 0u || exec.spec_policy() != SpecPolicy::Fixed) {
                const auto& sp = out.stats.spec_policy_stats;
                done_ev["spec_policy_stats"] = {
                    {"policy", spec_policy_name(exec.spec_policy())},
                    {"final_mode", spec_mode_name(out.stats.spec_policy_final_mode)},
                    {"switches", sp.switches},
                    {"rounds_ds_ng", sp.rounds_ds_ng},
                    {"rounds_ds_only", sp.rounds_ds_only},
                    {"rounds_ng_only", sp.rounds_ng_only},
                    {"rounds_pause", sp.rounds_pause},
                    {"pause_commits", sp.pause_commits},
                    {"pause_ms", sp.pause_ms},
                    {"spec_commits", sp.spec_commits},
                    {"spec_ms", sp.spec_ms},
                    {"ng_probes", sp.ng_probes},
                    {"ds_probes", sp.ds_probes},
                    {"coord_resets", sp.coord_resets},
                    {"graph_excluded_rounds", sp.graph_excluded_rounds},
                    {"coordination", exec.policy_coordination()},
                    {"reason", sp.last_reason != nullptr ? sp.last_reason : ""},
                };
            }
            if (out.stats.graph_captures > 0u || out.stats.graph_launches > 0u ||
                out.stats.graph_fallbacks > 0u) {
                done_ev["graph_stats"] = {
                    {"ext", exec.hip_graph_ext()},
                    {"captures", out.stats.graph_captures},
                    {"launches", out.stats.graph_launches},
                    {"fallbacks", out.stats.graph_fallbacks},
                    {"build_ms", out.stats.graph_build_ms},
                };
            }
            if (out.stats.spec_rounds > 0u) {
                Json vw = Json::object();
                for (std::uint32_t w = 1u; w <= 8u; ++w) {
                    if (out.stats.verify_w_rounds[w] > 0u) {
                        vw[std::to_string(w)] = {
                            {"rounds", out.stats.verify_w_rounds[w]},
                            {"rows", out.stats.verify_w_rows[w]},
                            {"accepted", out.stats.verify_w_accepted[w]},
                            {"committed", out.stats.verify_w_committed[w]},
                            {"ms", out.stats.verify_w_ms[w]},
                        };
                    }
                }
                done_ev["verify_stats"] = std::move(vw);
            }
            done_ev["cpu_moe_stats"] = {
                {"threads", out.stats.cpu_moe_threads},
                {"pin", exec.cpu_moe_pin() == CpuMoePinPolicy::L3Spread ? "l3" : "seq"},
                {"thp", exec.cpu_moe_thp()},
            };
            emit_json(done_ev);
        } catch (const Json::exception& e) {
            emit_error(req_id, "invalid_argument", e.what());
        } catch (const std::exception& e) {
            emit_error(req_id, "internal", e.what());
        }
    }

    std::signal(SIGPIPE, prior_sigpipe);
    return 0;
}

}

int run_compute(int argc, char** argv) {
    std::string model_dir;
    std::vector<std::string> input_ids_files;
    std::string dump_logits_path;
    std::string dump_profile_path;
    std::string dump_dspark_profile_path;
    std::string eval_nll_json_path;
    std::string eval_nll_out_path;
    std::uint32_t eval_nll_tail_mode = 0u;
    std::uint32_t eval_nll_prefix_tokens = 0u;
    std::uint32_t eval_nll_verify_width = 4u;
    LoadOptions load_opt{};
    ExecutorOptions exec_opt{};
    bool serve_mode = false;
    bool max_seq_explicit = false;
    bool max_prefill_explicit = false;
    bool prefix_cache_auto = true;
    exec_opt.max_seq_len = 4096u;
    exec_opt.max_prefill_tokens = 512u;
    exec_opt.cpu_threads = 32u;
    std::uint32_t max_new_tokens = 32u;

    int start_idx = 1;
    if (argc > 1) {
        const std::string_view first = argv[1];
        if (first == "serve") {
            serve_mode = true;
            start_idx = 2;
        } else if (first == "generate") {
            start_idx = 2;
        }
    }

    for (int i = start_idx; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need_val = [&](std::string_view& val) -> bool {
            if (i + 1 >= argc) return false;
            val = argv[++i];
            return true;
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(stdout);
            return 0;
        } else if (arg == "--serve-stdio") {
            serve_mode = true;
        } else if (arg == "--model-dir") {
            std::string_view v;
            if (!need_val(v)) return 2;
            model_dir = std::string(v);
        } else if (arg == "--input-ids-file") {
            std::string_view v;
            if (!need_val(v)) return 2;
            input_ids_files.emplace_back(v);
        } else if (arg == "--device") {
            std::string_view v;
            if (!need_val(v) || !parse_int_list(v, load_opt.devices)) return 2;
        } else if (arg == "--gpu-experts") {
            std::string_view v;
            if (!need_val(v) || !parse_u32_list(v, load_opt.gpu_experts_per_layer)) return 2;
        } else if (arg == "--max-new-tokens") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, max_new_tokens)) return 2;
        } else if (arg == "--max-seq-len") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "auto") {
                max_seq_explicit = false;
            } else {
                if (!parse_u32(v, exec_opt.max_seq_len) || exec_opt.max_seq_len == 0u) return 2;
                max_seq_explicit = true;
            }
        } else if (arg == "--max-prefill-tokens" || arg == "--prefill-chunk") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.max_prefill_tokens) || exec_opt.max_prefill_tokens == 0u) {
                return 2;
            }
            max_prefill_explicit = true;
        } else if (arg == "--max-concurrent-requests") {
            std::string_view v;
            std::uint32_t conc = 0u;
            if (!need_val(v) || !parse_u32(v, conc) || conc == 0u) return 2;
        } else if (arg == "--cpu-threads") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.cpu_threads)) return 2;
        } else if (arg == "--max-layers") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, load_opt.max_layers)) return 2;
        } else if (arg == "--engram-token-map") {
            std::string_view v;
            if (!need_val(v)) return 2;
            load_opt.engram_token_map_path = std::string(v);
        } else if (arg == "--engram-scale-cache") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "off") {
                load_opt.engram_scale_cache = EngramScaleCacheMode::Off;
            } else if (v == "ram") {
                load_opt.engram_scale_cache = EngramScaleCacheMode::Ram;
            } else {
                return 2;
            }
        } else if (arg == "--no-engram") {
            load_opt.disable_engram = true;
        } else if (arg == "--expert-profile") {
            std::string_view v;
            if (!need_val(v)) return 2;
            load_opt.expert_profile_path = std::string(v);
        } else if (arg == "--expert-profile-alpha") {
            std::string_view v;
            if (!need_val(v)) return 2;
            float alpha = -1.0f;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), alpha);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size() ||
                !std::isfinite(alpha) || alpha < 0.0f || alpha > 1.0f) {
                return 2;
            }
            load_opt.expert_profile_decode_weight = alpha;
        } else if (arg == "--expert-keep-map") {
            std::string_view v;
            if (!need_val(v)) return 2;
            load_opt.expert_keep_map_path = std::string(v);
        } else if (arg == "--gpu-protect-ratio") {
            std::string_view v;
            if (!need_val(v)) return 2;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), load_opt.gpu_protect_ratio);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size() ||
                !std::isfinite(load_opt.gpu_protect_ratio) || load_opt.gpu_protect_ratio < 0.0f ||
                load_opt.gpu_protect_ratio > 1.0f) {
                return 2;
            }
        } else if (arg == "--dump-expert-profile") {
            std::string_view v;
            if (!need_val(v)) return 2;
            dump_profile_path = std::string(v);
            exec_opt.record_expert_profile = true;
        } else if (arg == "--no-dynamic-cache") {
            exec_opt.enable_dynamic_cache = false;
        } else if (arg == "--no-hip-graph") {
            exec_opt.enable_hip_graph = false;
        } else if (arg == "--no-dspark") {
            load_opt.disable_dspark = true;
            exec_opt.enable_dspark = false;
        } else if (arg == "--dspark-drafts") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.dspark_draft_tokens)) return 2;
        } else if (arg == "--dspark-conf-threshold") {
            std::string_view v;
            if (!need_val(v)) return 2;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), exec_opt.dspark_conf_threshold);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size() ||
                !std::isfinite(exec_opt.dspark_conf_threshold) || exec_opt.dspark_conf_threshold < 0.0f) {
                return 2;
            }
        } else if (arg == "--dspark-gpu-experts") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, load_opt.dspark_gpu_experts_per_layer)) return 2;
        } else if (arg == "--dspark-expert-profile") {
            std::string_view v;
            if (!need_val(v)) return 2;
            load_opt.dspark_expert_profile_path = std::string(v);
        } else if (arg == "--dump-dspark-profile") {
            std::string_view v;
            if (!need_val(v)) return 2;
            dump_dspark_profile_path = std::string(v);
            exec_opt.record_dspark_profile = true;
        } else if (arg == "--dspark-head-trim") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            exec_opt.dspark_head_trim = (flag != 0u);
        } else if (arg == "--dspark-adaptive") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            exec_opt.dspark_adaptive = (flag != 0u);
        } else if (arg == "--gpu-argmax") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.gpu_argmax_mode) || exec_opt.gpu_argmax_mode > 2u) {
                return 2;
            }
        } else if (arg == "--gpu-moe-small-mode") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.gpu_moe_small_mode) ||
                exec_opt.gpu_moe_small_mode > 2u) {
                return 2;
            }
        } else if (arg == "--gpu-moe-highprec") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.gpu_moe_highprec) ||
                exec_opt.gpu_moe_highprec > 5u) {
                return 2;
            }
        } else if (arg == "--gpu-moe-decode") {
            std::string_view v;
            std::uint32_t m = 0u;
            if (!need_val(v) || !parse_u32(v, m) || (m != 0u && m != 4u && m != 5u)) {
                return 2;
            }
            exec_opt.gpu_moe_decode = static_cast<std::int32_t>(m);
        } else if (arg == "--gpu-moe-verify") {
            std::string_view v;
            std::uint32_t m = 0u;
            if (!need_val(v) || !parse_u32(v, m) || (m != 0u && m != 4u && m != 5u)) {
                return 2;
            }
            exec_opt.gpu_moe_verify = static_cast<std::int32_t>(m);
        } else if (arg == "--gpu-moe-q85-prefill") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.gpu_moe_q85_prefill) ||
                exec_opt.gpu_moe_q85_prefill > 2u) {
                return 2;
            }
        } else if (arg == "--verify-async-d2h") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            exec_opt.verify_async_d2h = (flag != 0u);
        } else if (arg == "--peer-sync-mode") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.peer_sync_mode) ||
                exec_opt.peer_sync_mode > 3u) {
                return 2;
            }
        } else if (arg == "--lm-head-int8") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            load_opt.quantize_lm_head_int8 = (flag != 0u);
        } else if (arg == "--embed-on-host") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            load_opt.embed_on_host = (flag != 0u);
        } else if (arg == "--kv-cache-dtype") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "auto" || v == "v41") {
                exec_opt.kv_cache_v41 = true;
            } else if (v == "bf16") {
                exec_opt.kv_cache_v41 = false;
            } else {
                return 2;
            }
        } else if (arg == "--stream-prefill") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            exec_opt.enable_stream_prefill = (flag != 0u);
        } else if (arg == "--prefix-cache") {
            std::string_view v;
            std::uint32_t flag = 0u;
            if (!need_val(v) || !parse_u32(v, flag) || flag > 1u) return 2;
            exec_opt.enable_prefix_cache = (flag != 0u);
        } else if (arg == "--prefix-cache-mode") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.prefix_cache_mode) ||
                exec_opt.prefix_cache_mode > 1u) {
                return 2;
            }
        } else if (arg == "--sparse-opt") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.sparse_opt) ||
                exec_opt.sparse_opt > 1u) {
                return 2;
            }
        } else if (arg == "--sampling-opt") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.sampling_opt) ||
                exec_opt.sampling_opt > 1u) {
                return 2;
            }
        } else if (arg == "--index-small-opt") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.index_small_opt) ||
                exec_opt.index_small_opt > 1u) {
                return 2;
            }
        } else if (arg == "--index-prefill-wmma") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.index_prefill_wmma) ||
                exec_opt.index_prefill_wmma > 1u) {
                return 2;
            }
        } else if (arg == "--host-expert-advise") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "off") {
                load_opt.host_expert_advise = HostExpertAdvise::Off;
            } else if (v == "seq") {
                load_opt.host_expert_advise = HostExpertAdvise::Sequential;
            } else if (v == "willneed") {
                load_opt.host_expert_advise = HostExpertAdvise::WillNeed;
            } else {
                return 2;
            }
        } else if (arg == "--host-expert-willneed-mib") {
            std::string_view v;
            std::uint64_t mib = 0u;
            if (!need_val(v)) return 2;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), mib);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size() ||
                mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
                return 2;
            }
            load_opt.host_expert_willneed_mib = mib;
        } else if (arg == "--attn-kv-share") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.attn_kv_share) ||
                exec_opt.attn_kv_share > 1u) {
                return 2;
            }
        } else if (arg == "--expert-cache-policy") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "legacy") {
                exec_opt.expert_cache_policy = ExpertCachePolicy::Legacy;
            } else if (v == "phase") {
                exec_opt.expert_cache_policy = ExpertCachePolicy::Phase;
            } else if (v == "cost") {
                exec_opt.expert_cache_policy = ExpertCachePolicy::Cost;
            } else if (v == "auto") {
                exec_opt.expert_cache_policy = ExpertCachePolicy::Auto;
            } else {
                return 2;
            }
        } else if (arg == "--spec-policy") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "fixed") {
                exec_opt.spec_policy = SpecPolicy::Fixed;
            } else if (v == "auto") {
                exec_opt.spec_policy = SpecPolicy::Auto;
            } else if (v == "single") {
                exec_opt.spec_policy = SpecPolicy::Single;
            } else {
                return 2;
            }
        } else if (arg == "--policy-coordination") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.policy_coordination) ||
                exec_opt.policy_coordination > 1u) {
                return 2;
            }
        } else if (arg == "--expert-vram-margin-mib") {
            std::string_view v;
            std::uint64_t mib = 0u;
            if (!need_val(v)) return 2;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), mib);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size() ||
                mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
                return 2;
            }
            load_opt.expert_vram_margin_mib = mib;
        } else if (arg == "--hip-graph-ext") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.hip_graph_ext) ||
                exec_opt.hip_graph_ext > 1u) {
                return 2;
            }
        } else if (arg == "--cpu-moe-pin") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "seq") {
                exec_opt.cpu_moe_pin = CpuMoePinPolicy::Seq;
            } else if (v == "l3") {
                exec_opt.cpu_moe_pin = CpuMoePinPolicy::L3Spread;
            } else {
                return 2;
            }
        } else if (arg == "--cpu-moe-thp") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.cpu_moe_thp) ||
                exec_opt.cpu_moe_thp > 1u) {
                return 2;
            }
        } else if (arg == "--prefix-cache-checkpoints") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "auto") {
                prefix_cache_auto = true;
                exec_opt.prefix_cache_max_checkpoints = 32u;
            } else {
                std::uint32_t cp = 0u;
                if (!parse_u32(v, cp) || cp > 65535u) return 2;
                prefix_cache_auto = false;
                if (cp == 0u) {
                    exec_opt.enable_prefix_cache = false;
                } else {
                    exec_opt.prefix_cache_max_checkpoints = cp;
                }
            }
        } else if (arg == "--ngram") {
            exec_opt.enable_ngram = true;
        } else if (arg == "--no-ngram") {
            exec_opt.enable_ngram = false;
        } else if (arg == "--ngram-drafts") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.ngram_max_drafts) || exec_opt.ngram_max_drafts == 0u) {
                return 2;
            }
        } else if (arg == "--ngram-min-match") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, exec_opt.ngram_min_match)) return 2;
        } else if (arg == "--dump-logits") {
            std::string_view v;
            if (!need_val(v)) return 2;
            dump_logits_path = std::string(v);
        } else if (arg == "--eval-nll-json") {
            std::string_view v;
            if (!need_val(v)) return 2;
            eval_nll_json_path = std::string(v);
        } else if (arg == "--eval-nll-out") {
            std::string_view v;
            if (!need_val(v)) return 2;
            eval_nll_out_path = std::string(v);
        } else if (arg == "--eval-nll-tail-mode") {
            std::string_view v;
            if (!need_val(v)) return 2;
            if (v == "prefill") eval_nll_tail_mode = 0u;
            else if (v == "decode") eval_nll_tail_mode = 1u;
            else if (v == "verify") eval_nll_tail_mode = 2u;
            else return 2;
        } else if (arg == "--eval-nll-prefix-tokens") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, eval_nll_prefix_tokens)) return 2;
        } else if (arg == "--eval-nll-verify-width") {
            std::string_view v;
            if (!need_val(v) || !parse_u32(v, eval_nll_verify_width) ||
                eval_nll_verify_width < 2u || eval_nll_verify_width > 8u) {
                return 2;
            }
        } else if (arg == "--profile") {
            exec_opt.profile = true;
        } else {
            std::fprintf(stderr, "deepseek41: unknown option: %s\n", argv[i]);
            print_usage(stderr);
            return 2;
        }
    }

    if (serve_mode) {
        if (!max_seq_explicit) exec_opt.max_seq_len = 131072u;
        if (!max_prefill_explicit) exec_opt.max_prefill_tokens = 1024u;
    }

    if (model_dir.empty() || (!serve_mode && input_ids_files.empty() && eval_nll_json_path.empty())) {
        print_usage(stderr);
        return 2;
    }

    {
        auto cfg_pre = load_config(model_dir);
        if (cfg_pre.ok()) {
            const auto& cfg_v = cfg_pre.value();
            const std::uint32_t active_l =
                (load_opt.max_layers > 0u && load_opt.max_layers < cfg_v.num_hidden_layers)
                    ? load_opt.max_layers
                    : cfg_v.num_hidden_layers;
            const bool est_dspark =
                !load_opt.disable_dspark && exec_opt.enable_dspark &&
                cfg_v.has_dspark() && active_l == cfg_v.num_hidden_layers;
            const bool est_engram = !load_opt.disable_engram && !cfg_v.engram_layer_ids.empty();
            const std::uint32_t eng_cols =
                (est_engram && cfg_v.engram_max_ngram_size > 1u)
                    ? (cfg_v.engram_n_heads * (cfg_v.engram_max_ngram_size - 1u))
                    : 0u;
            const std::size_t est_vram = Executor::estimate_primary_vram_bytes(
                cfg_v, active_l, est_dspark, est_engram, eng_cols, exec_opt);
            if (est_vram > load_opt.primary_reserve_bytes) {
                load_opt.primary_reserve_bytes = est_vram;
            }
            const std::size_t est_peer = Executor::estimate_peer_vram_bytes(cfg_v, exec_opt);
            if (est_peer > load_opt.peer_reserve_bytes) {
                load_opt.peer_reserve_bytes = est_peer;
            }
        }
    }

    std::vector<std::vector<std::uint32_t>> all_prompts;
    if (!serve_mode) {
        all_prompts.reserve(input_ids_files.size());
        for (const auto& path : input_ids_files) {
            const auto raw_ids = io::read_input_ids(path);
            if (raw_ids.empty()) {
                std::fprintf(stderr, "deepseek41: failed to read input ids from %s\n", path.c_str());
                return 1;
            }
            std::vector<std::uint32_t> prompt_ids;
            prompt_ids.reserve(raw_ids.size());
            for (std::int32_t id : raw_ids) {
                if (id < 0) {
                    std::fprintf(stderr, "deepseek41: negative token id in %s\n", path.c_str());
                    return 1;
                }
                prompt_ids.push_back(static_cast<std::uint32_t>(id));
            }
            all_prompts.push_back(std::move(prompt_ids));
        }
    }

    if (load_opt.expert_vram_margin_mib > 0u && !load_opt.gpu_experts_per_layer.empty()) {
        std::fprintf(stderr, "deepseek41: --expert-vram-margin-mib cannot be combined with --gpu-experts\n");
        return 2;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    auto ckpt_res = Checkpoint::load(model_dir, load_opt);
    if (!ckpt_res.ok()) {
        std::fprintf(stderr, "deepseek41 load failed: %s\n", ckpt_res.status().message().c_str());
        return 1;
    }
    auto ckpt = ckpt_res.release();
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
    std::fprintf(stderr, "deepseek41: loaded %u layers in %.2fs", ckpt.active_layers(), load_s);
    for (std::size_t d = 0; d < ckpt.devices().size(); ++d) {
        const std::size_t ds_cnt = ckpt.device_dspark_expert_count(d);
        if (ds_cnt > 0u) {
            std::fprintf(stderr, " gpu%d=%.2fGiB(%zuexp+%zudspark)", ckpt.devices()[d],
                         static_cast<double>(ckpt.device_used_bytes(d)) / (1024.0 * 1024.0 * 1024.0),
                         ckpt.device_expert_count(d), ds_cnt);
        } else {
            std::fprintf(stderr, " gpu%d=%.2fGiB(%zuexp)", ckpt.devices()[d],
                         static_cast<double>(ckpt.device_used_bytes(d)) / (1024.0 * 1024.0 * 1024.0),
                         ckpt.device_expert_count(d));
        }
    }
    if (ckpt.has_dspark()) {
        std::fprintf(stderr, " dspark=%uL(B=%u)", ckpt.dspark().num_layers, ckpt.config().dspark_block_size);
    }
    if (ckpt.masked_expert_count() > 0u) {
        std::fprintf(stderr, " masked=%u", ckpt.masked_expert_count());
    }
    if (std::fabs(ckpt.gpu_protect_ratio() - (1.0f / 3.0f)) > 1e-4f) {
        std::fprintf(stderr, " protect=%.2f", ckpt.gpu_protect_ratio());
    }
    if (load_opt.expert_vram_margin_mib > 0u) {
        std::fprintf(stderr, " vram_margin=%lluMiB",
                     static_cast<unsigned long long>(load_opt.expert_vram_margin_mib));
    }
    if (ckpt.host_advise_experts() > 0u) {
        std::fprintf(stderr, " host_advise=%s(%lluexp,%.2fGiB)",
                     load_opt.host_expert_advise == HostExpertAdvise::WillNeed ? "willneed" : "seq",
                     static_cast<unsigned long long>(ckpt.host_advise_experts()),
                     static_cast<double>(ckpt.host_advise_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }
    std::fprintf(stderr, "\n");

    auto exec_res = Executor::create(ckpt, exec_opt);
    if (!exec_res.ok()) {
        std::fprintf(stderr, "deepseek41 executor failed: %s\n", exec_res.status().message().c_str());
        return 1;
    }
    auto exec = exec_res.release();
    std::fprintf(stderr, "deepseek41: embed=%s lm_head=%s kv=%s(%u) stream_prefill=%s prefix_cache=%s(%u) ngram=%s engram_scale=%s",
                 ckpt.embed_is_on_host() ? "host" : "gpu",
                 ckpt.head_is_int8() ? "int8" : "bf16",
                 exec.kv_cache_v41() ? "v41" : "bf16",
                 exec.max_seq_len(),
                 exec.stream_prefill_enabled() ? "on" : "off",
                 exec.prefix_cache_enabled() ? "on" : "off",
                 exec.prefix_cache_enabled() ? exec.prefix_cache_max_checkpoints() : 0u,
                 exec.ngram_active() ? "on" : "off",
                 ckpt.engram().scale_ram_enabled() ? "ram" : "off");
    if (ckpt.engram().scale_ram_enabled()) {
        std::fprintf(stderr, "(load=%.2fs,%.2fGiB)", ckpt.engram().scale_load_seconds(),
                     static_cast<double>(ckpt.engram().scale_ram_bytes()) /
                         (1024.0 * 1024.0 * 1024.0));
    }
    std::fprintf(stderr, "\n");
    if (!ckpt.devices().empty()) {
        std::fprintf(stderr, "deepseek41 vram:");
        for (int dev_id : ckpt.devices()) {
            std::size_t free_b = 0u;
            std::size_t total_b = 0u;
            if (hipSetDevice(dev_id) == hipSuccess && hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                const double used_g = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
                const double free_g = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
                std::fprintf(stderr, " gpu%d=%.2f/%.2fGiB(free=%.2fGiB)", dev_id, used_g,
                             static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0), free_g);
            }
        }
        (void)hipSetDevice(ckpt.devices()[0]);
        std::fprintf(stderr, "\n");
    }

    int rc = 0;
    if (serve_mode) {
        rc = run_serve_stdio(exec, ckpt, prefix_cache_auto);
    } else if (!eval_nll_json_path.empty()) {
        std::ifstream nf(eval_nll_json_path);
        if (!nf.is_open()) {
            std::fprintf(stderr, "deepseek41: cannot open %s\n", eval_nll_json_path.c_str());
            return 1;
        }
        Json pieces_json;
        try {
            nf >> pieces_json;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "deepseek41: invalid eval-nll json: %s\n", e.what());
            return 1;
        }
        if (!pieces_json.is_array() || pieces_json.empty()) {
            std::fprintf(stderr, "deepseek41: eval-nll json must be a non-empty array\n");
            return 1;
        }
        Json out_json = Json::array();
        double total_lp = 0.0;
        std::size_t total_toks = 0u;
        const auto t_nll0 = std::chrono::steady_clock::now();
        for (std::size_t pi = 0; pi < pieces_json.size(); ++pi) {
            const auto& arr = pieces_json.at(pi);
            if (!arr.is_array() || arr.size() < 2u) {
                std::fprintf(stderr, "deepseek41: piece %zu must have >= 2 tokens\n", pi);
                return 1;
            }
            std::vector<std::uint32_t> tids;
            tids.reserve(arr.size());
            for (const auto& v : arr) {
                const std::int64_t tid = v.get<std::int64_t>();
                if (tid < 0 || static_cast<std::uint64_t>(tid) >= ckpt.config().vocab_size) {
                    std::fprintf(stderr, "deepseek41: token id out of range in piece %zu\n", pi);
                    return 1;
                }
                tids.push_back(static_cast<std::uint32_t>(tid));
            }
            auto lp_res = exec.eval_logprobs_phased(tids, eval_nll_prefix_tokens,
                                                    eval_nll_tail_mode, eval_nll_verify_width);
            if (!lp_res.ok()) {
                std::fprintf(stderr, "deepseek41 eval_logprobs piece %zu failed: %s\n",
                             pi, lp_res.status().message().c_str());
                return 1;
            }
            const auto& lps = lp_res.value();
            double p_sum = 0.0;
            for (float lp : lps) p_sum += static_cast<double>(lp);
            total_lp += p_sum;
            total_toks += lps.size();
            out_json.push_back(lps);
            std::fprintf(stderr, "deepseek41 eval-nll: piece %zu/%zu (%zu tok) piece_nll=%.4f running_nll=%.4f\n",
                         pi + 1u, pieces_json.size(), lps.size(),
                         -p_sum / static_cast<double>(lps.size()),
                         -total_lp / static_cast<double>(total_toks));
        }
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_nll0).count();
        const double mean_nll = (total_toks > 0u) ? (-total_lp / static_cast<double>(total_toks)) : 0.0;
        std::printf("EVAL_NLL_TOKENS=%zu\nEVAL_NLL_MEAN=%.6f\nEVAL_NLL_SECONDS=%.2f\n",
                    total_toks, mean_nll, elapsed_s);
        if (!eval_nll_out_path.empty()) {
            std::ofstream of(eval_nll_out_path);
            if (!of.is_open()) {
                std::fprintf(stderr, "deepseek41: cannot write %s\n", eval_nll_out_path.c_str());
                return 1;
            }
            of << out_json.dump() << "\n";
        }
    } else {
        for (std::size_t pi = 0; pi < all_prompts.size(); ++pi) {
            std::vector<float> prefill_logits;
            const bool want_logits = (!dump_logits_path.empty() && pi == 0u);
            SamplingParams gen_sampling{};
            auto gen_res = exec.generate(all_prompts[pi], max_new_tokens, gen_sampling, {}, {},
                                         want_logits ? &prefill_logits : nullptr);
            if (!gen_res.ok()) {
                std::fprintf(stderr, "deepseek41 generation failed: %s\n", gen_res.status().message().c_str());
                return 1;
            }
            const auto& stats = gen_res.value().stats;
            const auto& tokens = gen_res.value().tokens;
            const auto& finish_reason = gen_res.value().finish_reason;

            if (want_logits) {
                std::ofstream out(dump_logits_path, std::ios::binary);
                if (!out.is_open()) {
                    std::fprintf(stderr, "deepseek41: cannot write logits to %s\n", dump_logits_path.c_str());
                    return 1;
                }
                out.write(reinterpret_cast<const char*>(prefill_logits.data()),
                          static_cast<std::streamsize>(prefill_logits.size() * sizeof(float)));
            }

            std::printf("GENERATED_IDS=");
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                std::printf("%s%u", i ? "," : "", tokens[i]);
            }
            const double total_routes = static_cast<double>(stats.gpu_expert_routes + stats.cpu_expert_routes);
            const double gpu_hit = total_routes > 0.0 ? (100.0 * static_cast<double>(stats.gpu_expert_routes) / total_routes) : 0.0;
            const double decode_tps = (stats.generated_tokens > 1u && stats.decode_ms > 0.0)
                                          ? (static_cast<double>(stats.generated_tokens - 1u) * 1000.0 / stats.decode_ms)
                                          : 0.0;
            std::printf("\nGENERATED_TOKENS=%zu\nFINISH_REASON=%s\n", tokens.size(), finish_reason.c_str());
            std::fprintf(stderr,
                         "deepseek41: prefill=%u tok (%.1f ms) decode=%u tok (%.1f ms, %.2f tok/s) "
                         "gpu_hit=%.1f%% promotes=%llu engram_io=%.1f ms",
                         stats.prompt_tokens, stats.prefill_ms, stats.generated_tokens, stats.decode_ms,
                         decode_tps, gpu_hit, static_cast<unsigned long long>(stats.cache_promotes),
                         stats.engram_io_ms);
            if (stats.stream_expert_routes > 0u) {
                std::fprintf(stderr, " stream=%llu",
                             static_cast<unsigned long long>(stats.stream_expert_routes));
            }
            if (stats.restored_tokens > 0u) {
                std::fprintf(stderr, " cached=%u", stats.restored_tokens);
            }
            if (stats.spec_rounds > 0u) {
                const double acc_per_rnd =
                    static_cast<double>(stats.spec_accepted) / static_cast<double>(stats.spec_rounds);
                const double acc_rate =
                    stats.spec_proposed > 0u
                        ? (100.0 * static_cast<double>(stats.spec_accepted) /
                           static_cast<double>(stats.spec_proposed))
                        : 0.0;
                std::fprintf(stderr, " dspark=%.2f/rnd(%.1f%%,%llu/%llu,%.1fms)", acc_per_rnd,
                             acc_rate, static_cast<unsigned long long>(stats.spec_accepted),
                             static_cast<unsigned long long>(stats.spec_proposed),
                             stats.prof_dspark_ms);
            }
            if (stats.ngram_proposed > 0u) {
                std::fprintf(stderr, " ngram=skip:%llu,tail:%llu(%llu/%llu)",
                             static_cast<unsigned long long>(stats.ngram_dspark_skipped),
                             static_cast<unsigned long long>(stats.ngram_tail_hits),
                             static_cast<unsigned long long>(stats.ngram_accepted),
                             static_cast<unsigned long long>(stats.ngram_proposed));
            }
            std::fprintf(stderr, "\n");
            if (exec_opt.profile) {
                std::fprintf(stderr,
                             "deepseek41 profile (ms total): engram_io=%.1f engram_gpu=%.1f mhc=%.1f "
                             "attn=%.1f router+shared=%.1f moe_cpu=%.1f moe_gpu_wait=%.1f head=%.1f dspark=%.1f\n",
                             stats.engram_io_ms, stats.prof_engram_gpu_ms, stats.prof_mhc_ms,
                             stats.prof_attn_ms, stats.prof_router_shared_ms, stats.prof_moe_cpu_ms,
                             stats.prof_moe_gpu_ms, stats.prof_head_ms, stats.prof_dspark_ms);
                std::fprintf(stderr, "deepseek41 routes:");
                for (std::size_t d = 0; d < stats.gpu_dev_routes.size(); ++d) {
                    std::fprintf(stderr, " gpu%zu=%llu", d,
                                 static_cast<unsigned long long>(stats.gpu_dev_routes[d]));
                }
                std::fprintf(stderr, " cpu=%llu\n",
                             static_cast<unsigned long long>(stats.cpu_expert_routes));
                std::fprintf(stderr,
                             "deepseek41 spec_diag: rounds=%llu dspark=%llu/%llu conf_stops=%llu "
                             "dspark_routes=gpu:%llu/cpu:%llu ngram=%llu/%llu verify_rows=%llu "
                             "committed=%llu draft_ms=%.1f verify_ms=%.1f commit_ms=%.1f "
                             "logits_d2h_bytes=%llu logits_d2h_syncs=%llu\n",
                             static_cast<unsigned long long>(stats.spec_rounds),
                             static_cast<unsigned long long>(stats.dspark_accepted),
                             static_cast<unsigned long long>(stats.dspark_proposed),
                             static_cast<unsigned long long>(stats.dspark_conf_stops),
                             static_cast<unsigned long long>(stats.dspark_gpu_routes),
                             static_cast<unsigned long long>(stats.dspark_cpu_routes),
                             static_cast<unsigned long long>(stats.ngram_accepted),
                             static_cast<unsigned long long>(stats.ngram_proposed),
                             static_cast<unsigned long long>(stats.verify_rows),
                             static_cast<unsigned long long>(stats.committed_tokens),
                             stats.prof_dspark_ms, stats.prof_verify_ms, stats.prof_commit_ms,
                             static_cast<unsigned long long>(stats.logits_d2h_bytes),
                             static_cast<unsigned long long>(stats.logits_d2h_syncs));
                if (stats.dspark_draft_calls > 0u) {
                    const double avg_k =
                        static_cast<double>(stats.dspark_adaptive_k_sum) /
                        static_cast<double>(stats.dspark_draft_calls);
                    std::fprintf(stderr,
                                 "deepseek41 dspark_pos: limit_k=%u calls=%llu rem_lim=%llu "
                                 "adapt_sw=%llu avg_k=%.2f len_hist=%llu,%llu,%llu,%llu,%llu,%llu "
                                 "stop_hist=%llu,%llu,%llu,%llu,%llu",
                                 stats.dspark_limit_k,
                                 static_cast<unsigned long long>(stats.dspark_draft_calls),
                                 static_cast<unsigned long long>(stats.dspark_rem_limited),
                                 static_cast<unsigned long long>(stats.dspark_adaptive_switches),
                                 avg_k,
                                 static_cast<unsigned long long>(stats.dspark_len_hist[0]),
                                 static_cast<unsigned long long>(stats.dspark_len_hist[1]),
                                 static_cast<unsigned long long>(stats.dspark_len_hist[2]),
                                 static_cast<unsigned long long>(stats.dspark_len_hist[3]),
                                 static_cast<unsigned long long>(stats.dspark_len_hist[4]),
                                 static_cast<unsigned long long>(stats.dspark_len_hist[5]),
                                 static_cast<unsigned long long>(stats.dspark_conf_stop_hist[0]),
                                 static_cast<unsigned long long>(stats.dspark_conf_stop_hist[1]),
                                 static_cast<unsigned long long>(stats.dspark_conf_stop_hist[2]),
                                 static_cast<unsigned long long>(stats.dspark_conf_stop_hist[3]),
                                 static_cast<unsigned long long>(stats.dspark_conf_stop_hist[4]));
                    for (std::uint32_t pi = 0; pi < 5u; ++pi) {
                        std::fprintf(stderr, " p%u=%llu/%llu/%llu/%llu", pi,
                                     static_cast<unsigned long long>(stats.dspark_pos_proposed[pi]),
                                     static_cast<unsigned long long>(stats.dspark_pos_verified[pi]),
                                     static_cast<unsigned long long>(stats.dspark_pos_accepted[pi]),
                                     static_cast<unsigned long long>(stats.dspark_pos_rejected[pi]));
                    }
                    std::fprintf(stderr, "\n");
                }
                if (ckpt.engram().enabled()) {
                    const auto& es = stats.engram_io_stats;
                    std::fprintf(stderr,
                                 "deepseek41 engram_diag: jobs=%llu w_reqs=%llu w_bytes=%llu "
                                 "s_reqs=%llu s_bytes=%llu direct=%llu fallback=%llu hits=%llu "
                                 "pf_wait_ms=%.2f scale_load_s=%.2f scale_ram_mib=%.1f "
                                 "rss_mib=%.1f hwm_mib=%.1f\n",
                                 static_cast<unsigned long long>(es.jobs),
                                 static_cast<unsigned long long>(es.weight_reqs),
                                 static_cast<unsigned long long>(es.weight_bytes),
                                 static_cast<unsigned long long>(es.scale_reqs),
                                 static_cast<unsigned long long>(es.scale_bytes),
                                 static_cast<unsigned long long>(es.direct_reqs),
                                 static_cast<unsigned long long>(es.fallback_reqs),
                                 static_cast<unsigned long long>(es.cache_hits),
                                 es.prefetch_wait_ms, es.scale_load_s,
                                 static_cast<double>(es.scale_ram_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(es.rss_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(es.hwm_bytes) / (1024.0 * 1024.0));
                }
                std::fprintf(stderr,
                             "deepseek41 verify_diag: mhc=%.1f attn=%.1f router=%.1f moe_cpu=%.1f "
                             "moe_gpu_wait=%.1f head=%.1f | moe_calls=bat:%llu,grp:%llu,wmma:%llu "
                             "uniq_avg=%.2f tok_hist=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                             stats.prof_verify_mhc_ms, stats.prof_verify_attn_ms,
                             stats.prof_verify_router_ms, stats.prof_verify_moe_cpu_ms,
                             stats.prof_verify_moe_gpu_ms, stats.prof_verify_head_ms,
                             static_cast<unsigned long long>(stats.moe_calls_batched),
                             static_cast<unsigned long long>(stats.moe_calls_grouped),
                             static_cast<unsigned long long>(stats.moe_calls_wmma),
                             stats.moe_gpu_calls > 0u
                                 ? (static_cast<double>(stats.moe_unique_experts_sum) /
                                    static_cast<double>(stats.moe_gpu_calls))
                                 : 0.0,
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[1]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[2]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[3]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[4]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[5]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[6]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[7]),
                             static_cast<unsigned long long>(stats.moe_group_tok_hist[8]));
                std::fprintf(stderr,
                             "deepseek41 sync_diag: router=%.1f(busy=%llu) xd2h=%.1f(busy=%llu) "
                             "peer=%.1f(busy=%llu) host_merge=%.1f h2d_merge=%.1f "
                             "verify_id=%.1f(busy=%llu) peer_pre=%llu peer_ev=%llu peer_pipe=%llu "
                             "hp_calls=seq:%llu,grp:%llu,q85:%llu\n",
                             stats.wait_router_ms,
                             static_cast<unsigned long long>(stats.wait_router_busy),
                             stats.wait_xd2h_ms,
                             static_cast<unsigned long long>(stats.wait_xd2h_busy),
                             stats.wait_peer_ms,
                             static_cast<unsigned long long>(stats.wait_peer_busy),
                             stats.host_merge_ms, stats.h2d_merge_ms,
                             stats.wait_verify_id_ms,
                             static_cast<unsigned long long>(stats.wait_verify_id_busy),
                             static_cast<unsigned long long>(stats.peer_prelaunch_calls),
                             static_cast<unsigned long long>(stats.peer_done_ev_records),
                             static_cast<unsigned long long>(stats.peer_pipeline_merges),
                             static_cast<unsigned long long>(stats.hp_seq_calls),
                             static_cast<unsigned long long>(stats.hp_grp_calls),
                             static_cast<unsigned long long>(stats.hp_q85_calls));
                std::fprintf(stderr,
                             "deepseek41 phase_moe: pf(fp8=%llu,hp4=%llu,hp5=%llu,fb=%llu) "
                             "dec(fp8=%llu,hp4=%llu,hp5=%llu,fb=%llu) "
                             "ver(fp8=%llu,hp4=%llu,hp5=%llu,fb=%llu) "
                             "q85_wmma=%llu dev_hp=%llu,%llu,%llu\n",
                             static_cast<unsigned long long>(stats.moe_phase_fp8_calls[0]),
                             static_cast<unsigned long long>(stats.moe_phase_hp4_calls[0]),
                             static_cast<unsigned long long>(stats.moe_phase_hp5_calls[0]),
                             static_cast<unsigned long long>(stats.moe_phase_hp_fallback[0]),
                             static_cast<unsigned long long>(stats.moe_phase_fp8_calls[1]),
                             static_cast<unsigned long long>(stats.moe_phase_hp4_calls[1]),
                             static_cast<unsigned long long>(stats.moe_phase_hp5_calls[1]),
                             static_cast<unsigned long long>(stats.moe_phase_hp_fallback[1]),
                             static_cast<unsigned long long>(stats.moe_phase_fp8_calls[2]),
                             static_cast<unsigned long long>(stats.moe_phase_hp4_calls[2]),
                             static_cast<unsigned long long>(stats.moe_phase_hp5_calls[2]),
                             static_cast<unsigned long long>(stats.moe_phase_hp_fallback[2]),
                             static_cast<unsigned long long>(stats.moe_phase_q85_wmma_calls[0] +
                                                             stats.moe_phase_q85_wmma_calls[1] +
                                                             stats.moe_phase_q85_wmma_calls[2]),
                             static_cast<unsigned long long>(stats.moe_dev_hp_calls[0]),
                             static_cast<unsigned long long>(stats.moe_dev_hp_calls[1]),
                             static_cast<unsigned long long>(stats.moe_dev_hp_calls[2]));
                std::fprintf(stderr, "deepseek41 verify_widths:");
                for (std::uint32_t w = 1u; w <= 8u; ++w) {
                    if (stats.verify_w_rounds[w] > 0u) {
                        std::fprintf(stderr, " w%u(r=%llu,acc=%llu,com=%llu,ms=%.1f)", w,
                                     static_cast<unsigned long long>(stats.verify_w_rounds[w]),
                                     static_cast<unsigned long long>(stats.verify_w_accepted[w]),
                                     static_cast<unsigned long long>(stats.verify_w_committed[w]),
                                     stats.verify_w_ms[w]);
                    }
                }
                std::fprintf(stderr, "\n");
                std::fprintf(stderr,
                             "deepseek41 attn_diag: score=%.1f(calls=%llu) cand=%.1f topk=%.1f(calls=%llu,large=%llu,avg_clen=%.0f) sparse_attn=%.1f tile_hist=%llu,%llu,%llu,%llu\n",
                             stats.prof_idx_score_ms,
                             static_cast<unsigned long long>(stats.prof_idx_score_calls),
                             stats.prof_idx_cand_ms,
                             stats.prof_idx_topk_ms,
                             static_cast<unsigned long long>(stats.prof_idx_topk_calls),
                             static_cast<unsigned long long>(stats.prof_idx_topk_large),
                             stats.prof_idx_topk_calls > 0u
                                 ? (static_cast<double>(stats.prof_idx_comp_len_sum) /
                                    static_cast<double>(stats.prof_idx_topk_calls))
                                 : 0.0,
                             stats.prof_sparse_attn_ms,
                             static_cast<unsigned long long>(stats.prof_idx_tile_hist[0]),
                             static_cast<unsigned long long>(stats.prof_idx_tile_hist[1]),
                             static_cast<unsigned long long>(stats.prof_idx_tile_hist[2]),
                             static_cast<unsigned long long>(stats.prof_idx_tile_hist[3]));
            }
        }
        if (exec_opt.profile && !ckpt.devices().empty()) {
            std::fprintf(stderr, "deepseek41 vram_post:");
            for (int dev_id : ckpt.devices()) {
                std::size_t free_b = 0u;
                std::size_t total_b = 0u;
                if (hipSetDevice(dev_id) == hipSuccess && hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                    const double used_g = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
                    const double free_g = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
                    std::fprintf(stderr, " gpu%d=%.2f/%.2fGiB(free=%.2fGiB)", dev_id, used_g,
                                 static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0), free_g);
                }
            }
            (void)hipSetDevice(ckpt.devices()[0]);
            std::fprintf(stderr, "\n");
        }
    }

    if (!dump_profile_path.empty()) {
        Status st_p = exec.save_expert_profile(dump_profile_path);
        if (!st_p.ok()) {
            std::fprintf(stderr, "deepseek41 save expert profile failed: %s\n", st_p.message().c_str());
            return 1;
        }
        std::fprintf(stderr, "deepseek41: saved expert profile to %s\n", dump_profile_path.c_str());
    }
    if (!dump_dspark_profile_path.empty()) {
        Status st_dp = exec.save_dspark_expert_profile(dump_dspark_profile_path);
        if (!st_dp.ok()) {
            std::fprintf(stderr, "deepseek41 save dspark expert profile failed: %s\n",
                         st_dp.message().c_str());
            return 1;
        }
        std::fprintf(stderr, "deepseek41: saved dspark expert profile to %s\n",
                     dump_dspark_profile_path.c_str());
    }

    Status st = exec.shutdown();
    if (!st.ok()) {
        std::fprintf(stderr, "deepseek41 exec shutdown error: %s\n", st.message().c_str());
        return 1;
    }
    st = ckpt.shutdown();
    if (!st.ok()) {
        std::fprintf(stderr, "deepseek41 ckpt shutdown error: %s\n", st.message().c_str());
        return 1;
    }
    return rc;
}

}
