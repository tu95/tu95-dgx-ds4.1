#include "webui_server.hpp"

#include "third_party/httplib.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dswebui {

namespace {

constexpr const char* kPromContentType = "text/plain; version=0.0.4; charset=utf-8";
constexpr size_t kMaxStaticFileBytes = 4ULL * 1024 * 1024;   // 4 MiB max per static asset
constexpr size_t kMaxControlBodyBytes = 2ULL * 1024 * 1024;  // 2 MiB max POST body
constexpr size_t kMaxBenchPromptBytes = 4ULL * 1024 * 1024;  // 4 MiB hard cap per bench prompt
constexpr size_t kMaxSseLineBytes = 256ULL * 1024;           // 256 KiB cap on upstream SSE line buffer
constexpr size_t kMaxUpstreamMetricsBytes = 64ULL * 1024;    // 64 KiB cap on scraped /metrics

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

bool is_safe_asset_name(std::string_view name) {
    if (name.empty() || name.size() > 128) return false;
    if (name.front() == '.' || name.find("..") != std::string_view::npos) return false;
    for (char c : name) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_path_within_root(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    auto rit = root.begin();
    auto cit = candidate.begin();
    for (; rit != root.end(); ++rit, ++cit) {
        if (cit == candidate.end() || *rit != *cit) return false;
    }
    return true;
}

bool is_allowed_static_ext(const std::string& ext_lower) {
    return ext_lower == ".html" || ext_lower == ".js" || ext_lower == ".css" ||
           ext_lower == ".svg" || ext_lower == ".png" || ext_lower == ".ico" ||
           ext_lower == ".woff2" || ext_lower == ".txt" || ext_lower == ".json";
}

std::string lower_ext(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

std::string mime_type_for(const std::string& ext_lower) {
    if (ext_lower == ".html") return "text/html; charset=utf-8";
    if (ext_lower == ".js") return "application/javascript; charset=utf-8";
    if (ext_lower == ".css") return "text/css; charset=utf-8";
    if (ext_lower == ".svg") return "image/svg+xml";
    if (ext_lower == ".png") return "image/png";
    if (ext_lower == ".ico") return "image/x-icon";
    if (ext_lower == ".woff2") return "font/woff2";
    if (ext_lower == ".txt") return "text/plain; charset=utf-8";
    if (ext_lower == ".json") return "application/json; charset=utf-8";
    return "application/octet-stream";
}

bool read_regular_file_bounded(const std::filesystem::path& p, size_t max_bytes, std::string& out) {
    out.clear();
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) > max_bytes) {
        ::close(fd);
        return false;
    }
    const size_t expected = static_cast<size_t>(st.st_size);
    out.reserve(expected);
    char buf[16384];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            out.clear();
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        if (out.size() + static_cast<size_t>(n) > max_bytes) {
            out.clear();
            ::close(fd);
            return false;
        }
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return true;
}

std::string json_dump_safe(const ojson& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void add_security_headers(httplib::Response& res, const std::string& cors_origin) {
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("X-Frame-Options", "SAMEORIGIN");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Content-Security-Policy",
                   "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                   "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
                   "base-uri 'none'; frame-ancestors 'self'");
    if (!cors_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, Accept");
    }
}

void send_json(httplib::Response& res, int status, const ojson& obj, const std::string& cors_origin) {
    add_security_headers(res, cors_origin);
    res.set_header("Cache-Control", "no-store");
    res.status = status;
    res.set_content(json_dump_safe(obj), "application/json; charset=utf-8");
}

void send_error(httplib::Response& res, int status, const std::string& msg,
                const std::string& cors_origin,
                const std::string& type = "invalid_request_error",
                const std::string& code = "") {
    ojson err = ojson{{"message", msg}, {"type", type}};
    if (!code.empty()) err["code"] = code;
    send_json(res, status, ojson{{"error", std::move(err)}}, cors_origin);
}

bool sse_write(httplib::DataSink& sink, const std::string& payload) {
    if (!sink.is_writable()) return false;
    return sink.write(payload.data(), payload.size());
}

bool bench_sse_event(httplib::DataSink& sink, const char* event_name, const ojson& payload) {
    std::string wire = "event: ";
    wire.append(event_name);
    wire.append("\ndata: ");
    wire.append(json_dump_safe(payload));
    wire.append("\n\n");
    return sse_write(sink, wire);
}

std::string fmt_size_label(int32_t n) {
    if (n <= 0) return "0";
    if (n >= 1048576) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.1fM", static_cast<double>(n) / 1048576.0);
        return b;
    }
    if (n >= 1024) return std::to_string((n + 512) / 1024) + "K";
    return std::to_string(n);
}

// Build a deterministic prompt string sized approximately to `target_tokens`
// (~3.8 bytes/token for English/code prose) strictly capped at kMaxBenchPromptBytes.
std::string build_bench_prompt(int32_t target_tokens, const std::string& prompt_type,
                               const std::string& salt, int slot_idx) {
    std::string tail;
    if (prompt_type == "code") {
        tail = "Write a clean, complete C++20 lock-free ring buffer implementation with unit tests.";
    } else if (prompt_type == "json") {
        tail = "Return a detailed JSON object describing a 4-node RDMA cluster topology with 16 slots and latency budgets.";
    } else if (prompt_type == "structured") {
        tail = "Provide a structured Markdown architecture review with numbered sections, tables, and bullet points for distributed GPU inference.";
    } else {
        tail = "Write a detailed technical essay explaining memory bandwidth walls, KV-cache compression, and speculative decoding.";
    }

    if (target_tokens <= 64) {
        return "[run=" + salt + " stream=" + std::to_string(slot_idx) + "] " + tail;
    }

    // ~3.8 bytes per token conservative estimate for DeepSeek tokenizer
    const uint64_t want_bytes_u64 = static_cast<uint64_t>(target_tokens) * 38ULL / 10ULL;
    const size_t want_bytes = static_cast<size_t>(std::min<uint64_t>(want_bytes_u64, kMaxBenchPromptBytes));

    std::string out;
    out.reserve(want_bytes + 256);
    out.append("[bench-ctx run=").append(salt).append("]\n");
    static constexpr const char* kBlock =
        "Section telemetry: rank 0 coordinates switchless 200G RDMA ring collectives across four GB10 nodes "
        "executing block-scaled FP4 MoE routing, sparse compressed attention windows, and DSpark draft verification. "
        "Each session snapshot tracks deterministic prefix lineage and KV page eviction thresholds.\n";
    const size_t block_len = std::strlen(kBlock);
    int line_no = 0;
    while (out.size() + block_len + 32 < want_bytes) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "[%06d] ", line_no++);
        out.append(pfx);
        out.append(kBlock, block_len);
    }
    out.append("\n[stream=").append(std::to_string(slot_idx)).append("] ").append(tail);
    return out;
}

// RAII concurrency guard for SSE connections.
struct SseLease {
    std::atomic<int>& counter;
    bool acquired = false;
    SseLease(std::atomic<int>& c, int limit) : counter(c) {
        int cur = counter.load(std::memory_order_acquire);
        while (cur < limit) {
            if (counter.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {
                acquired = true;
                break;
            }
        }
    }
    ~SseLease() {
        if (acquired) counter.fetch_sub(1, std::memory_order_release);
    }
    SseLease(const SseLease&) = delete;
    SseLease& operator=(const SseLease&) = delete;
};

struct BenchLease {
    std::atomic<bool>& flag;
    bool held = false;
    explicit BenchLease(std::atomic<bool>& f) : flag(f) {
        bool expected = false;
        held = flag.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    void release() {
        if (held) {
            flag.store(false, std::memory_order_release);
            held = false;
        }
    }
    ~BenchLease() { release(); }
    BenchLease(const BenchLease&) = delete;
    BenchLease& operator=(const BenchLease&) = delete;
};

struct UpstreamStreamResult {
    bool ok = false;
    int http_status = 0;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    int32_t streamed_chunks = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double wall_ms = 0.0;
    std::string error;
};

// Execute one streaming OpenAI chat/completions request against the admin-configured upstream.
UpstreamStreamResult run_upstream_stream_req(const std::string& host, int port,
                                             const std::string& api_key,
                                             const ojson& req_body,
                                             const std::atomic<bool>& cancel_flag,
                                             std::atomic<int64_t>* live_tok_counter) {
    UpstreamStreamResult r;
    httplib::Client cli(host, port);
    cli.set_connection_timeout(10, 0);
    cli.set_read_timeout(180, 0);
    cli.set_write_timeout(30, 0);

    httplib::Headers hdrs = {{"Accept", "text/event-stream"}};
    if (!api_key.empty()) {
        hdrs.emplace("Authorization", "Bearer " + api_key);
    }

    const std::string body_str = json_dump_safe(req_body);
    const auto t_submit = std::chrono::steady_clock::now();
    auto t_first = t_submit;
    bool got_first = false;
    std::string line_buf;
    line_buf.reserve(4096);

    auto process_line = [&](std::string_view line) {
        if (line.rfind("data:", 0) != 0) return;
        std::string_view payload = line.substr(5);
        while (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
        if (payload.empty() || payload == "[DONE]") return;
        try {
            ojson obj = ojson::parse(payload);
            if (obj.contains("choices") && obj["choices"].is_array() && !obj["choices"].empty()) {
                const auto& ch = obj["choices"][0];
                if (ch.is_object() && ch.contains("delta") && ch["delta"].is_object()) {
                    const auto& d = ch["delta"];
                    bool has_tok = (d.contains("content") && d["content"].is_string() && !d["content"].get_ref<const std::string&>().empty()) ||
                                   (d.contains("reasoning_content") && d["reasoning_content"].is_string() && !d["reasoning_content"].get_ref<const std::string&>().empty());
                    if (has_tok) {
                        if (!got_first) {
                            got_first = true;
                            t_first = std::chrono::steady_clock::now();
                        }
                        ++r.streamed_chunks;
                        if (live_tok_counter) live_tok_counter->fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            if (obj.contains("usage") && obj["usage"].is_object()) {
                const auto& u = obj["usage"];
                if (u.contains("prompt_tokens") && u["prompt_tokens"].is_number_integer()) {
                    r.prompt_tokens = static_cast<int32_t>(std::max<int64_t>(0, u["prompt_tokens"].get<int64_t>()));
                }
                if (u.contains("completion_tokens") && u["completion_tokens"].is_number_integer()) {
                    r.completion_tokens = static_cast<int32_t>(std::max<int64_t>(0, u["completion_tokens"].get<int64_t>()));
                }
                if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object() &&
                    u["prompt_tokens_details"].contains("cached_tokens") &&
                    u["prompt_tokens_details"]["cached_tokens"].is_number_integer()) {
                    r.cached_tokens = static_cast<int32_t>(std::max<int64_t>(0, u["prompt_tokens_details"]["cached_tokens"].get<int64_t>()));
                }
            }
        } catch (...) {
            // Ignore malformed SSE frame gracefully
        }
    };

    int resp_status = 0;
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = "/v1/chat/completions";
    hreq.headers = hdrs;
    hreq.headers.emplace("Content-Type", "application/json");
    hreq.body = body_str;
    hreq.response_handler = [&](const httplib::Response& resp) -> bool {
        resp_status = resp.status;
        return !cancel_flag.load(std::memory_order_acquire);
    };
    hreq.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
        if (cancel_flag.load(std::memory_order_acquire)) return false;
        if (resp_status != 200) return true;
        for (size_t i = 0; i < len; ++i) {
            char c = data[i];
            if (c == '\n') {
                if (!line_buf.empty() && line_buf.back() == '\r') line_buf.pop_back();
                process_line(line_buf);
                line_buf.clear();
            } else if (line_buf.size() < kMaxSseLineBytes) {
                line_buf.push_back(c);
            }
        }
        return !cancel_flag.load(std::memory_order_acquire);
    };
    auto res = cli.send(hreq);

    const auto t_end = std::chrono::steady_clock::now();
    r.wall_ms = std::chrono::duration<double, std::milli>(t_end - t_submit).count();
    r.http_status = resp_status;

    if (cancel_flag.load(std::memory_order_acquire)) {
        r.error = "cancelled";
        return r;
    }
    if (!res) {
        r.error = "upstream connection failed";
        return r;
    }
    if (resp_status != 200) {
        r.error = "upstream HTTP " + std::to_string(resp_status);
        return r;
    }
    if (!line_buf.empty()) {
        if (line_buf.back() == '\r') line_buf.pop_back();
        process_line(line_buf);
    }
    if (r.completion_tokens <= 0) r.completion_tokens = r.streamed_chunks;
    if (!got_first) t_first = t_end;
    r.ttft_ms = std::max(0.0, std::chrono::duration<double, std::milli>(t_first - t_submit).count());
    r.decode_ms = std::max(0.0, std::chrono::duration<double, std::milli>(t_end - t_first).count());
    r.ok = (r.completion_tokens > 0 || got_first);
    if (!r.ok && r.error.empty()) r.error = "empty completion";
    return r;
}

}  // namespace

bool load_key_file(const std::string& path, std::string& out, std::string& err, bool check_mode_0600) {
    out.clear();
    err.clear();
    if (path.empty()) return true;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        err = "cannot open key file (or symlink refused): " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "key file is not a regular file: " + path;
        return false;
    }
    if (check_mode_0600 && (st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "key file permissions too open (require chmod 600): " + path;
        return false;
    }
    if (st.st_size < 0 || st.st_size > 4096) {
        ::close(fd);
        err = "key file size invalid (>4 KiB): " + path;
        return false;
    }
    std::string raw;
    char buf[512];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "read error on key file: " + path;
            return false;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > 4096) {
            ::close(fd);
            err = "key file grew past 4 KiB: " + path;
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    out = trim_ws(raw);
    if (out.empty()) {
        err = "key file is empty: " + path;
        return false;
    }
    return true;
}

bool parse_http_upstream(const std::string& url, std::string& host_out, int& port_out) {
    host_out.clear();
    port_out = 0;
    std::string s = trim_ws(url);
    if (s.rfind("http://", 0) != 0) return false;
    std::string rest = s.substr(7);
    // Strip optional trailing slash only; reject paths/queries/credentials
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    if (rest.empty()) return false;
    if (rest.find('@') != std::string::npos || rest.find('/') != std::string::npos ||
        rest.find('?') != std::string::npos || rest.find('#') != std::string::npos) {
        return false;
    }
    std::string host;
    int port = 80;
    auto colon = rest.rfind(':');
    if (colon != std::string::npos) {
        host = rest.substr(0, colon);
        std::string pstr = rest.substr(colon + 1);
        if (pstr.empty() || pstr.size() > 5) return false;
        for (char c : pstr) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        }
        long pval = std::strtol(pstr.c_str(), nullptr, 10);
        if (pval < 1 || pval > 65535) return false;
        port = static_cast<int>(pval);
    } else {
        host = rest;
    }
    if (host.empty() || host.size() > 253) return false;
    for (char c : host) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '-';
        if (!ok) return false;
    }
    host_out = std::move(host);
    port_out = port;
    return true;
}

struct WebUiServer::Impl {
    httplib::Server svr;
    std::thread srv_thread;
    std::thread scraper_thread;
    std::filesystem::path web_root;
    std::string upstream_host;
    int upstream_port = 0;
    bool has_upstream = false;
    std::atomic<bool> bench_busy{false};

    void setup_routes(WebUiServer& self);
    bool check_auth(const WebUiServer& self, const httplib::Request& req, httplib::Response& res) const;
    void serve_static_asset(const WebUiServer& self, const std::filesystem::path& rel, httplib::Response& res) const;
    void handle_api_bench(WebUiServer& self, const httplib::Request& req, httplib::Response& res);
    void scraper_loop(WebUiServer& self);
};

bool WebUiServer::Impl::check_auth(const WebUiServer& self, const httplib::Request& req,
                                   httplib::Response& res) const {
    if (self.cfg_.api_key.empty()) return true;
    std::string supplied;
    if (req.has_header("Authorization")) {
        std::string auth = req.get_header_value("Authorization");
        if (auth.rfind("Bearer ", 0) == 0 || auth.rfind("bearer ", 0) == 0) {
            supplied = trim_ws(auth.substr(7));
        }
    }
    if (supplied.empty() && req.has_header("x-api-key")) {
        supplied = trim_ws(req.get_header_value("x-api-key"));
    }
    if (!supplied.empty() && constant_time_eq(supplied, self.cfg_.api_key)) {
        return true;
    }
    send_error(res, 401, "Invalid API key", self.cfg_.cors_allow_origin,
               "authentication_error", "invalid_api_key");
    return false;
}

void WebUiServer::Impl::serve_static_asset(const WebUiServer& self, const std::filesystem::path& rel,
                                           httplib::Response& res) const {
    add_security_headers(res, self.cfg_.cors_allow_origin);
    if (web_root.empty()) {
        res.status = 404;
        res.set_content("Web root unavailable", "text/plain; charset=utf-8");
        return;
    }
    std::error_code ec;
    const std::filesystem::path candidate = std::filesystem::weakly_canonical(web_root / rel, ec);
    if (ec || !is_path_within_root(web_root, candidate)) {
        res.status = 403;
        res.set_content("Forbidden", "text/plain; charset=utf-8");
        return;
    }
    const std::string ext = lower_ext(candidate);
    if (!is_allowed_static_ext(ext)) {
        res.status = 403;
        res.set_content("Forbidden asset type", "text/plain; charset=utf-8");
        return;
    }
    std::string bytes;
    if (!read_regular_file_bounded(candidate, kMaxStaticFileBytes, bytes)) {
        res.status = 404;
        res.set_content("Not found", "text/plain; charset=utf-8");
        return;
    }
    res.set_header("Cache-Control", ext == ".woff2" ? "public, max-age=86400" : "no-cache");
    res.status = 200;
    res.set_content(std::move(bytes), mime_type_for(ext));
}

void WebUiServer::Impl::scraper_loop(WebUiServer& self) {
    while (!self.stopping_.load(std::memory_order_acquire)) {
        for (int i = 0; i < 10 && !self.stopping_.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (self.stopping_.load(std::memory_order_acquire) || !has_upstream) break;

        httplib::Client cli(upstream_host, upstream_port);
        cli.set_connection_timeout(2, 0);
        cli.set_read_timeout(2, 0);
        std::string body;
        auto res = cli.Get("/metrics", [&](const char* data, size_t len) -> bool {
            if (body.size() + len > kMaxUpstreamMetricsBytes) return false;
            body.append(data, len);
            return true;
        });
        if (!res || res->status != 200) {
            self.hub_.set_engine_alive(false);
            continue;
        }
        self.hub_.set_engine_alive(true);

        int32_t running = 0, waiting = 0;
        uint64_t gen_tot = 0, prompt_tot = 0, cached_tot = 0, ttft_cnt = 0, pf_cnt = 0;
        double ttft_sum = 0.0, pf_sum = 0.0;
        std::istringstream iss(body);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == '#') continue;
            auto sp = line.rfind(' ');
            if (sp == std::string::npos) continue;
            std::string_view key(line.data(), sp);
            const char* vstr = line.c_str() + sp + 1;
            double v = std::strtod(vstr, nullptr);
            if (!std::isfinite(v) || v < 0.0) continue;
            if (key == "tensorfold:requests_running") running = static_cast<int32_t>(std::min(v, 1000.0));
            else if (key == "tensorfold:requests_waiting") waiting = static_cast<int32_t>(std::min(v, 100000.0));
            else if (key == "tensorfold:generation_tokens_total") gen_tot = static_cast<uint64_t>(v);
            else if (key == "tensorfold:prompt_tokens_total") prompt_tot = static_cast<uint64_t>(v);
            else if (key == "tensorfold:prompt_tokens_cached_total") cached_tot = static_cast<uint64_t>(v);
            else if (key == "tensorfold:time_to_first_token_seconds_sum") ttft_sum = v;
            else if (key == "tensorfold:time_to_first_token_seconds_count") ttft_cnt = static_cast<uint64_t>(v);
            else if (key == "tensorfold:request_prefill_seconds_sum") pf_sum = v;
            else if (key == "tensorfold:request_prefill_seconds_count") pf_cnt = static_cast<uint64_t>(v);
        }
        self.hub_.update_upstream_metrics(running, waiting, gen_tot, prompt_tot, cached_tot,
                                          ttft_sum, ttft_cnt, pf_sum, pf_cnt);
    }
}

void WebUiServer::Impl::handle_api_bench(WebUiServer& self, const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(self, req, res)) return;
    if (!has_upstream) {
        send_error(res, 503, "Benchmark upstream URL not configured (--web-upstream)",
                   self.cfg_.cors_allow_origin, "server_error", "no_upstream");
        return;
    }

    ojson body;
    try {
        body = ojson::parse(req.body);
        if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
    } catch (const std::exception& e) {
        send_error(res, 400, std::string("Invalid JSON: ") + e.what(), self.cfg_.cors_allow_origin);
        return;
    }

    struct BenchSpec {
        std::string mode = "decode";  // "decode" | "prefill"
        std::vector<int32_t> concurrency;
        std::string prompt_type = "code";
        int32_t max_tokens = 256;
        double temperature = 0.0;
        bool thinking = false;
        int32_t start_ctx = 0;
        std::vector<int32_t> sizes;
    } spec;

    const int32_t max_slots = std::clamp(self.hub_.info().max_slots, 1, kMaxSlots);
    const int32_t max_ctx = std::max(1024, self.hub_.info().max_context);

    if (body.contains("mode") && body["mode"].is_string()) {
        std::string m = body["mode"].get<std::string>();
        if (m == "prefill") spec.mode = "prefill";
    }
    if (body.contains("prompt_type") && body["prompt_type"].is_string()) {
        std::string pt = body["prompt_type"].get<std::string>();
        if (pt == "code" || pt == "structured" || pt == "prose" || pt == "json") {
            spec.prompt_type = std::move(pt);
        }
    }
    if (body.contains("max_tokens") && body["max_tokens"].is_number()) {
        spec.max_tokens = std::clamp<int32_t>(static_cast<int32_t>(body["max_tokens"].get<int64_t>()), 1, 4096);
    }
    if (body.contains("temperature") && body["temperature"].is_number()) {
        double t = body["temperature"].get<double>();
        spec.temperature = std::isfinite(t) ? std::clamp(t, 0.0, 2.0) : 0.0;
    }
    if (body.contains("thinking") && body["thinking"].is_boolean()) {
        spec.thinking = body["thinking"].get<bool>();
    }
    if (body.contains("start_ctx") && body["start_ctx"].is_number()) {
        int64_t sc = body["start_ctx"].get<int64_t>();
        spec.start_ctx = static_cast<int32_t>(std::clamp<int64_t>(sc, 0, max_ctx - 512));
    }

    if (spec.mode == "decode") {
        std::set<int32_t> uniq;
        if (body.contains("concurrency") && body["concurrency"].is_array()) {
            for (const auto& x : body["concurrency"]) {
                if (!x.is_number() || uniq.size() >= 8) continue;
                int64_t v = x.get<int64_t>();
                if (v >= 1 && v <= max_slots) uniq.insert(static_cast<int32_t>(v));
            }
        }
        if (uniq.empty()) {
            for (int32_t d : {1, 4, 8, 16}) {
                if (d <= max_slots) uniq.insert(d);
            }
            if (uniq.empty()) uniq.insert(1);
        }
        spec.concurrency.assign(uniq.begin(), uniq.end());
    } else {
        std::set<int32_t> uniq;
        if (body.contains("sizes") && body["sizes"].is_array()) {
            for (const auto& x : body["sizes"]) {
                if (!x.is_number() || uniq.size() >= 10) continue;
                int64_t v = x.get<int64_t>();
                if (v >= 256 && v <= max_ctx - 64) uniq.insert(static_cast<int32_t>(v));
            }
        }
        if (uniq.empty()) {
            for (int32_t d : {4096, 16384, 65536}) {
                if (d <= max_ctx - 64) uniq.insert(d);
            }
        }
        spec.sizes.assign(uniq.begin(), uniq.end());
    }

    auto lease = std::make_shared<BenchLease>(bench_busy);
    if (!lease->held) {
        send_error(res, 409, "Another benchmark run is already active",
                   self.cfg_.cors_allow_origin, "conflict", "bench_busy");
        return;
    }

    add_security_headers(res, self.cfg_.cors_allow_origin);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    const std::string up_host = upstream_host;
    const int up_port = upstream_port;
    const std::string up_key = self.cfg_.upstream_api_key;
    const std::string model_name = self.hub_.info().model_name;

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [&self, lease, spec, up_host, up_port, up_key, model_name](size_t, httplib::DataSink& sink) -> bool {
            const std::string run_id = random_hex(8);
            bool cancelled = false;

            auto is_aborted = [&]() -> bool {
                return cancelled || self.stopping_.load(std::memory_order_acquire) || !sink.is_writable();
            };

            auto run_wave = [&](const std::vector<ojson>& bodies,
                                const std::function<bool(int64_t, double, double)>& on_tick)
                -> std::vector<UpstreamStreamResult> {
                const size_t n = bodies.size();
                std::vector<UpstreamStreamResult> outs(n);
                std::atomic<bool> wave_cancel{false};
                std::atomic<int64_t> live_toks{0};
                std::atomic<size_t> done_cnt{0};

                const auto t0 = std::chrono::steady_clock::now();
                std::vector<std::thread> workers;
                workers.reserve(n);
                for (size_t k = 0; k < n; ++k) {
                    workers.emplace_back([&, k]() {
                        outs[k] = run_upstream_stream_req(up_host, up_port, up_key, bodies[k], wave_cancel, &live_toks);
                        done_cnt.fetch_add(1, std::memory_order_release);
                    });
                }

                while (done_cnt.load(std::memory_order_acquire) < n) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    if (is_aborted()) {
                        cancelled = true;
                        wave_cancel.store(true, std::memory_order_release);
                        break;
                    }
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const int64_t cur = live_toks.load(std::memory_order_relaxed);
                    const double rate = (el > 0.1 && cur > 0) ? (static_cast<double>(cur) / el) : 0.0;
                    if (on_tick && !on_tick(cur, rate, el)) {
                        cancelled = true;
                        wave_cancel.store(true, std::memory_order_release);
                        break;
                    }
                }
                for (auto& th : workers) {
                    if (th.joinable()) th.join();
                }
                return outs;
            };

            auto make_req = [&](const std::string& prompt, int32_t max_tok) -> ojson {
                ojson body = ojson{
                    {"model", model_name},
                    {"messages", ojson::array({ojson{{"role", "user"}, {"content", prompt}}})},
                    {"max_tokens", max_tok},
                    {"temperature", spec.temperature},
                    {"stream", true},
                    {"stream_options", ojson{{"include_usage", true}}},
                };
                if (!spec.thinking) {
                    body["chat_template_kwargs"] = ojson{{"enable_thinking", false}};
                }
                return body;
            };

            if (spec.mode == "decode") {
                const size_t total_lv = spec.concurrency.size();
                self.hub_.log("bench", "info",
                              "Server-side decode bench started: levels=" + std::to_string(total_lv) +
                              ", type=" + spec.prompt_type + ", max_tokens=" + std::to_string(spec.max_tokens) +
                              ", start_ctx=" + std::to_string(spec.start_ctx));

                for (size_t i = 0; i < total_lv && !is_aborted(); ++i) {
                    const int32_t c = spec.concurrency[i];
                    const std::string lbl = "x" + std::to_string(c);
                    const int base_pct = static_cast<int>((i * 100) / total_lv);
                    const int next_pct = static_cast<int>(((i + 1) * 100) / total_lv);

                    bool warmed = false;
                    const std::string wave_salt = run_id + "_c" + std::to_string(c);
                    if (spec.start_ctx > 0) {
                        if (!bench_sse_event(sink, "status", ojson{
                                {"phase", "warming"}, {"label", lbl},
                                {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                                {"progressPct", base_pct},
                            })) {
                            cancelled = true;
                            break;
                        }
                        std::vector<ojson> warm_reqs;
                        warm_reqs.reserve(static_cast<size_t>(c));
                        for (int32_t k = 0; k < c; ++k) {
                            warm_reqs.push_back(make_req(build_bench_prompt(spec.start_ctx, spec.prompt_type, wave_salt, k), 1));
                        }
                        auto wout = run_wave(warm_reqs, [&](int64_t, double, double el) {
                            return bench_sse_event(sink, "status", ojson{
                                {"phase", "warming"}, {"label", lbl},
                                {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                                {"progressPct", base_pct}, {"elapsedSec", std::round(el * 10.0) / 10.0},
                            });
                        });
                        if (cancelled) break;
                        warmed = std::all_of(wout.begin(), wout.end(), [](const UpstreamStreamResult& x) { return x.ok; });
                    }

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }

                    std::vector<ojson> reqs;
                    reqs.reserve(static_cast<size_t>(c));
                    for (int32_t k = 0; k < c; ++k) {
                        reqs.push_back(make_req(build_bench_prompt(spec.start_ctx, spec.prompt_type, wave_salt, k), spec.max_tokens));
                    }

                    const auto t_wave0 = std::chrono::steady_clock::now();
                    auto outs = run_wave(reqs, [&](int64_t toks, double rate, double el) {
                        return bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                            {"progressPct", base_pct},
                            {"liveToks", toks},
                            {"liveRate", std::round(rate * 10.0) / 10.0},
                            {"elapsedSec", std::round(el * 10.0) / 10.0},
                        });
                    });
                    if (cancelled) break;

                    int ok_cnt = 0, fail_cnt = 0;
                    int64_t total_comp = 0;
                    int32_t ctx_toks = 0, cached_toks = 0;
                    double ttft_sum = 0.0, tps_sum = 0.0, max_dec_s = 0.0;
                    std::string first_err;
                    for (const auto& o : outs) {
                        if (o.ok) {
                            ++ok_cnt;
                            total_comp += o.completion_tokens;
                            ctx_toks = std::max(ctx_toks, o.prompt_tokens);
                            cached_toks = std::max(cached_toks, o.cached_tokens);
                            ttft_sum += o.ttft_ms;
                            const double ds = o.decode_ms / 1000.0;
                            max_dec_s = std::max(max_dec_s, ds);
                            if (ds > 0.0 && o.completion_tokens > 0) {
                                tps_sum += static_cast<double>(std::max<int32_t>(1, o.completion_tokens - 1)) / ds;
                            }
                        } else {
                            ++fail_cnt;
                            if (first_err.empty()) first_err = o.error;
                        }
                    }

                    const double wave_s = std::max(0.001, std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_wave0).count());
                    const double agg_tps = (max_dec_s > 0.0 && total_comp > 0)
                        ? (static_cast<double>(total_comp) / max_dec_s)
                        : (static_cast<double>(total_comp) / wave_s);
                    const double mean_tps = ok_cnt > 0 ? (tps_sum / static_cast<double>(ok_cnt)) : 0.0;
                    const double mean_ttft = ok_cnt > 0 ? (ttft_sum / static_cast<double>(ok_cnt)) : 0.0;

                    ojson res_obj = ojson{
                        {"concurrency", c},
                        {"streamsOk", ok_cnt},
                        {"streamsFailed", fail_cnt},
                        {"aggregateDecodeTps", std::round(agg_tps * 10.0) / 10.0},
                        {"meanDecodeTps", std::round(mean_tps * 10.0) / 10.0},
                        {"meanTtftMs", std::round(mean_ttft * 10.0) / 10.0},
                        {"totalCompletionTokens", total_comp},
                        {"contextTokens", spec.start_ctx > 0 ? ctx_toks : 0},
                        {"cachedTokens", cached_toks},
                        {"warmed", warmed},
                        {"al", 0.0},
                        {"progressPct", next_pct},
                        {"error", fail_cnt > 0 ? ojson(first_err.empty() ? "failed" : first_err) : ojson(nullptr)},
                    };
                    if (ok_cnt > 0) {
                        char lbuf[256];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench decode x%d (ctx=%d cached=%d%s): agg=%.1f tok/s, per_stream=%.1f tok/s, TTFT=%.0fms",
                                      c, ctx_toks, cached_toks, warmed ? " warmed" : "", agg_tps, mean_tps, mean_ttft);
                        self.hub_.log("bench", "info", lbuf);
                    }
                    if (!bench_sse_event(sink, "result", res_obj)) {
                        cancelled = true;
                        break;
                    }
                }
            } else {
                const size_t total_sz = spec.sizes.size();
                self.hub_.log("bench", "info",
                              "Server-side prefill bench started: points=" + std::to_string(total_sz));

                for (size_t i = 0; i < total_sz && !is_aborted(); ++i) {
                    const int32_t sz = spec.sizes[i];
                    const std::string lbl = fmt_size_label(sz);
                    const int base_pct = static_cast<int>((i * 100) / total_sz);
                    const int next_pct = static_cast<int>(((i + 1) * 100) / total_sz);

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }

                    // Unique salt guarantees cold prefill (zero KV cache reuse)
                    std::string prompt = build_bench_prompt(sz, "prose", run_id + "_pf_" + std::to_string(sz), 0);
                    std::vector<ojson> reqs = {make_req(prompt, 4)};
                    auto outs = run_wave(reqs, [&](int64_t, double, double el) {
                        return bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct}, {"elapsedSec", std::round(el * 10.0) / 10.0},
                        });
                    });
                    if (cancelled) break;

                    const auto& o = outs[0];
                    ojson res_obj;
                    if (o.ok) {
                        const int32_t pt = o.prompt_tokens > 0 ? o.prompt_tokens : sz;
                        const int32_t ct = std::clamp(o.cached_tokens, 0, pt);
                        const int32_t comp = std::max<int32_t>(1, pt - ct);
                        const double pf_tps = (o.ttft_ms > 0.0) ? (static_cast<double>(comp) / (o.ttft_ms / 1000.0)) : 0.0;
                        res_obj = ojson{
                            {"targetTokens", sz},
                            {"promptTokens", pt},
                            {"cachedTokens", ct},
                            {"ttftMs", std::round(o.ttft_ms * 10.0) / 10.0},
                            {"promptMs", std::round(o.ttft_ms * 10.0) / 10.0},
                            {"prefillTps", std::round(pf_tps * 10.0) / 10.0},
                            {"progressPct", next_pct},
                            {"error", nullptr},
                        };
                        char lbuf[192];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench prefill %s (%d tok, cached=%d): %.1f tok/s, TTFT=%.0fms",
                                      lbl.c_str(), pt, ct, pf_tps, o.ttft_ms);
                        self.hub_.log("bench", "info", lbuf);
                    } else {
                        res_obj = ojson{
                            {"targetTokens", sz},
                            {"promptTokens", 0},
                            {"cachedTokens", 0},
                            {"ttftMs", 0.0},
                            {"promptMs", 0.0},
                            {"prefillTps", 0.0},
                            {"progressPct", next_pct},
                            {"error", o.error.empty() ? "failed" : o.error},
                        };
                    }
                    if (!bench_sse_event(sink, "result", res_obj)) {
                        cancelled = true;
                        break;
                    }
                }
            }

            if (!cancelled) {
                bench_sse_event(sink, "done", ojson{{"status", "completed"}, {"error", nullptr}});
            }
            sink.done();
            lease->release();
            return true;
        });
}

void WebUiServer::Impl::setup_routes(WebUiServer& self) {
    svr.set_payload_max_length(kMaxControlBodyBytes);
    svr.set_read_timeout(15, 0);
    svr.set_write_timeout(300, 0);
    svr.set_keep_alive_max_count(64);
    const size_t pool_n = static_cast<size_t>(std::clamp(self.cfg_.thread_pool_size, 8, 64));
    const int eff_max_sse = std::min(std::clamp(self.cfg_.max_sse_clients, 2, 32),
                                     std::max(2, static_cast<int>(pool_n) / 2));
    svr.new_task_queue = [pool_n]() { return new httplib::ThreadPool(pool_n); };

    if (!self.cfg_.cors_allow_origin.empty()) {
        svr.Options(R"(.*)", [&self](const httplib::Request&, httplib::Response& res) {
            add_security_headers(res, self.cfg_.cors_allow_origin);
            res.status = 204;
        });
    }

    // ---- Static Web UI Assets (strict canonical root containment + allowlist) ----
    svr.Get("/", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "index.html", res);
    });
    svr.Get("/index.html", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "index.html", res);
    });
    svr.Get("/api-monitor", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "monitor.html", res);
    });
    svr.Get("/monitor", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "monitor.html", res);
    });
    svr.Get(R"(/web/([^/]+))", [this, &self](const httplib::Request& req, httplib::Response& res) {
        const std::string fname = req.matches[1].str();
        if (!is_safe_asset_name(fname)) {
            add_security_headers(res, self.cfg_.cors_allow_origin);
            res.status = 400;
            res.set_content("Invalid asset path", "text/plain; charset=utf-8");
            return;
        }
        serve_static_asset(self, std::filesystem::path(fname), res);
    });
    svr.Get(R"(/fonts/([^/]+))", [this, &self](const httplib::Request& req, httplib::Response& res) {
        const std::string fname = req.matches[1].str();
        if (!is_safe_asset_name(fname)) {
            add_security_headers(res, self.cfg_.cors_allow_origin);
            res.status = 400;
            res.set_content("Invalid font path", "text/plain; charset=utf-8");
            return;
        }
        serve_static_asset(self, std::filesystem::path("fonts") / fname, res);
    });

    // ---- Health & Server Info ----
    auto handle_health = [&self](const httplib::Request&, httplib::Response& res) {
        const bool ok = self.hub_.is_engine_alive();
        send_json(res, ok ? 200 : 503, ojson{
            {"status", ok ? "ok" : "unavailable"},
            {"engine", self.hub_.info().engine_name},
            {"model", self.hub_.info().model_name},
            {"api_key", !self.cfg_.api_key.empty()},
        }, self.cfg_.cors_allow_origin);
    };
    svr.Get("/health", handle_health);
    svr.Get("/api/health", handle_health);

    svr.Get("/api/extra/version", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        const auto& info = self.hub_.info();
        send_json(res, 200, ojson{
            {"engine", info.engine_name},
            {"version", info.version},
            {"commit", info.commit},
        }, self.cfg_.cors_allow_origin);
    });

    svr.Get("/get_server_info", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        const auto& info = self.hub_.info();
        send_json(res, 200, ojson{
            {"engine", info.engine_name},
            {"version", info.version},
            {"served_model_name", info.model_name},
            {"host", self.cfg_.host},
            {"port", self.bound_port()},
            {"world_size", info.world_size},
            {"max_slots", info.max_slots},
            {"max_context", info.max_context},
            {"kv_dtype", info.kv_dtype},
            {"dense_dtype", info.dense_dtype},
            {"enable_spec", info.enable_spec},
            {"enable_ced", info.enable_ced},
            {"enable_vision", info.enable_vision},
            {"gpu_name", info.gpu_name},
            {"interconnect", info.interconnect},
            {"cuda_version", info.cuda_version},
            {"has_upstream_bench", has_upstream},
        }, self.cfg_.cors_allow_origin);
    });

    // ---- Metrics (Prometheus default; JSON when ?format=json or Accept: application/json) ----
    svr.Get("/metrics", [this, &self](const httplib::Request& req, httplib::Response& res) {
        bool want_json = (req.has_param("format") && req.get_param_value("format") == "json");
        if (!want_json && req.has_header("Accept")) {
            const std::string acc = req.get_header_value("Accept");
            if (acc.find("application/json") != std::string::npos &&
                acc.find("text/plain") == std::string::npos) {
                want_json = true;
            }
        }
        if (want_json) {
            if (!check_auth(self, req, res)) return;
            send_json(res, 200, self.hub_.build_state_json(), self.cfg_.cors_allow_origin);
            return;
        }
        add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.status = 200;
        res.set_content(self.hub_.render_prometheus(self.hub_.is_engine_alive()), kPromContentType);
    });

    // ---- Real-Time State & Slots ----
    auto handle_status = [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        send_json(res, 200, self.hub_.build_state_json(), self.cfg_.cors_allow_origin);
    };
    svr.Get("/status", handle_status);
    svr.Get("/v1/status", handle_status);

    svr.Get("/slots", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        send_json(res, 200, self.hub_.build_slots_json(), self.cfg_.cors_allow_origin);
    });

    // ---- Real-Time SSE State Stream (bounded concurrency via SseLease) ----
    svr.Get("/api/state/stream", [this, &self, eff_max_sse](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        auto lease = std::make_shared<SseLease>(self.active_sse_, eff_max_sse);
        if (!lease->acquired) {
            res.set_header("Retry-After", "2");
            send_error(res, 429, "Too many concurrent SSE dashboard streams",
                       self.cfg_.cors_allow_origin, "rate_limit_error", "sse_limit");
            return;
        }
        add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&self, lease](size_t, httplib::DataSink& sink) -> bool {
                uint64_t seq = 0;
                while (!self.stopping_.load(std::memory_order_acquire)) {
                    ojson st = self.hub_.build_state_json();
                    std::string wire = "data: " + json_dump_safe(st) + "\n\n";
                    if (!sse_write(sink, wire)) return false;
                    self.hub_.wait_state_tick(seq, 1000, self.stopping_);
                }
                sink.done();
                return true;
            });
    });

    // ---- Logs & Logs SSE Stream ----
    svr.Get("/api/logs", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        int64_t after = 0;
        if (req.has_param("after")) {
            after = std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10));
        }
        std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
        send_json(res, 200, self.hub_.logs_snapshot(after, inst), self.cfg_.cors_allow_origin);
    });

    svr.Get("/api/logs/stream", [this, &self, eff_max_sse](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        auto lease = std::make_shared<SseLease>(self.active_sse_, eff_max_sse);
        if (!lease->acquired) {
            res.set_header("Retry-After", "2");
            send_error(res, 429, "Too many concurrent SSE streams",
                       self.cfg_.cors_allow_origin, "rate_limit_error", "sse_limit");
            return;
        }
        int64_t after = 0;
        if (req.has_param("after")) {
            after = std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10));
        }
        std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
        add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&self, lease, after, inst](size_t, httplib::DataSink& sink) mutable -> bool {
                ojson init = self.hub_.logs_snapshot(after, inst);
                if (!sse_write(sink, "data: " + json_dump_safe(init) + "\n\n")) return false;
                after = init["next"].get<int64_t>();
                inst = init["instance_id"].get<std::string>();
                while (!self.stopping_.load(std::memory_order_acquire)) {
                    ojson batch = self.hub_.logs_wait_next(after, inst, 2000, self.stopping_);
                    if (self.stopping_.load(std::memory_order_acquire)) break;
                    if (!batch["lines"].empty() || batch["reset"].get<bool>() || batch["dropped"].get<bool>()) {
                        if (!sse_write(sink, "data: " + json_dump_safe(batch) + "\n\n")) return false;
                        after = batch["next"].get<int64_t>();
                    } else {
                        if (!sse_write(sink, ": keepalive\n\n")) return false;
                    }
                }
                sink.done();
                return true;
            });
    });

    // ---- API Request Monitor ----
    svr.Get("/api/monitor", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        std::string id = req.has_param("id") ? req.get_param_value("id").substr(0, 64) : "";
        ojson snap = self.hub_.monitor_snapshot(id);
        if (!id.empty() && snap.is_null()) {
            send_error(res, 404, "Request record not found", self.cfg_.cors_allow_origin, "not_found");
            return;
        }
        send_json(res, 200, snap, self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/monitor/clear", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        int remaining = self.hub_.monitor_clear();
        send_json(res, 200, ojson{{"cleared", true}, {"remaining", remaining}}, self.cfg_.cors_allow_origin);
    });

    // ---- Pricing & Totals Reset ----
    svr.Post("/api/pricing", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        try {
            ojson body = ojson::parse(req.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            auto read_num = [&](const char* k, double def) -> double {
                auto it = body.find(k);
                if (it == body.end() || it->is_null()) return def;
                if (!it->is_number()) throw std::invalid_argument(std::string("field must be numeric: ") + k);
                double v = it->get<double>();
                if (!std::isfinite(v) || v < 0.0 || v > 1e6) {
                    throw std::invalid_argument(std::string("field out of range [0, 1e6]: ") + k);
                }
                return v;
            };
            double pin = read_num("cost_input_per_million", 0.0);
            double pout = read_num("cost_output_per_million", 0.0);
            std::optional<double> cw, ch;
            if (body.contains("cost_cache_write_per_million") && !body["cost_cache_write_per_million"].is_null()) {
                cw = read_num("cost_cache_write_per_million", pin);
            }
            if (body.contains("cost_cache_hit_per_million") && !body["cost_cache_hit_per_million"].is_null()) {
                ch = read_num("cost_cache_hit_per_million", pin);
            }
            self.hub_.set_pricing(pin, pout, cw, ch);
            send_json(res, 200, ojson{{"ok", true}}, self.cfg_.cors_allow_origin);
        } catch (const std::exception& e) {
            send_error(res, 400, e.what(), self.cfg_.cors_allow_origin);
        }
    });

    svr.Post("/api/totals-reset", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        self.hub_.reset_totals();
        send_json(res, 200, ojson{{"ok", true}}, self.cfg_.cors_allow_origin);
    });

    // ---- Server-Side Concurrent Benchmark (SSE) ----
    svr.Post("/api/bench", [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_api_bench(self, req, res);
    });
}

WebUiServer::WebUiServer(TelemetryHub& hub, WebUiConfig cfg)
    : hub_(hub), cfg_(std::move(cfg)), impl_(std::make_unique<Impl>()) {
    std::error_code ec;
    std::filesystem::path wd(cfg_.web_dir);
    if (!std::filesystem::exists(wd / "index.html", ec)) {
        for (const char* cand : {"web", "../web", "../../web", "ds41f-4xgx10-switchless/web"}) {
            if (std::filesystem::exists(std::filesystem::path(cand) / "index.html", ec)) {
                wd = cand;
                break;
            }
        }
    }
    if (std::filesystem::exists(wd / "index.html", ec)) {
        impl_->web_root = std::filesystem::weakly_canonical(wd, ec);
    }
    if (!cfg_.upstream_url.empty()) {
        impl_->has_upstream = parse_http_upstream(cfg_.upstream_url, impl_->upstream_host, impl_->upstream_port);
        if (!impl_->has_upstream) {
            hub_.log("webui", "warn", "Invalid upstream URL ignored: " + cfg_.upstream_url, true);
        }
    }
    impl_->setup_routes(*this);
}

WebUiServer::~WebUiServer() {
    stop();
}

int WebUiServer::run() {
    stopping_.store(false, std::memory_order_release);
    hub_.start_sampler();
    if (cfg_.scrape_upstream_metrics && impl_->has_upstream) {
        impl_->scraper_thread = std::thread(&Impl::scraper_loop, impl_.get(), std::ref(*this));
    }
    bound_port_.store(cfg_.port, std::memory_order_release);
    hub_.log("webui", "info",
             "Pure C++20 Web UI serving " + hub_.info().engine_name + " on http://" + cfg_.host + ":" +
             std::to_string(cfg_.port) + " (slots=" + std::to_string(hub_.info().max_slots) +
             ", max_ctx=" + std::to_string(hub_.info().max_context) +
             ", web_dir=" + impl_->web_root.string() + ")",
             true);
    const bool ok = impl_->svr.listen(cfg_.host, cfg_.port);
    stop();
    return ok ? 0 : 1;
}

int WebUiServer::start_async() {
    stopping_.store(false, std::memory_order_release);
    hub_.start_sampler();
    int port = cfg_.port;
    if (port == 0) {
        port = impl_->svr.bind_to_any_port(cfg_.host);
        if (port <= 0) {
            hub_.stop_sampler();
            return -1;
        }
    } else {
        if (!impl_->svr.bind_to_port(cfg_.host, port)) {
            hub_.stop_sampler();
            return -1;
        }
    }
    bound_port_.store(port, std::memory_order_release);
    if (cfg_.scrape_upstream_metrics && impl_->has_upstream) {
        impl_->scraper_thread = std::thread(&Impl::scraper_loop, impl_.get(), std::ref(*this));
    }
    impl_->srv_thread = std::thread([this]() { impl_->svr.listen_after_bind(); });
    for (int i = 0; i < 400 && !impl_->svr.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    hub_.log("webui", "info",
             "Pure C++20 Web UI listening on http://" + cfg_.host + ":" + std::to_string(port) +
             " (slots=" + std::to_string(hub_.info().max_slots) +
             ", max_ctx=" + std::to_string(hub_.info().max_context) + ")",
             true);
    return port;
}

void WebUiServer::stop() {
    stopping_.store(true, std::memory_order_release);
    hub_.notify_state_changed();
    if (impl_) {
        impl_->svr.stop();
        if (impl_->srv_thread.joinable()) impl_->srv_thread.join();
        if (impl_->scraper_thread.joinable()) impl_->scraper_thread.join();
    }
    hub_.stop_sampler();
}

}  // namespace dswebui
