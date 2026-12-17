#include "telemetry_hub.hpp"
#include "webui_server.hpp"

#include "third_party/httplib.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

using namespace dswebui;

namespace {

std::atomic<int> g_pass{0};
std::atomic<int> g_fail{0};

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) {                                                                       \
            g_pass.fetch_add(1, std::memory_order_relaxed);                               \
        } else {                                                                          \
            g_fail.fetch_add(1, std::memory_order_relaxed);                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
        }                                                                                 \
    } while (0)

void test_security_helpers() {
    // 1. Constant-time comparison
    CHECK(constant_time_eq("secret-key-123", "secret-key-123"), "ct_eq equal");
    CHECK(!constant_time_eq("secret-key-123", "secret-key-124"), "ct_eq last byte diff");
    CHECK(!constant_time_eq("secret-key-123", "secret-key-12"), "ct_eq len diff");
    CHECK(!constant_time_eq("", "a"), "ct_eq empty vs non-empty");
    CHECK(constant_time_eq("", ""), "ct_eq both empty");

    // 2. Upstream URL SSRF / validation
    std::string h;
    int p = 0;
    CHECK(parse_http_upstream("http://127.0.0.1:8888", h, p) && h == "127.0.0.1" && p == 8888, "valid loopback");
    CHECK(parse_http_upstream("http://spark-node-0:8888/", h, p) && h == "spark-node-0" && p == 8888, "valid hostname");
    CHECK(!parse_http_upstream("https://127.0.0.1:8888", h, p), "reject https");
    CHECK(!parse_http_upstream("http://user:pass@127.0.0.1:8888", h, p), "reject embedded creds");
    CHECK(!parse_http_upstream("http://127.0.0.1:8888/admin", h, p), "reject path");
    CHECK(!parse_http_upstream("http://127.0.0.1:8888?x=1", h, p), "reject query");
    CHECK(!parse_http_upstream("http://127.0.0.1:99999", h, p), "reject invalid port >65535");
    CHECK(!parse_http_upstream("http://127.0.0.1:0", h, p), "reject port 0");
    CHECK(!parse_http_upstream("file:///etc/passwd", h, p), "reject file scheme");

    // 3. Key file permission enforcement
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / ("dswebui_key_" + random_hex(8));
    {
        std::ofstream f(tmp);
        f << "  super-secret-token-xyz \n";
    }
    ::chmod(tmp.c_str(), 0644);
    std::string key, err;
    CHECK(!load_key_file(tmp.string(), key, err, true), "reject world-readable key file in strict 0600 mode");
    ::chmod(tmp.c_str(), 0600);
    CHECK(load_key_file(tmp.string(), key, err, true) && key == "super-secret-token-xyz", "accept 0600 key file");
    fs::remove(tmp);
}

void test_bounded_memory_and_oom_guards() {
    // 1. Giant 10 MiB JSON payload must truncate BEFORE serialization and stay <= 64 KiB
    std::string giant_b64(10ULL * 1024 * 1024, 'A');
    ojson huge = {
        {"model", "deepseek-v4.1-flash"},
        {"messages", ojson::array({{{"role", "user"}, {"content", giant_b64}}})},
    };
    auto [dumped, cut] = bounded_json_dump(huge, kMaxMonitorBytes);
    CHECK(cut, "giant 10MiB payload marked truncated");
    CHECK(dumped.size() <= kMaxMonitorBytes, "dumped JSON strictly <= kMaxMonitorBytes");

    // 2. Deeply nested JSON (depth 64) must not stack-overflow
    ojson deep = "leaf";
    for (int i = 0; i < 64; ++i) {
        ojson wrap = ojson::object();
        wrap["n"] = std::move(deep);
        deep = std::move(wrap);
    }
    auto [deep_dump, deep_cut] = bounded_json_dump(deep, kMaxMonitorBytes);
    CHECK(deep_cut && deep_dump.size() <= kMaxMonitorBytes, "deep nesting bounded safely");

    // 3. Ring buffers never exceed compile-time ceilings under heavy load
    ClusterInfo info;
    info.max_slots = 16;
    TelemetryHub hub(info);
    for (int i = 0; i < 5000; ++i) {
        hub.log("stress", "info", std::string(4096, 'X'), false);
    }
    ojson lsnap = hub.logs_snapshot(0, "");
    CHECK(lsnap["lines"].size() == kMaxLogs, "logs ring bounded to kMaxLogs");
    CHECK(lsnap["lines"][0]["msg"].get<std::string>().size() <= kMaxLogMsgBytes, "log line clamped");

    for (int i = 0; i < 500; ++i) {
        CompletedRequestInfo c;
        c.req_id = static_cast<uint64_t>(i + 1);
        c.slot = i % 16;
        c.prompt_tokens = 16384;
        c.reused_tokens = 4096;
        c.output_tokens = 256;
        c.prompt_ms = 800.0;
        c.decode_ms = 2000.0;
        c.duration_s = 2.8;
        c.ttft_s = 0.8;
        c.verify_steps = 80;
        c.drafts_verified = 320;
        c.drafts_accepted = 176;
        hub.on_request_complete(c);
    }
    ojson state = hub.build_state_json();
    CHECK(state["requests"].size() == kMaxRecentReqs, "recent_reqs ring bounded to kMaxRecentReqs");
    CHECK(state["totals"]["requests"].get<uint64_t>() == 500, "totals accurate across 500 reqs");

    for (int i = 0; i < 200; ++i) {
        std::string id = hub.monitor_begin("/v1/chat/completions", "deepseek", ojson{{"k", i}}, true);
        hub.monitor_append_delta(id, std::string(100000, 'Y'), std::string(100000, 'Z'));
        hub.monitor_finish(id, 200, {}, {});
    }
    ojson msnap = hub.monitor_snapshot();
    CHECK(msnap["records"].size() == kMaxMonitorRecords, "monitor ring bounded to kMaxMonitorRecords");
    std::string latest_id = msnap["records"][0]["id"].get<std::string>();
    ojson mdet = hub.monitor_snapshot(latest_id);
    CHECK(mdet["output"].get<std::string>().size() <= kMaxMonitorBytes, "monitor output clamped");
    CHECK(mdet["reasoning"].get<std::string>().size() <= kMaxMonitorBytes, "monitor reasoning clamped");
    CHECK(mdet["output_truncated"].get<bool>(), "monitor output_truncated set");

    // 4. Out-of-bounds slot calls must never crash or corrupt memory
    hub.on_slot_prefill_start(-1, 1, 1, 100, 0, 10, 1024);
    hub.on_slot_prefill_start(999, 1, 1, 100, 0, 10, 1024);
    hub.on_slot_prefill_progress(-5, 50, 100, 0, 0.1);
    hub.on_slot_decode_token(-1);
    hub.on_slot_decode_token(999);
    hub.on_slot_idle(999, 0);
    CHECK(true, "out-of-bounds slot indices safely ignored");
}

void test_http_security_sse_and_bench() {
    namespace fs = std::filesystem;
    fs::path tmp_root = fs::temp_directory_path() / ("dswebui_root_" + random_hex(8));
    fs::path web_dir = tmp_root / "web";
    fs::create_directories(web_dir / "fonts");
    {
        std::ofstream(web_dir / "index.html") << "<!doctype html><title>ok</title>";
        std::ofstream(web_dir / "monitor.html") << "<!doctype html><title>mon</title>";
        std::ofstream(web_dir / "app.js") << "console.log('ok');";
        std::ofstream(web_dir / "secret.env") << "SECRET=1";
        std::ofstream(tmp_root / "outside.txt") << "TOP_SECRET_OUTSIDE";
    }
    std::error_code ec;
    fs::create_symlink(tmp_root / "outside.txt", web_dir / "escape.txt", ec);

    // Start a lightweight mock OpenAI upstream for /api/bench testing
    httplib::Server mock_up;
    mock_up.Post("/v1/chat/completions", [](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [](size_t, httplib::DataSink& sink) {
                for (int i = 0; i < 8; ++i) {
                    std::string chunk =
                        "data: {\"choices\":[{\"delta\":{\"content\":\"tok \"}}]}\n\n";
                    if (!sink.write(chunk.data(), chunk.size())) return false;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                std::string usage =
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":128,\"completion_tokens\":8,"
                    "\"prompt_tokens_details\":{\"cached_tokens\":32}}}\n\n"
                    "data: [DONE]\n\n";
                sink.write(usage.data(), usage.size());
                sink.done();
                return true;
            });
    });
    int mock_port = mock_up.bind_to_any_port("127.0.0.1");
    CHECK(mock_port > 0, "mock upstream bound");
    std::thread mock_th([&]() { mock_up.listen_after_bind(); });

    ClusterInfo info;
    info.max_slots = 16;
    info.max_context = 1048576;
    info.api_key_enabled = true;
    TelemetryHub hub(info);

    WebUiConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.web_dir = web_dir.string();
    cfg.api_key = "test-secret-42";
    cfg.upstream_url = "http://127.0.0.1:" + std::to_string(mock_port);
    cfg.max_sse_clients = 2;  // Low cap to verify HTTP 429 enforcement
    cfg.thread_pool_size = 12;

    WebUiServer server(hub, cfg);
    int port = server.start_async();
    CHECK(port > 0, "WebUiServer bound");

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(15, 0);

    httplib::Headers auth = {{"Authorization", "Bearer test-secret-42"}};
    httplib::Headers bad_auth = {{"Authorization", "Bearer wrong-key"}};

    // 1. Static files, security headers, path traversal, symlink escape, disallowed ext
    auto r_idx = cli.Get("/");
    CHECK(r_idx && r_idx->status == 200, "GET / returns 200");
    CHECK(r_idx && r_idx->get_header_value("X-Content-Type-Options") == "nosniff", "nosniff header set");
    CHECK(r_idx && r_idx->get_header_value("X-Frame-Options") == "SAMEORIGIN", "X-Frame-Options set");
    CHECK(r_idx && !r_idx->get_header_value("Content-Security-Policy").empty(), "CSP header set");
    CHECK(r_idx && r_idx->get_header_value("Access-Control-Allow-Origin").empty(), "no wildcard CORS by default");

    auto r_trav = cli.Get("/web/..%2foutside.txt");
    CHECK(r_trav && (r_trav->status == 400 || r_trav->status == 403 || r_trav->status == 404), "path traversal blocked");
    auto r_sym = cli.Get("/web/escape.txt");
    CHECK(r_sym && r_sym->status == 403, "symlink escape outside web_root blocked with 403");
    auto r_env = cli.Get("/web/secret.env");
    CHECK(r_env && r_env->status == 403, "disallowed extension .env blocked with 403");

    // 2. Auth checks
    auto r_unauth = cli.Get("/status");
    CHECK(r_unauth && r_unauth->status == 401, "GET /status without key returns 401");
    auto r_bad = cli.Get("/status", bad_auth);
    CHECK(r_bad && r_bad->status == 401, "GET /status with bad key returns 401");
    auto r_ok = cli.Get("/status", auth);
    CHECK(r_ok && r_ok->status == 200, "GET /status with Bearer returns 200");
    auto r_xkey = cli.Get("/slots", httplib::Headers{{"x-api-key", "test-secret-42"}});
    CHECK(r_xkey && r_xkey->status == 200, "GET /slots with x-api-key returns 200");

    // 3. Real-time prefill progress reflected in /status
    hub.on_slot_prefill_start(0, 77, 0x99, 262144, 16384, 512, 1048576);
    hub.on_slot_prefill_progress(0, 131072, 262144, 16384, 7.6);
    auto r_pf = cli.Get("/status", auth);
    CHECK(r_pf && r_pf->status == 200, "GET /status during prefill");
    ojson st = ojson::parse(r_pf->body);
    CHECK(st["live"]["state"] == "reading", "live state is reading during prefill");
    CHECK(st["live"]["prefill_progress"]["percent"].get<int>() == 50, "live prefill progress 50%");
    CHECK(st["slots"].size() == 16, "16 slots exposed");
    CHECK(st["slots"][0]["prefill_done"].get<int>() == 131072, "slot 0 prefill_done accurate");

    // 4. Input validation on /api/pricing
    auto r_p_neg = cli.Post("/api/pricing", auth, R"({"cost_input_per_million":-5})", "application/json");
    CHECK(r_p_neg && r_p_neg->status == 400, "reject negative pricing");
    auto r_p_big = cli.Post("/api/pricing", auth, R"({"cost_input_per_million":99999999})", "application/json");
    CHECK(r_p_big && r_p_big->status == 400, "reject huge pricing");
    auto r_p_ok = cli.Post("/api/pricing", auth, R"({"cost_input_per_million":0.5,"cost_output_per_million":2.0})", "application/json");
    CHECK(r_p_ok && r_p_ok->status == 200, "valid pricing accepted");

    // 5. SSE client cap (max_sse_clients=2): 3rd concurrent SSE stream gets 429
    std::atomic<bool> hold_sse{true};
    std::atomic<int> sse_connected{0};
    auto open_sse = [&]() {
        httplib::Client sc("127.0.0.1", port);
        sc.set_read_timeout(5, 0);
        sc.Get("/api/state/stream", auth, [&](const char*, size_t) -> bool {
            sse_connected.fetch_add(1, std::memory_order_release);
            while (hold_sse.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            return false;
        });
    };
    std::thread s1(open_sse), s2(open_sse);
    for (int i = 0; i < 100 && server.active_sse_clients() < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK(server.active_sse_clients() == 2, "2 SSE clients active");
    auto r_429 = cli.Get("/api/state/stream", auth);
    CHECK(r_429 && r_429->status == 429, "3rd SSE stream rejected with 429");
    hold_sse.store(false, std::memory_order_release);
    s1.join();
    s2.join();
    for (int i = 0; i < 100 && server.active_sse_clients() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK(server.active_sse_clients() == 0, "SSE leases cleanly released after disconnect");

    // 6. Server-side concurrent /api/bench SSE + single-flight 409 check + oversized body 413 check
    std::string huge_body(3ULL * 1024 * 1024, 'A');
    auto r_413 = cli.Post("/api/pricing", auth, huge_body, "application/json");
    CHECK(r_413 && r_413->status == 413, "oversized >2MiB POST rejected with 413");

    std::atomic<int> bench_status1{0}, bench_status2{0};
    std::string bench_body1;
    std::thread b1([&]() {
        httplib::Client bc("127.0.0.1", port);
        bc.set_read_timeout(15, 0);
        auto r = bc.Post(
            "/api/bench", auth,
            R"({"mode":"decode","concurrency":[1,2],"prompt_type":"code","max_tokens":8,"temperature":0,"thinking":false,"start_ctx":0})",
            "application/json");
        if (r) {
            bench_status1.store(r->status);
            bench_body1 = r->body;
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    auto r_409 = cli.Post(
        "/api/bench", auth,
        R"({"mode":"decode","concurrency":[1],"max_tokens":4})",
        "application/json");
    if (r_409) bench_status2.store(r_409->status);
    b1.join();
    CHECK(bench_status1.load() == 200, "POST /api/bench returns 200 SSE");
    CHECK(bench_status2.load() == 409, "concurrent POST /api/bench rejected with 409 bench_busy");
    CHECK(bench_body1.find("event: result") != std::string::npos, "bench emitted result events");
    CHECK(bench_body1.find("event: done") != std::string::npos, "bench emitted done event");

    // 7. Concurrent stress: engine writers + HTTP readers simultaneously (ASan/UBSan check)
    std::atomic<bool> stop_stress{false};
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t]() {
            for (int iter = 0; iter < 200 && !stop_stress.load(); ++iter) {
                int sl = (t * 4 + iter) % 16;
                hub.on_slot_decode_start(sl, static_cast<uint64_t>(iter), 1024 + iter, iter, 256, 0.12);
                for (int k = 0; k < 16; ++k) hub.on_slot_decode_token(sl);
                hub.on_slot_idle(sl, 1024 + iter + 16);
            }
        });
    }
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&]() {
            httplib::Client rc("127.0.0.1", port);
            rc.set_read_timeout(5, 0);
            for (int iter = 0; iter < 40; ++iter) {
                auto res1 = rc.Get("/status", auth);
                auto res2 = rc.Get("/metrics");
                CHECK(res1 && res1->status == 200, "concurrent /status 200");
                CHECK(res2 && res2->status == 200, "concurrent /metrics 200");
            }
        });
    }
    for (auto& w : writers) w.join();
    for (auto& r : readers) r.join();

    server.stop();
    mock_up.stop();
    mock_th.join();
    fs::remove_all(tmp_root, ec);
}

void test_sidecar_slot_mirroring() {
    ClusterInfo info;
    info.max_slots = 16;
    TelemetryHub hub(info);
    // Initial scrape: 1 active stream, prefilling
    hub.update_upstream_metrics(1, 0, 100, 500, 0, 0.1, 1, 0.1, 1);
    auto st1 = hub.build_state_json();
    CHECK(st1["slots"].size() == 16, "sidecar slots array has 16 entries");
    CHECK(st1["slots"][0]["is_processing"] == true, "sidecar slot 0 is active when running=1");
    CHECK(st1["slots"][1]["is_processing"] == false, "sidecar slot 1 is idle when running=1");
    // Second scrape after 200ms with 2 streams generating 60 tokens -> both slots active & decoding with tok_s > 0
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    hub.update_upstream_metrics(2, 1, 160, 1000, 400, 0.2, 2, 0.2, 2);
    auto st2 = hub.build_state_json();
    CHECK(st2["slots"][0]["is_processing"] == true && st2["slots"][0]["state"] == "decode",
          "sidecar slot 0 transitions to decode");
    CHECK(st2["slots"][1]["is_processing"] == true && st2["slots"][1]["state"] == "decode",
          "sidecar slot 1 transitions to decode");
    CHECK(st2["slots"][0]["tok_s"].get<double>() > 0.0, "sidecar slot 0 reports positive tok_s");
    CHECK(st2["live"]["slots"]["active"] == 2, "live.slots.active matches running=2");
    // Idle transition: running=0 clears all slots
    hub.update_upstream_metrics(0, 0, 160, 1000, 400, 0.2, 2, 0.2, 2);
    auto st3 = hub.build_state_json();
    CHECK(st3["slots"][0]["is_processing"] == false && st3["slots"][0]["state"] == "idle",
          "sidecar slot 0 returns to idle when running=0");
    CHECK(st3["slots"][1]["is_processing"] == false && st3["slots"][1]["state"] == "idle",
          "sidecar slot 1 returns to idle when running=0");
}

void test_multi_node_cluster_gpu() {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / ("dswebui_fleet_" + random_hex(8) + ".conf");
    {
        std::ofstream f(tmp);
        f << "# test fleet\n"
          << "RANK0_NAME=spark-a470\n"
          << "RANK0_SSH=gx1000@192.168.100.101\n"
          << "RANK1_NAME=\"spark-4e00\"\n"
          << "RANK1_SSH=gx1000@192.168.100.104\n"
          << "RANK2_NAME=spark-0cdd\n"
          << "RANK2_SSH=gx1000@192.168.100.103\n"
          << "RANK3_NAME=spark-42ad\n"
          << "RANK3_SSH=gx1000@192.168.100.102\n";
    }
    auto nodes = TelemetryHub::parse_fleet_conf(tmp.string());
    fs::remove(tmp);
    CHECK(nodes.size() == 4, "parse_fleet_conf parsed 4 nodes");
    CHECK(nodes[0].name == "spark-a470" && nodes[0].is_local, "rank 0 is local spark-a470");
    CHECK(nodes[1].name == "spark-4e00" && !nodes[1].is_local && nodes[1].ssh_target == "gx1000@192.168.100.104",
          "rank 1 parsed quotes & ssh");
    CHECK(nodes[3].index == 3 && nodes[3].name == "spark-42ad", "rank 3 parsed");

    ClusterInfo info;
    info.max_slots = 16;
    TelemetryHub hub(info);
    hub.set_fleet_nodes(nodes);
    for (int i = 0; i < 4; ++i) {
        NodeGpuSample s;
        s.util_pct = 20.0 + i * 10.0;
        s.temp_c = 35.0 + i * 2.0;
        s.power_w = 12.5 + i * 3.0;
        s.power_limit_w = 120.0;
        s.sm_mhz = 2400 + i * 5;
        s.mem_total = 128ULL << 30;
        s.mem_used = (96ULL + static_cast<uint64_t>(i)) << 30;
        s.has_nvidia_smi = true;
        s.online = true;
        hub.update_node_gpu_sample(i, s);
    }
    ojson st = hub.build_state_json();
    CHECK(st["hardware"]["gpus"].size() == 4, "hardware.gpus exposes all 4 nodes");
    CHECK(st["hardware_static"]["gpus"].size() == 4, "hardware_static.gpus exposes all 4 nodes");
    CHECK(st["history"]["gpus"].size() == 4, "history.gpus exposes all 4 nodes");
    CHECK(st["hardware"]["gpus"][0]["node"] == "spark-a470", "rank 0 node name exposed");
    CHECK(st["hardware"]["gpus"][2]["node"] == "spark-0cdd", "rank 2 node name exposed");
    CHECK(st["hardware"]["gpus"][3]["temp"].get<double>() == 41.0, "rank 3 temp accurate");
    CHECK(st["hardware"]["gpus"][1]["power"].get<double>() == 15.5, "rank 1 power accurate");
    std::string prom = hub.render_prometheus(true);
    CHECK(prom.find("ds41f_node_gpu_temp_celsius{rank=\"3\",node=\"spark-42ad\"} 41.0") != std::string::npos,
          "prometheus exposes per-node gpu temp");
}

}  // namespace

int main() {
    test_security_helpers();
    test_bounded_memory_and_oom_guards();
    test_sidecar_slot_mirroring();
    test_multi_node_cluster_gpu();
    test_http_security_sse_and_bench();
    std::printf("dswebui_test: %d passed, %d failed\n", g_pass.load(), g_fail.load());
    return g_fail.load() == 0 ? 0 : 1;
}
