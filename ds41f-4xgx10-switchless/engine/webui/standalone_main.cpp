#include "telemetry_hub.hpp"
#include "webui_server.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};
dswebui::WebUiServer* g_server = nullptr;

void on_signal(int) {
    g_stop.store(true, std::memory_order_release);
    if (g_server) g_server->stop();
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "Pure C++20 Real-Time Web Dashboard for tu95-dgx-ds4.1 (4x DGX Spark / DeepSeek-V4.1-Flash)\n\n"
        "Options:\n"
        "  --addr IP            Bind address (default: 127.0.0.1)\n"
        "  --port PORT          HTTP port (default: 8000)\n"
        "  --web-dir DIR        Static web assets directory (default: web)\n"
        "  --model NAME         Display model name (default: deepseek-v4.1-flash)\n"
        "  --slots N            Slot count (default: 16, max 32)\n"
        "  --max-ctx N          Context length per slot (default: 1048576)\n"
        "  --upstream URL       Upstream OpenAI/metrics URL (e.g. http://127.0.0.1:8888)\n"
        "  --upstream-key FILE  API key file for upstream /v1/chat/completions bench\n"
        "  --key-file FILE      API key file protecting this Web UI (chmod 600)\n"
        "  --rank-log FILE      Optional rank.0.log path to tail in sidecar mode\n"
        "  --front-log FILE     Optional front.log path to tail in sidecar mode\n"
        "  --fleet FILE         Fleet config (default: ~/dsgb10/fleet.conf if present) for multi-node GPU temps\n"
        "  --no-fleet           Disable multi-node fleet probing\n"
        "  --scrape-metrics     Poll upstream GET /metrics every 500ms (sidecar mode)\n"
        "  --demo               Run live 16-slot prefill/decode simulation (for local preview)\n"
        "  -h, --help           Show this help\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    dswebui::ClusterInfo info;
    dswebui::WebUiConfig cfg;
    std::string key_file, up_key_file, rank_log, front_log, fleet_file;
    bool no_fleet = false;
    bool demo = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--addr") {
            cfg.host = need("--addr");
        } else if (a == "--port") {
            cfg.port = std::atoi(need("--port").c_str());
        } else if (a == "--web-dir") {
            cfg.web_dir = need("--web-dir");
        } else if (a == "--model") {
            info.model_name = need("--model");
        } else if (a == "--slots") {
            info.max_slots = std::atoi(need("--slots").c_str());
        } else if (a == "--max-ctx") {
            info.max_context = std::atoi(need("--max-ctx").c_str());
        } else if (a == "--upstream") {
            cfg.upstream_url = need("--upstream");
        } else if (a == "--upstream-key") {
            up_key_file = need("--upstream-key");
        } else if (a == "--key-file") {
            key_file = need("--key-file");
        } else if (a == "--rank-log") {
            rank_log = need("--rank-log");
        } else if (a == "--front-log") {
            front_log = need("--front-log");
        } else if (a == "--fleet") {
            fleet_file = need("--fleet");
        } else if (a == "--no-fleet") {
            no_fleet = true;
        } else if (a == "--scrape-metrics") {
            cfg.scrape_upstream_metrics = true;
        } else if (a == "--demo") {
            demo = true;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.port < 1 || cfg.port > 65535) {
        std::fprintf(stderr, "Invalid port: %d\n", cfg.port);
        return 2;
    }

    std::string err;
    if (!key_file.empty() && !dswebui::load_key_file(key_file, cfg.api_key, err, true)) {
        std::fprintf(stderr, "Error loading --key-file: %s\n", err.c_str());
        return 2;
    }
    if (!up_key_file.empty() && !dswebui::load_key_file(up_key_file, cfg.upstream_api_key, err, false)) {
        std::fprintf(stderr, "Error loading --upstream-key: %s\n", err.c_str());
        return 2;
    }

    info.api_key_enabled = !cfg.api_key.empty();
    info.weights_bytes_per_rank = 74ULL << 30;  // ~74 GiB per rank for DeepSeek-V4.1-Flash TP=4
    dswebui::TelemetryHub hub(info);
    if (!rank_log.empty() || !front_log.empty()) {
        hub.set_log_tail_paths(rank_log, front_log);
    }
    if (!no_fleet && !demo) {
        if (fleet_file.empty()) {
            const char* home = std::getenv("HOME");
            if (home && *home) {
                std::string cand = std::string(home) + "/dsgb10/fleet.conf";
                if (FILE* f = std::fopen(cand.c_str(), "r")) {
                    std::fclose(f);
                    fleet_file = std::move(cand);
                }
            }
        }
        if (!fleet_file.empty()) {
            auto nodes = dswebui::TelemetryHub::parse_fleet_conf(fleet_file);
            if (!nodes.empty()) {
                hub.set_fleet_nodes(std::move(nodes));
            }
        }
    }

    dswebui::WebUiServer server(hub, cfg);
    g_server = &server;

    std::thread demo_thread;
    if (demo) {
        hub.set_gpu_probe([]() {
            dswebui::GpuMemSample gs;
            gs.mem_total = 128ULL << 30;
            gs.mem_used = 92ULL << 30;
            gs.weights_bytes = 74ULL << 30;
            gs.kv_bytes = 12ULL << 30;
            return gs;
        });
        demo_thread = std::thread([&hub]() {
            hub.log("eng", "info", "Demo mode active: simulating 4x DGX Spark (16x1M) CED prefill & DSpark decode");
            dswebui::StoreStats st{};
            st.ram_used_bytes = 9ULL << 30;
            st.ram_cap_bytes = 12ULL << 30;
            st.disk_used_bytes = 14ULL << 30;
            st.disk_cap_bytes = 32ULL << 30;
            st.sessions_cached = 11;
            hub.on_store_update(st);

            // Seed one monitor record and completed requests so all tabs look realistic
            dswebui::ojson sample_req = {
                {"model", "deepseek-v4.1-flash"},
                {"stream", true},
                {"messages", dswebui::ojson::array({{{"role", "user"}, {"content", "Analyze 200G RDMA switchless ring latency."}}})},
            };
            std::string mid = hub.monitor_begin("/v1/chat/completions", "deepseek-v4.1-flash", sample_req, true);
            hub.monitor_append_delta(mid, "The 4-node switchless 200G ring achieves 15,050 tok/s at 256K context.", "Checking RDMA ring cut-through latency and CED prefill overlap.");
            hub.monitor_finish(mid, 200,
                               dswebui::ojson{{"prompt_tokens", 274989}, {"completion_tokens", 256}, {"prompt_tokens_details", {{"cached_tokens", 0}}}},
                               dswebui::ojson{{"prompt_ms", 18760.0}, {"predicted_per_second", 139.8}, {"cache_n", 0}});

            dswebui::CompletedRequestInfo c1;
            c1.req_id = 1001;
            c1.id_str = "req-1001";
            c1.slot = 0;
            c1.prompt_tokens = 274989;
            c1.reused_tokens = 0;
            c1.output_tokens = 512;
            c1.decoded_tokens = 512;
            c1.prompt_ms = 18760.0;
            c1.decode_ms = 3662.0;
            c1.duration_s = 22.42;
            c1.ttft_s = 18.76;
            c1.verify_steps = 168;
            c1.drafts_verified = 620;
            c1.drafts_accepted = 344;
            hub.on_request_complete(c1);

            uint64_t req_seq = 1002;
            while (!g_stop.load(std::memory_order_acquire)) {
                // Phase 1: simulate 262K prefill progress on slot 0 while slots 1-3 decode
                const int32_t total_p = 262144;
                hub.on_slot_prefill_start(0, req_seq, 0xABCD0001ULL, total_p, 32768, 512, 1048576);
                hub.on_slot_decode_start(1, req_seq + 1, 48120, 40, 512, 0.35);
                hub.on_slot_decode_start(2, req_seq + 2, 116415, 88, 512, 0.42);
                for (int32_t done = 40960; done <= total_p && !g_stop.load(std::memory_order_acquire); done += 16384) {
                    double el = static_cast<double>(done - 32768) / 15050.0;
                    hub.on_slot_prefill_progress(0, done, total_p, 32768, el);
                    for (int k = 0; k < 28; ++k) {
                        hub.on_slot_decode_token(1);
                        hub.on_slot_decode_token(2);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                }
                if (g_stop.load(std::memory_order_acquire)) break;
                // Phase 2: slot 0 enters decode
                hub.on_slot_decode_start(0, req_seq, total_p, 1, 512, 15.2);
                for (int step = 0; step < 15 && !g_stop.load(std::memory_order_acquire); ++step) {
                    for (int k = 0; k < 32; ++k) {
                        hub.on_slot_decode_token(0);
                        hub.on_slot_decode_token(1);
                        hub.on_slot_decode_token(2);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                }
                hub.on_slot_idle(0, total_p + 256);
                hub.on_slot_idle(1, 48600);
                hub.on_slot_idle(2, 117000);
                ++req_seq;
            }
        });
    }

    int rc = server.run();
    g_stop.store(true, std::memory_order_release);
    if (demo_thread.joinable()) demo_thread.join();
    g_server = nullptr;
    return rc;
}
