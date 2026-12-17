#pragma once

#include "third_party/json.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace dswebui {

using ojson = nlohmann::ordered_json;

// Strict compile-time upper bounds guaranteeing bounded heap memory (<12 MiB).
inline constexpr int kMaxSlots = 32;
inline constexpr size_t kHistLen = 60;
inline constexpr size_t kMaxRecentReqs = 64;
inline constexpr size_t kMaxQueueItems = 32;
inline constexpr size_t kMaxLogs = 512;
inline constexpr size_t kMaxLogMsgBytes = 2048;
inline constexpr size_t kMaxMonitorRecords = 48;
inline constexpr size_t kMaxMonitorBytes = 65536;
inline constexpr size_t kMaxMonitorTools = 64;
inline constexpr size_t kMaxMonitorToolCalls = 32;

struct ClusterInfo {
    std::string engine_name = "tu95-dgx-ds4.1";
    std::string model_name = "deepseek-v4.1-flash";
    std::string version = "v3.2.0";
    std::string commit;
    std::string gpu_name = "4× NVIDIA GB10 (SM121)";
    std::string cuda_version = "13.5";
    std::string driver_version = "GB10-Switchless";
    std::string interconnect = "200G Ring";
    std::string kv_dtype = "fp8";
    std::string dense_dtype = "nvfp4/fp8";
    int world_size = 4;
    int max_slots = 16;
    int max_context = 1048576;
    int big_slots = 16;
    bool enable_spec = true;
    bool enable_ced = true;
    bool enable_vision = true;
    bool api_key_enabled = false;
    uint64_t weights_bytes_per_rank = 0;
    uint64_t total_cluster_mem_bytes = 512ULL << 30;  // 4 x 128 GiB unified
};

struct QueuePreviewItem {
    uint64_t req_id = 0;
    std::string api = "openai";
    std::string path = "/v1/chat/completions";
    int32_t prompt_tokens = 0;
    double waited_s = 0.0;
};

struct CompletedRequestInfo {
    uint64_t req_id = 0;
    uint64_t session_id = 0;
    std::string id_str;
    std::string api = "openai";
    std::string path = "/v1/chat/completions";
    int slot = 0;
    int32_t prompt_tokens = 0;
    int32_t reused_tokens = 0;
    int32_t output_tokens = 0;
    int32_t decoded_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    double duration_s = 0.0;
    double ttft_s = 0.0;
    int64_t verify_steps = 0;
    int64_t drafts_verified = 0;
    int64_t drafts_accepted = 0;
    std::string finish_reason = "stop";
};

struct StoreStats {
    uint64_t ram_used_bytes = 0;
    uint64_t ram_cap_bytes = 0;
    uint64_t disk_used_bytes = 0;
    uint64_t disk_cap_bytes = 0;
    int32_t sessions_cached = 0;
    uint64_t evictions = 0;
    int32_t last_restored_tokens = 0;
    double last_restored_ms = 0.0;
};

struct GpuMemSample {
    uint64_t mem_used = 0;
    uint64_t mem_total = 0;
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
};

struct ClusterNode {
    int index = 0;
    std::string name;
    std::string ssh_target;
    bool is_local = false;
};

struct NodeGpuSample {
    double util_pct = 0.0;
    double temp_c = 0.0;
    double power_w = 0.0;
    double power_limit_w = 0.0;
    int sm_mhz = 0;
    uint64_t mem_used = 0;
    uint64_t mem_total = 0;
    bool has_nvidia_smi = false;
    bool online = false;
};

using GpuMemProbeFn = std::function<GpuMemSample()>;

struct MonitorRecord {
    std::string id;
    std::string path;
    std::string model;
    double started_at = 0.0;
    double finished_at = -1.0;
    std::string state = "queued";  // "queued" | "generating" | "completed" | "error"
    bool stream = false;
    std::string response_format;

    std::string input;
    bool input_truncated = false;
    std::string output;
    bool output_truncated = false;
    std::string reasoning;
    bool reasoning_truncated = false;
    std::string response;
    bool response_truncated = false;

    ojson tools = ojson::array();
    struct CallItem {
        std::string id;
        std::string name;
        std::string arguments;
    };
    std::vector<CallItem> tool_calls;
    bool tool_calls_truncated = false;

    std::string error_msg;
    int http_status = 0;
    ojson usage = ojson::object();
    ojson timings = ojson::object();
    double wallclock_s = -1.0;
    double first_token_s = -1.0;
    std::chrono::steady_clock::time_point clock0{};
    bool cleared = false;
};

// Utility: constant-time equality check (immune to timing side channels).
bool constant_time_eq(std::string_view a, std::string_view b);

// Utility: generate cryptographically seeded lowercase hex ID of length `n`.
std::string random_hex(size_t n);

// Utility: current UNIX wall-clock time in seconds.
double now_epoch_sec();

// Utility: sanitize & bound JSON object before serialization so huge payloads
// (e.g. 64 MiB base64 images) never allocate huge temporary strings.
std::pair<std::string, bool> bounded_json_dump(const ojson& j, size_t max_bytes);

class TelemetryHub {
public:
    explicit TelemetryHub(ClusterInfo info);
    ~TelemetryHub();

    TelemetryHub(const TelemetryHub&) = delete;
    TelemetryHub& operator=(const TelemetryHub&) = delete;

    // Configure per-slot context capacity (called at engine startup).
    void set_slot_capacity(int slot, int32_t n_ctx);

    // Optional GPU memory probe callback (injected by rank 0 using cudaMemGetInfo).
    void set_gpu_probe(GpuMemProbeFn fn);

    // Optional log files to tail in sidecar mode (safe rotation + bounded reads).
    void set_log_tail_paths(std::string rank_log, std::string front_log);

    // Optional multi-node cluster fleet configuration (e.g. ~/dsgb10/fleet.conf) for
    // live per-node GPU temperature / utilization / power / memory telemetry.
    void set_fleet_nodes(std::vector<ClusterNode> nodes);
    void update_node_gpu_sample(int node_idx, const NodeGpuSample& sample);
    static std::vector<ClusterNode> parse_fleet_conf(const std::string& path);

    // Start/stop 250ms background sampler (updates rolling 60s sparklines & HW stats).
    void start_sampler();
    void stop_sampler();

    // ---- Engine Hot-Path Hooks (serve.cpp rank 0) ----

    // Called when a request begins prefill in `slot` (or resumes).
    void on_slot_prefill_start(int slot, uint64_t req_id, uint64_t session_id,
                               int32_t prompt_tokens, int32_t reused_tokens,
                               int32_t max_tokens, int32_t n_ctx);

    // Called once per prefill chunk completion (every ~100-500ms) -> live progress bar!
    void on_slot_prefill_progress(int slot, int32_t prefill_done, int32_t prompt_tokens,
                                  int32_t reused_tokens, double elapsed_s);

    // Called when a slot enters decode_one / decode_batch.
    void on_slot_decode_start(int slot, uint64_t req_id, int32_t ctx_used,
                              int32_t generated_so_far, int32_t max_tokens, double ttft_s);

    // HOT PATH: lock-free single atomic increment (~3 ns, zero mutex, zero alloc).
    inline void on_slot_decode_token(int slot) noexcept {
        if (slot >= 0 && slot < kMaxSlots) {
            slot_tok_counter_[static_cast<size_t>(slot)].fetch_add(1, std::memory_order_relaxed);
            live_gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Called at end of a decode slice (paused/turn) or request end with exact DSpark stats.
    void on_slot_decode_slice_end(int slot, int32_t ctx_used, int32_t total_generated,
                                  int64_t vsteps, int64_t verified, int64_t accepted,
                                  bool still_active);

    // Called when slot becomes idle (persisted / released / finished).
    void on_slot_idle(int slot, int32_t ctx_used_retained);

    // Called when a request completes (finish() in serve.cpp).
    void on_request_complete(const CompletedRequestInfo& req);

    // Called to update queue depth and preview items.
    void on_queue_update(int32_t queued_count, const std::vector<QueuePreviewItem>& preview);

    // Called to update KV RAM & disk spill store counters.
    void on_store_update(const StoreStats& st);

    // Sidecar mode: feed parsed Prometheus counters from dsfront /metrics.
    void update_upstream_metrics(int32_t running, int32_t waiting,
                                 uint64_t gen_total, uint64_t prompt_total,
                                 uint64_t cached_total, double ttft_sum_s, uint64_t ttft_cnt,
                                 double prefill_sum_s, uint64_t prefill_cnt);

    // ---- Logs ----
    void log(std::string_view src, std::string_view lvl, std::string_view msg, bool mirror_stderr = false);
    ojson logs_snapshot(int64_t after_id, const std::string& client_instance) const;
    ojson logs_wait_next(int64_t after_id, const std::string& client_instance,
                         int timeout_ms, const std::atomic<bool>& stop_flag);
    std::string instance_id() const { return instance_id_; }

    // ---- Web UI JSON & Prometheus ----
    ojson build_state_json() const;
    ojson build_slots_json() const;
    std::string render_prometheus(bool engine_up) const;

    // ---- Pricing & Totals ----
    void set_pricing(double in_per_m, double out_per_m,
                     std::optional<double> cw_per_m, std::optional<double> ch_per_m);
    void reset_totals();

    // ---- SSE Wakeup ----
    void notify_state_changed();
    void wait_state_tick(uint64_t& last_seq, int timeout_ms, const std::atomic<bool>& stop_flag);

    // ---- API Request Monitor (/api/monitor) ----
    std::string monitor_begin(const std::string& path, const std::string& model,
                              const ojson& req_body, bool stream);
    void monitor_append_delta(const std::string& id, std::string_view content, std::string_view reasoning);
    void monitor_record_tool_call(const std::string& id, const std::string& call_id,
                                  const std::string& name, const std::string& arguments);
    void monitor_set_json_response(const std::string& id, int http_status,
                                   const ojson& resp_obj, const std::string& err_msg = "");
    void monitor_finish(const std::string& id, int http_status,
                        const ojson& usage, const ojson& timings,
                        const std::string& err_msg = "");
    int monitor_clear();
    ojson monitor_snapshot(const std::string& request_id = "") const;

    const ClusterInfo& info() const { return info_; }
    bool is_engine_alive() const { return engine_alive_.load(std::memory_order_acquire); }
    void set_engine_alive(bool v) { engine_alive_.store(v, std::memory_order_release); }

private:
    struct SlotState {
        int id = 0;
        bool is_processing = false;
        std::string state = "idle";  // "idle" | "prefill" | "decode" | "paused"
        std::string api = "openai";
        std::string path = "/v1/chat/completions";
        uint64_t req_id = 0;
        uint64_t session_id = 0;
        int32_t prompt_tokens = 0;
        int32_t reused = 0;
        int32_t prefill_done = 0;
        int32_t generated = 0;
        int32_t max_tokens = 0;
        int32_t ctx_used = 0;
        int32_t n_ctx = 1048576;
        double started = 0.0;
        double ttft_s = -1.0;
        double prompt_ms = -1.0;
        double prefill_tok_s = 0.0;
        double tok_s = 0.0;
        double draft_len = 0.0;
        int64_t drafts_offered = 0;
        int64_t drafts_accepted = 0;
    };

    struct RecentReq {
        std::string id;
        double time = 0.0;
        std::string api;
        std::string path;
        int slot = 0;
        int32_t prompt_tokens = 0;
        int32_t reused = 0;
        int32_t output_tokens = 0;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        double duration_s = 0.0;
        double ttft_s = 0.0;
        double decode_tok_s = 0.0;
        double draft_len = 0.0;
        int64_t drafts_offered = 0;
        int64_t drafts_accepted = 0;
        std::string finish = "stop";
    };

    struct BestRecord {
        bool valid = false;
        double tok_s = 0.0;
        std::string id;
        int32_t tokens = 0;
        double time = 0.0;
    };

    struct LogEntry {
        int64_t id = 0;
        double t = 0.0;
        std::string src;
        std::string lvl;
        std::string msg;
    };

    struct SysSample {
        double cpu_pct = 0.0;
        uint64_t ram_total = 0;
        uint64_t ram_used = 0;
        uint64_t ram_page_cache = 0;
        double disk_read_mb_s = 0.0;
        int gpu_sm_mhz = 0;
        double gpu_temp_c = 0.0;
    };

    struct TailState {
        std::string path;
        std::string src;
        uint64_t inode = 0;
        uint64_t offset = 0;
        std::string partial;
    };

    struct NodeGpuState {
        int index = 0;
        std::string name;
        std::string ssh_target;
        bool is_local = false;
        double util_pct = 0.0;
        double temp_c = 0.0;
        double power_w = 0.0;
        double power_limit_w = 0.0;
        int sm_mhz = 0;
        uint64_t mem_used = 0;
        uint64_t mem_total = 0;
        bool has_nvidia_smi = false;
        bool online = false;
        std::deque<double> hist_util;
        std::deque<double> hist_temp;
        std::deque<double> hist_power;
    };

    void sampler_loop();
    void cluster_probe_loop();
    static NodeGpuSample probe_node_gpu(const ClusterNode& node);
    void poll_log_tail(TailState& ts);
    void parse_engine_log_line(const std::string& line);
    void probe_static_hardware();
    SysSample read_sys_sample();

    ClusterInfo info_;
    std::string instance_id_;
    std::chrono::steady_clock::time_point start_mono_;
    double start_epoch_ = 0.0;
    std::atomic<bool> engine_alive_{true};

    // Lock-free hot-path per-slot decode token accumulators
    std::array<std::atomic<uint64_t>, kMaxSlots> slot_tok_counter_{};
    std::array<uint64_t, kMaxSlots> prev_slot_tok_counter_{};
    std::atomic<uint64_t> live_gen_tokens_total_{0};

    // Main telemetry mutex (never held across I/O or locks below)
    mutable std::mutex mu_;
    std::array<SlotState, kMaxSlots> slots_{};
    int32_t queued_count_ = 0;
    std::vector<QueuePreviewItem> queue_preview_;
    StoreStats store_{};
    GpuMemSample last_gpu_mem_{};
    GpuMemProbeFn gpu_probe_;

    // Totals & best records
    double totals_since_ = 0.0;
    uint64_t tot_requests_ = 0;
    uint64_t tot_written_ = 0;
    uint64_t tot_prompt_ = 0;
    uint64_t tot_reused_ = 0;
    double tot_prompt_ms_ = 0.0;
    double tot_decode_ms_ = 0.0;
    uint64_t tot_verify_steps_ = 0;
    uint64_t tot_drafts_verified_ = 0;
    uint64_t tot_drafts_accepted_ = 0;
    double tot_ttft_s_ = 0.0;
    uint64_t tot_ttft_cnt_ = 0;
    std::map<std::string, uint64_t> finish_reasons_;

    double price_input_per_m_ = 0.0;
    double price_output_per_m_ = 0.0;
    std::optional<double> price_cache_write_per_m_;
    std::optional<double> price_cache_hit_per_m_;

    std::deque<RecentReq> recent_reqs_;
    BestRecord best_decode_;
    BestRecord best_prefill_;

    // Upstream sidecar metrics fallback
    bool has_direct_slot_hooks_ = false;
    bool has_upstream_metrics_ = false;
    int32_t upstream_running_ = 0;
    int32_t upstream_waiting_ = 0;
    uint64_t prev_up_gen_ = 0;
    uint64_t prev_up_prompt_ = 0;
    std::chrono::steady_clock::time_point prev_up_scrape_ts_{};
    double upstream_live_tok_s_ = 0.0;
    int32_t last_plan_reused_ = 0;
    uint64_t last_plan_req_id_ = 0;

    // Hardware & 60s rolling sparklines
    std::string cpu_name_;
    std::string thermal_gpu_path_;
    uint64_t prev_cpu_total_ = 0;
    uint64_t prev_cpu_idle_ = 0;
#ifndef __APPLE__
    uint64_t prev_disk_read_sectors_ = 0;
    std::chrono::steady_clock::time_point prev_disk_ts_{};
#endif
    SysSample last_sys_{};

    double live_decode_tok_s_ = 0.0;
    double live_prefill_tok_s_ = 0.0;
    double live_gpu_util_pct_ = 0.0;

    std::deque<double> hist_tok_s_;
    std::deque<double> hist_prefill_tok_s_;
    std::array<std::deque<double>, kMaxSlots> hist_slot_tok_s_;
    std::deque<double> hist_gpu_util_;
    std::deque<double> hist_gpu_temp_;
    std::deque<double> hist_disk_read_;
    std::vector<NodeGpuState> cluster_nodes_;

    // Logs (separate mutex)
    mutable std::mutex log_mu_;
    std::condition_variable log_cv_;
    std::deque<LogEntry> logs_;
    int64_t next_log_id_ = 1;

    // Monitor (separate mutex)
    mutable std::mutex mon_mu_;
    std::deque<MonitorRecord> mon_records_;

    // SSE state wakeup (separate mutex)
    std::mutex state_mu_;
    std::condition_variable state_cv_;
    uint64_t state_seq_ = 0;

    // Background sampler & cluster hardware probe threads
    std::atomic<bool> sampler_stop_{false};
    std::thread sampler_thread_;
    std::thread cluster_probe_thread_;
    TailState rank_tail_;
    TailState front_tail_;
    std::mutex tail_cfg_mu_;
};

}  // namespace dswebui
