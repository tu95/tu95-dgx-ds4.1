#include "telemetry_hub.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <future>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/processor_info.h>
#include <sys/sysctl.h>
#endif

namespace dswebui {

namespace {

std::string strip_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

#ifndef __APPLE__
std::string read_small_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string line;
    std::getline(f, line);
    if (line.size() > 256) line.resize(256);
    return strip_ws(line);
}
#endif

std::string escape_prom_label(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\') out.append("\\\\");
        else if (c == '\n') out.append("\\n");
        else if (c == '"') out.append("\\\"");
        else out.push_back(c);
    }
    return out;
}

std::string fmt_f6(double v) {
    if (!std::isfinite(v)) return "0.000000";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return buf;
}

std::string collapse_line(std::string_view s, size_t limit = 240) {
    std::string out;
    out.reserve(std::min(s.size(), limit + 4));
    bool prev_ws = true;
    for (char c : s) {
        bool ws = (c == ' ' || c == '\t' || c == '\r' || c == '\n');
        if (ws) {
            if (!prev_ws) out.push_back(' ');
            prev_ws = true;
        } else {
            out.push_back(c);
            prev_ws = false;
        }
        if (out.size() > limit) break;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() > limit) {
        out.resize(limit > 1 ? limit - 1 : 0);
        while (!out.empty() && out.back() == ' ') out.pop_back();
        out.append("...");
    }
    return out;
}

std::string schema_type_str(const ojson& spec, int depth = 0) {
    if (depth > 6 || !spec.is_object()) return "";
    std::string kind;
    if (auto it = spec.find("type"); it != spec.end()) {
        if (it->is_string()) {
            kind = it->get<std::string>();
        } else if (it->is_array()) {
            size_t cnt = 0;
            for (const auto& k : *it) {
                if (++cnt > 8) break;
                if (!kind.empty()) kind.append(" | ");
                kind.append(k.is_string() ? k.get<std::string>() : "");
            }
        }
    }
    if (kind.empty()) {
        const ojson* opts = nullptr;
        if (spec.contains("anyOf") && spec["anyOf"].is_array()) opts = &spec["anyOf"];
        else if (spec.contains("oneOf") && spec["oneOf"].is_array()) opts = &spec["oneOf"];
        if (opts) {
            size_t cnt = 0;
            for (const auto& o : *opts) {
                if (++cnt > 8) break;
                std::string t = schema_type_str(o, depth + 1);
                if (!t.empty()) {
                    if (!kind.empty()) kind.append(" | ");
                    kind.append(t);
                }
            }
        } else if (spec.contains("enum")) {
            kind = "enum";
        }
    }
    if (kind == "array" && spec.contains("items") && spec["items"].is_object()) {
        std::string itype = schema_type_str(spec["items"], depth + 1);
        if (!itype.empty()) kind = "array of " + itype;
    }
    return kind;
}

// Recursively prune a JSON tree with a strict total byte budget BEFORE dumping,
// preventing huge transient allocations on multi-megabyte image/prompt payloads.
ojson prune_json_budget(const ojson& src, size_t& budget, bool& cut, int depth = 0) {
    constexpr int kMaxDepth = 16;
    if (depth > kMaxDepth || budget < 32) {
        cut = true;
        return ojson("[truncated]");
    }
    if (src.is_string()) {
        const std::string& s = src.get_ref<const std::string&>();
        const size_t cap = std::min<size_t>(budget, 8192);
        if (s.size() <= cap) {
            budget -= s.size();
            return src;
        }
        cut = true;
        size_t take = cap > 32 ? cap - 16 : 0;
        // Avoid cutting in the middle of a UTF-8 multibyte sequence
        while (take > 0 && (static_cast<unsigned char>(s[take]) & 0xC0) == 0x80) --take;
        budget = budget > take ? budget - take : 0;
        return ojson(s.substr(0, take) + "...[truncated]");
    }
    if (src.is_array()) {
        ojson arr = ojson::array();
        size_t count = 0;
        for (const auto& el : src) {
            if (++count > 256 || budget < 48) {
                cut = true;
                arr.push_back("[...truncated]");
                break;
            }
            arr.push_back(prune_json_budget(el, budget, cut, depth + 1));
        }
        return arr;
    }
    if (src.is_object()) {
        ojson obj = ojson::object();
        size_t count = 0;
        for (auto it = src.begin(); it != src.end(); ++it) {
            if (++count > 128 || budget < 48) {
                cut = true;
                obj["_truncated"] = true;
                break;
            }
            const size_t klen = std::min<size_t>(it.key().size(), 128);
            budget = budget > klen ? budget - klen : 0;
            obj[it.key().substr(0, klen)] = prune_json_budget(it.value(), budget, cut, depth + 1);
        }
        return obj;
    }
    budget = budget > 8 ? budget - 8 : 0;
    return src;
}

ojson extract_offered_tools(const ojson& tools) {
    ojson out = ojson::array();
    if (!tools.is_array()) return out;
    size_t count = 0;
    for (const auto& tool : tools) {
        if (count >= kMaxMonitorTools) break;
        if (!tool.is_object()) continue;
        const ojson& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
        std::string name;
        if (fn.contains("name") && fn["name"].is_string()) name = fn["name"].get<std::string>();
        else if (tool.contains("type") && tool["type"].is_string()) name = tool["type"].get<std::string>();
        if (name.empty()) continue;
        if (name.size() > 128) name.resize(128);

        const ojson empty_obj = ojson::object();
        const ojson* schema = &empty_obj;
        if (fn.contains("parameters") && fn["parameters"].is_object()) schema = &fn["parameters"];
        else if (fn.contains("input_schema") && fn["input_schema"].is_object()) schema = &fn["input_schema"];

        std::vector<std::string> req_list;
        if (schema->contains("required") && (*schema)["required"].is_array()) {
            for (const auto& r : (*schema)["required"]) {
                if (r.is_string() && req_list.size() < 64) req_list.push_back(r.get<std::string>());
            }
        }
        ojson params = ojson::array();
        if (schema->contains("properties") && (*schema)["properties"].is_object()) {
            size_t pc = 0;
            for (auto it = (*schema)["properties"].begin(); it != (*schema)["properties"].end() && pc < 64; ++it, ++pc) {
                std::string pdesc;
                if (it.value().is_object() && it.value().contains("description") && it.value()["description"].is_string()) {
                    pdesc = collapse_line(it.value()["description"].get_ref<const std::string&>());
                }
                bool is_req = std::find(req_list.begin(), req_list.end(), it.key()) != req_list.end();
                params.push_back(ojson{
                    {"name", it.key().substr(0, 128)},
                    {"type", schema_type_str(it.value())},
                    {"required", is_req},
                    {"description", std::move(pdesc)},
                });
            }
        }
        std::string desc;
        if (fn.contains("description") && fn["description"].is_string()) {
            desc = collapse_line(fn["description"].get_ref<const std::string&>());
        }
        out.push_back(ojson{
            {"name", std::move(name)},
            {"description", std::move(desc)},
            {"params", std::move(params)},
        });
        ++count;
    }
    return out;
}

std::string normalize_finish(std::string_view raw) {
    std::string s = strip_ws(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "stop" || s == "end_turn" || s == "completed") return "stop";
    if (s == "length" || s == "max_tokens") return "length";
    if (s == "tool_calls" || s == "tool_use") return "tool_calls";
    if (s == "cancelled" || s == "canceled") return "cancelled";
    if (s == "context") return "context";
    if (s == "error") return "error";
    return "other";
}

}  // namespace

bool constant_time_eq(std::string_view a, std::string_view b) {
    // Compare full length without early exit on mismatching content.
    const size_t max_len = std::max(a.size(), b.size());
    volatile unsigned char diff = (a.size() == b.size()) ? 0 : 1;
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0;
        diff = static_cast<unsigned char>(diff | (ca ^ cb));
    }
    return diff == 0;
}

std::string random_hex(size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    thread_local std::mt19937_64 rng([]() {
        std::random_device rd;
        uint64_t s1 = static_cast<uint64_t>(rd());
        uint64_t s2 = static_cast<uint64_t>(rd());
        uint64_t ts = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        return (s1 << 32) ^ s2 ^ ts;
    }());
    std::string out;
    out.reserve(n);
    while (out.size() < n) {
        uint64_t v = rng();
        for (int i = 0; i < 16 && out.size() < n; ++i) {
            out.push_back(kHex[(v >> (i * 4)) & 0xF]);
        }
    }
    return out;
}

double now_epoch_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

std::pair<std::string, bool> bounded_json_dump(const ojson& j, size_t max_bytes) {
    size_t budget = max_bytes;
    bool cut = false;
    ojson pruned = prune_json_budget(j, budget, cut, 0);
    std::string dumped = pruned.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
    if (dumped.size() > max_bytes) {
        size_t take = max_bytes;
        while (take > 0 && (static_cast<unsigned char>(dumped[take]) & 0xC0) == 0x80) --take;
        dumped.resize(take);
        cut = true;
    }
    return {std::move(dumped), cut};
}

// ============================================================================
// TelemetryHub
// ============================================================================
TelemetryHub::TelemetryHub(ClusterInfo info)
    : info_(std::move(info)),
      instance_id_(random_hex(12)),
      start_mono_(std::chrono::steady_clock::now()),
      start_epoch_(now_epoch_sec()),
      totals_since_(start_epoch_) {
    info_.max_slots = std::clamp(info_.max_slots, 1, kMaxSlots);
    info_.world_size = std::clamp(info_.world_size, 1, 64);
    for (int i = 0; i < kMaxSlots; ++i) {
        slots_[static_cast<size_t>(i)].id = i;
        slots_[static_cast<size_t>(i)].n_ctx = info_.max_context;
        slot_tok_counter_[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
        prev_slot_tok_counter_[static_cast<size_t>(i)] = 0;
    }
    probe_static_hardware();
    last_sys_ = read_sys_sample();
    // Default single local node entry until set_fleet_nodes() configures a multi-node cluster.
    NodeGpuState local_node;
    local_node.index = 0;
    local_node.name = info_.gpu_name;
    local_node.is_local = true;
    local_node.temp_c = last_sys_.gpu_temp_c;
    local_node.sm_mhz = last_sys_.gpu_sm_mhz;
    local_node.mem_total = last_sys_.ram_total;
    local_node.mem_used = last_sys_.ram_used;
    local_node.online = true;
    cluster_nodes_.push_back(std::move(local_node));
}

TelemetryHub::~TelemetryHub() {
    stop_sampler();
}

void TelemetryHub::set_slot_capacity(int slot, int32_t n_ctx) {
    if (slot < 0 || slot >= kMaxSlots || n_ctx <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    slots_[static_cast<size_t>(slot)].n_ctx = n_ctx;
}

void TelemetryHub::set_gpu_probe(GpuMemProbeFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    gpu_probe_ = std::move(fn);
}

void TelemetryHub::set_log_tail_paths(std::string rank_log, std::string front_log) {
    std::lock_guard<std::mutex> lk(tail_cfg_mu_);
    rank_tail_ = TailState{std::move(rank_log), "eng", 0, 0, ""};
    front_tail_ = TailState{std::move(front_log), "srv", 0, 0, ""};
}

namespace {

bool is_safe_ssh_token(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    if (s[0] == '-') return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == ':' || c == '@')) return false;
    }
    return true;
}

std::string run_exec_capture(const std::vector<std::string>& args, int timeout_ms) {
#ifdef __APPLE__
    (void)args;
    (void)timeout_ms;
    return "";
#else
    if (args.empty()) return "";
    int pipefd[2];
    if (::pipe(pipefd) != 0) return "";
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return "";
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    std::string out;
    out.reserve(512);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, timeout_ms));
    bool timed_out = false;
    char buf[512];
    for (;;) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            break;
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{pipefd[0], POLLIN, 0};
        int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
        if (pr <= 0) {
            if (pr == 0) timed_out = true;
            break;
        }
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            if (out.size() < 4096) out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            break;
        }
    }
    ::close(pipefd[0]);
    if (timed_out) {
        ::kill(pid, SIGKILL);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return timed_out ? "" : out;
#endif
}

bool parse_double_field(const std::string& raw, double& out) {
    std::string s = strip_ws(raw);
    if (s.empty() || s.find("N/A") != std::string::npos || s.find("Not Supported") != std::string::npos) return false;
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

void parse_node_probe_output(const std::string& text, NodeGpuSample& out) {
    std::istringstream iss(text);
    std::string line;
    uint64_t mem_total = 0, mem_avail = 0, mem_free = 0, cached = 0, buffers = 0;
    while (std::getline(iss, line)) {
        std::string s = strip_ws(line);
        if (s.empty()) continue;
        if (s.rfind("MEM ", 0) == 0) {
            std::istringstream ms(s.substr(4));
            std::string key;
            uint64_t kb = 0;
            if (ms >> key >> kb) {
                uint64_t bytes = kb * 1024ULL;
                if (key == "MemTotal:") mem_total = bytes;
                else if (key == "MemAvailable:") mem_avail = bytes;
                else if (key == "MemFree:") mem_free = bytes;
                else if (key == "Cached:") cached = bytes;
                else if (key == "Buffers:") buffers = bytes;
            }
            continue;
        }
        // Expected CSV from nvidia-smi: util, temp, power_draw, power_limit, sm_clock
        if (!out.has_nvidia_smi && s.find(',') != std::string::npos) {
            std::vector<std::string> cols;
            size_t p = 0;
            while (p <= s.size()) {
                size_t c = s.find(',', p);
                cols.push_back(c == std::string::npos ? s.substr(p) : s.substr(p, c - p));
                if (c == std::string::npos) break;
                p = c + 1;
            }
            if (cols.size() >= 2) {
                double u = 0.0, t = 0.0, pw = 0.0, pl = 0.0, sm = 0.0;
                bool ok_u = parse_double_field(cols[0], u);
                bool ok_t = parse_double_field(cols[1], t);
                if (ok_u || ok_t) {
                    if (ok_u) out.util_pct = std::clamp(u, 0.0, 100.0);
                    if (ok_t) out.temp_c = t;
                    if (cols.size() >= 3 && parse_double_field(cols[2], pw)) out.power_w = std::max(0.0, pw);
                    if (cols.size() >= 4 && parse_double_field(cols[3], pl)) out.power_limit_w = std::max(0.0, pl);
                    if (cols.size() >= 5 && parse_double_field(cols[4], sm)) out.sm_mhz = std::max(0, static_cast<int>(std::llround(sm)));
                    out.has_nvidia_smi = true;
                    out.online = true;
                }
            }
        }
    }
    if (mem_total > 0) {
        out.mem_total = mem_total;
        uint64_t avail = mem_avail > 0 ? mem_avail : (mem_free + cached + buffers);
        out.mem_used = (mem_total > avail) ? (mem_total - avail) : 0;
        out.online = true;
    }
}

}  // namespace

std::vector<ClusterNode> TelemetryHub::parse_fleet_conf(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::map<int, std::string> names, sshs, hosts;
    std::string line;
    while (std::getline(f, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::string s = strip_ws(line);
        if (s.empty()) continue;
        auto eq = s.find('=');
        if (eq == std::string::npos) continue;
        std::string key = strip_ws(s.substr(0, eq));
        std::string val = strip_ws(s.substr(eq + 1));
        if (val.size() >= 2 && ((val.front() == '"' && val.back() == '"') || (val.front() == '\'' && val.back() == '\''))) {
            val = val.substr(1, val.size() - 2);
        }
        val = strip_ws(val);
        if (key.rfind("RANK", 0) != 0) continue;
        auto us = key.find('_');
        if (us == std::string::npos || us <= 4) continue;
        int idx = -1;
        try {
            idx = std::stoi(key.substr(4, us - 4));
        } catch (...) {
            continue;
        }
        if (idx < 0 || idx >= 16) continue;
        std::string suffix = key.substr(us + 1);
        if (suffix == "NAME") names[idx] = val;
        else if (suffix == "SSH") sshs[idx] = val;
        else if (suffix == "HOSTNAME") hosts[idx] = val;
    }
    std::vector<ClusterNode> nodes;
    std::map<int, bool> seen;
    for (const auto& [k, _] : names) seen[k] = true;
    for (const auto& [k, _] : sshs) seen[k] = true;
    for (const auto& [k, _] : hosts) seen[k] = true;
    for (const auto& [idx, _] : seen) {
        ClusterNode n;
        n.index = idx;
        n.name = !names[idx].empty() ? names[idx] : (!hosts[idx].empty() ? hosts[idx] : sshs[idx]);
        if (n.name.empty()) n.name = "rank-" + std::to_string(idx);
        n.ssh_target = !sshs[idx].empty() ? sshs[idx] : hosts[idx];
        n.is_local = (idx == 0);
        nodes.push_back(std::move(n));
    }
    return nodes;
}

void TelemetryHub::set_fleet_nodes(std::vector<ClusterNode> nodes) {
    if (nodes.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    cluster_nodes_.clear();
    cluster_nodes_.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size() && i < 16; ++i) {
        NodeGpuState st;
        st.index = nodes[i].index >= 0 ? nodes[i].index : static_cast<int>(i);
        st.name = nodes[i].name.empty() ? ("node-" + std::to_string(i)) : nodes[i].name;
        st.ssh_target = nodes[i].ssh_target;
        st.is_local = nodes[i].is_local;
        if (st.is_local) {
            st.temp_c = last_sys_.gpu_temp_c;
            st.sm_mhz = last_sys_.gpu_sm_mhz;
            st.mem_total = last_sys_.ram_total;
            st.mem_used = last_sys_.ram_used;
            st.online = true;
        }
        cluster_nodes_.push_back(std::move(st));
    }
    info_.world_size = static_cast<int>(cluster_nodes_.size());
}

void TelemetryHub::update_node_gpu_sample(int node_idx, const NodeGpuSample& sample) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& nd : cluster_nodes_) {
        if (nd.index == node_idx) {
            if (sample.has_nvidia_smi) {
                nd.util_pct = sample.util_pct;
                nd.temp_c = sample.temp_c;
                nd.power_w = sample.power_w;
                nd.power_limit_w = sample.power_limit_w;
                if (sample.sm_mhz > 0) nd.sm_mhz = sample.sm_mhz;
                nd.has_nvidia_smi = true;
            }
            if (sample.mem_total > 0) {
                nd.mem_total = sample.mem_total;
                nd.mem_used = sample.mem_used;
            }
            nd.online = sample.online;
            if (nd.is_local && sample.has_nvidia_smi) {
                last_sys_.gpu_temp_c = sample.temp_c;
                if (sample.sm_mhz > 0) last_sys_.gpu_sm_mhz = sample.sm_mhz;
            }
            break;
        }
    }
}

NodeGpuSample TelemetryHub::probe_node_gpu(const ClusterNode& node) {
    NodeGpuSample out;
#ifdef __APPLE__
    (void)node;
    return out;
#else
    if (node.is_local) {
        std::string smi = run_exec_capture(
            {"nvidia-smi",
             "--query-gpu=utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.current.graphics",
             "--format=csv,noheader,nounits"},
            1800);
        if (!smi.empty()) parse_node_probe_output(smi, out);
        // Local memory from /proc/meminfo
        std::ifstream mf("/proc/meminfo");
        std::string key, rest;
        uint64_t kb = 0;
        uint64_t mem_total = 0, mem_avail = 0, mem_free = 0, cached = 0, buffers = 0;
        while (mf >> key >> kb) {
            std::getline(mf, rest);
            uint64_t bytes = kb * 1024ULL;
            if (key == "MemTotal:") mem_total = bytes;
            else if (key == "MemAvailable:") mem_avail = bytes;
            else if (key == "MemFree:") mem_free = bytes;
            else if (key == "Cached:") cached = bytes;
            else if (key == "Buffers:") buffers = bytes;
        }
        if (mem_total > 0) {
            out.mem_total = mem_total;
            uint64_t avail = mem_avail > 0 ? mem_avail : (mem_free + cached + buffers);
            out.mem_used = (mem_total > avail) ? (mem_total - avail) : 0;
            out.online = true;
        }
        return out;
    }
    if (!is_safe_ssh_token(node.ssh_target)) return out;
    const std::string remote_cmd =
        "nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.current.graphics "
        "--format=csv,noheader,nounits 2>/dev/null; "
        "awk '/^(MemTotal|MemAvailable|MemFree|Cached|Buffers):/{print \"MEM\",$1,$2}' /proc/meminfo 2>/dev/null";
    std::string res = run_exec_capture(
        {"ssh", "-n",
         "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=2",
         "-o", "StrictHostKeyChecking=accept-new",
         "-o", "ControlMaster=auto",
         "-o", "ControlPersist=300",
         "-o", "ControlPath=/tmp/dswebui-ssh-%r@%h:%p",
         node.ssh_target, remote_cmd},
        2500);
    if (!res.empty()) parse_node_probe_output(res, out);
    return out;
#endif
}

void TelemetryHub::cluster_probe_loop() {
    while (!sampler_stop_.load(std::memory_order_acquire)) {
        std::vector<ClusterNode> targets;
        {
            std::lock_guard<std::mutex> lk(mu_);
            targets.reserve(cluster_nodes_.size());
            for (const auto& nd : cluster_nodes_) {
                targets.push_back(ClusterNode{nd.index, nd.name, nd.ssh_target, nd.is_local});
            }
        }
        if (!targets.empty()) {
            std::vector<std::future<NodeGpuSample>> futs;
            futs.reserve(targets.size());
            for (const auto& t : targets) {
                futs.push_back(std::async(std::launch::async, [t]() { return probe_node_gpu(t); }));
            }
            for (size_t i = 0; i < targets.size(); ++i) {
                NodeGpuSample smp = futs[i].get();
                if (smp.online || smp.has_nvidia_smi) {
                    update_node_gpu_sample(targets[i].index, smp);
                }
            }
        }
        for (int k = 0; k < 20 && !sampler_stop_.load(std::memory_order_acquire); ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

void TelemetryHub::probe_static_hardware() {
#ifdef __APPLE__
    char buf[256] = {};
    size_t sz = sizeof(buf) - 1;
    if (::sysctlbyname("machdep.cpu.brand_string", buf, &sz, nullptr, 0) == 0 && buf[0]) {
        cpu_name_ = strip_ws(buf);
    } else {
        cpu_name_ = "Apple Silicon";
    }
#else
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line, part;
        int cores = 0;
        while (std::getline(f, line)) {
            if (line.rfind("processor", 0) == 0) ++cores;
            if (cpu_name_.empty() && line.rfind("model name", 0) == 0) {
                auto c = line.find(':');
                if (c != std::string::npos) cpu_name_ = strip_ws(line.substr(c + 1));
            }
            if (part.empty() && line.rfind("CPU part", 0) == 0) {
                auto c = line.find(':');
                if (c != std::string::npos) part = strip_ws(line.substr(c + 1));
            }
        }
        if (cpu_name_.empty()) {
            if (part == "0xd85" || part == "0xd87" || part == "0xd83" || part == "0xd82" || part == "0xd4f") {
                cpu_name_ = "Grace ARM64 (" + std::to_string(std::max(1, cores)) + "c)";
            } else {
                cpu_name_ = "ARM64 CPU (" + std::to_string(std::max(1, cores)) + "c)";
            }
        }
    }
    DIR* d = ::opendir("/sys/class/thermal");
    if (d) {
        std::string fallback;
        while (struct dirent* ent = ::readdir(d)) {
            if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            std::string base = std::string("/sys/class/thermal/") + ent->d_name;
            std::string t = read_small_file(base + "/type");
            if (t == "gpu-thermal" || t == "GPU-therm") {
                thermal_gpu_path_ = base + "/temp";
                break;
            }
            if (fallback.empty() && (t == "tj-thermal" || t.find("gpu") != std::string::npos || t.find("GPU") != std::string::npos)) {
                fallback = base + "/temp";
            }
        }
        ::closedir(d);
        if (thermal_gpu_path_.empty()) thermal_gpu_path_ = fallback;
    }
#endif
}

TelemetryHub::SysSample TelemetryHub::read_sys_sample() {
    SysSample s;
#ifdef __APPLE__
    // macOS RAM via sysctl + vm_statistics64
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (::sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
        s.ram_total = memsize;
    }
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t vmstat{};
    vm_size_t pagesize = 4096;
    host_page_size(mach_host_self(), &pagesize);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vmstat), &count) == KERN_SUCCESS) {
        uint64_t active = static_cast<uint64_t>(vmstat.active_count + vmstat.wire_count) * pagesize;
        uint64_t cache = static_cast<uint64_t>(vmstat.inactive_count + vmstat.speculative_count) * pagesize;
        s.ram_used = std::min(s.ram_total, active);
        s.ram_page_cache = cache;
    }
    // macOS CPU usage via host_processor_info
    natural_t ncpu = 0;
    processor_info_array_t cpu_info = nullptr;
    mach_msg_type_number_t num_cpu_info = 0;
    if (host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO, &ncpu, &cpu_info, &num_cpu_info) == KERN_SUCCESS &&
        cpu_info != nullptr) {
        uint64_t user = 0, sys = 0, idle = 0, nice = 0;
        for (natural_t i = 0; i < ncpu; ++i) {
            user += static_cast<uint64_t>(cpu_info[CPU_STATE_MAX * i + CPU_STATE_USER]);
            sys += static_cast<uint64_t>(cpu_info[CPU_STATE_MAX * i + CPU_STATE_SYSTEM]);
            idle += static_cast<uint64_t>(cpu_info[CPU_STATE_MAX * i + CPU_STATE_IDLE]);
            nice += static_cast<uint64_t>(cpu_info[CPU_STATE_MAX * i + CPU_STATE_NICE]);
        }
        vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(cpu_info),
                      sizeof(integer_t) * num_cpu_info);
        uint64_t total = user + sys + idle + nice;
        if (prev_cpu_total_ > 0 && total > prev_cpu_total_) {
            uint64_t dt = total - prev_cpu_total_;
            uint64_t di = (idle >= prev_cpu_idle_) ? (idle - prev_cpu_idle_) : 0;
            s.cpu_pct = 100.0 * static_cast<double>(dt - di) / static_cast<double>(dt);
        }
        prev_cpu_total_ = total;
        prev_cpu_idle_ = idle;
    }
#else
    // 1. CPU % from /proc/stat
    {
        std::ifstream f("/proc/stat");
        std::string tag;
        uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (f >> tag >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal) {
            uint64_t idle_all = idle + iowait;
            uint64_t total = user + nice + sys + idle_all + irq + softirq + steal;
            if (prev_cpu_total_ > 0 && total > prev_cpu_total_) {
                uint64_t dt = total - prev_cpu_total_;
                uint64_t di = (idle_all >= prev_cpu_idle_) ? (idle_all - prev_cpu_idle_) : 0;
                s.cpu_pct = 100.0 * static_cast<double>(dt - di) / static_cast<double>(dt);
            }
            prev_cpu_total_ = total;
            prev_cpu_idle_ = idle_all;
        }
    }
    // 2. RAM from /proc/meminfo
    {
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        uint64_t val = 0;
        uint64_t mem_total = 0, mem_avail = 0, mem_free = 0, cached = 0, buffers = 0, sreclaim = 0;
        while (f >> key >> val) {
            std::getline(f, unit);
            uint64_t bytes = val * 1024ULL;
            if (key == "MemTotal:") mem_total = bytes;
            else if (key == "MemAvailable:") mem_avail = bytes;
            else if (key == "MemFree:") mem_free = bytes;
            else if (key == "Cached:") cached = bytes;
            else if (key == "Buffers:") buffers = bytes;
            else if (key == "SReclaimable:") sreclaim = bytes;
        }
        s.ram_total = mem_total;
        uint64_t avail = mem_avail > 0 ? mem_avail : (mem_free + cached + buffers);
        s.ram_used = (mem_total > avail) ? (mem_total - avail) : 0;
        s.ram_page_cache = cached + sreclaim;
    }
    // 3. Disk read MB/s from /proc/diskstats
    {
        std::ifstream f("/proc/diskstats");
        std::string line;
        uint64_t read_sectors = 0;
        while (std::getline(f, line)) {
            std::istringstream iss(line);
            int maj = 0, min = 0;
            std::string dev;
            uint64_t rd_ios = 0, rd_merges = 0, rd_sec = 0;
            if (iss >> maj >> min >> dev >> rd_ios >> rd_merges >> rd_sec) {
                if (dev.rfind("loop", 0) == 0 || dev.rfind("ram", 0) == 0) continue;
                if ((dev.rfind("nvme", 0) == 0 && dev.find('p') == std::string::npos) ||
                    (dev.rfind("vblkdev", 0) == 0 && dev.find('p') == std::string::npos) ||
                    (dev.rfind("sd", 0) == 0 && dev.size() == 3)) {
                    read_sectors += rd_sec;
                }
            }
        }
        auto now = std::chrono::steady_clock::now();
        if (prev_disk_read_sectors_ > 0 && read_sectors >= prev_disk_read_sectors_) {
            double dt = std::chrono::duration<double>(now - prev_disk_ts_).count();
            if (dt > 0.05) {
                s.disk_read_mb_s = (static_cast<double>(read_sectors - prev_disk_read_sectors_) * 512.0) /
                                   (1024.0 * 1024.0 * dt);
            }
        }
        prev_disk_read_sectors_ = read_sectors;
        prev_disk_ts_ = now;
    }
    // 4. GPU SM clock from devfreq (if present on GB10/Tegra)
    {
        std::string freq_s = read_small_file("/sys/class/devfreq/gpu-0/cur_freq");
        if (!freq_s.empty()) {
            uint64_t hz = std::strtoull(freq_s.c_str(), nullptr, 10);
            s.gpu_sm_mhz = static_cast<int>(hz / 1000000ULL);
        }
    }
    // 5. GPU temp from thermal zone
    if (!thermal_gpu_path_.empty()) {
        std::string t_s = read_small_file(thermal_gpu_path_);
        if (!t_s.empty()) {
            double mc = std::strtod(t_s.c_str(), nullptr);
            if (std::isfinite(mc)) {
                s.gpu_temp_c = (mc > 200.0) ? (mc / 1000.0) : mc;
            }
        }
    }
#endif
    return s;
}

void TelemetryHub::start_sampler() {
    if (sampler_thread_.joinable()) return;
    sampler_stop_.store(false, std::memory_order_release);
    sampler_thread_ = std::thread(&TelemetryHub::sampler_loop, this);
    cluster_probe_thread_ = std::thread(&TelemetryHub::cluster_probe_loop, this);
}

void TelemetryHub::stop_sampler() {
    sampler_stop_.store(true, std::memory_order_release);
    state_cv_.notify_all();
    log_cv_.notify_all();
    if (sampler_thread_.joinable()) sampler_thread_.join();
    if (cluster_probe_thread_.joinable()) cluster_probe_thread_.join();
}

void TelemetryHub::poll_log_tail(TailState& ts) {
    if (ts.path.empty()) return;
    // Open first, then fstat to eliminate TOCTOU; O_NONBLOCK prevents blocking on FIFOs.
    int fd = ::open(ts.path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return;
    }
    const uint64_t ino = static_cast<uint64_t>(st.st_ino);
    const uint64_t fsz = static_cast<uint64_t>(std::max<off_t>(0, st.st_size));

    if (ts.inode == 0) {
        // First open: tail last 32 KiB only so giant historical logs never block startup.
        ts.inode = ino;
        ts.offset = (fsz > 32768ULL) ? (fsz - 32768ULL) : 0;
        ts.partial.clear();
    } else if (ts.inode != ino || fsz < ts.offset) {
        // Log rotated or truncated.
        ts.inode = ino;
        ts.offset = 0;
        ts.partial.clear();
    }
    if (fsz <= ts.offset) {
        ::close(fd);
        return;
    }
    if (::lseek(fd, static_cast<off_t>(ts.offset), SEEK_SET) < 0) {
        ::close(fd);
        return;
    }
    // Bounded 64 KiB read per tick
    char buf[65536];
    const size_t want = static_cast<size_t>(std::min<uint64_t>(sizeof(buf), fsz - ts.offset));
    ssize_t n = ::read(fd, buf, want);
    ::close(fd);
    if (n <= 0) return;
    ts.offset += static_cast<uint64_t>(n);

    size_t start = 0;
    for (ssize_t i = 0; i < n; ++i) {
        if (buf[i] == '\n') {
            std::string line;
            if (!ts.partial.empty()) {
                line = std::move(ts.partial);
                ts.partial.clear();
            }
            if (static_cast<size_t>(i) > start) {
                size_t chunk_len = static_cast<size_t>(i) - start;
                if (line.size() < kMaxLogMsgBytes) {
                    line.append(buf + start, std::min(chunk_len, kMaxLogMsgBytes - line.size()));
                }
            }
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) {
                std::string_view lvl = "info";
                if (line.find("ERROR") != std::string::npos || line.find("error:") != std::string::npos ||
                    line.find("FATAL") != std::string::npos || line.find("die:") != std::string::npos) {
                    lvl = "err";
                } else if (line.find("WARN") != std::string::npos || line.find("evicted") != std::string::npos ||
                           line.find("timeout") != std::string::npos) {
                    lvl = "warn";
                }
                log(ts.src, lvl, line, false);
                if (ts.src == "eng" || ts.src == "srv") parse_engine_log_line(line);
            }
            start = static_cast<size_t>(i) + 1;
        }
    }
    if (start < static_cast<size_t>(n)) {
        size_t rem = static_cast<size_t>(n) - start;
        if (ts.partial.size() < kMaxLogMsgBytes) {
            ts.partial.append(buf + start, std::min(rem, kMaxLogMsgBytes - ts.partial.size()));
        }
    }
}

void TelemetryHub::parse_engine_log_line(const std::string& line) {
    // Parse front.log plan line so newly active sidecar slots display cached/reused context right away:
    // "req 27 plan: session 1884845045186560 in place: it shares 688784 of 689844 bytes, 195100 ids in common"
    {
        unsigned long long rid = 0, sid = 0, sb = 0, tb = 0;
        int common_ids = 0;
        if (std::sscanf(line.c_str(), "req %llu plan: session %llu %*[^:]: it shares %llu of %llu bytes, %d ids",
                        &rid, &sid, &sb, &tb, &common_ids) >= 5) {
            std::lock_guard<std::mutex> lk(mu_);
            last_plan_req_id_ = static_cast<uint64_t>(rid);
            last_plan_reused_ = std::max(0, common_ids);
            if (!has_direct_slot_hooks_) {
                for (int i = 0; i < info_.max_slots; ++i) {
                    auto& sl = slots_[static_cast<size_t>(i)];
                    if (sl.is_processing && sl.req_id == 0) {
                        sl.req_id = last_plan_req_id_;
                        sl.session_id = static_cast<uint64_t>(sid);
                        sl.reused = last_plan_reused_;
                        sl.ctx_used = std::max(sl.ctx_used, last_plan_reused_);
                        break;
                    }
                }
            }
            return;
        }
    }
    // Parse session store capacity lines at engine startup
    {
        double gib = 0.0;
        if (std::sscanf(line.c_str(), "session store: %lf GiB on every rank", &gib) == 1 && gib > 0.0) {
            std::lock_guard<std::mutex> lk(mu_);
            store_.ram_cap_bytes = static_cast<uint64_t>(gib * 1073741824.0);
            return;
        }
        if (std::sscanf(line.c_str(), "session store's disk tier: %lf GiB", &gib) == 1 && gib > 0.0) {
            std::lock_guard<std::mutex> lk(mu_);
            store_.disk_cap_bytes = static_cast<uint64_t>(gib * 1073741824.0);
            return;
        }
    }
    // Parse rank 0 completion summary line from serve.cpp:
    // "serve: req %llu session %016llx: prompt %u, reused %d (%s), prefill %.1f ms (%.0f tok/s), %zu tokens in %.1f ms (%.1f tok/s), %s; store %.1f MiB; ..."
    unsigned long long req_id = 0, sess_id = 0;
    unsigned int n_prompt = 0;
    int reused = 0;
    char how[32] = {};
    double pf_ms = 0.0, pf_tps = 0.0, dec_ms = 0.0, dec_tps = 0.0;
    unsigned long long n_out = 0;
    char fin[32] = {};
    int parsed = std::sscanf(
        line.c_str(),
        "serve: req %llu session %llx: prompt %u, reused %d (%31[^)]), prefill %lf ms (%lf tok/s), %llu tokens in %lf ms (%lf tok/s), %31[^;]",
        &req_id, &sess_id, &n_prompt, &reused, how, &pf_ms, &pf_tps, &n_out, &dec_ms, &dec_tps, fin);
    if (parsed >= 11 && std::isfinite(pf_ms) && std::isfinite(dec_ms)) {
        if (auto pos = line.find("; store "); pos != std::string::npos) {
            double store_mib = 0.0;
            if (std::sscanf(line.c_str() + pos, "; store %lf MiB", &store_mib) == 1 && store_mib >= 0.0) {
                std::lock_guard<std::mutex> lk(mu_);
                store_.ram_used_bytes = static_cast<uint64_t>(store_mib * 1048576.0);
            }
        }
        CompletedRequestInfo c;
        c.req_id = static_cast<uint64_t>(req_id);
        c.session_id = static_cast<uint64_t>(sess_id);
        c.id_str = "req-" + std::to_string(req_id);
        c.prompt_tokens = static_cast<int32_t>(std::min<unsigned int>(n_prompt, 20000000U));
        c.reused_tokens = std::clamp(reused, 0, c.prompt_tokens);
        c.output_tokens = static_cast<int32_t>(std::min<unsigned long long>(n_out, 20000000ULL));
        c.decoded_tokens = c.output_tokens;
        c.prompt_ms = std::max(0.0, pf_ms);
        c.decode_ms = std::max(0.0, dec_ms);
        c.ttft_s = c.prompt_ms / 1000.0;
        c.duration_s = (c.prompt_ms + c.decode_ms) / 1000.0;
        c.finish_reason = fin;
        on_request_complete(c);
    }
}

void TelemetryHub::sampler_loop() {
    auto last_tick = std::chrono::steady_clock::now();
    int tick_idx = 0;

    while (!sampler_stop_.load(std::memory_order_acquire)) {
        // 250ms cadence: snappy live progress & decode rate updates, 1s history samples.
        for (int i = 0; i < 5 && !sampler_stop_.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (sampler_stop_.load(std::memory_order_acquire)) break;

        auto now = std::chrono::steady_clock::now();
        double dt = std::max(0.05, std::chrono::duration<double>(now - last_tick).count());
        last_tick = now;
        ++tick_idx;

        const bool is_1s_tick = (tick_idx % 4 == 0);
        SysSample sys;
        GpuMemSample gpu_sample;
        bool have_gpu_probe = false;
        GpuMemProbeFn probe_copy;
        if (is_1s_tick) {
            sys = read_sys_sample();
            {
                std::lock_guard<std::mutex> lk(mu_);
                probe_copy = gpu_probe_;
            }
            if (probe_copy) {
                gpu_sample = probe_copy();
                have_gpu_probe = true;
            }
        }

        // Poll optional sidecar log tails on every 500ms tick
        if (tick_idx % 2 == 0) {
            TailState rt, ft;
            {
                std::lock_guard<std::mutex> lk(tail_cfg_mu_);
                rt = rank_tail_;
                ft = front_tail_;
            }
            poll_log_tail(rt);
            poll_log_tail(ft);
            {
                std::lock_guard<std::mutex> lk(tail_cfg_mu_);
                if (rank_tail_.path == rt.path) rank_tail_ = std::move(rt);
                if (front_tail_.path == ft.path) front_tail_ = std::move(ft);
            }
        }

        bool any_active = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (is_1s_tick) {
                // Keep nvidia-smi temperature/clock if cluster_probe_loop updated it
                if (!cluster_nodes_.empty() && cluster_nodes_[0].is_local && cluster_nodes_[0].has_nvidia_smi) {
                    sys.gpu_temp_c = cluster_nodes_[0].temp_c;
                    if (cluster_nodes_[0].sm_mhz > 0) sys.gpu_sm_mhz = cluster_nodes_[0].sm_mhz;
                }
                last_sys_ = sys;
                if (have_gpu_probe) last_gpu_mem_ = gpu_sample;
            }

            double agg_dec_tps = 0.0;
            double pf_tps_sum = 0.0;
            int pf_active = 0;
            int dec_active = 0;

            for (int i = 0; i < info_.max_slots; ++i) {
                const size_t idx = static_cast<size_t>(i);
                auto& sl = slots_[idx];
                const uint64_t cur = slot_tok_counter_[idx].load(std::memory_order_relaxed);
                const uint64_t delta = (cur >= prev_slot_tok_counter_[idx]) ? (cur - prev_slot_tok_counter_[idx]) : 0;
                prev_slot_tok_counter_[idx] = cur;

                if (delta > 0) {
                    sl.generated += static_cast<int32_t>(std::min<uint64_t>(delta, 1000000ULL));
                    sl.ctx_used = std::min(sl.n_ctx, sl.ctx_used + static_cast<int32_t>(delta));
                }

                if (sl.is_processing) {
                    any_active = true;
                    if (sl.state == "decode") {
                        ++dec_active;
                        if (has_direct_slot_hooks_) {
                            const double inst = static_cast<double>(delta) / dt;
                            // Smooth 250ms delta with EMA so rate is responsive yet jitter-free
                            sl.tok_s = (sl.tok_s > 0.0) ? (0.65 * sl.tok_s + 0.35 * inst) : inst;
                        }
                        agg_dec_tps += sl.tok_s;
                    } else if (sl.state == "prefill") {
                        ++pf_active;
                        if (sl.prefill_tok_s > 0.0) pf_tps_sum += sl.prefill_tok_s;
                    }
                } else {
                    sl.tok_s = 0.0;
                }
            }

            if (dec_active > 0) {
                live_decode_tok_s_ = agg_dec_tps;
            } else if (has_upstream_metrics_ && upstream_running_ > 0) {
                any_active = true;
                live_decode_tok_s_ = upstream_live_tok_s_;
            } else {
                live_decode_tok_s_ = 0.0;
            }

            live_prefill_tok_s_ = (pf_active > 0) ? (pf_tps_sum / static_cast<double>(pf_active)) : 0.0;
            live_gpu_util_pct_ = (pf_active > 0) ? 98.0
                               : (dec_active > 0) ? std::min(96.0, 58.0 + 10.0 * static_cast<double>(dec_active))
                               : (has_upstream_metrics_ && upstream_running_ > 0) ? 75.0
                               : 0.0;

            if (is_1s_tick) {
                auto push_hist = [](std::deque<double>& dq, double v) {
                    dq.push_back(v);
                    if (dq.size() > kHistLen) dq.pop_front();
                };
                const bool gen_now = (dec_active > 0) || (has_upstream_metrics_ && upstream_running_ > 0 && live_decode_tok_s_ > 0.0);
                push_hist(hist_tok_s_, gen_now ? live_decode_tok_s_ : -1.0);
                push_hist(hist_prefill_tok_s_, (pf_active > 0) ? live_prefill_tok_s_ : 0.0);
                push_hist(hist_gpu_util_, live_gpu_util_pct_);
                push_hist(hist_gpu_temp_, last_sys_.gpu_temp_c);
                push_hist(hist_disk_read_, last_sys_.disk_read_mb_s);

                for (auto& nd : cluster_nodes_) {
                    double u_val = nd.has_nvidia_smi
                        ? std::max(nd.util_pct, (nd.is_local ? live_gpu_util_pct_ : 0.0))
                        : live_gpu_util_pct_;
                    double t_val = nd.has_nvidia_smi ? nd.temp_c : (nd.is_local ? last_sys_.gpu_temp_c : 0.0);
                    push_hist(nd.hist_util, u_val);
                    push_hist(nd.hist_temp, t_val);
                    if (nd.has_nvidia_smi) push_hist(nd.hist_power, nd.power_w);
                }

                for (int i = 0; i < info_.max_slots; ++i) {
                    const size_t idx = static_cast<size_t>(i);
                    const auto& sl = slots_[idx];
                    double v = (sl.is_processing && sl.state == "decode") ? sl.tok_s : -1.0;
                    push_hist(hist_slot_tok_s_[idx], v);
                }
            }
        }

        if (any_active || is_1s_tick) {
            notify_state_changed();
        }
    }
}

void TelemetryHub::on_slot_prefill_start(int slot, uint64_t req_id, uint64_t session_id,
                                         int32_t prompt_tokens, int32_t reused_tokens,
                                         int32_t max_tokens, int32_t n_ctx) {
    if (slot < 0 || slot >= info_.max_slots) return;
    const size_t idx = static_cast<size_t>(slot);
    {
        std::lock_guard<std::mutex> lk(mu_);
        has_direct_slot_hooks_ = true;
        auto& sl = slots_[idx];
        sl.is_processing = true;
        sl.state = "prefill";
        sl.req_id = req_id;
        sl.session_id = session_id;
        sl.prompt_tokens = std::max(0, prompt_tokens);
        sl.reused = std::clamp(reused_tokens, 0, sl.prompt_tokens);
        sl.prefill_done = sl.reused;
        sl.generated = 0;
        sl.max_tokens = std::max(0, max_tokens);
        sl.ctx_used = sl.reused;
        if (n_ctx > 0) sl.n_ctx = n_ctx;
        sl.started = now_epoch_sec();
        sl.ttft_s = -1.0;
        sl.prompt_ms = 0.0;
        sl.prefill_tok_s = 0.0;
        sl.tok_s = 0.0;
        sl.draft_len = 0.0;
        sl.drafts_offered = 0;
        sl.drafts_accepted = 0;
        prev_slot_tok_counter_[idx] = slot_tok_counter_[idx].load(std::memory_order_relaxed);
    }
    notify_state_changed();
}

void TelemetryHub::on_slot_prefill_progress(int slot, int32_t prefill_done, int32_t prompt_tokens,
                                            int32_t reused_tokens, double elapsed_s) {
    if (slot < 0 || slot >= info_.max_slots) return;
    const size_t idx = static_cast<size_t>(slot);
    {
        std::lock_guard<std::mutex> lk(mu_);
        has_direct_slot_hooks_ = true;
        auto& sl = slots_[idx];
        sl.is_processing = true;
        sl.state = "prefill";
        if (prompt_tokens > 0) sl.prompt_tokens = prompt_tokens;
        sl.reused = std::clamp(reused_tokens, 0, sl.prompt_tokens);
        sl.prefill_done = std::clamp(prefill_done, 0, sl.prompt_tokens);
        sl.ctx_used = std::clamp(sl.prefill_done, 0, sl.n_ctx);
        if (elapsed_s > 0.0) {
            sl.prompt_ms = elapsed_s * 1000.0;
            const int32_t computed = std::max(0, sl.prefill_done - sl.reused);
            if (computed > 0) {
                sl.prefill_tok_s = static_cast<double>(computed) / elapsed_s;
            }
        }
    }
    notify_state_changed();
}

void TelemetryHub::on_slot_decode_start(int slot, uint64_t req_id, int32_t ctx_used,
                                        int32_t generated_so_far, int32_t max_tokens, double ttft_s) {
    if (slot < 0 || slot >= info_.max_slots) return;
    const size_t idx = static_cast<size_t>(slot);
    {
        std::lock_guard<std::mutex> lk(mu_);
        has_direct_slot_hooks_ = true;
        auto& sl = slots_[idx];
        sl.is_processing = true;
        sl.state = "decode";
        sl.req_id = req_id;
        sl.prefill_done = sl.prompt_tokens;
        sl.ctx_used = std::clamp(ctx_used, 0, sl.n_ctx);
        sl.generated = std::max(0, generated_so_far);
        if (max_tokens > 0) sl.max_tokens = max_tokens;
        if (ttft_s >= 0.0) {
            sl.ttft_s = ttft_s;
            if (sl.prompt_ms <= 0.0) sl.prompt_ms = ttft_s * 1000.0;
        }
        prev_slot_tok_counter_[idx] = slot_tok_counter_[idx].load(std::memory_order_relaxed);
    }
    notify_state_changed();
}

void TelemetryHub::on_slot_decode_slice_end(int slot, int32_t ctx_used, int32_t total_generated,
                                            int64_t vsteps, int64_t verified, int64_t accepted,
                                            bool still_active) {
    if (slot < 0 || slot >= info_.max_slots) return;
    const size_t idx = static_cast<size_t>(slot);
    {
        std::lock_guard<std::mutex> lk(mu_);
        has_direct_slot_hooks_ = true;
        auto& sl = slots_[idx];
        sl.ctx_used = std::clamp(ctx_used, 0, sl.n_ctx);
        sl.generated = std::max(0, total_generated);
        if (verified > 0) {
            sl.drafts_offered = verified;
            sl.drafts_accepted = std::clamp(accepted, int64_t{0}, verified);
        }
        if (vsteps > 0 && total_generated > 0) {
            sl.draft_len = static_cast<double>(total_generated) / static_cast<double>(vsteps);
        }
        sl.is_processing = still_active;
        sl.state = still_active ? "paused" : "idle";
        if (!still_active) sl.tok_s = 0.0;
        prev_slot_tok_counter_[idx] = slot_tok_counter_[idx].load(std::memory_order_relaxed);
    }
    notify_state_changed();
}

void TelemetryHub::on_slot_idle(int slot, int32_t ctx_used_retained) {
    if (slot < 0 || slot >= info_.max_slots) return;
    const size_t idx = static_cast<size_t>(slot);
    {
        std::lock_guard<std::mutex> lk(mu_);
        has_direct_slot_hooks_ = true;
        auto& sl = slots_[idx];
        sl.is_processing = false;
        sl.state = "idle";
        sl.tok_s = 0.0;
        sl.prefill_tok_s = 0.0;
        sl.ctx_used = std::clamp(ctx_used_retained, 0, sl.n_ctx);
        prev_slot_tok_counter_[idx] = slot_tok_counter_[idx].load(std::memory_order_relaxed);
    }
    notify_state_changed();
}

void TelemetryHub::on_request_complete(const CompletedRequestInfo& req) {
    const double now_ep = now_epoch_sec();
    const int32_t p_toks = std::max(0, req.prompt_tokens);
    const int32_t cached = std::clamp(req.reused_tokens, 0, p_toks);
    const int32_t computed = p_toks - cached;
    const int32_t out_toks = std::max(0, req.output_tokens);
    const int32_t dec_toks = req.decoded_tokens > 0 ? req.decoded_tokens : out_toks;
    const double pf_ms = std::max(0.0, req.prompt_ms);
    const double dec_ms = std::max(0.0, req.decode_ms);
    const double dec_tps = (dec_ms > 0.0 && dec_toks > 0)
        ? (static_cast<double>(dec_toks) / (dec_ms / 1000.0))
        : 0.0;
    const std::string fin = normalize_finish(req.finish_reason);
    const std::string id_s = req.id_str.empty() ? ("req-" + std::to_string(req.req_id)) : req.id_str;

    {
        std::lock_guard<std::mutex> lk(mu_);
        tot_requests_ += 1;
        tot_written_ += static_cast<uint64_t>(out_toks);
        tot_prompt_ += static_cast<uint64_t>(p_toks);
        tot_reused_ += static_cast<uint64_t>(cached);
        tot_prompt_ms_ += pf_ms;
        tot_decode_ms_ += dec_ms;
        tot_verify_steps_ += static_cast<uint64_t>(std::max<int64_t>(0, req.verify_steps));
        tot_drafts_verified_ += static_cast<uint64_t>(std::max<int64_t>(0, req.drafts_verified));
        tot_drafts_accepted_ += static_cast<uint64_t>(std::max<int64_t>(0, req.drafts_accepted));
        if (req.ttft_s >= 0.0) {
            tot_ttft_s_ += req.ttft_s;
            tot_ttft_cnt_ += 1;
        }
        if (finish_reasons_.size() < 16 || finish_reasons_.count(fin)) {
            finish_reasons_[fin] += 1;
        }

        RecentReq rr;
        rr.id = id_s.substr(0, 48);
        rr.time = now_ep;
        rr.api = req.api.empty() ? "openai" : req.api.substr(0, 24);
        rr.path = req.path.empty() ? "/v1/chat/completions" : req.path.substr(0, 64);
        rr.slot = std::clamp(req.slot, 0, info_.max_slots - 1);
        rr.prompt_tokens = p_toks;
        rr.reused = cached;
        rr.output_tokens = out_toks;
        rr.prompt_ms = pf_ms;
        rr.decode_ms = dec_ms;
        rr.duration_s = std::max(0.0, req.duration_s);
        rr.ttft_s = std::max(0.0, req.ttft_s);
        rr.decode_tok_s = dec_tps;
        rr.finish = fin;
        if (req.verify_steps > 0 && dec_toks > 0) {
            rr.draft_len = static_cast<double>(dec_toks) / static_cast<double>(req.verify_steps);
            rr.drafts_offered = std::max<int64_t>(0, req.drafts_verified);
            rr.drafts_accepted = std::clamp<int64_t>(req.drafts_accepted, 0, rr.drafts_offered);
        }
        recent_reqs_.push_front(std::move(rr));
        if (recent_reqs_.size() > kMaxRecentReqs) recent_reqs_.pop_back();

        if (out_toks >= 8 && dec_tps > best_decode_.tok_s) {
            best_decode_ = BestRecord{true, dec_tps, id_s.substr(0, 48), out_toks, now_ep};
        }
        if (computed >= 512 && pf_ms > 0.0) {
            double pf_tps = static_cast<double>(computed) / (pf_ms / 1000.0);
            if (pf_tps > best_prefill_.tok_s) {
                best_prefill_ = BestRecord{true, pf_tps, id_s.substr(0, 48), computed, now_ep};
            }
        }
    }
    notify_state_changed();
}

void TelemetryHub::on_queue_update(int32_t queued_count, const std::vector<QueuePreviewItem>& preview) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        queued_count_ = std::max(0, queued_count);
        queue_preview_.clear();
        const size_t lim = std::min(preview.size(), kMaxQueueItems);
        queue_preview_.reserve(lim);
        for (size_t i = 0; i < lim; ++i) {
            queue_preview_.push_back(preview[i]);
        }
    }
    notify_state_changed();
}

void TelemetryHub::on_store_update(const StoreStats& st) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        store_ = st;
    }
}

void TelemetryHub::update_upstream_metrics(int32_t running, int32_t waiting,
                                           uint64_t gen_total, uint64_t prompt_total,
                                           uint64_t cached_total, double ttft_sum_s, uint64_t ttft_cnt,
                                           double prefill_sum_s, uint64_t prefill_cnt) {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now_mono = std::chrono::steady_clock::now();
        const double now_ep = now_epoch_sec();
        uint64_t gen_delta = 0;
        uint64_t prompt_delta = 0;
        if (has_upstream_metrics_) {
            const double dt = std::clamp(
                std::chrono::duration<double>(now_mono - prev_up_scrape_ts_).count(), 0.15, 5.0);
            if (gen_total >= prev_up_gen_) {
                gen_delta = gen_total - prev_up_gen_;
                const double inst_tps = static_cast<double>(gen_delta) / dt;
                upstream_live_tok_s_ = (running > 0)
                    ? ((upstream_live_tok_s_ > 0.0 && inst_tps > 0.0) ? (0.4 * upstream_live_tok_s_ + 0.6 * inst_tps) : inst_tps)
                    : 0.0;
            } else {
                upstream_live_tok_s_ = 0.0;
            }
            if (prompt_total >= prev_up_prompt_) prompt_delta = prompt_total - prev_up_prompt_;
        } else {
            upstream_live_tok_s_ = 0.0;
        }
        prev_up_scrape_ts_ = now_mono;
        has_upstream_metrics_ = true;
        const int32_t clamped_run = std::clamp(running, 0, info_.max_slots);
        if (clamped_run != upstream_running_ || gen_delta > 0 || prompt_delta > 0) changed = true;
        upstream_running_ = clamped_run;
        upstream_waiting_ = std::max(0, waiting);
        prev_up_gen_ = gen_total;
        prev_up_prompt_ = prompt_total;
        queued_count_ = upstream_waiting_;

        // Sidecar mode: mirror upstream active streams onto slots_[0..running-1] so slot cards reflect live traffic
        if (!has_direct_slot_hooks_) {
            const double per_slot_tps = (clamped_run > 0) ? (upstream_live_tok_s_ / static_cast<double>(clamped_run)) : 0.0;
            const int32_t per_slot_gen = (clamped_run > 0 && gen_delta > 0)
                ? static_cast<int32_t>(std::max<int64_t>(1, static_cast<int64_t>(std::lround(static_cast<double>(gen_delta) / clamped_run))))
                : 0;
            for (int i = 0; i < info_.max_slots; ++i) {
                auto& sl = slots_[static_cast<size_t>(i)];
                if (i < clamped_run) {
                    const bool newly_active = !sl.is_processing;
                    if (newly_active) {
                        sl.started = now_ep;
                        sl.generated = 0;
                        sl.req_id = (i == 0 && last_plan_req_id_ > 0) ? last_plan_req_id_ : 0;
                        sl.reused = (i == 0 && last_plan_reused_ > 0) ? last_plan_reused_ : 0;
                        sl.prompt_tokens = sl.reused;
                        sl.prefill_done = sl.reused;
                        sl.ctx_used = sl.reused;
                        sl.ttft_s = -1.0;
                        sl.prompt_ms = -1.0;
                        sl.api = "openai";
                        sl.path = "/v1/chat/completions";
                    }
                    sl.is_processing = true;
                    if (per_slot_gen > 0) {
                        sl.generated += per_slot_gen;
                        sl.ctx_used = std::min(sl.n_ctx, std::max(sl.prompt_tokens, sl.reused) + sl.generated);
                    }
                    if (upstream_live_tok_s_ > 0.0 || sl.generated > 0) {
                        sl.state = "decode";
                        sl.tok_s = per_slot_tps;
                    } else {
                        sl.state = "prefill";
                        sl.tok_s = 0.0;
                    }
                } else {
                    sl.is_processing = false;
                    sl.state = "idle";
                    sl.tok_s = 0.0;
                    sl.req_id = 0;
                }
            }
            live_decode_tok_s_ = (clamped_run > 0) ? upstream_live_tok_s_ : 0.0;
        }

        // Hydrate cumulative totals from upstream when direct engine hooks haven't populated them
        if (tot_requests_ == 0 && prefill_cnt > 0) {
            tot_requests_ = prefill_cnt;
            tot_written_ = gen_total;
            tot_prompt_ = prompt_total;
            tot_reused_ = std::min(cached_total, prompt_total);
            tot_prompt_ms_ = std::max(0.0, prefill_sum_s) * 1000.0;
            tot_ttft_s_ = std::max(0.0, ttft_sum_s);
            tot_ttft_cnt_ = ttft_cnt;
        }
    }
    if (changed) notify_state_changed();
}

void TelemetryHub::notify_state_changed() {
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        state_seq_ += 1;
    }
    state_cv_.notify_all();
}

void TelemetryHub::wait_state_tick(uint64_t& last_seq, int timeout_ms, const std::atomic<bool>& stop_flag) {
    const int clamped_ms = std::clamp(timeout_ms, 50, 5000);
    std::unique_lock<std::mutex> lk(state_mu_);
    state_cv_.wait_for(lk, std::chrono::milliseconds(clamped_ms), [&]() {
        return state_seq_ != last_seq ||
               stop_flag.load(std::memory_order_acquire) ||
               sampler_stop_.load(std::memory_order_acquire);
    });
    last_seq = state_seq_;
}

// ============================================================================
// Logs
// ============================================================================
void TelemetryHub::log(std::string_view src, std::string_view lvl, std::string_view msg, bool mirror_stderr) {
    std::string m(msg.substr(0, kMaxLogMsgBytes));
    // Replace control characters except tab so logs stay single-line and safe
    for (char& c : m) {
        if (static_cast<unsigned char>(c) < 0x20 && c != '\t') c = ' ';
    }
    std::string s(src.substr(0, 16));
    std::string l(lvl.substr(0, 16));
    if (mirror_stderr) {
        std::fprintf(stderr, "[%s] %s\n", s.c_str(), m.c_str());
        std::fflush(stderr);
    }
    {
        std::lock_guard<std::mutex> lk(log_mu_);
        logs_.push_back(LogEntry{next_log_id_++, now_epoch_sec(), std::move(s), std::move(l), std::move(m)});
        if (logs_.size() > kMaxLogs) logs_.pop_front();
    }
    log_cv_.notify_all();
}

ojson TelemetryHub::logs_snapshot(int64_t after_id, const std::string& client_instance) const {
    std::lock_guard<std::mutex> lk(log_mu_);
    const bool reset = (!client_instance.empty() && client_instance != instance_id_);
    const int64_t eff_after = reset ? 0 : std::max<int64_t>(0, after_id);
    const bool dropped = (!reset && eff_after > 0 && !logs_.empty() && logs_.front().id > eff_after + 1);
    ojson arr = ojson::array();
    for (const auto& e : logs_) {
        if (e.id > eff_after) {
            arr.push_back(ojson{
                {"id", e.id},
                {"t", e.t},
                {"src", e.src},
                {"lvl", e.lvl},
                {"msg", e.msg},
            });
        }
    }
    const int64_t next_id = logs_.empty() ? eff_after : logs_.back().id;
    return ojson{
        {"instance_id", instance_id_},
        {"reset", reset},
        {"dropped", dropped},
        {"next", next_id},
        {"lines", std::move(arr)},
    };
}

ojson TelemetryHub::logs_wait_next(int64_t after_id, const std::string& client_instance,
                                   int timeout_ms, const std::atomic<bool>& stop_flag) {
    const int clamped_ms = std::clamp(timeout_ms, 100, 5000);
    std::unique_lock<std::mutex> lk(log_mu_);
    const bool reset = (!client_instance.empty() && client_instance != instance_id_);
    const int64_t eff_after = reset ? 0 : std::max<int64_t>(0, after_id);
    auto has_new = [&]() {
        return reset || (!logs_.empty() && logs_.back().id > eff_after) ||
               stop_flag.load(std::memory_order_acquire) ||
               sampler_stop_.load(std::memory_order_acquire);
    };
    log_cv_.wait_for(lk, std::chrono::milliseconds(clamped_ms), has_new);
    const bool dropped = (!reset && eff_after > 0 && !logs_.empty() && logs_.front().id > eff_after + 1);
    ojson arr = ojson::array();
    for (const auto& e : logs_) {
        if (e.id > eff_after) {
            arr.push_back(ojson{
                {"id", e.id},
                {"t", e.t},
                {"src", e.src},
                {"lvl", e.lvl},
                {"msg", e.msg},
            });
        }
    }
    const int64_t next_id = logs_.empty() ? eff_after : logs_.back().id;
    return ojson{
        {"instance_id", instance_id_},
        {"reset", reset},
        {"dropped", dropped},
        {"next", next_id},
        {"lines", std::move(arr)},
    };
}

// ============================================================================
// Pricing & Totals
// ============================================================================
void TelemetryHub::set_pricing(double in_per_m, double out_per_m,
                               std::optional<double> cw_per_m, std::optional<double> ch_per_m) {
    auto clamp_p = [](double v) { return std::isfinite(v) ? std::clamp(v, 0.0, 1e6) : 0.0; };
    {
        std::lock_guard<std::mutex> lk(mu_);
        price_input_per_m_ = clamp_p(in_per_m);
        price_output_per_m_ = clamp_p(out_per_m);
        price_cache_write_per_m_ = cw_per_m.has_value() ? std::optional<double>(clamp_p(*cw_per_m)) : std::nullopt;
        price_cache_hit_per_m_ = ch_per_m.has_value() ? std::optional<double>(clamp_p(*ch_per_m)) : std::nullopt;
    }
    notify_state_changed();
}

void TelemetryHub::reset_totals() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        totals_since_ = now_epoch_sec();
        tot_requests_ = 0;
        tot_written_ = 0;
        tot_prompt_ = 0;
        tot_reused_ = 0;
        tot_prompt_ms_ = 0.0;
        tot_decode_ms_ = 0.0;
    }
    notify_state_changed();
}

// ============================================================================
// Basalt / Pico Web UI JSON Builders
// ============================================================================
ojson TelemetryHub::build_slots_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    ojson arr = ojson::array();
    for (int i = 0; i < info_.max_slots; ++i) {
        const auto& s = slots_[static_cast<size_t>(i)];
        ojson o = ojson::object();
        o["id"] = s.id;
        o["is_processing"] = s.is_processing;
        o["state"] = s.state;
        if (!s.api.empty()) o["api"] = s.api;
        if (!s.path.empty()) o["path"] = s.path;
        o["prompt_tokens"] = s.prompt_tokens;
        o["reused"] = s.reused;
        o["prefill_done"] = s.prefill_done;
        o["generated"] = s.generated;
        if (s.max_tokens > 0) o["max_tokens"] = s.max_tokens;
        o["ctx_used"] = s.ctx_used;
        o["n_ctx"] = s.n_ctx;
        if (s.started > 0.0) o["started"] = s.started;
        if (s.ttft_s >= 0.0) o["ttft_s"] = s.ttft_s;
        if (s.prompt_ms >= 0.0) o["prompt_ms"] = s.prompt_ms;
        o["tok_s"] = s.tok_s;
        if (s.draft_len > 0.0) o["draft_len"] = s.draft_len;
        if (s.drafts_offered > 0) {
            o["drafts_offered"] = s.drafts_offered;
            o["drafts_accepted"] = s.drafts_accepted;
        }
        arr.push_back(std::move(o));
    }
    return arr;
}

ojson TelemetryHub::build_state_json() const {
    ojson slots_json = build_slots_json();
    std::lock_guard<std::mutex> lk(mu_);

    int active_slots = 0;
    int pf_slots = 0;
    int dec_slots = 0;
    int64_t pf_done_sum = 0;
    int64_t pf_total_sum = 0;
    int64_t pf_cached_sum = 0;
    int32_t single_gen = 0;
    double single_elapsed = 0.0;
    const double now_ep = now_epoch_sec();

    for (int i = 0; i < info_.max_slots; ++i) {
        const auto& s = slots_[static_cast<size_t>(i)];
        if (!s.is_processing) continue;
        ++active_slots;
        if (s.state == "prefill") {
            ++pf_slots;
            pf_done_sum += s.prefill_done;
            pf_total_sum += s.prompt_tokens;
            pf_cached_sum += s.reused;
        } else if (s.state == "decode") {
            ++dec_slots;
        }
        if (active_slots == 1) {
            single_gen = s.generated;
            single_elapsed = (s.started > 0.0) ? std::max(0.0, now_ep - s.started) : 0.0;
        }
    }

    std::string live_state = "idle";
    if (pf_slots > 0) {
        live_state = "reading";
    } else if (dec_slots > 0 || (has_upstream_metrics_ && upstream_running_ > 0)) {
        live_state = "generating";
    }

    const int pf_pct = (pf_total_sum > 0)
        ? static_cast<int>(std::clamp<int64_t>((pf_done_sum * 100) / pf_total_sum, 0, 100))
        : 0;

    ojson engine = ojson{
        {"name", info_.engine_name},
        {"model", info_.model_name},
        {"version", info_.version},
        {"commit", info_.commit},
        {"max_context", info_.max_context},
        {"max_slots", info_.max_slots},
        {"big_slots", info_.big_slots},
        {"world_size", info_.world_size},
        {"interconnect", info_.interconnect},
        {"kv_dtype", info_.kv_dtype},
        {"dense_dtype", info_.dense_dtype},
        {"dspark", info_.enable_spec},
        {"dflash2", info_.enable_spec},  // UI backward-compat key
        {"ced", info_.enable_ced},
        {"vision", info_.enable_vision},
    };

    ojson queue_arr = ojson::array();
    for (const auto& q : queue_preview_) {
        queue_arr.push_back(ojson{
            {"api", q.api},
            {"path", q.path},
            {"prompt_tokens", q.prompt_tokens},
            {"waited_s", q.waited_s},
        });
    }

    ojson live = ojson{
        {"state", live_state},
        {"phase", ""},
        {"tok_s", live_decode_tok_s_},
        {"prefill_tok_s_mean", live_prefill_tok_s_},
        {"queued", queued_count_},
        {"queue", std::move(queue_arr)},
        {"generated", single_gen},
        {"elapsed_s", single_elapsed},
        {"slots", ojson{{"active", active_slots > 0 ? active_slots : upstream_running_}, {"total", info_.max_slots}}},
    };
    if (pf_slots > 0 && pf_total_sum > 0) {
        live["prefill_progress"] = ojson{
            {"done", pf_done_sum},
            {"total", pf_total_sum},
            {"cached", pf_cached_sum},
            {"percent", pf_pct},
            {"active_slots", pf_slots},
        };
    }

    ojson reqs = ojson::array();
    for (const auto& r : recent_reqs_) {
        ojson ro = ojson{
            {"id", r.id},
            {"time", r.time},
            {"api", r.api},
            {"path", r.path},
            {"slot", r.slot},
            {"prompt_tokens", r.prompt_tokens},
            {"reused", r.reused},
            {"output_tokens", r.output_tokens},
            {"prompt_ms", r.prompt_ms},
            {"decode_ms", r.decode_ms},
            {"duration_s", r.duration_s},
            {"ttft_s", r.ttft_s},
            {"decode_tok_s", r.decode_tok_s},
            {"finish", r.finish},
        };
        if (r.draft_len > 0.0) ro["draft_len"] = r.draft_len;
        if (r.drafts_offered > 0) {
            ro["drafts_offered"] = r.drafts_offered;
            ro["drafts_accepted"] = r.drafts_accepted;
        }
        reqs.push_back(std::move(ro));
    }

    ojson best = ojson::object();
    if (best_decode_.valid) {
        best["decode"] = ojson{
            {"tok_s", best_decode_.tok_s},
            {"id", best_decode_.id},
            {"output_tokens", best_decode_.tokens},
            {"time", best_decode_.time},
        };
    }
    if (best_prefill_.valid) {
        best["prefill"] = ojson{
            {"tok_s", best_prefill_.tok_s},
            {"id", best_prefill_.id},
            {"read_tokens", best_prefill_.tokens},
            {"time", best_prefill_.time},
        };
    }

    const double cw = price_cache_write_per_m_.value_or(price_input_per_m_);
    const double ch = price_cache_hit_per_m_.value_or(price_input_per_m_);
    const uint64_t held = std::min(tot_reused_, tot_prompt_);
    const double cost_usd = (static_cast<double>(tot_prompt_ - held) * cw +
                             static_cast<double>(held) * ch +
                             static_cast<double>(tot_written_) * price_output_per_m_) / 1e6;

    ojson totals = ojson{
        {"since", totals_since_},
        {"requests", tot_requests_},
        {"written", tot_written_},
        {"prompt", tot_prompt_},
        {"reused", tot_reused_},
        {"prompt_ms", tot_prompt_ms_},
        {"decode_ms", tot_decode_ms_},
        {"cost_usd", cost_usd},
        {"cost_input_per_million", price_input_per_m_},
        {"cost_output_per_million", price_output_per_m_},
        {"cost_cache_write_per_million", price_cache_write_per_m_.has_value() ? ojson(*price_cache_write_per_m_) : ojson(nullptr)},
        {"cost_cache_hit_per_million", price_cache_hit_per_m_.has_value() ? ojson(*price_cache_hit_per_m_) : ojson(nullptr)},
    };

    // Conversation/session store (RAM + disk spill)
    ojson conv = ojson{
        {"parked", store_.sessions_cached},
        {"bytes", store_.ram_used_bytes + store_.disk_used_bytes},
        {"ram_bytes", store_.ram_used_bytes},
        {"ram_cap", store_.ram_cap_bytes},
        {"disk_bytes", store_.disk_used_bytes},
        {"disk_cap", store_.disk_cap_bytes},
        {"evictions", store_.evictions},
        {"restored", store_.last_restored_tokens},
        {"restored_ms", store_.last_restored_ms},
    };

    auto dq_to_json = [](const std::deque<double>& dq, bool neg_as_null) {
        ojson a = ojson::array();
        for (double v : dq) {
            if (neg_as_null && v < 0.0) a.push_back(nullptr);
            else a.push_back(v);
        }
        return a;
    };

    // Unified memory breakdown & multi-node GPUs (strictly clamped so weights + kv + other == mem_used <= mem_total)
    const uint64_t local_mem_total = last_gpu_mem_.mem_total > 0
        ? last_gpu_mem_.mem_total
        : (last_sys_.ram_total > 0 ? last_sys_.ram_total : info_.total_cluster_mem_bytes);
    const uint64_t local_mem_used = std::min(local_mem_total, last_gpu_mem_.mem_used > 0 ? last_gpu_mem_.mem_used : last_sys_.ram_used);
    const uint64_t raw_weights = last_gpu_mem_.weights_bytes > 0 ? last_gpu_mem_.weights_bytes : info_.weights_bytes_per_rank;
    const uint64_t raw_kv = last_gpu_mem_.kv_bytes > 0 ? last_gpu_mem_.kv_bytes : store_.ram_used_bytes;

    ojson hw_gpus = ojson::array();
    ojson st_gpus = ojson::array();
    ojson hist_gpus = ojson::array();
    const bool multi_node = cluster_nodes_.size() > 1;
    for (const auto& nd : cluster_nodes_) {
        const uint64_t mt = nd.mem_total > 0 ? nd.mem_total : local_mem_total;
        const uint64_t mu = std::min<uint64_t>(mt, nd.mem_used > 0 ? nd.mem_used : (nd.is_local ? local_mem_used : uint64_t{0}));
        const uint64_t wb = std::min(raw_weights, mu);
        const uint64_t kb = std::min(raw_kv, mu - wb);
        const uint64_t ob = mu - wb - kb;
        const double util_v = nd.has_nvidia_smi
            ? (nd.util_pct > 0.0 ? nd.util_pct : (nd.is_local ? live_gpu_util_pct_ : 0.0))
            : live_gpu_util_pct_;
        const double temp_v = nd.has_nvidia_smi ? nd.temp_c : (nd.is_local ? last_sys_.gpu_temp_c : 0.0);
        const int sm_v = nd.sm_mhz > 0 ? nd.sm_mhz : (nd.is_local ? last_sys_.gpu_sm_mhz : 0);

        ojson g = ojson{
            {"index", nd.index},
            {"node", nd.name},
            {"util", util_v},
            {"temp", temp_v},
            {"mem_used", mu},
            {"mem_total", mt},
            {"vram_parts", ojson{
                {"experts", wb},
                {"kv", kb},
                {"other", ob},
            }},
            {"sm_clock", sm_v > 0 ? ojson(sm_v) : ojson(nullptr)},
            {"throttle", ""},
        };
        if (nd.has_nvidia_smi && nd.power_w > 0.0) {
            g["power"] = nd.power_w;
            if (nd.power_limit_w > 0.0) g["power_limit"] = nd.power_limit_w;
        }
        hw_gpus.push_back(std::move(g));

        std::string disp_name = multi_node ? (nd.name + " · GB10") : info_.gpu_name;
        st_gpus.push_back(ojson{{"index", nd.index}, {"name", std::move(disp_name)}});

        hist_gpus.push_back(ojson{
            {"index", nd.index},
            {"util", dq_to_json(nd.hist_util.empty() && nd.is_local ? hist_gpu_util_ : nd.hist_util, false)},
            {"power", dq_to_json(nd.hist_power, false)},
            {"temp", dq_to_json(nd.hist_temp.empty() && nd.is_local ? hist_gpu_temp_ : nd.hist_temp, false)},
        });
    }

    ojson disk_hist = ojson::array();
    for (double v : hist_disk_read_) disk_hist.push_back(v);

    ojson hardware = ojson{
        {"gpus", std::move(hw_gpus)},
        {"cpu", last_sys_.cpu_pct},
        {"ram_total", last_sys_.ram_total},
        {"ram_used", last_sys_.ram_used},
        {"ram_parts", ojson{
            {"experts", 0},
            {"other", last_sys_.ram_used},
            {"page_cache", last_sys_.ram_page_cache},
        }},
        {"disk_read_mb", last_sys_.disk_read_mb_s},
        {"disk_hist", std::move(disk_hist)},
    };

    ojson hardware_static = ojson{
        {"gpus", std::move(st_gpus)},
        {"cpu_name", cpu_name_},
        {"driver", info_.driver_version},
        {"cuda", info_.cuda_version},
    };

    ojson slot_hist = ojson::array();
    for (int i = 0; i < info_.max_slots; ++i) {
        slot_hist.push_back(dq_to_json(hist_slot_tok_s_[static_cast<size_t>(i)], true));
    }

    ojson history = ojson{
        {"tok_s", dq_to_json(hist_tok_s_, true)},
        {"prefill_tok_s_mean", dq_to_json(hist_prefill_tok_s_, false)},
        {"slot_tok_s", std::move(slot_hist)},
        {"gpus", std::move(hist_gpus)},
    };

    return ojson{
        {"models", ojson::array()},
        {"engine", std::move(engine)},
        {"live", std::move(live)},
        {"slots", std::move(slots_json)},
        {"requests", std::move(reqs)},
        {"best", std::move(best)},
        {"totals", std::move(totals)},
        {"conversation", std::move(conv)},
        {"hardware", std::move(hardware)},
        {"hardware_static", std::move(hardware_static)},
        {"history", std::move(history)},
    };
}

std::string TelemetryHub::render_prometheus(bool engine_up) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string out;
    out.reserve(4096);
    auto line = [&](const std::string& s) { out.append(s).push_back('\n'); };

    int running = 0;
    for (int i = 0; i < info_.max_slots; ++i) {
        if (slots_[static_cast<size_t>(i)].is_processing) ++running;
    }
    if (running == 0 && has_upstream_metrics_) running = upstream_running_;
    const double uptime = std::max(0.0, std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_mono_).count());
    const uint64_t live_gen = std::max(tot_written_, live_gen_tokens_total_.load(std::memory_order_relaxed));
    const double hit_ratio = (tot_prompt_ > 0)
        ? (static_cast<double>(tot_reused_) / static_cast<double>(tot_prompt_))
        : 0.0;
    const double spec_al = (tot_verify_steps_ > 0)
        ? (static_cast<double>(tot_written_) / static_cast<double>(tot_verify_steps_))
        : 0.0;

    line("# HELP ds41f_up Whether the inference engine is healthy (1=up, 0=down).");
    line("# TYPE ds41f_up gauge");
    line(std::string("ds41f_up ") + (engine_up ? "1" : "0"));

    line("# HELP ds41f_uptime_seconds Web UI and engine uptime in seconds.");
    line("# TYPE ds41f_uptime_seconds gauge");
    line("ds41f_uptime_seconds " + fmt_f6(uptime));

    // Compatible with sparkDash `tensorfold:*` metric names
    line("# TYPE tensorfold:requests_running gauge");
    line("tensorfold:requests_running " + std::to_string(running));
    line("# TYPE tensorfold:requests_waiting gauge");
    line("tensorfold:requests_waiting " + std::to_string(queued_count_));
    line("# TYPE tensorfold:generation_tokens_total counter");
    line("tensorfold:generation_tokens_total " + std::to_string(live_gen));
    line("# TYPE tensorfold:prompt_tokens_total counter");
    line("tensorfold:prompt_tokens_total " + std::to_string(tot_prompt_));
    line("# TYPE tensorfold:prompt_tokens_cached_total counter");
    line("tensorfold:prompt_tokens_cached_total " + std::to_string(tot_reused_));
    line("# TYPE tensorfold:time_to_first_token_seconds summary");
    line("tensorfold:time_to_first_token_seconds_sum " + fmt_f6(tot_ttft_s_));
    line("tensorfold:time_to_first_token_seconds_count " + std::to_string(tot_ttft_cnt_));
    line("# TYPE tensorfold:request_prefill_seconds summary");
    line("tensorfold:request_prefill_seconds_sum " + fmt_f6(tot_prompt_ms_ / 1000.0));
    line("tensorfold:request_prefill_seconds_count " + std::to_string(tot_requests_));

    line("# HELP ds41f_prefix_cache_hit_ratio Cumulative prefix cache hit ratio (0..1).");
    line("# TYPE ds41f_prefix_cache_hit_ratio gauge");
    line("ds41f_prefix_cache_hit_ratio " + fmt_f6(hit_ratio));

    line("# HELP ds41f_dspark_tokens_per_step Average output tokens per DSpark verify step.");
    line("# TYPE ds41f_dspark_tokens_per_step gauge");
    line("ds41f_dspark_tokens_per_step " + fmt_f6(spec_al));

    line("# HELP ds41f_store_ram_bytes Session store RAM bytes in use.");
    line("# TYPE ds41f_store_ram_bytes gauge");
    line("ds41f_store_ram_bytes " + std::to_string(store_.ram_used_bytes));

    line("# HELP ds41f_store_disk_bytes Session store disk spill bytes in use.");
    line("# TYPE ds41f_store_disk_bytes gauge");
    line("ds41f_store_disk_bytes " + std::to_string(store_.disk_used_bytes));

    for (const auto& [fin, cnt] : finish_reasons_) {
        line("ds41f_request_finish_reason_total{finish_reason=\"" + escape_prom_label(fin) + "\"} " + std::to_string(cnt));
    }
    for (const auto& nd : cluster_nodes_) {
        std::string lbl = "{rank=\"" + std::to_string(nd.index) + "\",node=\"" + escape_prom_label(nd.name) + "\"}";
        line("ds41f_node_gpu_temp_celsius" + lbl + " " + fmt_f6(nd.temp_c));
        line("ds41f_node_gpu_utilization_percent" + lbl + " " + fmt_f6(nd.util_pct));
        if (nd.has_nvidia_smi) {
            line("ds41f_node_gpu_power_watts" + lbl + " " + fmt_f6(nd.power_w));
        }
    }
    return out;
}

// ============================================================================
// API Request Monitor (/api/monitor)
// ============================================================================
std::string TelemetryHub::monitor_begin(const std::string& path, const std::string& model,
                                        const ojson& req_body, bool stream) {
    MonitorRecord rec;
    rec.id = random_hex(12);  // Strict lowercase hex [0-9a-f]{12} -> XSS/selector safe
    rec.path = path.substr(0, 128);
    rec.model = (model.empty() ? info_.model_name : model).substr(0, 128);
    rec.started_at = now_epoch_sec();
    rec.clock0 = std::chrono::steady_clock::now();
    rec.state = "queued";
    rec.stream = stream;

    if (req_body.is_object()) {
        if (req_body.contains("response_format") && req_body["response_format"].is_object() &&
            req_body["response_format"].contains("type") && req_body["response_format"]["type"].is_string()) {
            rec.response_format = req_body["response_format"]["type"].get<std::string>().substr(0, 64);
        }
        if (req_body.contains("tools")) {
            rec.tools = extract_offered_tools(req_body["tools"]);
        }
    }
    auto [trunc_in, cut] = bounded_json_dump(req_body, kMaxMonitorBytes);
    rec.input = std::move(trunc_in);
    rec.input_truncated = cut;

    std::string id = rec.id;
    std::lock_guard<std::mutex> lk(mon_mu_);
    mon_records_.push_back(std::move(rec));
    if (mon_records_.size() > kMaxMonitorRecords) mon_records_.pop_front();
    return id;
}

void TelemetryHub::monitor_append_delta(const std::string& id, std::string_view content, std::string_view reasoning) {
    if (id.empty() || (content.empty() && reasoning.empty())) return;
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->id == id) {
            if (it->first_token_s < 0.0) {
                it->first_token_s = std::round(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - it->clock0).count() * 1000.0) / 1000.0;
                it->state = "generating";
            }
            if (!content.empty() && !it->output_truncated) {
                if (it->output.size() + content.size() <= kMaxMonitorBytes) {
                    it->output.append(content.data(), content.size());
                } else {
                    size_t take = kMaxMonitorBytes - it->output.size();
                    while (take > 0 && (static_cast<unsigned char>(content[take]) & 0xC0) == 0x80) --take;
                    it->output.append(content.data(), take);
                    it->output_truncated = true;
                }
            }
            if (!reasoning.empty() && !it->reasoning_truncated) {
                if (it->reasoning.size() + reasoning.size() <= kMaxMonitorBytes) {
                    it->reasoning.append(reasoning.data(), reasoning.size());
                } else {
                    size_t take = kMaxMonitorBytes - it->reasoning.size();
                    while (take > 0 && (static_cast<unsigned char>(reasoning[take]) & 0xC0) == 0x80) --take;
                    it->reasoning.append(reasoning.data(), take);
                    it->reasoning_truncated = true;
                }
            }
            break;
        }
    }
}

void TelemetryHub::monitor_record_tool_call(const std::string& id, const std::string& call_id,
                                            const std::string& name, const std::string& arguments) {
    if (id.empty()) return;
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->id == id) {
            if (it->first_token_s < 0.0) {
                it->first_token_s = std::round(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - it->clock0).count() * 1000.0) / 1000.0;
                it->state = "generating";
            }
            if (it->tool_calls.size() < kMaxMonitorToolCalls) {
                bool cut = arguments.size() > 8192;
                std::string a = cut ? arguments.substr(0, 8192) : arguments;
                it->tool_calls.push_back(MonitorRecord::CallItem{
                    call_id.substr(0, 64), name.substr(0, 128), std::move(a)});
                it->tool_calls_truncated = it->tool_calls_truncated || cut;
            } else {
                it->tool_calls_truncated = true;
            }
            break;
        }
    }
}

void TelemetryHub::monitor_set_json_response(const std::string& id, int http_status,
                                             const ojson& resp_obj, const std::string& err_msg) {
    if (id.empty()) return;
    auto [body, cut] = bounded_json_dump(resp_obj, kMaxMonitorBytes);
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->id == id) {
            it->http_status = http_status;
            it->response = std::move(body);
            it->response_truncated = cut;
            if (http_status >= 400 || !err_msg.empty()) {
                it->error_msg = err_msg.empty() ? ("HTTP " + std::to_string(http_status)) : err_msg.substr(0, 512);
                it->state = "error";
            }
            break;
        }
    }
}

void TelemetryHub::monitor_finish(const std::string& id, int http_status,
                                  const ojson& usage, const ojson& timings,
                                  const std::string& err_msg) {
    if (id.empty()) return;
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.begin(); it != mon_records_.end(); ++it) {
        if (it->id == id) {
            if (it->cleared) {
                mon_records_.erase(it);
                return;
            }
            if (it->finished_at < 0.0) {
                it->finished_at = now_epoch_sec();
                it->wallclock_s = std::round(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - it->clock0).count() * 1000.0) / 1000.0;
                if (http_status > 0) it->http_status = http_status;
                else if (it->http_status == 0 && it->state != "error") it->http_status = 200;
                if (!err_msg.empty()) {
                    it->error_msg = err_msg.substr(0, 512);
                    it->state = "error";
                } else if (it->state != "error") {
                    it->state = "completed";
                }
                if (usage.is_object() && !usage.empty()) it->usage = usage;
                if (timings.is_object() && !timings.empty()) it->timings = timings;
            }
            return;
        }
    }
}

int TelemetryHub::monitor_clear() {
    std::lock_guard<std::mutex> lk(mon_mu_);
    std::deque<MonitorRecord> running;
    for (auto& r : mon_records_) {
        if (r.finished_at < 0.0) {
            r.cleared = true;
            running.push_back(std::move(r));
        }
    }
    mon_records_.swap(running);
    return static_cast<int>(mon_records_.size());
}

ojson TelemetryHub::monitor_snapshot(const std::string& request_id) const {
    std::lock_guard<std::mutex> lk(mon_mu_);
    auto to_summary = [](const MonitorRecord& r) -> ojson {
        return ojson{
            {"id", r.id},
            {"path", r.path},
            {"model", r.model},
            {"started_at", r.started_at},
            {"finished_at", r.finished_at >= 0.0 ? ojson(r.finished_at) : ojson(nullptr)},
            {"state", r.state},
            {"stream", r.stream},
            {"response_format", r.response_format.empty() ? ojson(nullptr) : ojson(r.response_format)},
            {"input_truncated", r.input_truncated},
            {"output_truncated", r.output_truncated},
            {"reasoning_truncated", r.reasoning_truncated},
            {"response_truncated", r.response_truncated},
            {"tool_calls_truncated", r.tool_calls_truncated},
            {"error", r.error_msg.empty() ? ojson(nullptr) : ojson{{"message", r.error_msg}}},
            {"http_status", r.http_status > 0 ? ojson(r.http_status) : ojson(nullptr)},
            {"usage", r.usage},
            {"timings", r.timings},
            {"wallclock_s", r.wallclock_s >= 0.0 ? ojson(r.wallclock_s) : ojson(nullptr)},
            {"first_token_s", r.first_token_s >= 0.0 ? ojson(r.first_token_s) : ojson(nullptr)},
        };
    };

    if (!request_id.empty()) {
        for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
            if (it->id == request_id) {
                ojson d = to_summary(*it);
                d["input"] = it->input;
                d["output"] = it->output;
                d["reasoning"] = it->reasoning;
                d["response"] = it->response;
                d["tools"] = it->tools;
                ojson tcs = ojson::array();
                for (const auto& tc : it->tool_calls) {
                    tcs.push_back(ojson{{"id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}});
                }
                d["tool_calls"] = std::move(tcs);
                return d;
            }
        }
        return ojson(nullptr);
    }

    int in_flight = 0;
    ojson arr = ojson::array();
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->finished_at < 0.0) ++in_flight;
        arr.push_back(to_summary(*it));
    }
    return ojson{
        {"capacity", static_cast<int>(kMaxMonitorRecords)},
        {"in_flight", in_flight},
        {"records", std::move(arr)},
    };
}

}  // namespace dswebui
