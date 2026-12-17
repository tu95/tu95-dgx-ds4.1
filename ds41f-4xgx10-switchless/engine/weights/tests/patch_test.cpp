// Host-only test suite for dsw_patch: builds synthetic .dsw rank files covering every SliceKind
// (Replicated, Rows, Cols, RowsSeg) and every Layout (Natural, L1, L2, L3 stacked experts),
// verifies single-file overlays, directory+index overlays, multi-overlay stacking, partial stacked
// expert updates, --in-place, --dry-run, and fail-closed rejection of bad inputs.
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "weights/io.h"
#include "weights/layout.h"

using namespace dsw;

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

struct TensorSpec {
  std::string name;
  std::string source;
  DType dtype;
  SliceKind kind;
  Layout layout;
  uint32_t nstack = 0;
  uint32_t nseg = 0;
  std::vector<uint64_t> src_shape;
  std::vector<uint64_t> rank_shape;
  std::vector<uint8_t> natural_bytes;  // rank's natural bytes (all stacked experts concatenated)
};

std::string dtype_st(DType dt) {
  switch (dt) {
    case DType::F32: return "F32";
    case DType::BF16: return "BF16";
    case DType::F8_E4M3: return "F8_E4M3";
    case DType::F8_E8M0: return "F8_E8M0";
    case DType::E2M1X2: return "I8";
  }
  die("bad dtype");
}

struct StEntry {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

void write_safetensors(const std::string& path, const std::vector<StEntry>& entries) {
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < entries.size(); i++) {
    const auto& e = entries[i];
    if (i) hdr += ",";
    hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
    for (size_t d = 0; d < e.shape.size(); d++) hdr += (d ? "," : "") + std::to_string(e.shape[d]);
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.data.size()) + "]}";
    off += e.data.size();
  }
  hdr += "}";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) die("open %s", path.c_str());
  uint64_t hlen = hdr.size();
  if (std::fwrite(&hlen, 1, 8, f) != 8 || std::fwrite(hdr.data(), 1, hdr.size(), f) != hdr.size())
    die("write hdr %s", path.c_str());
  for (const auto& e : entries)
    if (!e.data.empty() && std::fwrite(e.data.data(), 1, e.data.size(), f) != e.data.size())
      die("write data %s", path.c_str());
  if (std::fclose(f) != 0) die("close %s", path.c_str());
}

std::vector<uint8_t> slice_full(const StEntry& src, SliceKind kind, uint32_t nseg, uint32_t rank, uint32_t world) {
  const uint64_t eb = (src.dtype == "F32") ? 4 : (src.dtype == "BF16" ? 2 : 1);
  const uint64_t R = src.shape[0];
  uint64_t rb = eb;
  for (size_t i = 1; i < src.shape.size(); i++) rb *= src.shape[i];
  std::vector<uint8_t> out;
  if (kind == SliceKind::Replicated) {
    out = src.data;
  } else if (kind == SliceKind::Rows) {
    uint64_t n = R / world;
    out.assign(src.data.begin() + n * rank * rb, src.data.begin() + (n * rank + n) * rb);
  } else if (kind == SliceKind::Cols) {
    uint64_t c = (src.shape[1] / world) * eb;
    out.resize(R * c);
    for (uint64_t r = 0; r < R; r++) std::memcpy(out.data() + r * c, src.data.data() + r * rb + c * rank, c);
  } else if (kind == SliceKind::RowsSeg) {
    uint64_t seg = R / nseg, n = seg / world;
    out.resize(nseg * n * rb);
    for (uint32_t s = 0; s < nseg; s++)
      std::memcpy(out.data() + s * n * rb, src.data.data() + (s * seg + n * rank) * rb, n * rb);
  }
  return out;
}

void write_dsw(const std::string& path, uint32_t rank, uint32_t world, const std::vector<TensorSpec>& specs) {
  const uint64_t toc_off = kAlign;
  const uint64_t data_off = toc_off + align_up(specs.size() * sizeof(TocEntry));
  std::vector<TocEntry> toc(specs.size());
  uint64_t cur = data_off;
  std::vector<std::vector<uint8_t>> payloads(specs.size());

  for (size_t i = 0; i < specs.size(); i++) {
    const auto& sp = specs[i];
    TocEntry& e = toc[i];
    std::memset(&e, 0, sizeof e);
    std::snprintf(e.name, sizeof e.name, "%s", sp.name.c_str());
    std::snprintf(e.source, sizeof e.source, "%s", sp.source.c_str());
    e.dtype = uint32_t(sp.dtype);
    e.ndim = uint32_t(sp.rank_shape.size());
    for (size_t d = 0; d < sp.rank_shape.size(); d++) e.shape[d] = sp.rank_shape[d];
    e.src_ndim = uint32_t(sp.src_shape.size());
    for (size_t d = 0; d < sp.src_shape.size(); d++) e.src_shape[d] = sp.src_shape[d];
    e.offset = cur;
    e.bytes = sp.natural_bytes.size();
    e.kind = uint32_t(sp.kind);
    e.nstack = sp.nstack;
    e.nseg = sp.nseg;
    e.layout = uint32_t(sp.layout);

    payloads[i].resize(align_up(e.bytes), 0);
    if (sp.layout == Layout::Natural) {
      std::memcpy(payloads[i].data(), sp.natural_bytes.data(), e.bytes);
    } else {
      TileGeom g;
      if (!tile_geom(sp.layout, sp.dtype, e.ndim, e.shape, g, nullptr)) die("bad test tile_geom %s", sp.name.c_str());
      retile(sp.layout, sp.dtype, g, sp.natural_bytes.data(), payloads[i].data(), /*untile=*/false);
    }
    e.crc32c = crc32c(payloads[i].data(), e.bytes);
    cur += payloads[i].size();
  }

  Header h{};
  std::memcpy(h.magic, kMagic, 8);
  h.version = kVersion;
  h.header_bytes = sizeof(Header);
  h.rank = rank;
  h.world = world;
  h.n_tensors = uint32_t(toc.size());
  h.toc_entry_bytes = sizeof(TocEntry);
  h.toc_offset = toc_off;
  h.data_offset = data_off;
  h.data_bytes = cur - data_off;
  h.file_bytes = cur;
  h.alignment = kAlign;
  h.toc_crc32c = crc32c(toc.data(), toc.size() * sizeof(TocEntry));
  std::snprintf(h.model, sizeof h.model, "patch_test");

  std::vector<uint8_t> file(cur, 0);
  std::memcpy(file.data(), &h, sizeof h);
  std::memcpy(file.data() + toc_off, toc.data(), toc.size() * sizeof(TocEntry));
  for (size_t i = 0; i < specs.size(); i++)
    std::memcpy(file.data() + toc[i].offset, payloads[i].data(), payloads[i].size());

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(file.data(), 1, file.size(), f) != file.size() || std::fclose(f) != 0)
    die("write %s", path.c_str());
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::vector<uint8_t> read_dsw_natural(const std::string& path, const std::string& name) {
  auto bytes = read_file_bytes(path);
  Header h{};
  std::memcpy(&h, bytes.data(), sizeof h);
  std::vector<TocEntry> toc(h.n_tensors);
  std::memcpy(toc.data(), bytes.data() + h.toc_offset, h.n_tensors * sizeof(TocEntry));
  if (crc32c(toc.data(), toc.size() * sizeof(TocEntry)) != h.toc_crc32c) die("bad toc crc in %s", path.c_str());
  for (const auto& e : toc) {
    if (std::string(e.name) != name) continue;
    const uint8_t* raw = bytes.data() + e.offset;
    if (crc32c(raw, e.bytes) != e.crc32c) die("bad tensor crc for %s", name.c_str());
    for (uint64_t k = e.bytes; k < align_up(e.bytes); k++)
      if (raw[k] != 0) die("non-zero padding for %s", name.c_str());
    if (Layout(e.layout) == Layout::Natural) return std::vector<uint8_t>(raw, raw + e.bytes);
    TileGeom g;
    if (!tile_geom(Layout(e.layout), DType(e.dtype), e.ndim, e.shape, g, nullptr)) die("tile_geom %s", name.c_str());
    std::vector<uint8_t> nat(e.bytes);
    retile(Layout(e.layout), DType(e.dtype), g, raw, nat.data(), /*untile=*/true);
    return nat;
  }
  die("missing tensor %s in %s", name.c_str(), path.c_str());
}

struct RunRes {
  int exit_code = -1;
  bool signalled = false;
  std::string output;
};

RunRes run_cmd(const std::string& bin, const std::vector<std::string>& args) {
  int p[2];
  if (pipe(p) != 0) die("pipe");
  std::fflush(stdout);
  pid_t pid = fork();
  if (pid < 0) die("fork");
  if (pid == 0) {
    dup2(p[1], 1);
    dup2(p[1], 2);
    close(p[0]);
    close(p[1]);
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(bin.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    execv(bin.c_str(), argv.data());
    _exit(127);
  }
  close(p[1]);
  RunRes res;
  char buf[1024];
  for (ssize_t n; (n = read(p[0], buf, sizeof buf)) > 0;) res.output.append(buf, size_t(n));
  close(p[0]);
  int st = 0;
  waitpid(pid, &st, 0);
  if (WIFEXITED(st)) res.exit_code = WEXITSTATUS(st);
  else if (WIFSIGNALED(st)) res.signalled = true;
  return res;
}

std::vector<uint8_t> fill_pattern(size_t n, uint8_t seed, uint8_t max_val = 255) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; i++) v[i] = uint8_t(((i * 37 + seed * 13 + 7) % (uint32_t(max_val) + 1)));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) die("usage: dsw_patch_test PATH_TO_DSW_PATCH [PATH_TO_DSW_VERIFY]");
  const std::string patch_bin = argv[1];
  const std::string verify_bin = argc >= 3 ? argv[2] : "";

  char tmpl[] = "/tmp/dsw_patch_test_XXXXXX";
  char* td = mkdtemp(tmpl);
  if (!td) die("mkdtemp");
  const std::string dir = td;

  constexpr uint32_t W = 4;
  constexpr uint32_t R = 2;

  // Build synthetic stock tensors covering every SliceKind and Layout:
  // 1) norm.weight: F32 [64] Replicated Natural (untouched control)
  // 2) layers.10.attn.wo_b.weight: F8_E4M3 [32, 256] Cols L1 (rank: [32, 64])
  // 3) layers.10.attn.wo_b.scale:  F8_E8M0 [1, 8]    Cols Natural (rank: [1, 2])
  // 4) layers.10.attn.wo_a.scale:  F8_E8M0 [4, 2]    Rows Natural (rank: [1, 2], <= 134)
  // 5) head.weight:                BF16    [32, 32]  Rows L2 (rank: [8, 32], 2K=64)
  // 6) layers.1.engram.wkv.weight: F8_E4M3 [40, 16]  RowsSeg(5) Natural (rank: [10, 16])
  // 7) layers.7.ffn.experts.w2.weight: E2M1X2 stacked 4x [16, 128] Cols L3 (rank: [4, 16, 32], K=64)
  // 8) layers.7.ffn.experts.w2.scale:  F8_E8M0 stacked 4x [16, 8]  Cols L3 (rank: [4, 16, 2], K=64)
  StEntry st_norm{"norm.weight", "F32", {64}, fill_pattern(64 * 4, 1)};
  StEntry st_wob_w{"layers.10.attn.wo_b.weight", "F8_E4M3", {32, 256}, fill_pattern(32 * 256, 2)};
  StEntry st_wob_s{"layers.10.attn.wo_b.scale", "F8_E8M0", {1, 8}, fill_pattern(8, 3, 130)};
  StEntry st_woa_s{"layers.10.attn.wo_a.scale", "F8_E8M0", {4, 2}, fill_pattern(8, 4, 120)};
  StEntry st_head{"head.weight", "BF16", {32, 32}, fill_pattern(32 * 32 * 2, 5)};
  StEntry st_eng{"layers.1.engram.wkv.weight", "F8_E4M3", {40, 16}, fill_pattern(40 * 16, 6)};

  std::vector<StEntry> st_exp_w, st_exp_s;
  std::vector<uint8_t> exp_w_nat, exp_s_nat;
  for (uint32_t e = 0; e < 4; e++) {
    StEntry ew{"layers.7.ffn.experts." + std::to_string(e) + ".w2.weight", "I8", {16, 128}, fill_pattern(16 * 128, uint8_t(10 + e))};
    StEntry es{"layers.7.ffn.experts." + std::to_string(e) + ".w2.scale", "F8_E8M0", {16, 8}, fill_pattern(16 * 8, uint8_t(20 + e), 130)};
    auto sw = slice_full(ew, SliceKind::Cols, 0, R, W);
    auto ss = slice_full(es, SliceKind::Cols, 0, R, W);
    exp_w_nat.insert(exp_w_nat.end(), sw.begin(), sw.end());
    exp_s_nat.insert(exp_s_nat.end(), ss.begin(), ss.end());
    st_exp_w.push_back(std::move(ew));
    st_exp_s.push_back(std::move(es));
  }

  std::vector<TensorSpec> specs = {
      {"norm.weight", "norm.weight", DType::F32, SliceKind::Replicated, Layout::Natural, 0, 0, {64}, {64},
       slice_full(st_norm, SliceKind::Replicated, 0, R, W)},
      {"layers.10.attn.wo_b.weight", "layers.10.attn.wo_b.weight", DType::F8_E4M3, SliceKind::Cols, Layout::L1, 0, 0, {32, 256}, {32, 64},
       slice_full(st_wob_w, SliceKind::Cols, 0, R, W)},
      {"layers.10.attn.wo_b.scale", "layers.10.attn.wo_b.scale", DType::F8_E8M0, SliceKind::Cols, Layout::Natural, 0, 0, {1, 8}, {1, 2},
       slice_full(st_wob_s, SliceKind::Cols, 0, R, W)},
      {"layers.10.attn.wo_a.scale", "layers.10.attn.wo_a.scale", DType::F8_E8M0, SliceKind::Rows, Layout::Natural, 0, 0, {4, 2}, {1, 2},
       slice_full(st_woa_s, SliceKind::Rows, 0, R, W)},
      {"head.weight", "head.weight", DType::BF16, SliceKind::Rows, Layout::L2, 0, 0, {32, 32}, {8, 32},
       slice_full(st_head, SliceKind::Rows, 0, R, W)},
      {"layers.1.engram.wkv.weight", "layers.1.engram.wkv.weight", DType::F8_E4M3, SliceKind::RowsSeg, Layout::Natural, 0, 5, {40, 16}, {10, 16},
       slice_full(st_eng, SliceKind::RowsSeg, 5, R, W)},
      {"layers.7.ffn.experts.w2.weight", "layers.7.ffn.experts.{e}.w2.weight", DType::E2M1X2, SliceKind::Cols, Layout::L3, 4, 0, {16, 128}, {4, 16, 32},
       exp_w_nat},
      {"layers.7.ffn.experts.w2.scale", "layers.7.ffn.experts.{e}.w2.scale", DType::F8_E8M0, SliceKind::Cols, Layout::L3, 4, 0, {16, 8}, {4, 16, 2},
       exp_s_nat},
  };

  const std::string stock_dsw = dir + "/rank2.stock.dsw";
  write_dsw(stock_dsw, R, W, specs);
  const auto stock_bytes_orig = read_file_bytes(stock_dsw);

  // Overlay 1: patch L1 (wo_b), Natural Cols (wo_b.scale), L2 Rows (head), RowsSeg (engram.wkv),
  // and ONLY expert #2 of the L3 stacked experts (partial stacked update!).
  StEntry ov_wob_w{"layers.10.attn.wo_b.weight", "F8_E4M3", {32, 256}, fill_pattern(32 * 256, 71)};
  StEntry ov_wob_s{"layers.10.attn.wo_b.scale", "F8_E8M0", {1, 8}, fill_pattern(8, 72, 130)};
  StEntry ov_head{"head.weight", "BF16", {32, 32}, fill_pattern(32 * 32 * 2, 73)};
  StEntry ov_eng{"layers.1.engram.wkv.weight", "F8_E4M3", {40, 16}, fill_pattern(40 * 16, 74)};
  StEntry ov_exp2_w{"layers.7.ffn.experts.2.w2.weight", "I8", {16, 128}, fill_pattern(16 * 128, 75)};
  StEntry ov_exp2_s{"layers.7.ffn.experts.2.w2.scale", "F8_E8M0", {16, 8}, fill_pattern(16 * 8, 76, 130)};

  const std::string ov1_path = dir + "/ov1.safetensors";
  write_safetensors(ov1_path, {ov_wob_w, ov_wob_s, ov_head, ov_eng, ov_exp2_w, ov_exp2_s});

  // 1. Dry-run must succeed and not create --out.
  const std::string out_dsw = dir + "/rank2.patched.dsw";
  {
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", ov1_path, "--out", out_dsw, "--rank", "2", "--world", "4", "--dry-run"});
    struct stat st {};
    expect(r.exit_code == 0 && ::stat(out_dsw.c_str(), &st) != 0, "dry-run exits 0 and does not write --out");
  }

  // 2. Full --in / --out patch across Natural, L1, L2, RowsSeg, and partial L3 stack.
  {
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", ov1_path, "--out", out_dsw, "--rank", "2", "--world", "4", "--threads", "4"});
    expect(r.exit_code == 0, "patch --in/--out succeeds: " + r.output);
    expect(read_file_bytes(stock_dsw) == stock_bytes_orig, "--in stock .dsw untouched");
    expect(read_dsw_natural(out_dsw, "norm.weight") == specs[0].natural_bytes, "untouched Replicated tensor unchanged");
    expect(read_dsw_natural(out_dsw, "layers.10.attn.wo_b.weight") == slice_full(ov_wob_w, SliceKind::Cols, 0, R, W), "L1 Cols weight patched");
    expect(read_dsw_natural(out_dsw, "layers.10.attn.wo_b.scale") == slice_full(ov_wob_s, SliceKind::Cols, 0, R, W), "Natural Cols scale patched");
    expect(read_dsw_natural(out_dsw, "head.weight") == slice_full(ov_head, SliceKind::Rows, 0, R, W), "L2 Rows BF16 weight patched");
    expect(read_dsw_natural(out_dsw, "layers.1.engram.wkv.weight") == slice_full(ov_eng, SliceKind::RowsSeg, 5, R, W), "RowsSeg tensor patched");

    // Partial L3 stack check: experts 0,1,3 untouched, expert 2 updated!
    std::vector<uint8_t> exp_w_want = exp_w_nat, exp_s_want = exp_s_nat;
    auto sw2 = slice_full(ov_exp2_w, SliceKind::Cols, 0, R, W);
    auto ss2 = slice_full(ov_exp2_s, SliceKind::Cols, 0, R, W);
    std::memcpy(exp_w_want.data() + 2 * sw2.size(), sw2.data(), sw2.size());
    std::memcpy(exp_s_want.data() + 2 * ss2.size(), ss2.data(), ss2.size());
    expect(read_dsw_natural(out_dsw, "layers.7.ffn.experts.w2.weight") == exp_w_want, "partial L3 stacked values patched");
    expect(read_dsw_natural(out_dsw, "layers.7.ffn.experts.w2.scale") == exp_s_want, "partial L3 stacked scales patched");

    if (!verify_bin.empty()) {
      auto vr = run_cmd(verify_bin, {"--file", out_dsw, "--crc-only", "--threads", "2"});
      expect(vr.exit_code == 0, "dsw_verify --crc-only PASS on patched .dsw");
    }
  }

  // 3. Multi-overlay stacking + --in-place on patched copy.
  {
    StEntry ov2_wob_w{"layers.10.attn.wo_b.weight", "F8_E4M3", {32, 256}, fill_pattern(32 * 256, 99)};
    StEntry ov2_wob_s{"layers.10.attn.wo_b.scale", "F8_E8M0", {1, 8}, fill_pattern(8, 100, 129)};
    const std::string ov2_path = dir + "/ov2.safetensors";
    write_safetensors(ov2_path, {ov2_wob_w, ov2_wob_s});
    auto r = run_cmd(patch_bin, {"--in-place", out_dsw, "--overlay", ov1_path, "--overlay", ov2_path, "--rank", "2"});
    expect(r.exit_code == 0, "--in-place multi-overlay succeeds");
    expect(read_dsw_natural(out_dsw, "layers.10.attn.wo_b.weight") == slice_full(ov2_wob_w, SliceKind::Cols, 0, R, W),
           "later --overlay overrides earlier one");
  }

  // 4. Directory overlay with model.safetensors.index.json.
  {
    const std::string ovdir = dir + "/ovdir";
    ::mkdir(ovdir.c_str(), 0755);
    StEntry base_n{"norm.weight", "F32", {64}, fill_pattern(64 * 4, 11)};
    StEntry over_n{"norm.weight", "F32", {64}, fill_pattern(64 * 4, 88)};
    write_safetensors(ovdir + "/base.safetensors", {base_n});
    write_safetensors(ovdir + "/override.safetensors", {over_n});
    std::ofstream(ovdir + "/model.safetensors.index.json") << "{\"weight_map\":{\"norm.weight\":\"override.safetensors\"}}\n";
    const std::string out_dir_dsw = dir + "/rank2.dir.dsw";
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", ovdir, "--out", out_dir_dsw});
    expect(r.exit_code == 0, "directory overlay honoring model.safetensors.index.json succeeds");
    expect(read_dsw_natural(out_dir_dsw, "norm.weight") == over_n.data, "directory index weight_map picked override shard");
  }

  // 5. Fail-closed checks:
  // 5a. --out aliasing --in refused.
  {
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", ov1_path, "--out", stock_dsw});
    expect(r.exit_code != 0 || r.signalled, "refuses --out == --in");
  }
  // 5b. Wrong --rank refused.
  {
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", ov1_path, "--out", dir + "/bad_rank.dsw", "--rank", "0"});
    expect(r.exit_code != 0 || r.signalled, "refuses wrong --rank");
  }
  // 5c. Extra/unknown tensor refused without --allow-extra, accepted with --allow-extra.
  {
    StEntry extra{"vision.dummy.weight", "F32", {4}, fill_pattern(16, 1)};
    const std::string extra_ov = dir + "/extra.safetensors";
    write_safetensors(extra_ov, {ov_wob_w, ov_wob_s, extra});
    auto r1 = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", extra_ov, "--out", dir + "/ex1.dsw"});
    expect(r1.exit_code != 0 || r1.signalled, "refuses unknown overlay tensor without --allow-extra");
    auto r2 = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", extra_ov, "--out", dir + "/ex2.dsw", "--allow-extra"});
    expect(r2.exit_code == 0, "accepts unknown overlay tensor with --allow-extra");
  }
  // 5d. Wrong shape refused.
  {
    StEntry bad_sh{"layers.10.attn.wo_b.weight", "F8_E4M3", {16, 256}, fill_pattern(16 * 256, 1)};
    const std::string bad_ov = dir + "/bad_shape.safetensors";
    write_safetensors(bad_ov, {bad_sh});
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", bad_ov, "--out", dir + "/bs.dsw"});
    expect(r.exit_code != 0 || r.signalled, "refuses mismatched tensor shape");
  }
  // 5e. Wrong dtype refused.
  {
    StEntry bad_dt{"layers.10.attn.wo_b.weight", "BF16", {32, 256}, fill_pattern(32 * 256 * 2, 1)};
    const std::string bad_ov = dir + "/bad_dtype.safetensors";
    write_safetensors(bad_ov, {bad_dt});
    auto r = run_cmd(patch_bin, {"--in", stock_dsw, "--overlay", bad_ov, "--out", dir + "/bd.dsw"});
    expect(r.exit_code != 0 || r.signalled, "refuses mismatched tensor dtype");
  }
  // 5f. wo_a scale > 134 refused BEFORE mutating --in-place!
  {
    const std::string ip_dsw = dir + "/rank2.woa.dsw";
    write_dsw(ip_dsw, R, W, specs);
    const auto before = read_file_bytes(ip_dsw);
    StEntry bad_woa{"layers.10.attn.wo_a.scale", "F8_E8M0", {4, 2}, {120, 120, 120, 120, 135, 120, 120, 120}};
    const std::string bad_ov = dir + "/bad_woa.safetensors";
    write_safetensors(bad_ov, {ov_wob_w, ov_wob_s, bad_woa});
    auto r = run_cmd(patch_bin, {"--in-place", ip_dsw, "--overlay", bad_ov});
    expect((r.exit_code != 0 || r.signalled) && read_file_bytes(ip_dsw) == before,
           "refuses wo_a scale > 134 without mutating --in-place file");
  }
  // 5g. Corrupted TOC CRC in input .dsw refused.
  {
    const std::string bad_dsw = dir + "/rank2.corrupt.dsw";
    auto bytes = read_file_bytes(stock_dsw);
    bytes[kAlign + 5] ^= 0xff;  // flip a bit inside TOC
    std::ofstream(bad_dsw, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    auto r = run_cmd(patch_bin, {"--in", bad_dsw, "--overlay", ov1_path, "--out", dir + "/corrupt_out.dsw"});
    expect(r.exit_code != 0 || r.signalled, "refuses corrupt input .dsw TOC CRC");
  }

  // Cleanup temp dir
  std::string rm = "rm -rf " + dir;
  if (std::system(rm.c_str()) != 0) {}

  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
