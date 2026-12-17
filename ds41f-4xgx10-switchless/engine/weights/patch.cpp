// dsw_patch: apply one or more safetensors overlay shards to a per-rank weight file (".dsw")
// without re-converting the full checkpoint.
//
//   dsw_patch --in FILE --overlay PATH [--overlay PATH ...] --out FILE
//             [--rank R] [--world W] [--threads 8] [--allow-extra] [--dry-run]
//   dsw_patch --in-place FILE --overlay PATH [--overlay PATH ...]
//             [--rank R] [--world W] [--threads 8] [--allow-extra] [--dry-run]
//
// Host-only (no GPU needed). Every overlay tensor is matched against the .dsw TOC, checked for
// dtype, source shape and rank slice divisibility, sliced for the file's rank/world, re-tiled with
// layout.h when needed (L1/L2/L3, including partial or full stacked-expert updates), and written
// with updated per-tensor CRC32C and header.toc_crc32c. With --in / --out, the source file is never
// opened for write: it is cloned (FICLONE when supported) or copied via O_DIRECT (zero page-cache
// build-up) into FILE.tmp and renamed atomically only after fsync.
#include <dirent.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "weights/io.h"
#include "weights/layout.h"
#include "weights/safetensors.h"

using namespace dsw;

namespace {

// gemv_woa widens wo_a's FP8 to bf16 exactly only while every block scale is <= 2^7, i.e. its ue8m0
// byte <= 127 + 7 (engine/kernels/README.md).
constexpr uint8_t kWoaMaxScale = 134;

struct Overlay {
  std::vector<std::string> shards;
  std::vector<uint64_t> shard_bytes;
  std::unordered_map<std::string, SrcTensor> tensors;
};

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

std::string read_text_file(const std::string& path) {
  int fd = open_or_die(path, O_RDONLY);
  uint64_t sz = file_size_of(fd);
  std::string out(sz, '\0');
  if (sz) pread_all(fd, out.data(), out.size(), 0);
  ::close(fd);
  return out;
}

int open_direct_or_buffered(const std::string& path, int flags, mode_t mode = 0644) {
  int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
  if (fd < 0 && errno == EINVAL) fd = ::open(path.c_str(), flags, mode);
  if (fd < 0) die("open %s: %s", path.c_str(), std::strerror(errno));
  return fd;
}

std::string expand_source(const char* tmpl, uint32_t e) {
  std::string s(tmpl, strnlen(tmpl, 128));
  size_t p = s.find("{e}");
  if (p != std::string::npos) s.replace(p, 3, std::to_string(e));
  return s;
}

std::string cstr_field(const char* buf, size_t cap) {
  return std::string(buf, strnlen(buf, cap));
}

// Parse one .safetensors file into `ov`. Rejects duplicate tensor names inside `seen_in_path`, while
// allowing a later --overlay path to override an earlier one.
void load_shard(const std::string& path, const std::unordered_map<std::string, std::string>* idx_map,
                Overlay& ov, std::set<std::string>& seen_in_path) {
  const size_t slash = path.rfind('/');
  const std::string shard_base = slash == std::string::npos ? path : path.substr(slash + 1);
  int fd = open_or_die(path, O_RDONLY);
  uint64_t fsz = file_size_of(fd);
  if (fsz < 8) die("%s: file too small to be safetensors", path.c_str());
  uint64_t hlen = 0;
  pread_all(fd, &hlen, 8, 0);
  if (hlen == 0 || hlen > (100u << 20) || 8 + hlen > fsz) die("%s: bad safetensors header length", path.c_str());
  std::string htxt(hlen, '\0');
  pread_all(fd, htxt.data(), hlen, 8);
  ::close(fd);

  const int si = int(ov.shards.size());
  ov.shards.push_back(path);
  ov.shard_bytes.push_back(fsz);

  Json h = Json::parse(htxt);
  if (h.t != Json::T::Obj) die("%s: safetensors header is not an object", path.c_str());
  const uint64_t base = 8 + hlen;
  for (auto& [name, v] : h.obj) {
    if (name == "__metadata__") continue;
    if (idx_map && !idx_map->empty()) {
      auto it = idx_map->find(name);
      if (it == idx_map->end() || it->second != shard_base) continue;
    }
    const Json* dt = v.get("dtype");
    const Json* sh = v.get("shape");
    const Json* off = v.get("data_offsets");
    if (!dt || !sh || !off || off->arr.size() != 2) die("%s: malformed entry %s", path.c_str(), name.c_str());
    if (off->arr[0].i < 0 || off->arr[1].i < off->arr[0].i) die("%s: bad data_offsets for %s", path.c_str(), name.c_str());
    SrcTensor t;
    t.name = name;
    t.shard = si;
    t.dtype = dt->s;
    uint64_t n = 1;
    for (auto& x : sh->arr) {
      if (x.i < 0) die("%s: negative dim in %s", path.c_str(), name.c_str());
      t.shape.push_back(uint64_t(x.i));
      n *= uint64_t(x.i);
    }
    t.offset = base + uint64_t(off->arr[0].i);
    t.bytes = uint64_t(off->arr[1].i - off->arr[0].i);
    if (t.bytes != n * st_dtype_bytes(t.dtype)) die("%s: size mismatch for %s", path.c_str(), name.c_str());
    if (t.offset + t.bytes > fsz) die("%s: %s runs past EOF", path.c_str(), name.c_str());
    if (!seen_in_path.insert(name).second) die("%s: duplicate tensor %s", path.c_str(), name.c_str());
    ov.tensors[name] = std::move(t);
  }
}

Overlay load_overlays(const std::vector<std::string>& paths) {
  Overlay ov;
  for (const std::string& path : paths) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) die("stat %s: %s", path.c_str(), std::strerror(errno));
    std::set<std::string> seen;
    if (S_ISREG(st.st_mode)) {
      load_shard(path, nullptr, ov, seen);
    } else if (S_ISDIR(st.st_mode)) {
      std::vector<std::string> files;
      DIR* d = ::opendir(path.c_str());
      if (!d) die("opendir %s: %s", path.c_str(), std::strerror(errno));
      while (dirent* e = ::readdir(d)) {
        std::string n = e->d_name;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(path + "/" + n);
      }
      ::closedir(d);
      std::sort(files.begin(), files.end());
      if (files.empty()) die("no .safetensors files in %s", path.c_str());

      std::unordered_map<std::string, std::string> idx_map;
      const std::string idx_path = path + "/model.safetensors.index.json";
      if (::access(idx_path.c_str(), R_OK) == 0) {
        Json idx = Json::parse(read_text_file(idx_path));
        const Json* wm = idx.get("weight_map");
        if (!wm) die("%s has no weight_map", idx_path.c_str());
        for (auto& [k, v] : wm->obj) idx_map.emplace(k, v.s);
      }
      for (const std::string& f : files) load_shard(f, idx_map.empty() ? nullptr : &idx_map, ov, seen);
      if (!idx_map.empty()) {
        for (auto& [k, f] : idx_map) {
          if (!seen.count(k)) die("%s: index names %s (%s), which was not loaded", idx_path.c_str(), k.c_str(), f.c_str());
        }
      }
    } else {
      die("%s: overlay must be a .safetensors file or directory", path.c_str());
    }
  }
  return ov;
}

DType overlay_dtype_for(const SrcTensor& src, DType expected) {
  if (src.dtype == "F32") return DType::F32;
  if (src.dtype == "BF16") return DType::BF16;
  if (src.dtype == "F8_E4M3") return DType::F8_E4M3;
  if (src.dtype == "F8_E8M0") return DType::F8_E8M0;
  if (src.dtype == "I8" && expected == DType::E2M1X2) return DType::E2M1X2;
  die("%s: overlay dtype %s does not match .dsw dtype %s", src.name.c_str(), src.dtype.c_str(), dtype_name(expected));
}

std::string shape_str(const uint64_t* s, uint32_t ndim) {
  std::string o = "[";
  for (uint32_t i = 0; i < ndim; i++) o += (i ? "," : "") + std::to_string(s[i]);
  return o + "]";
}

void validate_slice_spec(const TocEntry& te, const SrcTensor& src, uint32_t rank, uint32_t world) {
  const DType dt = overlay_dtype_for(src, DType(te.dtype));
  if (dt != DType(te.dtype))
    die("%s: overlay dtype %s != .dsw dtype %s", src.name.c_str(), src.dtype.c_str(), dtype_name(DType(te.dtype)));
  if (src.shape.size() != te.src_ndim)
    die("%s: overlay ndim %zu != .dsw src_ndim %u", src.name.c_str(), src.shape.size(), te.src_ndim);
  for (uint32_t d = 0; d < te.src_ndim; d++) {
    if (src.shape[d] != te.src_shape[d])
      die("%s: overlay shape %s != .dsw src_shape %s", src.name.c_str(),
          shape_str(src.shape.data(), uint32_t(src.shape.size())).c_str(), shape_str(te.src_shape, te.src_ndim).c_str());
  }
  const uint64_t eb = st_dtype_bytes(src.dtype);
  const uint64_t R = src.shape.empty() ? 1 : src.shape[0];
  uint64_t rb = eb;
  for (size_t i = 1; i < src.shape.size(); i++) rb *= src.shape[i];
  const uint32_t ns = std::max(1u, te.nstack);
  if (te.bytes % ns != 0) die("%s: bytes %llu not divisible by nstack %u", te.name, (unsigned long long)te.bytes, ns);
  const uint64_t per = te.bytes / ns;
  uint64_t sliced_bytes = 0;
  switch (SliceKind(te.kind)) {
    case SliceKind::Replicated:
      sliced_bytes = R * rb;
      break;
    case SliceKind::Rows:
      if (src.shape.empty() || R % world != 0)
        die("%s: %llu rows do not divide by world %u", src.name.c_str(), (unsigned long long)R, world);
      sliced_bytes = (R / world) * rb;
      break;
    case SliceKind::Cols:
      if (src.shape.size() != 2 || src.shape[1] % world != 0)
        die("%s: shape %s cannot be column-sliced by world %u", src.name.c_str(),
            shape_str(src.shape.data(), uint32_t(src.shape.size())).c_str(), world);
      sliced_bytes = R * (src.shape[1] / world) * eb;
      break;
    case SliceKind::RowsSeg:
      if (te.nseg == 0 || src.shape.empty() || R % (uint64_t(te.nseg) * world) != 0)
        die("%s: %llu rows do not divide into %u x %u", src.name.c_str(), (unsigned long long)R, te.nseg, world);
      sliced_bytes = (R / world) * rb;
      break;
    default:
      die("%s: unknown slice kind %u", te.name, te.kind);
  }
  if (sliced_bytes != per)
    die("%s: rank %u/%u slice is %llu bytes, TOC expects %llu bytes", src.name.c_str(), rank, world,
        (unsigned long long)sliced_bytes, (unsigned long long)per);
}

void read_slice(const TocEntry& te, const SrcTensor& src, uint32_t rank, uint32_t world, int sfd,
                std::vector<uint8_t>& out) {
  const uint64_t eb = st_dtype_bytes(src.dtype);
  const uint64_t R = src.shape.empty() ? 1 : src.shape[0];
  uint64_t rb = eb;
  for (size_t i = 1; i < src.shape.size(); i++) rb *= src.shape[i];

  out.clear();
  switch (SliceKind(te.kind)) {
    case SliceKind::Replicated:
      out.resize(R * rb);
      if (!out.empty()) pread_all(sfd, out.data(), out.size(), src.offset);
      break;
    case SliceKind::Rows: {
      const uint64_t n = R / world;
      out.resize(n * rb);
      if (!out.empty()) pread_all(sfd, out.data(), out.size(), src.offset + n * rank * rb);
      break;
    }
    case SliceKind::Cols: {
      std::vector<uint8_t> whole(R * rb);
      if (!whole.empty()) pread_all(sfd, whole.data(), whole.size(), src.offset);
      const uint64_t c = (src.shape[1] / world) * eb;
      out.resize(R * c);
      for (uint64_t r = 0; r < R; r++) std::memcpy(out.data() + r * c, whole.data() + r * rb + c * rank, c);
      break;
    }
    case SliceKind::RowsSeg: {
      const uint64_t seg = R / te.nseg;
      const uint64_t n = seg / world;
      out.resize(te.nseg * n * rb);
      for (uint32_t s = 0; s < te.nseg; s++) {
        pread_all(sfd, out.data() + s * n * rb, n * rb, src.offset + (s * seg + n * rank) * rb);
      }
      break;
    }
    default:
      die("%s: unknown slice kind %u", te.name, te.kind);
  }
}

void validate_dsw_header_and_toc(const std::string& path, int fd, uint64_t fsize, Header& h,
                                 std::vector<TocEntry>& toc, int want_rank, int want_world) {
  if (fsize < sizeof(Header)) die("%s: file too small (%llu bytes)", path.c_str(), (unsigned long long)fsize);
  AlignedBuf hb(sizeof(Header));
  pread_all(fd, hb.p, sizeof(Header), 0);
  std::memcpy(&h, hb.p, sizeof h);

  if (std::memcmp(h.magic, kMagic, 8) != 0) die("%s: not a dsw file (bad magic)", path.c_str());
  if (h.version < kMinVersion || h.version > kVersion || h.header_bytes != sizeof(Header) ||
      h.toc_entry_bytes != sizeof(TocEntry) || h.alignment != kAlign)
    die("%s: unexpected version or geometry", path.c_str());
  if (h.file_bytes != fsize || h.data_offset + h.data_bytes != fsize || h.data_offset % kAlign || h.toc_offset % kAlign)
    die("%s: header sizes do not match file (%llu vs %llu)", path.c_str(), (unsigned long long)h.file_bytes,
        (unsigned long long)fsize);
  if (h.world == 0 || h.rank >= h.world) die("%s: invalid rank %u/%u", path.c_str(), h.rank, h.world);
  if (want_rank >= 0) {
    const uint32_t w = want_world > 0 ? uint32_t(want_world) : h.world;
    const std::string why = rank_mismatch(h, uint32_t(want_rank), w);
    if (!why.empty()) die("%s: %s", path.c_str(), why.c_str());
  } else if (want_world > 0 && h.world != uint32_t(want_world)) {
    die("%s: file world %u != requested world %d", path.c_str(), h.world, want_world);
  }

  const uint64_t toc_padded = h.data_offset - h.toc_offset;
  if (h.toc_offset >= h.data_offset || h.n_tensors * sizeof(TocEntry) > toc_padded)
    die("%s: TOC does not fit before data_offset", path.c_str());
  AlignedBuf tb(toc_padded);
  pread_all(fd, tb.p, toc_padded, h.toc_offset);
  const uint32_t got_crc = crc32c(tb.p, h.n_tensors * sizeof(TocEntry));
  if (got_crc != h.toc_crc32c)
    die("%s: TOC CRC mismatch (got 0x%08x, header 0x%08x)", path.c_str(), got_crc, h.toc_crc32c);

  toc.resize(h.n_tensors);
  std::memcpy(toc.data(), tb.p, h.n_tensors * sizeof(TocEntry));

  uint64_t expect_off = h.data_offset;
  for (const TocEntry& e : toc) {
    if (e.offset != expect_off)
      die("%s: %s offset %llu, expected %llu", path.c_str(), e.name, (unsigned long long)e.offset,
          (unsigned long long)expect_off);
    if (e.ndim > 4 || e.src_ndim > 4) die("%s: %s bad ndim", path.c_str(), e.name);
    uint64_t elems = 1;
    for (uint32_t d = 0; d < e.ndim; d++) elems *= e.shape[d];
    if (elems * dtype_bytes(DType(e.dtype)) != e.bytes) die("%s: %s shape does not match size", path.c_str(), e.name);
    if (e.layout > uint32_t(Layout::L3) || (h.version < 2 && e.layout != 0))
      die("%s: %s bad layout %u", path.c_str(), e.name, e.layout);
    TileGeom g;
    std::string why;
    if (Layout(e.layout) != Layout::Natural && !tile_geom(Layout(e.layout), DType(e.dtype), e.ndim, e.shape, g, &why))
      die("%s: %s layout %s invalid: %s", path.c_str(), e.name, layout_name(Layout(e.layout)), why.c_str());
    expect_off += align_up(e.bytes);
  }
  if (expect_off != fsize)
    die("%s: tensors end at %llu, file at %llu", path.c_str(), (unsigned long long)expect_off, (unsigned long long)fsize);
}

void check_not_same_file(const std::string& a, const std::string& b) {
  struct stat sa {}, sb {};
  if (::stat(a.c_str(), &sa) != 0) die("stat %s: %s", a.c_str(), std::strerror(errno));
  if (::stat(b.c_str(), &sb) == 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino)
    die("refusing to overwrite input %s with --out %s (use --in-place explicitly to mutate a copy)", a.c_str(), b.c_str());
}

double copy_dsw_file(int ifd, int ofd, uint64_t fsize, const std::string& tmp_path) {
  const double t0 = now_s();
  // Try instant CoW reflink first (btrfs/xfs); fall back to O_DIRECT chunk copy (zero page-cache bloat).
  if (::ioctl(ofd, FICLONE, ifd) == 0) {
    // Zero the header block until patched TOC + header are committed.
    AlignedBuf zero(kAlign);
    std::memset(zero.p, 0, kAlign);
    pwrite_all(ofd, zero.p, kAlign, 0);
    const double dt = now_s() - t0;
    std::printf("cloned %.2f GiB via FICLONE in %.2f s\n", fsize / 1073741824.0, dt);
    return dt;
  }
  if (int e = ::posix_fallocate(ofd, 0, off_t(fsize))) die("fallocate %s: %s", tmp_path.c_str(), std::strerror(e));

  // Leave [0, kAlign) zeroed until TOC and header are written at the end.
  AlignedBuf zero(kAlign);
  std::memset(zero.p, 0, kAlign);
  pwrite_all(ofd, zero.p, kAlign, 0);

  constexpr uint64_t kChunk = 64ull << 20;
  AlignedBuf buf(kChunk);
  uint64_t off = kAlign;
  uint64_t next_log = 16ull << 30;
  while (off < fsize) {
    const uint64_t n = std::min<uint64_t>(kChunk, fsize - off);
    pread_all(ifd, buf.p, n, off);
    pwrite_all(ofd, buf.p, n, off);
    off += n;
    if (off >= next_log && off < fsize) {
      const double dt = now_s() - t0;
      std::printf("  copied %.1f / %.1f GiB (%.2f GB/s)\n", off / 1073741824.0, fsize / 1073741824.0, off / dt / 1e9);
      std::fflush(stdout);
      next_log += 16ull << 30;
    }
  }
  const double dt = now_s() - t0;
  std::printf("copied %.2f GiB in %.1f s (%.2f GB/s)\n", fsize / 1073741824.0, dt, fsize / dt / 1e9);
  return dt;
}

void usage() {
  die("usage:\n"
      "  dsw_patch --in FILE --overlay PATH [--overlay PATH ...] --out FILE\n"
      "            [--rank R] [--world W] [--threads 8] [--allow-extra] [--dry-run]\n"
      "  dsw_patch --in-place FILE --overlay PATH [--overlay PATH ...]\n"
      "            [--rank R] [--world W] [--threads 8] [--allow-extra] [--dry-run]");
}

}  // namespace

int main(int argc, char** argv) {
  std::string in_path, out_path, in_place_path;
  std::vector<std::string> overlay_paths;
  int want_rank = -1, want_world = 0, threads = 8;
  bool allow_extra = false, dry_run = false;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--in") in_path = next();
    else if (a == "--out") out_path = next();
    else if (a == "--in-place") in_place_path = next();
    else if (a == "--overlay") overlay_paths.push_back(next());
    else if (a == "--rank") want_rank = std::stoi(next());
    else if (a == "--world") want_world = std::stoi(next());
    else if (a == "--threads") threads = std::max(1, std::stoi(next()));
    else if (a == "--allow-extra") allow_extra = true;
    else if (a == "--dry-run") dry_run = true;
    else die("unknown argument %s", a.c_str());
  }

  const bool in_place = !in_place_path.empty();
  if (overlay_paths.empty()) usage();
  if (in_place) {
    if (!in_path.empty() || !out_path.empty()) die("--in-place cannot be combined with --in or --out");
    in_path = in_place_path;
  } else {
    if (in_path.empty() || (out_path.empty() && !dry_run)) usage();
  }
  if (!in_place && !out_path.empty()) {
    check_not_same_file(in_path, out_path);
    check_not_same_file(in_path, out_path + ".tmp");
  }

  const double t_total = now_s();
  int ifd = open_direct_or_buffered(in_path, O_RDONLY);
  const uint64_t fsize = file_size_of(ifd);
  Header h{};
  std::vector<TocEntry> toc;
  validate_dsw_header_and_toc(in_path, ifd, fsize, h, toc, want_rank, want_world);

  // Map every source tensor name in the TOC -> (toc_index, stack_index).
  std::unordered_map<std::string, std::pair<size_t, uint32_t>> src_to_toc;
  std::unordered_map<std::string, size_t> name_to_toc;
  for (size_t i = 0; i < toc.size(); i++) {
    const TocEntry& e = toc[i];
    name_to_toc.emplace(cstr_field(e.name, sizeof e.name), i);
    const uint32_t ns = std::max(1u, e.nstack);
    for (uint32_t k = 0; k < ns; k++) {
      src_to_toc.emplace(expand_source(e.source, k), std::make_pair(i, k));
    }
  }

  Overlay ov = load_overlays(overlay_paths);
  if (ov.tensors.empty()) die("overlay contains 0 tensors");

  // Match and validate every overlay tensor before writing anything.
  struct TargetJob {
    size_t toc_idx = 0;
    std::vector<std::pair<uint32_t, const SrcTensor*>> slices;  // (stack_idx, overlay tensor)
  };
  std::map<size_t, TargetJob> jobs_map;
  std::vector<std::string> extra;
  for (const auto& [name, src] : ov.tensors) {
    auto it = src_to_toc.find(name);
    if (it == src_to_toc.end()) {
      extra.push_back(name);
      continue;
    }
    const size_t ti = it->second.first;
    const uint32_t si = it->second.second;
    validate_slice_spec(toc[ti], src, h.rank, h.world);
    auto& job = jobs_map[ti];
    job.toc_idx = ti;
    job.slices.emplace_back(si, &src);
  }
  if (!extra.empty() && !allow_extra) {
    std::sort(extra.begin(), extra.end());
    die("overlay contains %zu tensor(s) not present in %s, e.g. %s (pass --allow-extra to ignore)", extra.size(),
        in_path.c_str(), extra[0].c_str());
  }
  if (jobs_map.empty()) die("overlay matched 0 tensors in %s", in_path.c_str());

  // Warn if a quantized weight is patched without its companion scale (or vice versa).
  for (const auto& [ti, _] : jobs_map) {
    const std::string name = cstr_field(toc[ti].name, sizeof toc[ti].name);
    if (ends_with(name, ".weight") && (DType(toc[ti].dtype) == DType::F8_E4M3 || DType(toc[ti].dtype) == DType::E2M1X2)) {
      const std::string sc = name.substr(0, name.size() - 7) + ".scale";
      auto it = name_to_toc.find(sc);
      if (it != name_to_toc.end() && !jobs_map.count(it->second))
        std::fprintf(stderr, "warning: patching %s without companion %s\n", name.c_str(), sc.c_str());
    } else if (ends_with(name, ".scale") && DType(toc[ti].dtype) == DType::F8_E8M0) {
      const std::string wt = name.substr(0, name.size() - 6) + ".weight";
      auto it = name_to_toc.find(wt);
      if (it != name_to_toc.end() && !jobs_map.count(it->second))
        std::fprintf(stderr, "warning: patching %s without companion %s\n", name.c_str(), wt.c_str());
    }
  }

  std::vector<TargetJob> jobs;
  jobs.reserve(jobs_map.size());
  uint64_t patch_bytes = 0;
  size_t patch_src_count = 0, tiled_count = 0;
  for (auto& [_, job] : jobs_map) {
    std::sort(job.slices.begin(), job.slices.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    patch_bytes += toc[job.toc_idx].bytes;
    patch_src_count += job.slices.size();
    if (Layout(toc[job.toc_idx].layout) != Layout::Natural) tiled_count++;
    jobs.push_back(std::move(job));
  }

  std::printf("dsw_patch: %s (v%u, rank %u/%u, %u tensors, %.2f GiB)\n", in_path.c_str(), h.version, h.rank, h.world,
              h.n_tensors, fsize / 1073741824.0);
  std::printf("overlay: %zu matched source tensor(s) -> %zu TOC entries (%zu tiled, %.2f MiB)%s\n", patch_src_count,
              jobs.size(), tiled_count, patch_bytes / 1048576.0,
              extra.empty() ? "" : (" (" + std::to_string(extra.size()) + " extra ignored)").c_str());

  // Pre-validate wo_a scale limit before copying or writing anything (even in --in-place / --dry-run).
  {
    std::vector<uint8_t> nat;
    for (const TargetJob& job : jobs) {
      const TocEntry& e = toc[job.toc_idx];
      const std::string ename = cstr_field(e.name, sizeof e.name);
      if (!ends_with(ename, ".attn.wo_a.scale")) continue;
      const SrcTensor& src = *job.slices[0].second;
      int fd = open_or_die(ov.shards[src.shard], O_RDONLY);
      read_slice(e, src, h.rank, h.world, fd, nat);
      ::close(fd);
      if (!nat.empty()) {
        const int mx = *std::max_element(nat.begin(), nat.end());
        if (mx > kWoaMaxScale)
          die("%s: a scale byte is %d > %u (breaks gemv_woa exact bf16 widening)", ename.c_str(), mx, kWoaMaxScale);
      }
    }
  }

  if (dry_run) {
    ::close(ifd);
    std::printf("dry-run: all %zu target TOC entries validated; no files modified\n", jobs.size());
    return 0;
  }

  // Open destination fd.
  int ofd = -1;
  std::string tmp_path;
  double copy_s = 0.0;
  if (in_place) {
    ::close(ifd);
    ifd = -1;
    ofd = open_direct_or_buffered(in_path, O_RDWR);
  } else {
    const size_t oslash = out_path.rfind('/');
    const std::string dir = oslash == std::string::npos ? "." : (oslash == 0 ? "/" : out_path.substr(0, oslash));
    struct statvfs vfs {};
    if (::statvfs(dir.c_str(), &vfs) != 0) die("statvfs %s: %s", dir.c_str(), std::strerror(errno));
    const uint64_t free_bytes = uint64_t(vfs.f_bavail) * vfs.f_frsize;
    const uint64_t margin = std::min<uint64_t>(2ull << 30, std::max<uint64_t>(64ull << 20, fsize / 16));
    if (free_bytes < fsize + margin)
      die("%s: %.1f GiB free, need %.1f GiB + %.2f GiB margin", dir.c_str(), free_bytes / 1073741824.0,
          fsize / 1073741824.0, margin / 1073741824.0);

    tmp_path = out_path + ".tmp";
    ofd = open_direct_or_buffered(tmp_path, O_RDWR | O_CREAT | O_TRUNC);
    copy_s = copy_dsw_file(ifd, ofd, fsize, tmp_path);
    ::close(ifd);
    ifd = -1;
  }

  std::vector<int> sfd(ov.shards.size());
  for (size_t i = 0; i < ov.shards.size(); i++) sfd[i] = open_or_die(ov.shards[i], O_RDONLY);

  const double t_patch = now_s();
  std::atomic<size_t> next{0};
  std::atomic<int> woa_max{0};
  std::atomic<size_t> woa_checked{0};
  std::vector<uint32_t> new_crcs(jobs.size(), 0);

  auto worker = [&]() {
    std::vector<uint8_t> nat;
    for (size_t ji; (ji = next.fetch_add(1)) < jobs.size();) {
      const TargetJob& job = jobs[ji];
      const TocEntry& e = toc[job.toc_idx];
      const uint64_t padded = align_up(e.bytes);
      const Layout lay = Layout(e.layout);
      const DType dt = DType(e.dtype);
      const std::string ename = cstr_field(e.name, sizeof e.name);
      const bool check_woa = ends_with(ename, ".attn.wo_a.scale");

      AlignedBuf out(padded);
      if (e.nstack == 0) {
        read_slice(e, *job.slices[0].second, h.rank, h.world, sfd[job.slices[0].second->shard], nat);
        if (nat.size() != e.bytes) die("%s: slice bytes %zu != %llu", ename.c_str(), nat.size(), (unsigned long long)e.bytes);
        if (check_woa && !nat.empty()) {
          const int mx = *std::max_element(nat.begin(), nat.end());
          if (mx > kWoaMaxScale)
            die("%s: a scale byte is %d > %u (breaks gemv_woa exact bf16 widening)", ename.c_str(), mx, kWoaMaxScale);
          for (int cur = woa_max.load(); mx > cur && !woa_max.compare_exchange_weak(cur, mx);) {
          }
          woa_checked++;
        }
        if (lay == Layout::Natural) {
          std::memcpy(out.p, nat.data(), e.bytes);
        } else {
          TileGeom g;
          std::string why;
          if (!tile_geom(lay, dt, e.ndim, e.shape, g, &why)) die("%s: %s", ename.c_str(), why.c_str());
          retile(lay, dt, g, nat.data(), out.p, /*untile=*/false);
        }
      } else {
        const uint64_t per = e.bytes / e.nstack;
        const bool full = job.slices.size() == e.nstack;
        if (!full) {
          pread_all(ofd, out.p, padded, e.offset);
          const uint32_t cur_crc = crc32c(out.p, e.bytes);
          if (cur_crc != e.crc32c)
            die("%s: existing tensor CRC mismatch before partial update (got 0x%08x, TOC 0x%08x)", ename.c_str(),
                cur_crc, e.crc32c);
        }
        TileGeom g;
        if (lay != Layout::Natural) {
          std::string why;
          if (!tile_geom(lay, dt, e.ndim, e.shape, g, &why)) die("%s: %s", ename.c_str(), why.c_str());
          if (lay != Layout::L3) die("%s: stacked tensor has non-L3 tiled layout %s", ename.c_str(), layout_name(lay));
        }
        const bool scales = dt == DType::F8_E8M0;
        for (const auto& [k, src] : job.slices) {
          read_slice(e, *src, h.rank, h.world, sfd[src->shard], nat);
          if (nat.size() != per) die("%s[%u]: slice bytes %zu != %llu", ename.c_str(), k, nat.size(), (unsigned long long)per);
          if (lay == Layout::Natural) {
            std::memcpy(out.p + uint64_t(k) * per, nat.data(), per);
          } else {
            l3_matrix(nat.data(), out.p + uint64_t(k) * per, g.mat_rows, g.k, scales, /*untile=*/false);
          }
        }
      }

      std::memset(out.p + e.bytes, 0, padded - e.bytes);
      new_crcs[ji] = crc32c(out.p, e.bytes);
      pwrite_all(ofd, out.p, padded, e.offset);
    }
  };

  const int nthreads = std::min<int>(threads, int(jobs.size()));
  std::vector<std::thread> pool;
  pool.reserve(nthreads);
  for (int t = 0; t < nthreads; t++) pool.emplace_back(worker);
  for (auto& t : pool) t.join();

  for (int fd : sfd) {
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }

  for (size_t ji = 0; ji < jobs.size(); ji++) toc[jobs[ji].toc_idx].crc32c = new_crcs[ji];

  const uint64_t toc_padded = h.data_offset - h.toc_offset;
  AlignedBuf tb(toc_padded);
  std::memset(tb.p, 0, toc_padded);
  std::memcpy(tb.p, toc.data(), toc.size() * sizeof(TocEntry));
  pwrite_all(ofd, tb.p, toc_padded, h.toc_offset);

  h.toc_crc32c = crc32c(toc.data(), toc.size() * sizeof(TocEntry));
  std::time_t now = std::time(nullptr);
  std::strftime(h.created, sizeof h.created, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  AlignedBuf hb(sizeof(Header));
  std::memset(hb.p, 0, sizeof(Header));
  std::memcpy(hb.p, &h, sizeof(Header));
  pwrite_all(ofd, hb.p, sizeof(Header), 0);

  if (::fsync(ofd) != 0) die("fsync: %s", std::strerror(errno));
  ::close(ofd);

  const std::string final_path = in_place ? in_path : out_path;
  if (!in_place) {
    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) die("rename %s -> %s: %s", tmp_path.c_str(), out_path.c_str(), std::strerror(errno));
  }

  const double patch_s = now_s() - t_patch;
  const double total_s = now_s() - t_total;
  if (woa_checked) std::printf("wo_a: %zu scale tensor(s) checked, largest byte %d (limit %u)\n", size_t(woa_checked), woa_max.load(), kWoaMaxScale);
  std::printf("patched %zu TOC entries (%zu source tensors, %zu tiled, %.2f MiB) in %.2f s (copy %.2f s, total %.2f s) -> %s\n",
              jobs.size(), patch_src_count, tiled_count, patch_bytes / 1048576.0, patch_s, copy_s, total_s,
              final_path.c_str());
  return 0;
}
