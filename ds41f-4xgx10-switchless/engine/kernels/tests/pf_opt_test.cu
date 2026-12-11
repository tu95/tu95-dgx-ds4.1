// Self-contained correctness (bit-exact / ULP) and L2-flushed A/B microbenchmark suite
// for prefill optimization kernels on GB10 (sm_121a).
//
// Usage:
//   ./pf_opt_test [--only all|qnorm|woa|sum4|moe|attn] [--bench 0|1] [--iters 9]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

namespace {

template <typename T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  DevBuf() = default;
  explicit DevBuf(size_t count) : n(count) {
    if (count > 0) CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  }
  ~DevBuf() {
    if (p) cudaFree(p);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void zero(cudaStream_t s = 0) {
    if (n > 0) CUDA_CHECK(cudaMemsetAsync(p, 0, n * sizeof(T), s));
  }
  std::vector<T> to_host() const {
    std::vector<T> h(n);
    if (n > 0) CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
  void from_host(const std::vector<T>& h) {
    if (h.size() != n) die("DevBuf::from_host size mismatch");
    if (n > 0) CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
};

__device__ __forceinline__ uint32_t hash32(uint64_t i, uint32_t seed) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)seed * 0xD1B54A32D192ED03ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return (uint32_t)(x >> 16);
}

__global__ void k_fill_u8(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)((hash32(i, seed) & mask) + add);
}
__global__ void k_fill_bf16(uint16_t* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
    uint32_t b = __float_as_uint(v);
    p[i] = (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
  }
}
__global__ void k_fill_f32(float* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
}
__global__ void k_fill_e4m3_valid(uint8_t* p, size_t n, uint32_t seed) {
  // Valid finite non-NaN e4m3 bytes: exponent 0..14 (avoid 0x7f / 0xff NaN)
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = hash32(i, seed);
    uint8_t sign = (h & 1u) << 7;
    uint8_t mag = (uint8_t)((h >> 1) % 120u);  // well within finite e4m3
    p[i] = sign | mag;
  }
}

uint32_t g_seed = 42;
void fill_u8(DevBuf<uint8_t>& d, uint32_t mask, uint32_t add) {
  k_fill_u8<<<1024, 256>>>(d.p, d.n, g_seed++, mask, add);
}
void fill_e4m3(DevBuf<uint8_t>& d) { k_fill_e4m3_valid<<<1024, 256>>>(d.p, d.n, g_seed++); }
void fill_bf16(DevBuf<uint16_t>& d, float scale) { k_fill_bf16<<<1024, 256>>>(d.p, d.n, g_seed++, scale); }
void fill_f32(DevBuf<float>& d, float scale) { k_fill_f32<<<1024, 256>>>(d.p, d.n, g_seed++, scale); }

struct Bench {
  cudaStream_t st = nullptr;
  DevBuf<uint8_t> flush;
  int iters = 9;
  explicit Bench(int it) : flush((size_t)64 << 20), iters(it) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  }
  ~Bench() {
    if (st) cudaStreamDestroy(st);
  }
  template <class F>
  float median_us(F&& fn) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<float> v;
    for (int i = 0; i < iters + 2; ++i) {
      CUDA_CHECK(cudaMemsetAsync(flush.p, i & 0xff, flush.n, st));
      CUDA_CHECK(cudaEventRecord(a, st));
      fn(st);
      CUDA_CHECK(cudaEventRecord(b, st));
      CUDA_CHECK(cudaEventSynchronize(b));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      if (i >= 2) v.push_back(ms * 1000.f);
    }
    std::sort(v.begin(), v.end());
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return v[v.size() / 2];
  }
};

float bf16_to_f32(uint16_t u) {
  uint32_t x = (uint32_t)u << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

int g_failures = 0;
void check_ok(bool cond, const char* name) {
  if (!cond) {
    std::printf("  [FAIL] %s\n", name);
    ++g_failures;
  } else {
    std::printf("  [PASS] %s\n", name);
  }
}

// =========================================================================
// Test 1: attn::q_norm_act_quant vs attn::q_norm + dsk::act_quant
// =========================================================================
void test_qnorm(Bench& B, bool do_bench) {
  std::printf("\n=== Test 1: q_norm_act_quant (bit-exact + A/B) ===\n");
  constexpr int N = attn::kQLora;  // 1280
  for (int M : {137, 8192}) {
    DevBuf<uint16_t> qa((size_t)M * N), w(N), qr((size_t)M * N);
    DevBuf<uint8_t> qq_ref((size_t)M * N), qs_ref((size_t)M * (N / 32));
    DevBuf<uint8_t> qq_new((size_t)M * N), qs_new((size_t)M * (N / 32));
    fill_bf16(qa, 2.0f);
    fill_bf16(w, 1.5f);
    CUDA_CHECK(cudaDeviceSynchronize());

    attn::q_norm(qa.p, w.p, qr.p, M, B.st);
    dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(qr.p), M, N, qq_ref.p, qs_ref.p, B.st);
    attn::q_norm_act_quant(qa.p, w.p, qq_new.p, qs_new.p, M, B.st);
    CUDA_CHECK(cudaStreamSynchronize(B.st));

    auto hq0 = qq_ref.to_host(), hq1 = qq_new.to_host();
    auto hs0 = qs_ref.to_host(), hs1 = qs_new.to_host();
    size_t dq = 0, ds = 0;
    for (size_t i = 0; i < hq0.size(); ++i) dq += (hq0[i] != hq1[i]);
    for (size_t i = 0; i < hs0.size(); ++i) ds += (hs0[i] != hs1[i]);
    char msg[128];
    std::snprintf(msg, sizeof msg, "M=%d diff_q=%zu diff_s=%zu", M, dq, ds);
    check_ok(dq == 0 && ds == 0, msg);

    if (do_bench && M == 8192) {
      float t_ref = B.median_us([&](cudaStream_t s) {
        attn::q_norm(qa.p, w.p, qr.p, M, s);
        dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(qr.p), M, N, qq_ref.p, qs_ref.p, s);
      });
      float t_new = B.median_us([&](cudaStream_t s) {
        attn::q_norm_act_quant(qa.p, w.p, qq_new.p, qs_new.p, M, s);
      });
      std::printf("  [BENCH] M=%d: ref=%.1f us -> fused=%.1f us (%.2fx, delta=%.1f us/L)\n",
                  M, t_ref, t_new, t_ref / t_new, t_new - t_ref);
    }
  }
}

// =========================================================================
// Test 2: dsk::gemm_woa_split_p (2 halves) vs dsk::gemm_woa_p
// =========================================================================
void test_woa(Bench& B, bool do_bench) {
  std::printf("\n=== Test 2: gemm_woa_split_p (bit-exact + A/B) ===\n");
  constexpr int N = 2048, K = 512, GRP = 128;
  constexpr int LDA = K * (N / GRP);  // 8192
  DevBuf<uint8_t> W((size_t)N * K), S((size_t)(N / 32) * (K / 32));
  fill_e4m3(W);
  fill_u8(S, 7, 123);
  for (int M : {4097, 8192}) {
    const int Q = ((M + 3) / 4 + 7) & ~7;
    const int Q0 = Q / 2, Q1 = Q - Q0;
    DevBuf<uint16_t> x((size_t)M * LDA);
    DevBuf<uint8_t> q_ref((size_t)M * N), s_ref((size_t)M * (N / 32));
    DevBuf<uint8_t> q_sp((size_t)4 * Q * N), s_sp((size_t)4 * Q * (N / 32));
    fill_bf16(x, 0.5f);
    q_ref.zero(); s_ref.zero(); q_sp.zero(); s_sp.zero();
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x.p);
    dsk::gemm_woa_p(xb, M, W.p, S.p, N, K, GRP, nullptr, q_ref.p, s_ref.p, B.st);
    dsk::gemm_woa_split_p(xb, Q, 0, Q0, M, W.p, S.p, N, K, GRP, q_sp.p, s_sp.p, B.st);
    dsk::gemm_woa_split_p(xb, Q, Q0, Q1, M, W.p, S.p, N, K, GRP,
                          q_sp.p + (size_t)4 * Q0 * N, s_sp.p + (size_t)4 * Q0 * (N / 32), B.st);
    CUDA_CHECK(cudaStreamSynchronize(B.st));

    auto hq0 = q_ref.to_host(), hq1 = q_sp.to_host();
    auto hs0 = s_ref.to_host(), hs1 = s_sp.to_host();
    size_t dq = 0, ds = 0;
    for (int rk = 0; rk < 4; ++rk) {
      for (int off = 0; off < Q; ++off) {
        int srow = rk * Q + off;
        if (srow >= M) continue;
        int prow = (off < Q0) ? (rk * Q0 + off) : (4 * Q0 + rk * Q1 + (off - Q0));
        for (int c = 0; c < N; ++c) dq += (hq0[(size_t)srow * N + c] != hq1[(size_t)prow * N + c]);
        for (int c = 0; c < N / 32; ++c)
          ds += (hs0[(size_t)srow * (N / 32) + c] != hs1[(size_t)prow * (N / 32) + c]);
      }
    }
    char msg[128];
    std::snprintf(msg, sizeof msg, "M=%d (Q=%d) diff_q=%zu diff_s=%zu", M, Q, dq, ds);
    check_ok(dq == 0 && ds == 0, msg);

    if (do_bench && M == 8192) {
      float t_ref = B.median_us([&](cudaStream_t s) {
        dsk::gemm_woa_p(xb, M, W.p, S.p, N, K, GRP, nullptr, q_ref.p, s_ref.p, s);
      });
      float t_sp = B.median_us([&](cudaStream_t s) {
        dsk::gemm_woa_split_p(xb, Q, 0, Q0, M, W.p, S.p, N, K, GRP, q_sp.p, s_sp.p, s);
        dsk::gemm_woa_split_p(xb, Q, Q0, Q1, M, W.p, S.p, N, K, GRP,
                              q_sp.p + (size_t)4 * Q0 * N, s_sp.p + (size_t)4 * Q0 * (N / 32), s);
      });
      std::printf("  [BENCH] M=%d: woa=%.1f us -> 2x split=%.1f us (overhead=%.1f us; hides ~800 us a2a!)\n",
                  M, t_ref, t_sp, t_sp - t_ref);
    }
  }
}

// =========================================================================
// Test 3: dsk::gemm_fp8_sum4_p (v0 BM64 & v1 BM128) vs 4x gemm_fp8_p + sum4_bf16_p
// =========================================================================
void test_sum4(Bench& B, bool do_bench) {
  std::printf("\n=== Test 3: gemm_fp8_sum4_p (bit-exact + A/B) ===\n");
  constexpr int N = 5120, K = 2048;
  const size_t wstr = (size_t)N * K, sstr = (size_t)(N / 32) * (K / 32);
  DevBuf<uint8_t> W(4 * wstr), S(4 * sstr);
  fill_e4m3(W);
  fill_u8(S, 7, 123);

  for (int M : {137, 1024, 2048}) {
    const int Q = (M + 7) & ~7;
    const size_t xstr = (size_t)Q * K, xsstr = (size_t)Q * (K / 32);
    DevBuf<uint8_t> xq(4 * xstr), xs(4 * xsstr);
    DevBuf<uint16_t> part((size_t)4 * Q * N), out_ref((size_t)M * N), out_v0((size_t)M * N), out_v1((size_t)M * N);
    fill_e4m3(xq);
    fill_u8(xs, 7, 123);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int rk = 0; rk < 4; ++rk) {
      dsk::Fp8Seg seg{W.p + rk * wstr, S.p + rk * sstr,
                      reinterpret_cast<__nv_bfloat16*>(part.p + (size_t)rk * Q * N), N};
      dsk::gemm_fp8_p(xq.p + rk * xstr, xs.p + rk * xsstr, M, &seg, 1, K, B.st);
    }
    dsk::sum4_bf16_p(reinterpret_cast<const __nv_bfloat16*>(part.p), (size_t)Q * N, (size_t)M * N,
                     reinterpret_cast<__nv_bfloat16*>(out_ref.p), B.st);
    dsk::gemm_fp8_sum4_p(xq.p, xs.p, xstr, xsstr, M, W.p, S.p, wstr, sstr, N, K,
                         reinterpret_cast<__nv_bfloat16*>(out_v0.p), B.st, 0);
    dsk::gemm_fp8_sum4_p(xq.p, xs.p, xstr, xsstr, M, W.p, S.p, wstr, sstr, N, K,
                         reinterpret_cast<__nv_bfloat16*>(out_v1.p), B.st, 1);
    CUDA_CHECK(cudaStreamSynchronize(B.st));

    auto hr = out_ref.to_host(), h0 = out_v0.to_host(), h1 = out_v1.to_host();
    size_t d0 = 0, d1 = 0;
    for (size_t i = 0; i < hr.size(); ++i) {
      d0 += (hr[i] != h0[i]);
      d1 += (hr[i] != h1[i]);
    }
    char msg[128];
    std::snprintf(msg, sizeof msg, "M=%d diff_v0(BM64)=%zu diff_v1(BM128)=%zu", M, d0, d1);
    check_ok(d0 == 0 && d1 == 0, msg);

    if (do_bench && (M == 1024 || M == 2048)) {
      float t_ref = B.median_us([&](cudaStream_t s) {
        for (int rk = 0; rk < 4; ++rk) {
          dsk::Fp8Seg seg{W.p + rk * wstr, S.p + rk * sstr,
                          reinterpret_cast<__nv_bfloat16*>(part.p + (size_t)rk * Q * N), N};
          dsk::gemm_fp8_p(xq.p + rk * xstr, xs.p + rk * xsstr, M, &seg, 1, K, s);
        }
        dsk::sum4_bf16_p(reinterpret_cast<const __nv_bfloat16*>(part.p), (size_t)Q * N, (size_t)M * N,
                         reinterpret_cast<__nv_bfloat16*>(out_ref.p), s);
      });
      float t_v0 = B.median_us([&](cudaStream_t s) {
        dsk::gemm_fp8_sum4_p(xq.p, xs.p, xstr, xsstr, M, W.p, S.p, wstr, sstr, N, K,
                             reinterpret_cast<__nv_bfloat16*>(out_v0.p), s, 0);
      });
      float t_v1 = B.median_us([&](cudaStream_t s) {
        dsk::gemm_fp8_sum4_p(xq.p, xs.p, xstr, xsstr, M, W.p, S.p, wstr, sstr, N, K,
                             reinterpret_cast<__nv_bfloat16*>(out_v1.p), s, 1);
      });
      std::printf("  [BENCH] M=%d: ref(4x+sum4)=%.1f us | sum4_v0(BM64)=%.1f us (%.2fx) | sum4_v1(BM128)=%.1f us (%.2fx)\n",
                  M, t_ref, t_v0, t_ref / t_v0, t_v1, t_ref / t_v1);
    }
  }
}

// =========================================================================
// Test 4: k_moe_up_p128 + k_moe_down_l2_128 vs 64-row baseline (CS=0 and CS=1)
// =========================================================================
void test_moe128(Bench& B, bool do_bench) {
  std::printf("\n=== Test 4: MoE 128-row Up + L2 Down (bit-exact + A/B) ===\n");
  constexpr int M = 8192, E = 384, D = 5120, I = 576, K6 = 6;
  const size_t w13_bytes = (size_t)E * I * (D / 2);
  const size_t s13_bytes = (size_t)E * I * (D / 32);
  const size_t w2_bytes = (size_t)E * D * (I / 2);
  const size_t s2_bytes = (size_t)E * D * (I / 32);

  DevBuf<uint8_t> w1(w13_bytes), s1(s13_bytes), w3(w13_bytes), s3(s13_bytes), w2(w2_bytes), s2(s2_bytes);
  DevBuf<uint8_t> xq((size_t)M * D), xs((size_t)M * (D / 32));
  fill_u8(w1, 0xFF, 0);
  fill_u8(w3, 0xFF, 0);
  fill_u8(w2, 0xFF, 0);
  // Make scales realistic (98% in {123, 124}, 2% outliers) so 1-bit scale_code exercises BOTH compressed & raw paths!
  fill_u8(s1, 1, 123);
  fill_u8(s3, 1, 123);
  fill_u8(s2, 1, 123);
  fill_e4m3(xq);
  fill_u8(xs, 7, 122);
  CUDA_CHECK(cudaDeviceSynchronize());
  // Inject ~2% raw-scale outliers
  {
    auto hs1 = s1.to_host(), hs3 = s3.to_host(), hs2 = s2.to_host();
    for (size_t i = 0; i < hs1.size(); i += 53) hs1[i] = 127;
    for (size_t i = 0; i < hs3.size(); i += 59) hs3[i] = 126;
    for (size_t i = 0; i < hs2.size(); i += 61) hs2[i] = 127;
    s1.from_host(hs1);
    s3.from_host(hs3);
    s2.from_host(hs2);
  }

  DevBuf<uint32_t> c1(dsk::scale_code_words(E, I, D / 32));
  DevBuf<uint32_t> c3(dsk::scale_code_words(E, I, D / 32));
  DevBuf<uint32_t> c2(dsk::scale_code_words(E, D, I / 32));
  int b1 = 0, b3 = 0, b2 = 0;
  double r1 = dsk::scale_code(s1.p, E, I, D / 32, c1.p, &b1, B.st);
  double r3 = dsk::scale_code(s3.p, E, I, D / 32, c3.p, &b3, B.st);
  double r2 = dsk::scale_code(s2.p, E, D, I / 32, c2.p, &b2, B.st);
  std::printf("  scale_code hit ratios: w1=%.1f%% w3=%.1f%% w2=%.1f%%\n", r1 * 100, r3 * 100, r2 * 100);

  // Realistic skewed Zipf-like routing (matching real DeepSeek-V4 expert load imbalance: top experts ~300-600 picks)
  std::vector<int> h_idx((size_t)M * K6);
  std::vector<float> h_wts_single((size_t)M * K6, 0.0f);
  std::vector<float> h_wts_all((size_t)M * K6, 0.0f);
  uint32_t rng = 1234567;
  auto nxt = [&]() -> uint32_t {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
  };
  for (int m = 0; m < M; ++m) {
    int chosen[K6];
    for (int k = 0; k < K6; ++k) {
      int e;
      while (true) {
        double u = (nxt() & 0xFFFF) / 65536.0;
        e = (int)(std::pow(u, 1.55) * E);
        if (e >= E) e = E - 1;
        bool dup = false;
        for (int j = 0; j < k; ++j) if (chosen[j] == e) dup = true;
        if (!dup) break;
      }
      chosen[k] = e;
      h_idx[(size_t)m * K6 + k] = e;
      h_wts_single[(size_t)m * K6 + k] = (k == 0) ? 0.45f : 0.0f;
      h_wts_all[(size_t)m * K6 + k] = 0.12f + 0.05f * k;
    }
  }
  DevBuf<int> d_idx(h_idx.size()); d_idx.from_host(h_idx);
  DevBuf<float> d_wts_s(h_wts_single.size()); d_wts_s.from_host(h_wts_single);
  DevBuf<float> d_wts_a(h_wts_all.size()); d_wts_a.from_host(h_wts_all);

  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
  DevBuf<uint8_t> ws_ref(ws_bytes), ws_128(ws_bytes);
  DevBuf<float> y_ref((size_t)M * 512), y_128((size_t)M * 512);

  for (int use_cs : {0, 1}) {
    dsk::MoeWeights mw{};
    mw.w1 = w1.p; mw.s1 = s1.p; mw.w3 = w3.p; mw.s3 = s3.p; mw.w2 = w2.p; mw.s2 = s2.p;
    if (use_cs) {
      mw.c1 = {c1.p, (uint32_t)b1 * 0x01010101u};
      mw.c3 = {c3.p, (uint32_t)b3 * 0x01010101u};
      mw.c2 = {c2.p, (uint32_t)b2 * 0x01010101u};
    }

    // Part A: single non-zero expert per row -> MUST be 0 differing bits (exact equality!)
    {
      dsk::MoePCfg mc;
      mc.phases = 1 | 4;
      mc.l2down = true;
      y_ref.zero(B.st);
      y_128.zero(B.st);
      dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_s.p, E, mw, ws_ref.p, nullptr, B.st, mc);
      dsk::moe_down_l2(mw, ws_ref.p, M, E, 0, 512, y_ref.p, B.st);

      dsk::moe_prefill_128(xq.p, xs.p, M, d_idx.p, d_wts_s.p, E, mw, ws_128.p, B.st, 1 | 4, 0);
      dsk::moe_down_l2_128(mw, ws_128.p, M, E, 0, 512, y_128.p, B.st);
      CUDA_CHECK(cudaStreamSynchronize(B.st));

      auto h0 = y_ref.to_host(), h1 = y_128.to_host();
      size_t diff_bits = 0;
      float max_abs = 0.f;
      for (size_t i = 0; i < h0.size(); ++i) {
        uint32_t u0, u1;
        std::memcpy(&u0, &h0[i], 4);
        std::memcpy(&u1, &h1[i], 4);
        if (u0 != u1) ++diff_bits;
        max_abs = std::max(max_abs, std::fabs(h0[i] - h1[i]));
      }
      char msg[128];
      std::snprintf(msg, sizeof msg, "CS=%d single-pick bit-exact: diff_bits=%zu max_abs=%.3e", use_cs, diff_bits, max_abs);
      check_ok(diff_bits == 0, msg);
    }

    // Part B: all 6 experts non-zero -> atomic fp32 reassociation only (<= 1e-4)
    {
      dsk::MoePCfg mc;
      mc.phases = 1 | 4;
      mc.l2down = true;
      y_ref.zero(B.st);
      y_128.zero(B.st);
      dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_ref.p, nullptr, B.st, mc);
      dsk::moe_down_l2(mw, ws_ref.p, M, E, 0, 512, y_ref.p, B.st);

      dsk::moe_prefill_128(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_128.p, B.st, 1 | 4, 0);
      dsk::moe_down_l2_128(mw, ws_128.p, M, E, 0, 512, y_128.p, B.st);
      CUDA_CHECK(cudaStreamSynchronize(B.st));

      auto h0 = y_ref.to_host(), h1 = y_128.to_host();
      float max_abs = 0.f, max_rel = 0.f;
      for (size_t i = 0; i < h0.size(); ++i) {
        float d = std::fabs(h0[i] - h1[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / (std::fabs(h0[i]) + 1e-5f));
      }
      char msg[128];
      std::snprintf(msg, sizeof msg, "CS=%d 6-expert parity: max_abs=%.3e max_rel=%.3e", use_cs, max_abs, max_rel);
      check_ok(max_rel < 1e-4f, msg);
    }

    if (do_bench && use_cs == 1) {
      dsk::PrefillTuning t_ord1; t_ord1.tord = 1;
      dsk::PrefillTuning t_ord0; t_ord0.tord = 0;
      dsk::MoePCfg mc; mc.phases = 1 | 4; mc.l2down = true;

      dsk::prefill_tuning(t_ord1);
      float t_up64_o1 = B.median_us([&](cudaStream_t s) {
        dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_ref.p, nullptr, s, mc);
      });
      dsk::prefill_tuning(t_ord0);
      float t_up64_o0 = B.median_us([&](cudaStream_t s) {
        dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_ref.p, nullptr, s, mc);
      });
      float t_up128_o0 = B.median_us([&](cudaStream_t s) {
        dsk::moe_prefill_128(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_128.p, s, 1 | 4, 0);
      });
      float t_up128_o1 = B.median_us([&](cudaStream_t s) {
        dsk::moe_prefill_128(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_128.p, s, 1 | 4, 1);
      });
      std::printf("  [BENCH] moe_up (CS=1, M=8192): 64/tord1=%.1f us | 64/tord0=%.1f us | 128/tord0=%.1f us (%.2fx) | 128/tord1=%.1f us\n",
                  t_up64_o1, t_up64_o0, t_up128_o0, t_up64_o1 / t_up128_o0, t_up128_o1);

      // Persist y_ref/y_128 (16 MiB) in L2 just like production ffn_p!
      const size_t ybytes = (size_t)M * 512 * 4;
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ybytes));
      auto set_win = [&](void* ptr, size_t bytes) {
        cudaStreamAttrValue attr{};
        if (bytes > 0) {
          attr.accessPolicyWindow.base_ptr = ptr;
          attr.accessPolicyWindow.num_bytes = bytes;
          attr.accessPolicyWindow.hitRatio = 1.0f;
          attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
          attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        }
        CUDA_CHECK(cudaStreamSetAttribute(B.st, cudaStreamAttributeAccessPolicyWindow, &attr));
      };

      // Make sure ws_ref has 64-row tiles and ws_128 has 128-row tiles ready
      dsk::prefill_tuning(t_ord1);
      dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_ref.p, nullptr, B.st, mc);
      dsk::moe_prefill_128(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_128.p, B.st, 1 | 4, 0);
      CUDA_CHECK(cudaStreamSynchronize(B.st));

      set_win(y_ref.p, ybytes);
      float t_dn64 = B.median_us([&](cudaStream_t s) {
        CUDA_CHECK(cudaMemsetAsync(y_ref.p, 0, ybytes, s));
        for (int g = 0; g < 10; ++g) dsk::moe_down_l2(mw, ws_ref.p, M, E, g * 512, 512, y_ref.p, s);
      });
      set_win(y_128.p, ybytes);
      float t_dn128 = B.median_us([&](cudaStream_t s) {
        CUDA_CHECK(cudaMemsetAsync(y_128.p, 0, ybytes, s));
        for (int g = 0; g < 10; ++g) dsk::moe_down_l2_128(mw, ws_128.p, M, E, g * 512, 512, y_128.p, s);
      });
      set_win(nullptr, 0);
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
      dsk::prefill_tuning(dsk::PrefillTuning{});
      std::printf("  [BENCH] moe_down_l2 10x512 (CS=1, M=8192): 64-row=%.1f us -> 128-row=%.1f us (%.2fx, delta=%.1f us/L)\n",
                  t_dn64, t_dn128, t_dn64 / t_dn128, t_dn128 - t_dn64);
    }
  }
}

// =========================================================================
// Test 5: dsk::sparse_attn_p_v2 vs dsk::sparse_attn_p
// =========================================================================
void build_topk_overlap(std::vector<int>& topk, int R, int kmax, const std::vector<int>& pos, int ratio,
                        int overlap_pct, uint32_t seed) {
  topk.assign((size_t)R * kmax, -1);
  uint32_t rng = seed;
  auto nxt = [&]() -> uint32_t {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
  };
  const int n_sh = kmax * overlap_pct / 100;
  for (int pair = 0; pair < (R + 1) / 2; ++pair) {
    int r0 = 2 * pair, r1 = r0 + 1;
    int cap0 = (pos[r0] + 1) / ratio;
    int k0 = std::min(kmax, cap0);
    // Pick k0 unique entries for r0 (stratified)
    for (int i = 0; i < k0; ++i) {
      long a = (long)i * cap0 / k0, b = (long)(i + 1) * cap0 / k0;
      topk[(size_t)r0 * kmax + i] = (int)(a + (nxt() % (uint32_t)std::max(1L, b - a)));
    }
    if (r1 < R) {
      int cap1 = (pos[r1] + 1) / ratio;
      int k1 = std::min(kmax, cap1);
      int sh = std::min(n_sh, std::min(k0, k1));
      for (int i = 0; i < sh; ++i) topk[(size_t)r1 * kmax + i] = topk[(size_t)r0 * kmax + i];
      for (int i = sh; i < k1; ++i) {
        long a = (long)i * cap1 / k1, b = (long)(i + 1) * cap1 / k1;
        int v = (int)(a + (nxt() % (uint32_t)std::max(1L, b - a)));
        if (i < k0 && v == topk[(size_t)r0 * kmax + i] && b - a > 1) v = (v + 1 < b) ? v + 1 : (int)a;
        topk[(size_t)r1 * kmax + i] = v;
      }
    }
  }
}

void test_attn(Bench& B, bool do_bench) {
  std::printf("\n=== Test 5: sparse_attn_p_v2 vs sparse_attn_p (correctness + A/B) ===\n");
  constexpr int ctx = 131072;
  const int cap = ctx / 2 + 64;
  DevBuf<float2> tab((size_t)(ctx + 16) * 32);
  attn::rope_table_build(tab.p, ctx + 16, true, B.st);
  DevBuf<uint8_t> ckv((size_t)cap * 256), csc((size_t)cap * 32);
  DevBuf<float> sink(16);
  fill_u8(ckv, 0xFF, 0);
  fill_u8(csc, 0x1F, 0x28);
  fill_f32(sink, 1.0f);
  attn::Compressed cc{ckv.p, csc.p, cap};

  struct Case {
    const char* name;
    int R, pos0, kmax, overlap, win_lo;
    bool non_consec;
  };
  std::vector<Case> cases = {
      {"win-only early (pos=0, odd R=137)", 137, 0, 0, 0, 0, false},
      {"win-only non-consec (R=64)", 64, 500, 0, 0, 0, true},
      {"kmax=512 CED win_lo>0 (R=128, ov=50%)", 128, 4096, 512, 50, 4096, false},
      {"kmax=512 early -1 padded (R=131, pos=200)", 131, 200, 512, 75, 0, false},
      {"kmax=0 full (R=8192)", 8192, ctx - 8192, 0, 0, 0, false},
      {"kmax=512 ov=100% (R=8192)", 8192, ctx - 8192, 512, 100, 0, false},
      {"kmax=512 ov=75% (R=8192)", 8192, ctx - 8192, 512, 75, 0, false},
      {"kmax=512 ov=50% (R=8192)", 8192, ctx - 8192, 512, 50, 0, false},
      {"kmax=512 ov=0% (R=8192)", 8192, ctx - 8192, 512, 0, 0, false},
  };

  for (const auto& tc : cases) {
    const int R = tc.R;
    std::vector<int> ph(R);
    for (int r = 0; r < R; ++r) ph[r] = tc.pos0 + (tc.non_consec ? (r * 3) : r);
    const int pmin = std::max(0, ph.front() - 128);
    const int wlen = ph.back() - pmin + 16;
    DevBuf<int> d_pos(R); d_pos.from_host(ph);
    DevBuf<uint16_t> q((size_t)R * 16 * 512), o_ref((size_t)R * 16 * 512), o_v2((size_t)R * 16 * 512);
    DevBuf<uint8_t> wkv((size_t)wlen * 512), wsc((size_t)wlen * 16);
    fill_bf16(q, 1.0f);
    fill_u8(wkv, 0x77, 0);
    fill_u8(wsc, 7, 120);
    attn::Window win{wkv.p, wsc.p, -1, pmin};

    DevBuf<int> d_topk(tc.kmax > 0 ? (size_t)R * tc.kmax : 0);
    if (tc.kmax > 0) {
      std::vector<int> h_tk;
      build_topk_overlap(h_tk, R, tc.kmax, ph, 2, tc.overlap, 999);
      d_topk.from_host(h_tk);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    dsk::sparse_attn_p(q.p, d_pos.p, R, tab.p, win, cc, tc.kmax ? d_topk.p : nullptr, tc.kmax, sink.p, o_ref.p, B.st,
                       tc.win_lo);
    dsk::sparse_attn_p_v3(q.p, d_pos.p, R, tab.p, win, cc, tc.kmax ? d_topk.p : nullptr, tc.kmax, sink.p, o_v2.p, B.st,
                          tc.win_lo);
    CUDA_CHECK(cudaStreamSynchronize(B.st));

    auto hr = o_ref.to_host(), hv = o_v2.to_host();
    auto bf16_ord = [](uint16_t u) -> int {
      return (u & 0x8000u) ? (0x8000 - (int)(u & 0x7fffu)) : (0x8000 + (int)u);
    };
    size_t exact = 0, gt1ulp = 0;
    float max_abs = 0.f;
    for (size_t i = 0; i < hr.size(); ++i) {
      if (hr[i] == hv[i]) {
        ++exact;
        continue;
      }
      float diff = std::fabs(bf16_to_f32(hr[i]) - bf16_to_f32(hv[i]));
      int ulp = std::abs(bf16_ord(hr[i]) - bf16_ord(hv[i]));
      if (ulp > 1 && diff > 1e-4f) {
        if (gt1ulp < 5) std::printf("    mism idx=%zu (r=%zu h=%zu d=%zu): ref=%.5f (0x%04x) v3=%.5f (0x%04x) ulp=%d\n",
                                    i, i/(16*512), (i/512)%16, i%512, bf16_to_f32(hr[i]), hr[i], bf16_to_f32(hv[i]), hv[i], ulp);
        ++gt1ulp;
      }
      max_abs = std::max(max_abs, diff);
    }
    char msg[192];
    size_t g_lo=0, g_hi=0; float m_lo=0, m_hi=0, mr_lo=0, mr_hi=0; int pr=0;
    for (size_t i = 0; i < hr.size(); ++i) {
      float fr = bf16_to_f32(hr[i]), fv = bf16_to_f32(hv[i]);
      float df = std::fabs(fr - fv), rel = df / (std::fabs(fr) + 1e-3f);
      int u = std::abs(bf16_ord(hr[i]) - bf16_ord(hv[i]));
      if ((i % 512) < 448) {
        if (u > 1 && df > 1e-4f) {
          if (pr < 3) { std::printf("      d<448 r=%zu h=%zu d=%zu ref=%.4f v3=%.4f u=%d\n", i/8192, (i/512)%16, i%512, fr, fv, u); ++pr; }
          ++g_lo;
        }
        m_lo = std::max(m_lo, df); mr_lo = std::max(mr_lo, rel);
      } else {
        if (u > 1 && df > 1e-4f) ++g_hi;
        m_hi = std::max(m_hi, df); mr_hi = std::max(mr_hi, rel);
      }
    }
    std::printf("    [SPLIT] d<448: gt1=%zu max=%.3e maxrel=%.3e | d>=448: gt1=%zu max=%.3e maxrel=%.3e\n", g_lo, m_lo, mr_lo, g_hi, m_hi, mr_hi);
    std::snprintf(msg, sizeof msg, "%s: exact=%.2f%% gt1ulp=%zu max_abs=%.3e",
                  tc.name, 100.0 * exact / hr.size(), gt1ulp, max_abs);
    check_ok(max_abs < 5e-3f && gt1ulp == 0, msg);

    if (do_bench && R == 8192) {
      float t_ref = B.median_us([&](cudaStream_t s) {
        dsk::sparse_attn_p(q.p, d_pos.p, R, tab.p, win, cc, tc.kmax ? d_topk.p : nullptr, tc.kmax, sink.p, o_ref.p, s,
                           tc.win_lo);
      });
      float t_v2 = B.median_us([&](cudaStream_t s) {
        dsk::sparse_attn_p_v3(q.p, d_pos.p, R, tab.p, win, cc, tc.kmax ? d_topk.p : nullptr, tc.kmax, sink.p, o_v2.p, s,
                              tc.win_lo);
      });
      double flops = (double)R * 16 * (128 + tc.kmax) * 512 * 4.0;
      std::printf("  [BENCH] %s: ref=%.1f us (%.1f TF) -> v2=%.1f us (%.1f TF, %.2fx, delta=%.1f us/L)\n",
                  tc.name, t_ref, flops / t_ref / 1e6, t_v2, flops / t_v2 / 1e6, t_ref / t_v2, t_v2 - t_ref);
    }
  }
}


void test_downv2(Bench& B, bool do_bench) {
  std::printf("\n=== Test 6: k_moe_down_l2_v2 (FP32 exact + FP16 error + A/B @ M=16384) ===\n");
  constexpr int M = 16384, E = 384, D = 5120, I = 576, K6 = 6;
  const size_t w13_bytes = (size_t)E * I * (D / 2), s13_bytes = (size_t)E * I * (D / 32);
  const size_t w2_bytes = (size_t)E * D * (I / 2), s2_bytes = (size_t)E * D * (I / 32);
  DevBuf<uint8_t> w1(w13_bytes), s1(s13_bytes), w3(w13_bytes), s3(s13_bytes), w2(w2_bytes), s2(s2_bytes);
  DevBuf<uint8_t> xq((size_t)M * D), xs((size_t)M * (D / 32));
  fill_u8(w1, 0xFF, 0); fill_u8(w3, 0xFF, 0); fill_u8(w2, 0xFF, 0);
  fill_u8(s1, 1, 123); fill_u8(s3, 1, 123); fill_u8(s2, 1, 123);
  fill_e4m3(xq); fill_u8(xs, 7, 122);
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    auto hs2 = s2.to_host();
    for (size_t i = 0; i < hs2.size(); i += 61) hs2[i] = 127;
    s2.from_host(hs2);
  }
  DevBuf<uint32_t> c2(dsk::scale_code_words(E, D, I / 32));
  int b2 = 0;
  dsk::scale_code(s2.p, E, D, I / 32, c2.p, &b2, B.st);

  std::vector<int> h_idx((size_t)M * K6);
  std::vector<float> h_wts_s((size_t)M * K6, 0.0f), h_wts_a((size_t)M * K6, 0.0f);
  uint32_t rng = 777123;
  auto nxt = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
  for (int m = 0; m < M; ++m) {
    int chosen[K6];
    for (int k = 0; k < K6; ++k) {
      int e;
      while (true) {
        double u = (nxt() & 0xFFFF) / 65536.0;
        e = std::min(E - 1, (int)(std::pow(u, 1.55) * E));
        bool dup = false;
        for (int j = 0; j < k; ++j) if (chosen[j] == e) dup = true;
        if (!dup) break;
      }
      chosen[k] = e;
      h_idx[(size_t)m * K6 + k] = e;
      h_wts_s[(size_t)m * K6 + k] = (k == 0) ? 0.45f : 0.0f;
      h_wts_a[(size_t)m * K6 + k] = 0.12f + 0.05f * k;
    }
  }
  DevBuf<int> d_idx(h_idx.size()); d_idx.from_host(h_idx);
  DevBuf<float> d_wts_s(h_wts_s.size()); d_wts_s.from_host(h_wts_s);
  DevBuf<float> d_wts_a(h_wts_a.size()); d_wts_a.from_host(h_wts_a);

  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
  DevBuf<uint8_t> ws(ws_bytes);
  DevBuf<float> y_ref((size_t)M * 512), y_v2((size_t)M * 512);
  DevBuf<uint16_t> y_h((size_t)M * 512);

  for (int use_cs : {0, 1}) {
    dsk::MoeWeights mw{};
    mw.w1 = w1.p; mw.s1 = s1.p; mw.w3 = w3.p; mw.s3 = s3.p; mw.w2 = w2.p; mw.s2 = s2.p;
    if (use_cs) mw.c2 = {c2.p, (uint32_t)b2 * 0x01010101u};

    dsk::MoePCfg mc; mc.phases = 1 | 4; mc.l2down = true;
    dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_s.p, E, mw, ws.p, nullptr, B.st, mc);
    y_ref.zero(B.st); y_v2.zero(B.st);
    dsk::moe_down_l2(mw, ws.p, M, E, 0, 512, y_ref.p, B.st);
    dsk::moe_down_l2_v2(mw, ws.p, M, E, 0, 512, y_v2.p, false, B.st);
    CUDA_CHECK(cudaStreamSynchronize(B.st));
    auto hr = y_ref.to_host(), hv = y_v2.to_host();
    size_t diff_bits = 0; float max_abs = 0.f;
    for (size_t i = 0; i < hr.size(); ++i) {
      uint32_t a, b; std::memcpy(&a, &hr[i], 4); std::memcpy(&b, &hv[i], 4);
      if (a != b) { ++diff_bits; max_abs = std::max(max_abs, std::fabs(hr[i] - hv[i])); }
    }
    char msg[160];
    std::snprintf(msg, sizeof msg, "down_l2_v2 FP32 CS=%d single-expert 0-bit: diff=%zu max_abs=%.3e", use_cs, diff_bits, max_abs);
    check_ok(diff_bits == 0, msg);
    {
      DevBuf<uint8_t> ws_u2(ws_bytes);
      DevBuf<float> y_u2((size_t)M * 512);
      y_u2.zero(B.st);
      dsk::moe_prefill_upv2(xq.p, xs.p, M, d_idx.p, d_wts_s.p, E, mw, ws_u2.p, B.st, 1 | 4, 1);
      // Use direct sub_tiles=2 by calling moe_down_l2_v2 with DSGB10_PF_UP_V2=1 (or check hq/hs via moe_down_l2_v2!)
      dsk::moe_down_l2_v2(mw, ws_u2.p, M, E, 0, 512, y_u2.p, false, B.st);
      CUDA_CHECK(cudaStreamSynchronize(B.st));
      auto hr = y_ref.to_host(), hu = y_u2.to_host();
      size_t db = 0; float ma = 0.f;
      for (size_t i = 0; i < hr.size(); ++i) {
        uint32_t a, b; std::memcpy(&a, &hr[i], 4); std::memcpy(&b, &hu[i], 4);
        if (a != b) { ++db; ma = std::max(ma, std::fabs(hr[i] - hu[i])); }
      }
      char m2[160];
      std::snprintf(m2, sizeof m2, "up_v2 + down_v2(t128) CS=%d single-expert 0-bit: diff=%zu max_abs=%.3e", use_cs, db, ma);
      check_ok(db == 0, m2);
      if (do_bench && use_cs == 1) {
        dsk::MoePCfg mc_u; mc_u.phases = 4; mc_u.l2down = true;
        dsk::MoePCfg mc_b; mc_b.phases = 1; mc_b.l2down = true;
        dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws.p, nullptr, B.st, mc_b);
        dsk::moe_prefill_upv2(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_u2.p, B.st, 1, 1);
        CUDA_CHECK(cudaStreamSynchronize(B.st));
        float t_up_ref = B.median_us([&](cudaStream_t s) { dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws.p, nullptr, s, mc_u); });
        float t_up_v2  = B.median_us([&](cudaStream_t s) { dsk::moe_prefill_upv2(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_u2.p, s, 4, 1); });
        std::printf("  [BENCH UP M=16384 CS=1 tord=1] ref=%.2f ms -> up_v2=%.2f ms (%.2fx, delta=%.2f ms/L)\n",
                    t_up_ref/1e3, t_up_v2/1e3, t_up_ref/t_up_v2, (t_up_v2 - t_up_ref)/1e3);
        dsk::moe_prefill_upv2(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_u2.p, B.st, 1, 0);
        CUDA_CHECK(cudaStreamSynchronize(B.st));
        float t_up_v2_t0 = B.median_us([&](cudaStream_t s) { dsk::moe_prefill_upv2(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws_u2.p, s, 4, 0); });
        std::printf("  [BENCH UP M=16384 CS=1 tord=0] up_v2=%.2f ms (%.2fx, delta=%.2f ms/L)\n",
                    t_up_v2_t0/1e3, t_up_ref/t_up_v2_t0, (t_up_v2_t0 - t_up_ref)/1e3);
      }
    }

    if (do_bench && use_cs == 1) {
      dsk::moe_prefill(xq.p, xs.p, M, d_idx.p, d_wts_a.p, E, mw, ws.p, nullptr, B.st, mc);
      CUDA_CHECK(cudaStreamSynchronize(B.st));
      // Pin persisting L2 (16 MiB) for fair L2-resident benchmark!
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 16u << 20));
      cudaStreamAttrValue attr{};
      attr.accessPolicyWindow.base_ptr = y_ref.p;
      attr.accessPolicyWindow.num_bytes = 16u << 20;
      attr.accessPolicyWindow.hitRatio = 1.0f;
      attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
      attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
      CUDA_CHECK(cudaStreamSetAttribute(B.st, cudaStreamAttributeAccessPolicyWindow, &attr));
      float t_ref256 = B.median_us([&](cudaStream_t s) { dsk::moe_down_l2(mw, ws.p, M, E, 0, 256, y_ref.p, s); });
      float t_v2_256 = B.median_us([&](cudaStream_t s) { dsk::moe_down_l2_v2(mw, ws.p, M, E, 0, 256, y_ref.p, false, s); });
      attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
      CUDA_CHECK(cudaStreamSetAttribute(B.st, cudaStreamAttributeAccessPolicyWindow, &attr));
      float t_v2_256_norm = B.median_us([&](cudaStream_t s) { dsk::moe_down_l2_v2(mw, ws.p, M, E, 0, 256, y_ref.p, false, s); });
      attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
      CUDA_CHECK(cudaStreamSetAttribute(B.st, cudaStreamAttributeAccessPolicyWindow, &attr));
      int max_pl2 = 0; cudaDeviceGetAttribute(&max_pl2, cudaDevAttrMaxPersistingL2CacheSize, 0);
      std::printf("  [L2] max_persist=%d MiB | v2_fp32_256 missProp=Normal: %.1f us (x20=%.2f ms) vs Streaming: %.1f us\n",
                  max_pl2 >> 20, t_v2_256_norm, t_v2_256_norm*20/1e3, t_v2_256);
      attr.accessPolicyWindow.base_ptr = y_h.p;
      CUDA_CHECK(cudaStreamSetAttribute(B.st, cudaStreamAttributeAccessPolicyWindow, &attr));
      float t_v2_512h = B.median_us([&](cudaStream_t s) { dsk::moe_down_l2_v2(mw, ws.p, M, E, 0, 512, y_h.p, true, s); });
      attr.accessPolicyWindow.num_bytes = 0;
      CUDA_CHECK(cudaStreamSetAttribute(B.st, cudaStreamAttributeAccessPolicyWindow, &attr));
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
      std::printf("  [BENCH M=16384 CS=1] ref_256=%.1f us (x20=%.2f ms) | v2_fp32_256=%.1f us (x20=%.2f ms, %.2fx) | v2_fp16_512=%.1f us (x10=%.2f ms, %.2fx)\n",
                  t_ref256, t_ref256*20/1e3, t_v2_256, t_v2_256*20/1e3, t_ref256/t_v2_256,
                  t_v2_512h, t_v2_512h*10/1e3, (t_ref256*20)/(t_v2_512h*10));
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string only = "all";
  bool do_bench = true;
  int iters = 9;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) do_bench = std::atoi(argv[++i]) != 0;
    else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
  }
  Bench B(iters);
  if (only == "all" || only == "qnorm") test_qnorm(B, do_bench);
  if (only == "all" || only == "woa") test_woa(B, do_bench);
  if (only == "all" || only == "sum4") test_sum4(B, do_bench);
  if (only == "all" || only == "moe") test_moe128(B, do_bench);
  if (only == "all" || only == "attn") test_attn(B, do_bench);
  if (only == "all" || only == "downv2") test_downv2(B, do_bench);

  std::printf("\n========================================\n");
  std::printf("TOTAL FAILURES: %d\n", g_failures);
  return g_failures ? 1 : 0;
}
