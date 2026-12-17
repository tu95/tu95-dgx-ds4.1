// Unit test + microbenchmark for native sm_121a drafter MXFP4/FP8 quantization and gemv_fp8x4_bf16.
// Verifies bit-accurate L3 layout / mma_e4m3_e2m1 indexing against exact CPU dequantized MXFP4 reference
// across M = 1, 5, 7, 15, 16 and checks BF16 L2 -> FP8 L1 router quantization.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

float e4m3_to_f(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b >> 7) ? -v : v;
}

float e2m1_to_f(uint8_t nib) {
  static constexpr float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = lut[nib & 7u];
  return (nib & 8u) ? -v : v;
}

float ue8m0_to_f(uint8_t e) {
  uint32_t u = (uint32_t)e << 23;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint8_t f_to_e4m3(float y) {
  const bool neg = y < 0.f;
  const float a = std::min(448.f, std::fabs(y));
  if (a == 0.f) return neg ? 0x80u : 0u;
  int best = 0;
  float best_d = 1e30f;
  for (int code = 0; code < 127; ++code) {
    const float v = e4m3_to_f((uint8_t)code);
    const float d = std::fabs(a - v);
    if (d < best_d) best_d = d, best = code;
  }
  return (uint8_t)(best | (neg ? 0x80 : 0));
}

uint16_t f_to_bf16_bits(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

float bf16_bits_to_f(uint16_t u) {
  uint32_t w = (uint32_t)u << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

uint32_t rng_next(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

float rng_f(uint32_t& s) { return ((int)(rng_next(s) >> 8) / 8388608.0f) - 1.0f; }

void pack_fp8_l1(const std::vector<uint8_t>& nat, int N, int K, std::vector<uint8_t>& l1) {
  l1.assign((size_t)N * K, 0);
  const int tk = K / 64;
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      const size_t dst = ((size_t)(n / 8) * tk + (k / 64)) * 512 + (size_t)(n & 7) * 64 + (k & 63);
      l1[dst] = nat[(size_t)n * K + k];
    }
}

void unpack_mxfp4_l3(const std::vector<uint8_t>& w4, const std::vector<uint8_t>& s4, int N, int K,
                     std::vector<float>& out) {
  out.assign((size_t)N * K, 0.f);
  const int P = K / 64;
  for (int n = 0; n < N; ++n) {
    const int n16 = n >> 4, g = n & 7, nh = (n >> 3) & 1;
    for (int k = 0; k < K; ++k) {
      const int p = k >> 6, kh = (k >> 5) & 1, t = (k & 31) >> 3;
      const int lane = g * 4 + t;
      const int word = nh * 2 + kh;
      const uint8_t b = w4[((size_t)n16 * P + p) * 512 + lane * 16 + word * 4 + ((k & 7) >> 1)];
      const uint8_t nib = (k & 1) ? (b >> 4) : (b & 0xFu);
      const float sc = ue8m0_to_f(s4[((size_t)n16 * P + p) * 32 + g * 4 + word]);
      out[(size_t)n * K + k] = e2m1_to_f(nib) * sc;
    }
  }
}

void pack_bf16_l2(const std::vector<uint16_t>& nat, int N, int K, std::vector<uint8_t>& l2) {
  l2.assign((size_t)N * K * 2, 0);
  const int tk = (2 * K) / 64;
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      const int kb = k * 2;
      const size_t dst = ((size_t)(n / 8) * tk + (kb / 64)) * 512 + (size_t)(n & 7) * 64 + (kb & 63);
      l2[dst] = (uint8_t)(nat[(size_t)n * K + k] & 0xFFu);
      l2[dst + 1] = (uint8_t)(nat[(size_t)n * K + k] >> 8);
    }
  }
}

void test_fp4_shape(int N, int K, dsk::GemvCfg cfg4, dsk::GemvCfg cfg8, const int* Ms, int nM) {
  uint32_t seed = (uint32_t)(N * 31 + K * 17 + 1);
  std::vector<uint8_t> w8_nat((size_t)N * K);
  std::vector<uint8_t> s8((size_t)(N / 32) * (K / 32));
  for (auto& e : s8) e = (uint8_t)(124 + (rng_next(seed) % 7));
  for (size_t i = 0; i < w8_nat.size(); ++i) w8_nat[i] = f_to_e4m3(rng_f(seed) * 3.0f);
  std::vector<uint8_t> w8_l1;
  pack_fp8_l1(w8_nat, N, K, w8_l1);

  uint8_t *d_w8, *d_s8, *d_w4, *d_s4;
  CUDA_CHECK(cudaMalloc(&d_w8, w8_l1.size()));
  CUDA_CHECK(cudaMalloc(&d_s8, s8.size()));
  CUDA_CHECK(cudaMalloc(&d_w4, (size_t)N * K / 2));
  CUDA_CHECK(cudaMalloc(&d_s4, (size_t)N * (K / 32)));
  CUDA_CHECK(cudaMemcpy(d_w8, w8_l1.data(), w8_l1.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_s8, s8.data(), s8.size(), cudaMemcpyHostToDevice));

  dsk::quant_fp8_l1_to_mxfp4_l3(d_w8, d_s8, N, K, d_w4, d_s4, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> h_w4((size_t)N * K / 2), h_s4((size_t)N * (K / 32));
  CUDA_CHECK(cudaMemcpy(h_w4.data(), d_w4, h_w4.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_s4.data(), d_s4, h_s4.size(), cudaMemcpyDeviceToHost));
  std::vector<float> w4_f;
  unpack_mxfp4_l3(h_w4, h_s4, N, K, w4_f);

  const int maxM = 16;
  std::vector<uint8_t> h_xq((size_t)maxM * K), h_xs((size_t)maxM * (K / 32));
  for (auto& e : h_xs) e = (uint8_t)(125 + (rng_next(seed) % 5));
  for (size_t i = 0; i < h_xq.size(); ++i) h_xq[i] = f_to_e4m3(rng_f(seed) * 2.0f);
  uint8_t *d_xq, *d_xs;
  __nv_bfloat16 *d_y4, *d_y8;
  CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
  CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size()));
  CUDA_CHECK(cudaMalloc(&d_y4, (size_t)maxM * N * 2));
  CUDA_CHECK(cudaMalloc(&d_y8, (size_t)maxM * N * 2));
  CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));

  for (int mi = 0; mi < nM; ++mi) {
    const int M = Ms[mi];
    CUDA_CHECK(cudaMemset(d_y4, 0, (size_t)M * N * 2));
    CUDA_CHECK(cudaMemset(d_y8, 0, (size_t)M * N * 2));
    dsk::gemv_fp8x4_bf16(d_xq, d_xs, M, d_w4, d_s4, N, K, d_y4, cfg4, 0);
    dsk::gemv_fp8(d_xq, d_xs, M, d_w8, d_s8, N, K, d_y8, cfg8, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> y4((size_t)M * N), y8((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(y4.data(), d_y4, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y8.data(), d_y8, (size_t)M * N * 2, cudaMemcpyDeviceToHost));

    // Exact check against CPU dequantized MXFP4 on sampled rows (every 31st output row so fast)
    double max_rel = 0.0, max_abs = 0.0;
    double dot_48 = 0.0, n4 = 0.0, n8 = 0.0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        const float v4 = bf16_bits_to_f(y4[(size_t)m * N + n]);
        const float v8 = bf16_bits_to_f(y8[(size_t)m * N + n]);
        dot_48 += (double)v4 * v8;
        n4 += (double)v4 * v4;
        n8 += (double)v8 * v8;
        if (n % 64 == 0 || n == N - 1) {
          double ref = 0.0;
          for (int k = 0; k < K; ++k) {
            const float xv = e4m3_to_f(h_xq[(size_t)m * K + k]) * ue8m0_to_f(h_xs[(size_t)m * (K / 32) + (k / 32)]);
            ref += (double)xv * (double)w4_f[(size_t)n * K + k];
          }
          const float ref_bf = bf16_bits_to_f(f_to_bf16_bits((float)ref));
          const double diff = std::fabs((double)v4 - (double)ref_bf);
          const double denom = std::max(1e-3, std::fabs((double)ref_bf));
          max_abs = std::max(max_abs, diff);
          max_rel = std::max(max_rel, diff / denom);
        }
      }
    }
    const double cos48 = dot_48 / std::sqrt(std::max(1e-30, n4 * n8));
    // Microbenchmark
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 200;
    for (int i = 0; i < 20; ++i) dsk::gemv_fp8(d_xq, d_xs, M, d_w8, d_s8, N, K, d_y8, cfg8, 0);
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) dsk::gemv_fp8(d_xq, d_xs, M, d_w8, d_s8, N, K, d_y8, cfg8, 0);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms8 = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms8, e0, e1));

    for (int i = 0; i < 20; ++i) dsk::gemv_fp8x4_bf16(d_xq, d_xs, M, d_w4, d_s4, N, K, d_y4, cfg4, 0);
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) dsk::gemv_fp8x4_bf16(d_xq, d_xs, M, d_w4, d_s4, N, K, d_y4, cfg4, 0);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms4 = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms4, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));

    std::printf("FP8x4 [%dx%d] M=%2d: max_rel_vs_cpu=%.5f max_abs=%.4f cos_vs_fp8=%.5f | fp8=%.1f us fp4=%.1f us (%.2fx)\n",
                N, K, M, max_rel, max_abs, cos48, 1000.f * ms8 / iters, 1000.f * ms4 / iters, ms8 / ms4);
    if (max_rel > 0.02 || cos48 < 0.985) {
      std::fprintf(stderr, "FAIL: [%dx%d] M=%d max_rel=%.5f cos=%.5f\n", N, K, M, max_rel, cos48);
      std::exit(1);
    }
  }
  cudaFree(d_w8);
  cudaFree(d_s8);
  cudaFree(d_w4);
  cudaFree(d_s4);
  cudaFree(d_xq);
  cudaFree(d_xs);
  cudaFree(d_y4);
  cudaFree(d_y8);
}

void test_gate_bf16_to_fp8() {
  const int N = 128, K = 5120, M = 7;
  uint32_t seed = 42u;
  std::vector<uint16_t> w_nat((size_t)N * K);
  for (size_t i = 0; i < w_nat.size(); ++i) w_nat[i] = f_to_bf16_bits(rng_f(seed) * 0.5f);
  std::vector<uint8_t> w_l2;
  pack_bf16_l2(w_nat, N, K, w_l2);

  std::vector<uint16_t> x_h((size_t)M * K);
  for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = f_to_bf16_bits(rng_f(seed) * 1.5f);

  uint8_t *d_w2, *d_w8, *d_s8;
  __nv_bfloat16* d_x;
  float *d_y2, *d_y8;
  CUDA_CHECK(cudaMalloc(&d_w2, w_l2.size()));
  CUDA_CHECK(cudaMalloc(&d_w8, (size_t)N * K));
  CUDA_CHECK(cudaMalloc(&d_s8, (size_t)(N / 32) * (K / 32)));
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)M * K * 2));
  CUDA_CHECK(cudaMalloc(&d_y2, (size_t)M * N * 4));
  CUDA_CHECK(cudaMalloc(&d_y8, (size_t)M * N * 4));
  CUDA_CHECK(cudaMemcpy(d_w2, w_l2.data(), w_l2.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, x_h.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice));

  dsk::quant_bf16_l2_to_fp8_l1(d_w2, N, K, d_w8, d_s8, 0);
  dsk::gemv_bf16(d_x, M, d_w2, N, K, d_y2, nullptr, dsk::GemvCfg{1, 1, 8}, false, 0);
  dsk::gemv_fp8w_f32(d_x, M, d_w8, d_s8, N, K, d_y8, dsk::GemvCfg{1, 1, 8}, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> y2((size_t)M * N), y8((size_t)M * N);
  CUDA_CHECK(cudaMemcpy(y2.data(), d_y2, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(y8.data(), d_y8, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
  double dot = 0, n2 = 0, n8 = 0, max_abs = 0;
  for (size_t i = 0; i < y2.size(); ++i) {
    dot += (double)y2[i] * y8[i];
    n2 += (double)y2[i] * y2[i];
    n8 += (double)y8[i] * y8[i];
    max_abs = std::max(max_abs, std::fabs((double)y2[i] - (double)y8[i]));
  }
  const double cos = dot / std::sqrt(std::max(1e-30, n2 * n8));
  std::printf("Gate BF16->FP8 [%dx%d] M=%d: cos=%.6f max_abs=%.4f\n", N, K, M, cos, max_abs);
  if (cos < 0.997) {
    std::fprintf(stderr, "FAIL: gate BF16->FP8 cos=%.6f\n", cos);
    std::exit(1);
  }
  cudaFree(d_w2);
  cudaFree(d_w8);
  cudaFree(d_s8);
  cudaFree(d_x);
  cudaFree(d_y2);
  cudaFree(d_y8);
}

}  // namespace

int main() {
  const int Ms[] = {1, 5, 7, 15, 16};
  dsk::GemvCfg cqb8{2, 1, 8}; cqb8.tiled = true;
  dsk::GemvCfg cob8{2, 1, 16}; cob8.tiled = true;
  test_fp4_shape(8192, 1280, dsk::GemvCfg{1, 2, 4}, cqb8, Ms, 5);
  test_fp4_shape(5120, 2048, dsk::GemvCfg{1, 1, 8}, cob8, Ms, 5);
  test_fp4_shape(1280, 15360, dsk::GemvCfg{1, 1, 8}, cob8, Ms, 5);
  test_gate_bf16_to_fp8();
  std::printf("ALL FP8x4 & GATE_FP8 TESTS PASSED!\n");
  return 0;
}
