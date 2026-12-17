// Weight-streaming GEMV with MXFP4 weights (e2m1 under a power-of-two scale per 32 values of a row) and bf16
// activations, fp32 out, for a few rows: the drafter's head as MXFP4 (docs/engine.md, "The draft pass's
// approximations"). A lane widens its e2m1 values to bf16 in registers (times their group's scale, exact) and
// runs gemv16.cu's kWOA MMAs on them (m16n8k16 bf16, fp32 accumulation; split-K across the warps of a CTA,
// fixed-order reduction), the same steps in the same order: on weights that the FP8 head also holds, with the
// same wk, gemv_fp4w_f32 gives gemv_fp8w_f32's bits at half the weight bytes.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// 16 e2m1 weights (8 bytes in lo, hi; value 2i in byte i's low nibble) -> 8 bf16x2 words of w * 2^(s-127),
// word i holding values 2i, 2i + 1 (widen16's order): each nibble's sign, exponent and mantissa bits moved into
// bf16's fields (the value times 2^-126, the subnormal 0.5 included), then one multiply by 2^(s-1) (exact;
// needs s <= 128, scales <= 2).
__device__ __forceinline__ void widen16_fp4(uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // byte j's low nibble at bits 3:0 and its high nibble at bits 19:16 (the other bits are not read)
      const uint32_t y = __byte_perm(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

// W [N/8][K/128][8 rows][4][16 B]: lane (g, t) of tile (n/8, j) holds row g's values k = 128j + 16t + i (bytes
// 0-7, i = 0..15: kWOA's step 2j) and k = 128j + 64 + 16t + i (bytes 8-15: step 2j + 1); S [N/8][K/128][8 rows]
// [4]: row g's scales of the groups 4j .. 4j + 3. Warp wi_k takes kWOA's steps p0 .. p1 - 1 (even bounds: the
// host checks), in batches of KU tiles, double-buffered, the scales beside their tiles.
template <int MT>
__global__ void __launch_bounds__(512) k_gemv_fp4w(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                                                    const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf,
                                                    int wn, int wk) {
  constexpr int RB = kLowRows, KU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int J = K / 128, P = K / 64;
  const int j0 = (P * wi_k) / wk / 2, j1 = (P * (wi_k + 1)) / wk / 2;
  const bool live = g < M;

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * J * 512 + 16 * lane;
    srow[i] = S + (size_t)(n / 8) * J * 32 + 4 * g;
  }
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;
  const int sh = 8 * (t >> 1);  // the lane's scale byte: bits sh of the tile's word (step 2j), sh + 16 (step 2j + 1)

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (j + u < j1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (j + u >= j1) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k0 = (2 * (j + u) + h) * 64;
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
        if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          uint32_t wv[8];
          widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
          mma_bf16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
          mma_bf16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
          mma_bf16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
          mma_bf16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
        }
      }
    }
  };

  load(ba, sa, j0);
  pdl_launch_dependents();
  pdl_wait();
  for (int j = j0; j < j1; j += 2 * KU) {
    if (j + KU < j1) load(bb, sb, j + KU);
    comp(ba, sa, j);
    if (j + KU >= j1) break;
    if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
    comp(bb, sb, j + KU);
  }

  // gemv16_body's reduction: the warps' partial sums over K, added in warp order
  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    yf[(size_t)m * N + n_cta + r] = v;
  }
}

template <int MT>
void launch_fp4w(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf, GemvCfg cfg,
                 cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  if (N % rows_cta) die("gemv_fp4w_f32: N=%d not a multiple of %d", N, rows_cta);
  launch_pdl(k_gemv_fp4w<MT>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), (size_t)cfg.wk * kLowRows * rows_cta * 4,
             st, cfg.pdl, x, M, W, S, N, K, yf, cfg.wn, cfg.wk);
}

}  // namespace

void gemv_fp4w_f32(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kLowRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % (128 * cfg.wk))
    die("gemv_fp4w_f32: unsupported call M=%d K=%d wn=%d wk=%d", M, K, cfg.wn, cfg.wk);
  switch (cfg.mt) {
    case 1: launch_fp4w<1>(x, M, W, S, N, K, yf, cfg, st); break;
    case 2: launch_fp4w<2>(x, M, W, S, N, K, yf, cfg, st); break;
    case 4: launch_fp4w<4>(x, M, W, S, N, K, yf, cfg, st); break;
    default: die("gemv_fp4w_f32: mt=%d (1, 2 or 4)", cfg.mt);
  }
}

namespace {

__device__ __forceinline__ float fp4_e4m3_to_f(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
  return __half2float(__half(h));
}

__device__ __forceinline__ uint32_t fp4_f_to_e2m1(float x) {
  const float a = fabsf(x);
  uint32_t c = 0;
  c = a > 0.25f ? 1u : c;
  c = a >= 0.75f ? 2u : c;
  c = a > 1.25f ? 3u : c;
  c = a >= 1.75f ? 4u : c;
  c = a > 2.5f ? 5u : c;
  c = a >= 3.5f ? 6u : c;
  c = a > 5.0f ? 7u : c;
  return c | ((__float_as_uint(x) >> 31) << 3);
}

// 1 warp per (row, kb) 32-element K-block of L1 FP8 -> L3 MXFP4 [N/16][K/64][32 lanes][16 B] + scales [N/16][K/64][8][4 B].
// MIT-adapted from manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4 (gemv_fp4.cu), exact layout match with tile_fp4().
__global__ void k_quant_fp8_l1_to_mxfp4_l3(const uint8_t* __restrict__ w8, const uint8_t* __restrict__ s8, int N, int K,
                                           uint32_t* __restrict__ w4_u32, uint8_t* __restrict__ s4_u8) {
  const int KB = K >> 5, P = K >> 6;
  const size_t total_warps = (size_t)N * KB;
  const int lane = threadIdx.x & 31, t = lane & 7, g8 = lane >> 3;
  for (size_t wi = ((size_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5); wi < total_warps;
       wi += (size_t)gridDim.x * (blockDim.x >> 5)) {
    const int row = (int)(wi / KB), kb = (int)(wi % KB);
    const int k = kb * 32 + lane;
    const size_t l1_off = (((size_t)(row >> 3) * P + (k >> 6)) * 512) + (row & 7) * 64 + (k & 63);
    const float u = fp4_e4m3_to_f(w8[l1_off]);
    const uint8_t s8_byte = s8[(size_t)(row >> 5) * KB + kb];
    float amax = fabsf(u);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    uint32_t nib = 0u;
    uint8_t e_out = 127u;
    if (amax > 0.f) {
      const uint32_t b = __float_as_uint(__fmul_rn(fmaxf(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f));
      const int eg = (int)((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0);
      const int e_tot = (int)s8_byte + eg - 127;
      if (e_tot >= 1) {
        const int e_clamped = e_tot > 254 ? 254 : e_tot;
        const int eg_eff = e_clamped - (int)s8_byte + 127;
        const float inv_g = __uint_as_float((uint32_t)(254 - eg_eff) << 23);
        nib = fp4_f_to_e2m1(fminf(fmaxf(__fmul_rn(u, inv_g), -6.0f), 6.0f));
        e_out = (uint8_t)e_clamped;
      } else {
        e_out = 1u;
        nib = 0u;
      }
    }
    uint32_t w = nib << (4 * t);
    w |= __shfl_xor_sync(0xffffffffu, w, 1);
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    w |= __shfl_xor_sync(0xffffffffu, w, 4);
    const size_t n16 = (size_t)(row >> 4);
    const int in16 = row & 15, g = in16 & 7, hi8 = in16 >> 3;
    const int p = kb >> 1, b_odd = kb & 1, j = 2 * hi8 + b_odd;
    if (t == 0) {
      w4_u32[((n16 * P + p) * 32 + 4 * g + g8) * 4 + j] = w;
    }
    if (lane == 0) {
      s4_u8[((n16 * P + p) * 8 + g) * 4 + j] = e_out;
    }
  }
}

// 1 warp per 32x32 block: BF16 L2-tiled -> FP8 E4M3 L1-tiled + UE8M0 [N/32][K/32].
__global__ void __launch_bounds__(256) k_quant_bf16_l2_to_fp8_l1(const uint8_t* __restrict__ w_l2, int N, int K,
                                                                 uint8_t* __restrict__ w8, uint8_t* __restrict__ s8) {
  const int KB = K >> 5;
  const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (blk >= (N >> 5) * KB) return;
  const int n0 = (blk / KB) * 32;
  const int k = (blk % KB) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n >> 3) * (2 * K / 64) + (k >> 5)) * 512 + (n & 7) * 64 + (k & 31) * 2;
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(w_l2 + off);
    v[i] = __uint_as_float((uint32_t)bits << 16);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const uint32_t e = act_scale_byte(warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t l1_off = ((size_t)(n >> 3) * (K >> 6) + (k >> 6)) * 512 + (n & 7) * 64 + (k & 63);
    w8[l1_off] = (uint8_t)quant_e4m3(v[i], e);
  }
  if (lane == 0) s8[blk] = (uint8_t)e;
}

// Native sm_121a hardware block-scaled FP8-act x L3-MXFP4-weight -> BF16 GEMV using mma_e4m3_e2m1.
// Supports both M <= 8 (RB = kLowRows) and M = 9..16 (RB = kMaxRows).
template <int MT, int NT, int RB>
__global__ void __launch_bounds__(NT, NT <= 256 ? 2 : 1)
    k_gemv_fp8x4(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                 const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, int N, int K,
                 __nv_bfloat16* __restrict__ y, int wn, int wk) {
  constexpr bool kHi = RB > kLowRows;
  constexpr int KU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 16 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, odd = lane & 1;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 16 * MT;
  const int KB = K >> 5, P = K >> 6;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M);
  const int srow_idx = kHi ? (g + 8 * odd) : g;
  const bool slive = kHi ? (srow_idx < M) : (!odd && live);

  const uint8_t* arow = xq + (size_t)(live ? g : 0) * K + 8 * t;
  const uint8_t* arow2 = xq + (size_t)(live2 ? (g + 8) : 0) * K + 8 * t;
  const uint8_t* srow = xs + (size_t)(slive ? srow_idx : 0) * KB;

  const uint8_t* wp[MT];
  const uint8_t* sp[MT];
  float c[MT][2][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const size_t n16 = (size_t)((n0 >> 4) + i);
    wp[i] = W4 + n16 * (size_t)P * 512 + lane * 16;
    sp[i] = S4 + n16 * (size_t)P * 32 + g * 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
  }

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wp[i] + (size_t)(p + u) * 512);
          s[u][i] = ldg_stream32(sp[i] + (size_t)(p + u) * 32);
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int pp = p + u;
      uint2 av[2], av2[2];
      uint32_t sfa[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        av[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * pp + h) * 32)) : make_uint2(0, 0);
        if constexpr (kHi)
          av2[h] = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + (2 * pp + h) * 32)) : make_uint2(0, 0);
        else
          av2[h] = make_uint2(0, 0);
        sfa[h] = slive ? (uint32_t)__ldg(srow + 2 * pp + h) : 127u;
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = b[u][i];
        const uint32_t sc = s[u][i];
        mma_e4m3_e2m1(c[i][0], av[0].x, av2[0].x, av[0].y, av2[0].y, e2m1x4_expand(w.x & 0xFFFFu),
                      e2m1x4_expand_hi(w.x), sfa[0], sc & 0xFFu);
        mma_e4m3_e2m1(c[i][0], av[1].x, av2[1].x, av[1].y, av2[1].y, e2m1x4_expand(w.y & 0xFFFFu),
                      e2m1x4_expand_hi(w.y), sfa[1], (sc >> 8) & 0xFFu);
        mma_e4m3_e2m1(c[i][1], av[0].x, av2[0].x, av[0].y, av2[0].y, e2m1x4_expand(w.z & 0xFFFFu),
                      e2m1x4_expand_hi(w.z), sfa[0], (sc >> 16) & 0xFFu);
        mma_e4m3_e2m1(c[i][1], av[1].x, av2[1].x, av[1].y, av2[1].y, e2m1x4_expand(w.w & 0xFFFFu),
                      e2m1x4_expand_hi(w.w), sfa[1], sc >> 24);
      }
    }
  };

  load(ba, sa, p0);
  pdl_launch_dependents();
  pdl_wait();
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load(bb, sb, p + KU);
    comp(ba, sa, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, sa, p + 2 * KU);
    comp(bb, sb, p + KU);
  }

  if (wk == 1) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = n0 + 16 * i + 8 * h + 2 * t;
        if (live) {
          y[(size_t)g * N + col] = __float2bfloat16_rn(c[i][h][0]);
          y[(size_t)g * N + col + 1] = __float2bfloat16_rn(c[i][h][1]);
        }
        if constexpr (kHi) {
          if (live2) {
            y[(size_t)(g + 8) * N + col] = __float2bfloat16_rn(c[i][h][2]);
            y[(size_t)(g + 8) * N + col + 1] = __float2bfloat16_rn(c[i][h][3]);
          }
        }
      }
    return;
  }

#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = wi_n * 16 * MT + 16 * i + 8 * h + 2 * t;
      if (live) {
        red[(wi_k * RB + g) * rows_cta + r] = c[i][h][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][h][1];
      }
      if constexpr (kHi) {
        if (live2) {
          red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][h][2];
          red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][h][3];
        }
      }
    }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    y[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
  }
}

template <int MT, int RB>
void launch_fp8x4(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                  __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * MT, nth = 32 * cfg.wn * cfg.wk;
  if (N % rows_cta) die("gemv_fp8x4_bf16: N=%d not a multiple of %d", N, rows_cta);
  const size_t smem = cfg.wk == 1 ? 0 : (size_t)cfg.wk * RB * rows_cta * 4;
  if (nth <= 256)
    launch_pdl(k_gemv_fp8x4<MT, 256, RB>, dim3(N / rows_cta), dim3(nth), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, y,
               cfg.wn, cfg.wk);
  else
    launch_pdl(k_gemv_fp8x4<MT, 512, RB>, dim3(N / rows_cta), dim3(nth), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, y,
               cfg.wn, cfg.wk);
}

}  // namespace

void quant_fp8_l1_to_mxfp4_l3(const uint8_t* w8, const uint8_t* s8, int N, int K, uint8_t* w4, uint8_t* s4,
                              cudaStream_t st) {
  if (N % 32 || K % 64) die("quant_fp8_l1_to_mxfp4_l3: N=%d K=%d", N, K);
  const size_t total_warps = (size_t)N * (K >> 5);
  const int blocks = (int)std::min<size_t>((total_warps + 7) / 8, 4096);
  k_quant_fp8_l1_to_mxfp4_l3<<<blocks, 256, 0, st>>>(w8, s8, N, K, reinterpret_cast<uint32_t*>(w4), s4);
  CUDA_CHECK(cudaGetLastError());
}

void quant_bf16_l2_to_fp8_l1(const uint8_t* w_l2, int N, int K, uint8_t* w8, uint8_t* s8, cudaStream_t st) {
  if (N % 32 || K % 64) die("quant_bf16_l2_to_fp8_l1: N=%d K=%d", N, K);
  const int blocks = ((N >> 5) * (K >> 5) + 7) / 8;
  k_quant_bf16_l2_to_fp8_l1<<<blocks, 256, 0, st>>>(w_l2, N, K, w8, s8);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_fp8x4_bf16(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                     __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 64)
    die("gemv_fp8x4_bf16: unsupported call M=%d K=%d wn=%d wk=%d", M, K, cfg.wn, cfg.wk);
  if (M > kLowRows) {
    switch (cfg.mt) {
      case 1: launch_fp8x4<1, kMaxRows>(xq, xs, M, W4, S4, N, K, y, cfg, st); break;
      case 2: launch_fp8x4<2, kMaxRows>(xq, xs, M, W4, S4, N, K, y, cfg, st); break;
      default: die("gemv_fp8x4_bf16: mt=%d (1 or 2)", cfg.mt);
    }
    return;
  }
  switch (cfg.mt) {
    case 1: launch_fp8x4<1, kLowRows>(xq, xs, M, W4, S4, N, K, y, cfg, st); break;
    case 2: launch_fp8x4<2, kLowRows>(xq, xs, M, W4, S4, N, K, y, cfg, st); break;
    default: die("gemv_fp8x4_bf16: mt=%d (1 or 2)", cfg.mt);
  }
}

}  // namespace dsk
