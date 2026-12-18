#include "foxburrow/h3_vdn_kernels.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace foxburrow::vdnk {

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Block-wide sum over blockDim.x (<= 1024) floats; result broadcast via smem.
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    const int nw = (blockDim.x + 31) >> 5;
    for (int w = 0; w < nw; ++w) s += red[w];
    __syncthreads();
    return s;
}

// ---------------------------------------------------------------------------
// tconv + act. One block per (token row t*L+s, head h); one thread per channel
// of the head (d threads). Reads the 5 taps (or 1) of its channel column.
template <int TAPS>
__global__ void tconv_act_kernel(const __nv_bfloat16* __restrict__ x,   // [F,L,C]
                                 const __nv_bfloat16* __restrict__ w,   // [C,5] or null
                                 const float* __restrict__ scale,       // [F*L,H] or null
                                 __nv_bfloat16* __restrict__ out,       // feature (may be null)
                                 __nv_bfloat16* __restrict__ out_s,     // feature * scale (may be null)
                                 int F, int L, int H, int d, int l2, int head_major) {
    __shared__ float red[32];
    const int row = blockIdx.x;            // t*L + s
    const int h   = blockIdx.y;
    const int c   = threadIdx.x;           // channel within head
    if (c >= d) return;
    const int t = row / L, s = row - t * L;
    const int C = H * d;
    const int ch = h * d + c;
    float acc = 0.f;
    if (TAPS == 1) {
        acc = bf2f(x[(size_t)row * C + ch]);
    } else {
#pragma unroll
        for (int j = 0; j < TAPS; ++j) {
            const int tt = t + j - TAPS / 2;
            if (tt < 0 || tt >= F) continue;
            const float wj = bf2f(w[(size_t)ch * TAPS + j]);
            acc += wj * bf2f(x[((size_t)tt * L + s) * C + ch]);
        }
    }
    float v = silu_f(acc);
    if (l2) {
        const float ss = block_sum(v * v, red);
        const float n = fmaxf(sqrtf(ss), 1e-6f);
        v = v / n;
    }
    // [F*L,H,d] token-major, or [F,H,L,d] head-major (the layout the per-frame
    // GEMMs and the readout matmul want; saves the permute copies).
    const size_t o = head_major ? (((size_t)t * H + h) * L + s) * d + c
                                : ((size_t)row * H + h) * d + c;
    if (out) out[o] = f2bf(v);
    if (out_s) out_s[o] = f2bf(v * scale[(size_t)row * H + h]);
}

// ---------------------------------------------------------------------------
// depthwise 5x5, channels last, shared-memory tiled. A block owns a TY x TX
// pixel tile of one frame and CB channels; it stages the (TY+4) x (TX+4) x CB
// input patch (zero outside the frame) in smem once, then each thread computes
// one output pixel of one channel from the 25 smem taps. Global traffic is
// ~(TY+4)(TX+4)/(TY TX) reads per input element plus one write; the naive
// per-pixel form re-read every element 25 times through L1 and ran at 8 ms.
// Tile 8 x 8 pixels x 64 channels, 512 threads: thread = (channel, output
// column), computing the tile's 8 vertical outputs of that column with a
// 12-row register window per dx (60 smem loads for 200 FMAs; the previous
// 4 x 4 tile did 25 loads per output and was smem-bound at 4.6 ms).
constexpr int kDwTY = 8, kDwTX = 8, kDwCB = 64, kDwThreads = kDwTX * kDwCB;
__global__ void __launch_bounds__(kDwThreads)
dwconv5x5_kernel(const __nv_bfloat16* __restrict__ x,   // [F,gh,gw,C]
                 const __nv_bfloat16* __restrict__ w,   // [C,25]
                 __nv_bfloat16* __restrict__ out,
                 int F, int gh, int gw, int C) {
    __shared__ float tile[(kDwTY + 4) * (kDwTX + 4) * kDwCB];   // 36 KB
    const int tiles_x = (gw + kDwTX - 1) / kDwTX, tiles_y = (gh + kDwTY - 1) / kDwTY;
    const int cblk = blockIdx.y;                       // channel block
    const int c0 = cblk * kDwCB;
    int b = blockIdx.x;
    const int tx = b % tiles_x; b /= tiles_x;
    const int ty = b % tiles_y; b /= tiles_y;
    const int f  = b;
    const int y0 = ty * kDwTY - 2, x0 = tx * kDwTX - 2;   // patch origin (may be negative)
    const int tid = threadIdx.x;
    const int c = tid % kDwCB, ox = tid / kDwCB;
    const bool cok = (c0 + c) < C;
    // stage the input patch: (TY+4)*(TX+4) pixels x CB channels (zero outside)
    for (int i = tid; i < (kDwTY + 4) * (kDwTX + 4) * kDwCB; i += kDwThreads) {
        const int cc = i % kDwCB, p = i / kDwCB;
        const int py = p / (kDwTX + 4), px = p - py * (kDwTX + 4);
        const int yy = y0 + py, xx = x0 + px;
        float v = 0.f;
        if (yy >= 0 && yy < gh && xx >= 0 && xx < gw && c0 + cc < C)
            v = bf2f(x[(((size_t)f * gh + yy) * gw + xx) * C + c0 + cc]);
        tile[i] = v;
    }
    // this thread's 25 weights
    float wr[25];
#pragma unroll
    for (int t = 0; t < 25; ++t) wr[t] = cok ? bf2f(w[(size_t)(c0 + c) * 25 + t]) : 0.f;
    __syncthreads();
    float acc[kDwTY];
#pragma unroll
    for (int oy = 0; oy < kDwTY; ++oy) acc[oy] = 0.f;
#pragma unroll
    for (int dx = 0; dx < 5; ++dx) {
        float col[kDwTY + 4];
#pragma unroll
        for (int r = 0; r < kDwTY + 4; ++r) col[r] = tile[(r * (kDwTX + 4) + ox + dx) * kDwCB + c];
#pragma unroll
        for (int oy = 0; oy < kDwTY; ++oy)
#pragma unroll
            for (int dy = 0; dy < 5; ++dy) acc[oy] = fmaf(wr[dy * 5 + dx], col[oy + dy], acc[oy]);
    }
    const int xx = tx * kDwTX + ox;
    if (!cok || xx >= gw) return;
#pragma unroll
    for (int oy = 0; oy < kDwTY; ++oy) {
        const int yy = ty * kDwTY + oy;
        if (yy < gh) out[(((size_t)f * gh + yy) * gw + xx) * C + c0 + c] = f2bf(acc[oy]);
    }
}

// ---------------------------------------------------------------------------
// epilogue: one block per (f, s, h) = readout row; d threads.
__global__ void epilogue_kernel(const __nv_bfloat16* __restrict__ r,     // [F,H,L,d]
                                const __nv_bfloat16* __restrict__ nw,    // [d]
                                const __nv_bfloat16* __restrict__ gpre,  // [F*L, C]
                                __nv_bfloat16* __restrict__ out,         // [F*L, C]
                                int F, int H, int L, int d, float eps) {
    __shared__ float red[32];
    const int row = blockIdx.x;            // f*L + s
    const int h   = blockIdx.y;
    const int c   = threadIdx.x;
    if (c >= d) return;
    const int f = row / L, s = row - f * L;
    const int C = H * d;
    const float v = bf2f(r[(((size_t)f * H + h) * L + s) * d + c]);
    const float ms = block_sum(v * v, red) / (float)d;
    const float normed = v * rsqrtf(ms + eps) * bf2f(nw[c]);
    const float g = sigmoid_f(bf2f(gpre[(size_t)row * C + h * d + c]));
    out[(size_t)row * C + h * d + c] = f2bf(normed * g);
}

// ---------------------------------------------------------------------------
// gather + bridge: one block per (f, h); threads over the dv x dk matrix.
template <typename OutT>
__global__ void gather_kernel(const float* __restrict__ prefix,  // [F,H,dv,dk]
                              const float* __restrict__ suffix,
                              const float* __restrict__ text,    // [H,dv,dk]
                              const long* __restrict__ lo, const long* __restrict__ hi,
                              const float* __restrict__ lap,     // [F+1,H,dk]
                              OutT* __restrict__ out,            // [F,H,dv,dk]
                              int F, int H, int dv, int dk) {
    const int f = blockIdx.x, h = blockIdx.y;
    const long last_before = lo[f] - 1, first_after = hi[f] + 1;
    const bool has_b = last_before >= 0, has_a = first_after <= F - 1;
    const long bidx = has_b ? last_before : 0, aidx = has_a ? first_after : F - 1;
    const long bridge_b = lo[f] < 0 ? 0 : lo[f];                     // clamp(lo, 0)
    const long bridge_a = first_after > F ? F : first_after;         // clamp(hi+1, F)
    const float* sb = has_b ? prefix + (((size_t)bidx * H + h) * dv) * dk : text + ((size_t)h * dv) * dk;
    const float* sa = has_a ? suffix + (((size_t)aidx * H + h) * dv) * dk : text + ((size_t)h * dv) * dk;
    const float* lap_f1 = lap + ((size_t)(f + 1) * H + h) * dk;
    const float* lap_bb = lap + ((size_t)bridge_b * H + h) * dk;
    const float* lap_ba = lap + ((size_t)bridge_a * H + h) * dk;
    const float* lap_f  = lap + ((size_t)f * H + h) * dk;
    OutT* o = out + (((size_t)f * H + h) * dv) * dk;
    for (int i = threadIdx.x; i < dv * dk; i += blockDim.x) {
        const int k = i % dk;
        const float ab = __expf(lap_f1[k] - lap_bb[k]);
        const float aa = __expf(lap_ba[k] - lap_f[k]);
        const float v = sb[i] * ab + sa[i] * aa;
        if constexpr (std::is_same<OutT, float>::value) o[i] = v;
        else o[i] = f2bf(v);
    }
}

// ---------------------------------------------------------------------------
// (I + A)^{-1} for a batch of SPD d x d fp32 matrices, one CTA per matrix,
// in-place Gauss-Jordan in shared memory. No pivoting: A + I is SPD with every
// pivot >= 1 (A is a Gram matrix, PSD), so elimination is stable in fp32 --
// condition number <= 1 + lambda_max(A) <= 1 + rows-per-frame. cuSOLVER's
// batched Cholesky + potri did the same 6k matrices in 10.7 ms at 15 s; this is
// 128 steps of 64 FMAs per thread and one 64 KB tile per CTA.
constexpr int kInvD = 128, kInvThreads = 512, kInvB = 4;
// Blocked Gauss-Jordan, pivot blocks of B = 4 (32 steps of 3 barriers). The
// FMA total is n^3 whatever B is; B trades steps for per-thread register
// work. Measured on the 5090, 5880 matrices: B=1 8.6 ms, B=4 4.2 ms, B=8
// 5.5 ms (the redundant B x B pivot inverse and the wider tiles cost more
// than the 16 saved barriers bought). cuSOLVER Cholesky + potri: 8.7 ms.
// Per step, with P the pivot block, C = M[:,P], R = M[P,:], Pinv = M[P,P]^-1:
//   M[P,P] = Pinv;  M[P,j] = Pinv R;  M[i,P] = -C Pinv;  M[i,j] -= C Pinv R.
__global__ void __launch_bounds__(kInvThreads)
spd_inverse_kernel(const float* __restrict__ A, float* __restrict__ out) {
    constexpr int D = kInvD, B = kInvB, PER = D * D / kInvThreads;   // 32 elements per thread
    extern __shared__ __align__(16) float inv_sm[];
    float* M  = inv_sm;                 // [D*D]
    float* C  = M + D * D;              // [D][B]   column block
    float* R  = C + D * B;              // [B][D]   row block
    float* W  = R + B * D;              // [D][B]   C @ Pinv
    float* RP = W + D * B;              // [B][D]   Pinv @ R
    const size_t base = (size_t)blockIdx.x * D * D;
    const int tid = threadIdx.x;
#pragma unroll
    for (int t = 0; t < PER; ++t) {
        const int e = tid + kInvThreads * t, i = e >> 7, j = e & (D - 1);
        M[e] = A[base + e] + (i == j ? 1.f : 0.f);
    }
    __syncthreads();
    for (int p = 0; p < D; p += B) {
        // 1. gather the pivot column block and row block
        for (int e = tid; e < D * B; e += kInvThreads) { const int i = e / B, a = e % B; C[e] = M[i * D + p + a]; }
        for (int e = tid; e < B * D; e += kInvThreads) { const int c = e / D, j = e % D; R[c * D + j] = M[(p + c) * D + j]; }
        __syncthreads();
        // 2. Pinv (B x B, every thread redundantly; GJ without pivoting on an SPD block)
        float P[B][B];
#pragma unroll
        for (int r = 0; r < B; ++r)
#pragma unroll
            for (int c = 0; c < B; ++c) P[r][c] = R[r * D + p + c];
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const float inv = 1.f / P[k][k];
#pragma unroll
            for (int r = 0; r < B; ++r) {
                if (r == k) continue;
                const float f = P[r][k] * inv;
#pragma unroll
                for (int c = 0; c < B; ++c) P[r][c] = (c == k) ? -f : P[r][c] - f * P[k][c];
            }
#pragma unroll
            for (int c = 0; c < B; ++c) P[k][c] = (c == k) ? inv : P[k][c] * inv;
        }
        //    W = C @ Pinv  [D][B]  (128 threads, B outputs each);  RP = Pinv @ R  [B][D]
        if (tid < D) {
            float cr[B];
#pragma unroll
            for (int a = 0; a < B; ++a) cr[a] = C[tid * B + a];
#pragma unroll
            for (int c = 0; c < B; ++c) {
                float acc = 0.f;
#pragma unroll
                for (int a = 0; a < B; ++a) acc = fmaf(cr[a], P[a][c], acc);
                W[tid * B + c] = acc;
            }
        }
        for (int e = tid; e < B * D; e += kInvThreads) {
            const int c = e / D, j = e % D;
            float acc = 0.f;
#pragma unroll
            for (int a = 0; a < B; ++a) acc = fmaf(P[c][a], R[a * D + j], acc);
            RP[c * D + j] = acc;
        }
        __syncthreads();
        // 3. update every element; each thread owns a 4 x 8 tile so W (per
        //    row) and R (per column) are loaded once per tile, not per element.
        {
            const int i0 = (tid >> 4) * 4, j0 = (tid & 15) * 8;
            float r[B][8];
#pragma unroll
            for (int c = 0; c < B; ++c) {
                const float4 x0 = *reinterpret_cast<const float4*>(R + c * D + j0);
                const float4 x1 = *reinterpret_cast<const float4*>(R + c * D + j0 + 4);
                r[c][0] = x0.x; r[c][1] = x0.y; r[c][2] = x0.z; r[c][3] = x0.w;
                r[c][4] = x1.x; r[c][5] = x1.y; r[c][6] = x1.z; r[c][7] = x1.w;
            }
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int i = i0 + rr;
                const bool ip = (i - p) >= 0 && (i - p) < B;
                float w[B];
#pragma unroll
                for (int c = 0; c < B; c += 4) {
                    const float4 w4 = *reinterpret_cast<const float4*>(W + i * B + c);
                    w[c] = w4.x; w[c + 1] = w4.y; w[c + 2] = w4.z; w[c + 3] = w4.w;
                }
                float4 m0 = *reinterpret_cast<const float4*>(M + i * D + j0);
                float4 m1 = *reinterpret_cast<const float4*>(M + i * D + j0 + 4);
                float v[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
                for (int cc = 0; cc < 8; ++cc) {
                    const int j = j0 + cc;
                    const bool jp = (j - p) >= 0 && (j - p) < B;
                    float x;
                    if (ip)      x = jp ? P[i - p][j - p] : RP[(i - p) * D + j];
                    else if (jp) x = -w[j - p];
                    else {
                        x = v[cc];
#pragma unroll
                        for (int c = 0; c < B; ++c) x = fmaf(-w[c], r[c][cc], x);
                    }
                    v[cc] = x;
                }
                *reinterpret_cast<float4*>(M + i * D + j0)     = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(M + i * D + j0 + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < PER; ++t) { const int e = tid + kInvThreads * t; out[base + e] = M[e]; }
}

// ---------------------------------------------------------------------------
// Serial affine scan per head: S_f = S_{f-1} @ T_f + I_f (forward, blockIdx.y
// = 0, f = 0..F-1) or S_f = S_{f+1} @ T_f + I_f (reverse, blockIdx.y = 1, f =
// F-1..0), S_start = start[h]; every S_f is written to bank[f]. One CTA per
// (head, direction): the state and T_f live in shared memory, each thread
// owns a 4 x 8 output tile (4 state loads + 2 float4 T loads per 32 FMAs).
// The eager form was 2F cuBLAS launches of ~20 us each (5 ms at 15 s).
constexpr int kScanD = 128, kScanThreads = 512, kScanKT = 32;
__global__ void __launch_bounds__(kScanThreads)
affine_scan_kernel(const float* __restrict__ T,     // [F,H,dk,dk]
                   const float* __restrict__ I,     // [F,H,dv,dk]
                   const float* __restrict__ start, // [H,dv,dk]
                   float* __restrict__ bank_fwd,    // [F,H,dv,dk]
                   float* __restrict__ bank_rev,    // [F,H,dv,dk]
                   int F, int H) {
    constexpr int D = kScanD, KT = kScanKT;
    extern __shared__ __align__(16) float scan_sm[];   // S [D*D], Tt [KT*D]
    float* S = scan_sm; float* Tt = scan_sm + D * D;
    const int h = blockIdx.x; const bool rev = blockIdx.y == 1;
    float* bank = rev ? bank_rev : bank_fwd;
    const int tid = threadIdx.x;
    const int i0 = (tid / 16) * 4, j0 = (tid % 16) * 8;    // 32 x 16 tiles of 4 x 8
    for (int e = tid; e < D * D; e += kScanThreads) S[e] = start[(size_t)h * D * D + e];
    for (int step = 0; step < F; ++step) {
        const int f = rev ? (F - 1 - step) : step;
        const float* Tf = T + ((size_t)f * H + h) * D * D;
        const float* If = I + ((size_t)f * H + h) * D * D;
        float* Bf = bank + ((size_t)f * H + h) * D * D;
        float acc[4][8];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = If[(size_t)(i0 + r) * D + j0 + c];
        // T_f in KT-row slices: the 5090 allows ~99 KB dynamic smem per block,
        // so S (64 KB) + a whole T (64 KB) does not fit; S + 32 rows does.
        for (int kb = 0; kb < D; kb += KT) {
            __syncthreads();   // previous slice consumed
            for (int e = tid * 4; e < KT * D; e += kScanThreads * 4)
                *reinterpret_cast<float4*>(Tt + e) = *reinterpret_cast<const float4*>(Tf + (size_t)kb * D + e);
            __syncthreads();
#pragma unroll 8
            for (int kk = 0; kk < KT; ++kk) {
                const int k = kb + kk;
                const float4 t0 = *reinterpret_cast<const float4*>(Tt + kk * D + j0);
                const float4 t1 = *reinterpret_cast<const float4*>(Tt + kk * D + j0 + 4);
                const float tv[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float sv = S[(i0 + r) * D + k];
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(sv, tv[c], acc[r][c]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float* dst = Bf + (size_t)(i0 + r) * D + j0;
            *reinterpret_cast<float4*>(dst)     = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        }
        __syncthreads();   // everyone done reading S before it is replaced
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float* dst = S + (i0 + r) * D + j0;
            *reinterpret_cast<float4*>(dst)     = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        }
        __syncthreads();
    }
}

// > 48 KB dynamic smem needs cudaFuncSetAttribute, and the attribute is PER
// DEVICE (per context): a process-wide once-flag granted it only on whichever
// card ran first. Same shape as int8_convrot.cu's ensure_dynamic_smem.
void ensure_dyn_smem(const void* fn, int device, std::size_t bytes, const char* what) {
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, std::size_t> done;
    std::lock_guard<std::mutex> lk(mu);
    const auto key = std::make_pair(fn, device);
    auto it = done.find(key);
    if (it != done.end() && it->second >= bytes) return;
    const auto err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(bytes));
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("h3-vdn ") + what + ": cudaFuncSetAttribute("
                                 + std::to_string(bytes) + " B) failed on cuda:"
                                 + std::to_string(device) + ": " + cudaGetErrorString(err));
    done[key] = bytes;
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("h3-vdn cublas: ") + what + " failed (" +
                                 std::to_string(static_cast<int>(st)) + ")");
}
}  // namespace

// ---------------------------------------------------------------------------
torch::Tensor dwconv5x5_nhwc(const torch::Tensor& x, const torch::Tensor& w) {
    TORCH_CHECK(x.dim() == 4 && x.scalar_type() == torch::kBFloat16, "dwconv5x5_nhwc: x [F,gh,gw,C] bf16");
    auto xc = x.contiguous();
    TORCH_CHECK(fb::weight_numel(w) == fb::dim(xc, 3) * 25, "dwconv5x5_nhwc: w must be [C,25]");
    auto wc = w.to(torch::kBFloat16).contiguous();
    auto out = torch::empty_like(xc);
    if (xc.is_meta()) return out;   // (planning: the same tensors, no launch)
    const auto sizes = fb::launch_sizes(xc);
    const int F = (int)sizes[0], gh = (int)sizes[1], gw = (int)sizes[2], C = (int)sizes[3];
    const c10::cuda::CUDAGuard g(xc.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const unsigned tiles = (unsigned)(F * ((gh + kDwTY - 1) / kDwTY) * ((gw + kDwTX - 1) / kDwTX));
    dim3 grid(tiles, (unsigned)((C + kDwCB - 1) / kDwCB));
    dwconv5x5_kernel<<<grid, kDwThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), F, gh, gw, C);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

TconvOut tconv_act2(const torch::Tensor& x, const torch::Tensor& w_tm,
                    int64_t heads, int64_t head_dim, bool l2norm,
                    const torch::Tensor& scale, bool head_major, bool want_feature) {
    TORCH_CHECK((x.is_cuda() || x.is_meta()) && x.scalar_type() == torch::kBFloat16 && x.dim() == 3,
                "tconv_act: x [F,L,C] bf16");
    TORCH_CHECK(head_dim <= 1024 && (head_dim % 32) == 0, "tconv_act: head_dim must be a multiple of 32");
    auto xc = x.contiguous();
    TORCH_CHECK(fb::dim(xc, 2) == heads * head_dim, "tconv_act: C != heads*head_dim");
    TORCH_CHECK(want_feature || scale.defined(), "tconv_act: nothing to produce");
    // (on Meta at the trace's Dims: L follows a plan's symbols, design B11)
    const auto Fd = fb::dim(xc, 0), Ld = fb::dim(xc, 1);
    const auto shape = head_major ? fb::Shape{Fd, heads, Ld, head_dim} : fb::Shape{Fd * Ld, heads, head_dim};
    TconvOut r;
    if (want_feature) r.feature = fb::empty(shape, xc.options());
    torch::Tensor sc;
    if (scale.defined()) {
        TORCH_CHECK(fb::numel(scale) == Fd * Ld * heads, "tconv_act: scale must be [F*L, H]");
        sc = scale.to(torch::kFloat32).contiguous();
        r.scaled = fb::empty(shape, xc.options());
    }
    if (w_tm.defined()) TORCH_CHECK(fb::weight_numel(w_tm) == fb::dim(xc, 2) * 5, "tconv_act: w_tm must be [C,5]");
    auto wc = w_tm.defined() ? w_tm.contiguous() : torch::Tensor{};
    if (xc.is_meta()) return r;   // (planning: the same tensors, no launch)
    const int F = (int)fb::launch_size(xc, 0), L = (int)fb::launch_size(xc, 1);
    const c10::cuda::CUDAGuard g(xc.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)(F * L), (unsigned)heads), block((unsigned)head_dim);
    auto* outp  = r.feature.defined() ? reinterpret_cast<__nv_bfloat16*>(r.feature.data_ptr()) : nullptr;
    auto* outsp = r.scaled.defined()  ? reinterpret_cast<__nv_bfloat16*>(r.scaled.data_ptr())  : nullptr;
    const float* scp = sc.defined() ? sc.data_ptr<float>() : nullptr;
    if (w_tm.defined()) {
        tconv_act_kernel<5><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), scp, outp, outsp,
            F, L, (int)heads, (int)head_dim, l2norm, head_major);
    } else {
        tconv_act_kernel<1><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), nullptr, scp, outp, outsp,
            F, L, (int)heads, (int)head_dim, l2norm, head_major);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return r;
}

torch::Tensor tconv_act(const torch::Tensor& x, const torch::Tensor& w_tm,
                        int64_t heads, int64_t head_dim, bool l2norm) {
    return tconv_act2(x, w_tm, heads, head_dim, l2norm, {}, /*head_major=*/false, /*want_feature=*/true).feature;
}

torch::Tensor epilogue(const torch::Tensor& readout, const torch::Tensor& norm_w,
                       const torch::Tensor& gate_pre, double eps) {
    TORCH_CHECK(readout.dim() == 4 && readout.scalar_type() == torch::kBFloat16, "epilogue: readout [F,H,L,d] bf16");
    auto r = readout.contiguous();
    auto gp = gate_pre.contiguous();
    TORCH_CHECK(fb::dim(gp, 0) == fb::dim(r, 0) * fb::dim(r, 2) && fb::dim(gp, 1) == fb::dim(r, 1) * fb::dim(r, 3),
                "epilogue: gate_pre [F*L, H*d]");
    auto nw = norm_w.to(torch::kBFloat16).contiguous();
    auto out = fb::empty({fb::dim(r, 0) * fb::dim(r, 2), fb::dim(r, 1) * fb::dim(r, 3)}, r.options());
    if (r.is_meta()) return out;   // (planning: the same tensors, no launch)
    const auto sizes = fb::launch_sizes(r);
    const int F = (int)sizes[0], H = (int)sizes[1], L = (int)sizes[2], d = (int)sizes[3];
    const c10::cuda::CUDAGuard g(r.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)(F * L), (unsigned)H), block((unsigned)d);
    epilogue_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(r.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), F, H, L, d, (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor gather_bridge(const torch::Tensor& prefix, const torch::Tensor& suffix,
                            const torch::Tensor& text_state, const torch::Tensor& lo,
                            const torch::Tensor& hi, const torch::Tensor& lap,
                            c10::ScalarType out_dtype) {
    auto p = prefix.contiguous(), s = suffix.contiguous(), t = text_state.contiguous(), lp = lap.contiguous();
    auto loc = lo.to(torch::kLong).contiguous(), hic = hi.to(torch::kLong).contiguous();
    // (Dims: the frame count is a formula inside a PlanTrace; a plain read froze the traced video length)
    const auto Fd = fb::dim(p, 0), Hd = fb::dim(p, 1), dvd = fb::dim(p, 2), dkd = fb::dim(p, 3);
    TORCH_CHECK(fb::dim(lp, 0) == Fd + 1 && fb::dim(lp, 1) == Hd && fb::dim(lp, 2) == dkd,
                "gather_bridge: lap [F+1,H,dk]");
    auto out = fb::empty({Fd, Hd, dvd, dkd}, p.options().dtype(out_dtype));
    TORCH_CHECK(out_dtype == torch::kFloat32 || out_dtype == torch::kBFloat16,
                "gather_bridge: out dtype must be f32 or bf16");
    if (p.is_meta()) return out;   // (planning: the same tensors, no launch)
    const auto sizes = fb::launch_sizes(p);
    const int F = (int)sizes[0], H = (int)sizes[1], dv = (int)sizes[2], dk = (int)sizes[3];
    const c10::cuda::CUDAGuard g(p.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)F, (unsigned)H), block(256);
    if (out_dtype == torch::kFloat32) {
        gather_kernel<float><<<grid, block, 0, stream>>>(
            p.data_ptr<float>(), s.data_ptr<float>(), t.data_ptr<float>(),
            loc.data_ptr<long>(), hic.data_ptr<long>(), lp.data_ptr<float>(),
            out.data_ptr<float>(), F, H, dv, dk);
    } else {
        gather_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            p.data_ptr<float>(), s.data_ptr<float>(), t.data_ptr<float>(),
            loc.data_ptr<long>(), hic.data_ptr<long>(), lp.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), F, H, dv, dk);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor spd_inverse_i_plus(const torch::Tensor& A) {
    TORCH_CHECK(A.dim() >= 2 && A.scalar_type() == torch::kFloat32 && A.size(-1) == A.size(-2),
                "spd_inverse_i_plus: [..., d, d] fp32");
    TORCH_CHECK(fb::dim(A, -1) == kInvD, "spd_inverse_i_plus: d must be 128");
    auto Ac = A.contiguous();
    auto out = torch::empty_like(Ac);
    if (Ac.is_meta()) return out;   // (planning: the same tensors, no launch)
    const int64_t N = fb::launch_numel(Ac) / ((int64_t)kInvD * kInvD);
    if (N == 0) return out;
    const c10::cuda::CUDAGuard g(Ac.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr size_t kSmem = (size_t)(kInvD * kInvD + 4 * kInvD * kInvB) * sizeof(float);   // 72 KB
    ensure_dyn_smem(reinterpret_cast<const void*>(spd_inverse_kernel), Ac.device().index(), kSmem,
                    "spd_inverse_i_plus");
    spd_inverse_kernel<<<(unsigned)N, kInvThreads, kSmem, stream>>>(Ac.data_ptr<float>(), out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::pair<torch::Tensor, torch::Tensor>
affine_scan_both(const torch::Tensor& T, const torch::Tensor& I, const torch::Tensor& start) {
    TORCH_CHECK(T.dim() == 4 && I.dim() == 4 && start.dim() == 3, "affine_scan_both: T [F,H,dk,dk], I [F,H,dv,dk], start [H,dv,dk]");
    TORCH_CHECK(T.scalar_type() == torch::kFloat32 && I.scalar_type() == torch::kFloat32 && start.scalar_type() == torch::kFloat32, "fp32");
    TORCH_CHECK(fb::dim(T, 2) == kScanD && fb::dim(T, 3) == kScanD && fb::dim(I, 2) == kScanD
                && fb::dim(I, 3) == kScanD && fb::dim(start, 0) == fb::dim(T, 1) && fb::dim(start, 1) == kScanD
                && fb::dim(start, 2) == kScanD, "affine_scan_both: d must be 128");
    auto Tc = T.contiguous(), Ic = I.contiguous(), Sc = start.contiguous();
    auto fwd = torch::empty_like(Ic), rev = torch::empty_like(Ic);
    if (Tc.is_meta()) return {fwd, rev};   // (planning: the same tensors, no launch)
    const int F = (int)fb::launch_size(Tc, 0), H = (int)fb::launch_size(Tc, 1);
    if (F == 0) return {fwd, rev};
    const c10::cuda::CUDAGuard g(Tc.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)H, 2);
    constexpr size_t kScanSmem = (size_t)(kScanD * kScanD + kScanKT * kScanD) * sizeof(float);   // 80 KB
    ensure_dyn_smem(reinterpret_cast<const void*>(affine_scan_kernel), Tc.device().index(), kScanSmem,
                    "affine_scan_both");
    affine_scan_kernel<<<grid, kScanThreads, kScanSmem, stream>>>(
        Tc.data_ptr<float>(), Ic.data_ptr<float>(), Sc.data_ptr<float>(),
        fwd.data_ptr<float>(), rev.data_ptr<float>(), F, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {fwd, rev};
}

torch::Tensor bf16_gemm_tn_f32(const torch::Tensor& ys, const torch::Tensor& xs) {
    TORCH_CHECK(xs.dim() == 3 && ys.dim() == 3 && xs.size(0) == ys.size(0) && xs.size(1) == ys.size(1),
                "bf16_gemm_tn_f32: xs [N,L,dk], ys [N,L,dv]");
    TORCH_CHECK(xs.scalar_type() == torch::kBFloat16 && ys.scalar_type() == torch::kBFloat16, "bf16 inputs");
    auto X = xs.contiguous(), Y = ys.contiguous();
    // (Dims: the batch is a formula inside a PlanTrace; a plain read froze it)
    auto out = fb::empty({fb::dim(X, 0), fb::dim(Y, 2), fb::dim(X, 2)}, X.options().dtype(torch::kFloat32));
    // (planning: the same tensors, no launch. cuBLAS's workspace is the handle's, charged as every cuBLAS call's;
    // the fp32 fallback below is taken only for a shape cuBLAS refuses at run time, which planning cannot ask)
    if (X.is_meta()) return out;
    const auto xsz = fb::launch_sizes(X);
    const int64_t N = xsz[0], L = xsz[1], dk = xsz[2], dv = fb::launch_size(Y, 2);
    const c10::cuda::CUDAGuard g(X.device());
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    check_cublas(cublasSetStream(handle, at::cuda::getCurrentCUDAStream()), "set stream");
    // Row-major out[n][i][j] = sum_l Y[n][l][i] X[n][l][j]   (out: dv x dk).
    // cuBLAS is column-major. Row-major X[L][dk] IS the column-major matrix
    // Mx(dk, L) with ld = dk (Mx(j,l) = X[l][j]); likewise My(dv, L), ld = dv.
    // Row-major out[dv][dk] IS column-major C(dk, dv) with ldc = dk, and
    //   C(j,i) = sum_l Mx(j,l) My(i,l)  =  (Mx @ My^T)(j,i)
    // so m = dk, n = dv, k = L, opA = N on Mx, opB = T on My.
    const float alpha = 1.f, beta = 0.f;
    const auto st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T,
        (int)dk, (int)dv, (int)L, &alpha,
        X.data_ptr(), CUDA_R_16BF, (int)dk, dk * L,
        Y.data_ptr(), CUDA_R_16BF, (int)dv, dv * L,
        &beta, out.data_ptr(), CUDA_R_32F, (int)dk, dk * dv,
        (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        // Fallback (odd shapes cuBLAS refuses for 16-bit inputs): fp32 operands
        // through ATen. Same arithmetic, one fp32 copy of each operand.
        out.copy_(fb::matmul(Y.to(torch::kFloat32).transpose(-1, -2), X.to(torch::kFloat32)));
    }
    return out;
}

}  // namespace foxburrow::vdnk
