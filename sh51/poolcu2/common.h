// common.h -- shared by the pool-memory CUDA kernels (NVRTC, sm_80).  Names between at-signs are substituted in Python.
#include <cuda_bf16.h>
typedef __nv_bfloat16 bf;
typedef __nv_bfloat162 bf2;
union U16 { float4 f; bf2 h[4]; };
#define NEG -1e30f

__device__ __forceinline__ unsigned sh16(bf x) { return (unsigned)__bfloat16_as_ushort(x); }
__device__ __forceinline__ unsigned pk2(bf x, bf y) { return sh16(x) | (sh16(y) << 16); }
__device__ __forceinline__ unsigned pkf(float x, float y) { bf2 r = __floats2bfloat162_rn(x, y); return *(unsigned*)&r; }
__device__ __forceinline__ float2 up2(unsigned u) { bf2 r = *(bf2*)&u; return __bfloat1622float2(r); }
// prefix mask of allocation m at dims d and d+1
__device__ __forceinline__ float2 mfac(float m, int d) {
    float a = m - (float)d, b = a - 1.f;
    return make_float2(a > 0.f ? (a < 1.f ? a : 1.f) : 0.f, b > 0.f ? (b < 1.f ? b : 1.f) : 0.f);
}
__device__ __forceinline__ float mfac1(float m, int d) { float a = m - (float)d; return a > 0.f ? (a < 1.f ? a : 1.f) : 0.f; }

// D = A . B,  A row-major 16x16, B n-major 16x8 (row n, col k), C fp32 16x8
__device__ __forceinline__ void mma(float* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// A fragment of a row-major tile (ld = row stride): rows r0+g, r0+g+8; cols c0+2i2 (+1, +8, +9)
__device__ __forceinline__ void ldA(const bf* base, int ld, int r0, int c0, int g, int i2, unsigned* a) {
    a[0] = *(const unsigned*)(base + (r0 + g) * ld + c0 + 2 * i2);
    a[1] = *(const unsigned*)(base + (r0 + g + 8) * ld + c0 + 2 * i2);
    a[2] = *(const unsigned*)(base + (r0 + g) * ld + c0 + 2 * i2 + 8);
    a[3] = *(const unsigned*)(base + (r0 + g + 8) * ld + c0 + 2 * i2 + 8);
}
// B fragment, B stored n-major (row n, col k): rows r0+g, cols c0+2i2 (+1, +8, +9)
__device__ __forceinline__ void ldBT(const bf* base, int ld, int r0, int c0, int g, int i2, unsigned* b) {
    b[0] = *(const unsigned*)(base + (r0 + g) * ld + c0 + 2 * i2);
    b[1] = *(const unsigned*)(base + (r0 + g) * ld + c0 + 2 * i2 + 8);
}
// B fragment, B stored k-major (row k, col n): elements (k0+2i2, +1, +8, +9)[n0+g]
__device__ __forceinline__ void ldBK(const bf* base, int ld, int k0, int n0, int g, int i2, unsigned* b) {
    b[0] = pk2(base[(k0 + 2 * i2) * ld + n0 + g], base[(k0 + 2 * i2 + 1) * ld + n0 + g]);
    b[1] = pk2(base[(k0 + 2 * i2 + 8) * ld + n0 + g], base[(k0 + 2 * i2 + 9) * ld + n0 + g]);
}
// A fragment of a TRANSPOSED row-major tile: A[m][n] = base[(n0+n)][m0+m], m = rows of the product
__device__ __forceinline__ void ldAT(const bf* base, int ld, int m0, int n0, int g, int i2, unsigned* a) {
    a[0] = pk2(base[(n0 + 2 * i2) * ld + m0 + g], base[(n0 + 2 * i2 + 1) * ld + m0 + g]);
    a[1] = pk2(base[(n0 + 2 * i2) * ld + m0 + g + 8], base[(n0 + 2 * i2 + 1) * ld + m0 + g + 8]);
    a[2] = pk2(base[(n0 + 2 * i2 + 8) * ld + m0 + g], base[(n0 + 2 * i2 + 9) * ld + m0 + g]);
    a[3] = pk2(base[(n0 + 2 * i2 + 8) * ld + m0 + g + 8], base[(n0 + 2 * i2 + 9) * ld + m0 + g + 8]);
}
// c = D[g][2i2], D[g][2i2+1], D[g+8][2i2], D[g+8][2i2+1]
__device__ __forceinline__ void cstore(float* p, int ld, int g, int i2, const float* c) {
    p[g * ld + 2 * i2] = c[0]; p[g * ld + 2 * i2 + 1] = c[1]; p[(g + 8) * ld + 2 * i2] = c[2]; p[(g + 8) * ld + 2 * i2 + 1] = c[3];
}
__device__ __forceinline__ void caccum(float* p, int ld, int g, int i2, const float* c) {
    p[g * ld + 2 * i2] += c[0]; p[g * ld + 2 * i2 + 1] += c[1]; p[(g + 8) * ld + 2 * i2] += c[2]; p[(g + 8) * ld + 2 * i2 + 1] += c[3];
}

// Gather one FT-fact tile from the row versions.  Keys are masked to their allocated prefix (raw bf16,
// zero beyond) and then scaled by 1/kn, kn = max(sqrt(sum of squares of the masked key), 1e-6) (fp32,
// fractional edge included); values are masked and rounded to bf16.  K0 / V0 hold the raw key / value at
// the fractional edge dim when there is one.  Needs a __syncthreads() before and after by the caller.
template <int FT, int NT>
__device__ __forceinline__ void load_tile(const bf* Kver, const bf* Vver, const int* Lc, const float* mc,
                                          long kbase, long vbase, long hstride, int nv, int D,
                                          bf* KT, bf* VT, float* ssq, float* kn, float* K0, float* V0, int tid) {
    const int CH = D / 8;
    if (tid < FT) { ssq[tid] = 0.f; K0[tid] = 0.f; V0[tid] = 0.f; }
    __syncthreads();
    for (int c = tid; c < FT * CH; c += NT) {
        const int f = c / CH, d = (c % CH) * 8;
        const int tok = (f < nv) ? Lc[f] : -1;
        const float m = (tok >= 0) ? mc[f] : 0.f;
        U16 k, v;
        if (tok >= 0) {
            k.f = *(const float4*)(Kver + kbase + (long)tok * hstride + d);
            v.f = *(const float4*)(Vver + vbase + (long)tok * hstride + d);
        } else { k.f = make_float4(0.f, 0.f, 0.f, 0.f); v.f = k.f; }
        float s = 0.f;
        const int d0 = (int)m;
        const bool edge = (m - (float)d0) > 0.f;
        bf2 ko[4], vo[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 kk = __bfloat1622float2(k.h[j]), vv = __bfloat1622float2(v.h[j]);
            float2 fc = mfac(m, d + 2 * j);
            const float a0 = kk.x * fc.x, a1 = kk.y * fc.y;
            s += a0 * a0 + a1 * a1;
            ko[j] = __floats2bfloat162_rn(fc.x > 0.f ? kk.x : 0.f, fc.y > 0.f ? kk.y : 0.f);
            vo[j] = __floats2bfloat162_rn(vv.x * fc.x, vv.y * fc.y);
            if (edge && d0 >= d && d0 < d + 8) { const int o = d0 - d; K0[f] = (o & 1) ? kk.y : kk.x; V0[f] = (o & 1) ? vv.y : vv.x; }
        }
        for (int j = 0; j < 4; j++) {
            KT[f * D + d + 2 * j] = ko[j].x; KT[f * D + d + 2 * j + 1] = ko[j].y;
            VT[f * D + d + 2 * j] = vo[j].x; VT[f * D + d + 2 * j + 1] = vo[j].y;
        }
        if (tok >= 0) atomicAdd(ssq + f, s);
    }
    __syncthreads();
    if (tid < FT) kn[tid] = fmaxf(sqrtf(ssq[tid]), 1e-6f);
    __syncthreads();
    for (int c = tid; c < FT * CH; c += NT) {
        const int f = c / CH, d = (c % CH) * 8;
        if (f >= nv || Lc[f] < 0) continue;
        const float inv = 1.f / kn[f], m = mc[f];
        bf2 o[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 x = __bfloat1622float2(*((bf2*)(KT + f * D + d + 2 * j)));
            float2 fc = mfac(m, d + 2 * j);
            o[j] = __floats2bfloat162_rn(x.x * fc.x * inv, x.y * fc.y * inv);
        }
        for (int j = 0; j < 4; j++) { KT[f * D + d + 2 * j] = o[j].x; KT[f * D + d + 2 * j + 1] = o[j].y; }
    }
    __syncthreads();
}
