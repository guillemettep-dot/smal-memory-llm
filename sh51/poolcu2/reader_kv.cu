// reader_kv.cu -- the pool reader's key / value backward, organised by FACT (token) instead of by query block.
// @D@ @M@ substituted in Python.  One CTA (256 threads) per (b, h, tile of FT = 16 consecutive tokens).  The CTA keeps
// the tile's raw keys / values in shared memory and walks the query blocks j that can see them (j > s / G, while the
// token is still in its slot of snapshot j); per block it recomputes, bit-identically to read_fwd / read_bwd,
//   kn, Ku = bf16(k*mask(m_j) / kn), Vm = bf16(v*mask(m_j)), s = bf16(q . Ku), P = exp(s e ts - lse), dP = dO . Vm^T,
//   dl = P (dP - Delta), dsc = bf16(dl e ts)
// and accumulates in registers
//   dV += (bf16(P)^T . dO) * mask(m_j)
//   dK += ((dsc^T . q) - ((dsc^T . q) . Ku) Ku) / kn * mask(m_j)
// and writes dm(j, slot) (the fractional-edge terms) straight into the dense snapshot layout.  Each (j, slot) entry
// and each token belong to exactly one CTA: plain stores, no atomics into global memory.
#define D_   @D@
#define M_   @M@
#define LD   (D_ + 8)
#define NT   256
#define NW   8
#define DW   (D_ / NW)
#define NTW  (DW / 8)
#define FT   16

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// the unit key / masked value at (token row t, dims d, d+1), exactly as load_facts computes them
__device__ __forceinline__ unsigned kupair(const bf* raw, int t, int d, float m, float inv) {
    const float2 x = up2(*(const unsigned*)(raw + t * LD + d)), fc = mfac(m, d);
    const float k0 = x.x * fc.x, k1 = x.y * fc.y;
    return pkf(k0 * inv, k1 * inv);
}
__device__ __forceinline__ unsigned vmpair(const bf* raw, int t, int d, float m) {
    const float2 x = up2(*(const unsigned*)(raw + t * LD + d)), fc = mfac(m, d);
    return pkf(x.x * fc.x, x.y * fc.y);
}

extern "C" __global__ void __launch_bounds__(NT, 1) read_bwd_kv(
    const bf* __restrict__ q, const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ L,
    const float* __restrict__ ms, const int* __restrict__ R, const float* __restrict__ ts, const float* __restrict__ e_ptr,
    int has_ts, const float* __restrict__ lse, const float* __restrict__ delta, const bf* __restrict__ gout,
    float* __restrict__ dK, float* __restrict__ dV, float* __restrict__ dms, int NB, int H, int T, int G, int N, int F, int NTILE,
    float* __restrict__ prof)
{
    const bool PRF = prof != nullptr && blockIdx.x == 0 && threadIdx.x == 0;
    unsigned long long pacc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, pt0 = 0, pt1; int pit = 0;
#define GT(r) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r))
#define PMARK(i) if (PRF) { GT(pt1); pacc[i] += pt1 - pt0; pt0 = pt1; }
    if (PRF) GT(pt0);
    extern __shared__ __align__(16) unsigned char sm_[];
    bf* Q  = (bf*)sm_;                       // [M_][LD]
    bf* GO = Q + M_ * LD;                    // [M_][LD]
    bf* KR = GO + M_ * LD;                   // [FT][LD]  raw keys of the tile
    bf* VR = KR + FT * LD;                   // [FT][LD]  raw values
    float* Sa = (float*)(VR + FT * LD);      // [M_][FT + 1]
    float* Pa = Sa + M_ * (FT + 1);          // [M_][FT + 1]
    bf* PB = (bf*)(Pa + M_ * (FT + 1));      // [M_][FT]
    bf* DS = PB + M_ * FT;                   // [M_][FT]
    __shared__ float s_m[FT], s_kn[FT], s_inv[FT], s_dm[FT], s_lse[M_], s_del[M_], s_ets[M_], s_red[FT][NW];
    __shared__ int s_jw[FT], s_slot[FT], s_gone[FT], s_live[FT];
    const int pid = blockIdx.x, tile = pid % NTILE, h = (pid / NTILE) % H, b = pid / (NTILE * H);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, i2 = lane & 3;
    const int s0 = tile * FT;
    const long hstride = (long)H * D_, kbase = ((long)b * T * H + h) * D_;
    const float e = e_ptr[0];
    const int NF = N * F;
    for (int i = tid; i < FT * D_ / 8; i += NT) {
        const int t = i / (D_ / 8), c = (i % (D_ / 8)) * 8, s = s0 + t;
        float4 kz = make_float4(0.f, 0.f, 0.f, 0.f), vz = kz;
        if (s < T) { kz = *(const float4*)(K + kbase + (long)s * hstride + c); vz = *(const float4*)(V + kbase + (long)s * hstride + c); }
        *(float4*)(KR + t * LD + c) = kz;
        *(float4*)(VR + t * LD + c) = vz;
    }
    if (tid < FT) {
        const int s = s0 + tid, jw = s / G + 1;
        int slot = -1;
        if (s < T && jw < NB) {
            const int n = R[((long)b * T + s) * H + h];
            const int* Lp = L + (((size_t)b * NB + jw) * H + h) * NF + (size_t)n * F;
            for (int f = 0; f < F; f++) if (Lp[f] == s) { slot = n * F + f; break; }
        }
        s_jw[tid] = jw; s_slot[tid] = slot; s_gone[tid] = (slot < 0); s_dm[tid] = 0.f;
    }
    float accV[NTW][4], accK[NTW][4];
    #pragma unroll
    for (int n = 0; n < NTW; n++)
        #pragma unroll
        for (int x = 0; x < 4; x++) { accV[n][x] = 0.f; accK[n][x] = 0.f; }

    for (int j = s0 / G + 1; j < NB; j++) {
        __syncthreads();
        PMARK(0)
        if (tid < FT) {
            int live = 0; float m = 0.f;
            if (!s_gone[tid] && j >= s_jw[tid]) {
                const size_t ix = (((size_t)b * NB + j) * H + h) * NF + s_slot[tid];
                if (L[ix] == s0 + tid) { live = 1; m = ms[ix]; } else s_gone[tid] = 1;    // a slot never gets its token back
            }
            s_live[tid] = live; s_m[tid] = m;
        }
        __syncthreads();
        int left = 0, anylive = 0;
        #pragma unroll
        for (int t = 0; t < FT; t++) { left |= !s_gone[t]; anylive |= s_live[t]; }
        if (!left) break;
        if (!anylive) continue;
        PMARK(1)
        if (PRF) pit++;
        const size_t qb = ((size_t)b * NB + j) * H + h;
        for (int i = tid; i < M_ * D_ / 8; i += NT) {
            const int r = i / (D_ / 8), c = (i % (D_ / 8)) * 8;
            *(float4*)(Q + r * LD + c) = *(const float4*)(q + qb * M_ * D_ + r * D_ + c);
            *(float4*)(GO + r * LD + c) = *(const float4*)(gout + qb * M_ * D_ + r * D_ + c);
        }
        if (tid < M_) { s_lse[tid] = lse[qb * M_ + tid]; s_del[tid] = delta[qb * M_ + tid]; s_ets[tid] = e * (has_ts ? ts[qb * M_ + tid] : 1.f); }
        PMARK(2)
        // key norms at this block's allocations (load_facts' order: lane chunks, then the warp reduction)
        for (int t = w; t < FT; t += NW) {
            const float m = s_m[t];
            float s = 0.f;
            #pragma unroll
            for (int c = 0; c < D_ / 256; c++) {
                const int d = (c * 32 + lane) * 8;
                U16 uk; uk.f = *(const float4*)(KR + t * LD + d);
                #pragma unroll
                for (int x = 0; x < 4; x++) {
                    const float2 a = __bfloat1622float2(uk.h[x]);
                    const float2 fc = mfac(m, d + 2 * x);
                    const float k0 = a.x * fc.x, k1 = a.y * fc.y;
                    s += k0 * k0 + k1 * k1;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) { const float kn = fmaxf(sqrtf(s), 1e-6f); s_kn[t] = kn; s_inv[t] = 1.f / kn; }
        }
        __syncthreads();
        PMARK(3)
        {   // warps 0-3: S = Q . Ku^T ; warps 4-7: dP = dO . Vm^T.  tile (mt, nt) = ((w&3)>>1, w&1), as read_bwd
            const int mt = (w & 3) >> 1, ntl = w & 1, t = ntl * 8 + g;
            const bool isS = w < 4;
            const bf* A = isS ? Q : GO;
            const bf* RAW = isS ? KR : VR;
            const float m = s_m[t], inv = s_inv[t];
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            unsigned a[4], bb[2];
            #pragma unroll 4
            for (int kk = 0; kk < D_ / 16; kk++) {
                ldA(A, LD, mt * 16, kk * 16, g, i2, a);
                const int d = kk * 16 + 2 * i2;
                if (isS) { bb[0] = kupair(RAW, t, d, m, inv); bb[1] = kupair(RAW, t, d + 8, m, inv); }
                else     { bb[0] = vmpair(RAW, t, d, m);      bb[1] = vmpair(RAW, t, d + 8, m); }
                mma(c, a, bb);
            }
            cstore((isS ? Sa : Pa) + (mt * 16) * (FT + 1) + ntl * 8, FT + 1, g, i2, c);
        }
        __syncthreads();
        PMARK(4)
        for (int i = tid; i < M_ * FT; i += NT) {
            const int r = i / FT, f = i % FT;
            float p = 0.f, dl = 0.f;
            if (s_live[f]) {
                const float s = bfr(Sa[r * (FT + 1) + f]);
                p = __expf(s * s_ets[r] - s_lse[r]);
                dl = p * (Pa[r * (FT + 1) + f] - s_del[r]);
            }
            PB[r * FT + f] = __float2bfloat16_rn(p);
            DS[r * FT + f] = __float2bfloat16_rn(dl * s_ets[r]);
        }
        __syncthreads();
        PMARK(5)
        // dVm = bf16(P)^T . dO, masked into the register accumulator; the value part of dm at the fractional edge
        {
            unsigned a0[4], a1[4];
            ldAT(PB, FT, 0, 0, g, i2, a0);
            ldAT(PB, FT, 0, 16, g, i2, a1);
            #pragma unroll
            for (int n = 0; n < NTW; n++) {
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                unsigned bb[2];
                ldBK(GO, LD, 0, w * DW + n * 8, g, i2, bb); mma(c, a0, bb);
                ldBK(GO, LD, 16, w * DW + n * 8, g, i2, bb); mma(c, a1, bb);
                const int d = w * DW + n * 8 + 2 * i2;
                #pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    const int t = g + 8 * hf;
                    if (!s_live[t]) continue;
                    const float m = s_m[t];
                    const float2 fc = mfac(m, d);
                    accV[n][2 * hf] += c[2 * hf] * fc.x;
                    accV[n][2 * hf + 1] += c[2 * hf + 1] * fc.y;
                    const int d0 = (int)m;
                    if ((m - (float)d0) > 0.f && (d0 == d || d0 == d + 1))
                        atomicAdd(&s_dm[t], (d0 == d ? c[2 * hf] : c[2 * hf + 1]) * __bfloat162float(VR[t * LD + d0]));
                }
            }
        }
        // dKu = dsc^T . Q, then the key prep adjoint dkm = (gu - (gu . Ku) Ku) / kn, masked
        {
            unsigned a0[4], a1[4];
            ldAT(DS, FT, 0, 0, g, i2, a0);
            ldAT(DS, FT, 0, 16, g, i2, a1);
            float gu[NTW][4];
            float sg[2] = {0.f, 0.f};
            #pragma unroll
            for (int n = 0; n < NTW; n++) {
                gu[n][0] = gu[n][1] = gu[n][2] = gu[n][3] = 0.f;
                unsigned bb[2];
                ldBK(Q, LD, 0, w * DW + n * 8, g, i2, bb); mma(gu[n], a0, bb);
                ldBK(Q, LD, 16, w * DW + n * 8, g, i2, bb); mma(gu[n], a1, bb);
                const int d = w * DW + n * 8 + 2 * i2;
                #pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    const int t = g + 8 * hf;
                    const float2 ku = up2(kupair(KR, t, d, s_m[t], s_inv[t]));
                    sg[hf] += gu[n][2 * hf] * ku.x + gu[n][2 * hf + 1] * ku.y;
                }
            }
            #pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                float s = sg[hf];
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                if (i2 == 0) s_red[g + 8 * hf][w] = s;
            }
            __syncthreads();
            #pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int t = g + 8 * hf;
                if (!s_live[t]) continue;
                float sgk = 0.f;
                #pragma unroll
                for (int x = 0; x < NW; x++) sgk += s_red[t][x];
                const float m = s_m[t], ik = 1.f / s_kn[t], inv = s_inv[t];
                const int d0 = (int)m;
                const bool edge = (m - (float)d0) > 0.f;
                #pragma unroll
                for (int n = 0; n < NTW; n++) {
                    const int d = w * DW + n * 8 + 2 * i2;
                    const float2 fc = mfac(m, d);
                    if (fc.x <= 0.f) continue;
                    const float2 ku = up2(kupair(KR, t, d, m, inv));
                    const float dk0 = (gu[n][2 * hf] - sgk * ku.x) * ik, dk1 = (gu[n][2 * hf + 1] - sgk * ku.y) * ik;
                    accK[n][2 * hf] += dk0 * fc.x;
                    if (fc.y > 0.f) accK[n][2 * hf + 1] += dk1 * fc.y;
                    if (edge && (d0 == d || d0 == d + 1))
                        atomicAdd(&s_dm[t], (d0 == d ? dk0 : dk1) * __bfloat162float(KR[t * LD + d0]));
                }
            }
        }
        __syncthreads();
        PMARK(6)
        if (tid < FT) {
            if (s_live[tid]) dms[(((size_t)b * NB + j) * H + h) * NF + s_slot[tid]] = s_dm[tid];
            s_dm[tid] = 0.f;
        }
    }
    if (PRF) { for (int i = 0; i < 7; i++) prof[i] = (float)(pacc[i] * 1e-3); prof[7] = (float)pit; }
    #pragma unroll
    for (int n = 0; n < NTW; n++) {
        const int d = w * DW + n * 8 + 2 * i2;
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int s = s0 + g + 8 * hf;
            if (s >= T) continue;
            const long o = kbase + (long)s * hstride + d;
            *(float2*)(dK + o) = make_float2(accK[n][2 * hf], accK[n][2 * hf + 1]);
            *(float2*)(dV + o) = make_float2(accV[n][2 * hf], accV[n][2 * hf + 1]);
        }
    }
}
