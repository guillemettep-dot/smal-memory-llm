// reader.cu -- the pool memory reader on tensor cores, forward and backward.  @D@ @M@ substituted in Python.
// One block (256 threads, 8 warps) per (b, block j, head).  The block's M = 32 queries read the live facts of
// snapshot j (compact list Lc / mc, Vcap long, entries < 0 are empty) in tiles of FT facts:
//   unit key  Ku = bf16(k*mask(m) / max(|k*mask(m)|, 1e-6)),  masked value Vm = bf16(v*mask(m))   (as _prep_fwd_k)
//   s = bf16(q . Ku)  (as the bf16 einsum),  logit = s * e * ts_m,  att = softmax over the facts,  out = att . Vm
// Forward: online softmax; out bf16 and the row log-sum-exp (logit units) for the backward.
// Backward (flash style, recomputes the tiles): with P = exp(logit - lse), dP = dO . Vm^T, Delta = dO . O,
//   dl = P (dP - Delta), de += dl s ts, dts_m += dl s e, dsc = bf16(dl e ts)
//   dq += dsc . Ku,  dKu = dsc^T . q,  dVm = bf16(P)^T . dO
//   then the prep adjoint per fact: dkm = dKu/kn - (dKu . km) km / kn^3, dK += dkm*mask, dV += dVm*mask (fp32 atomics
//   into (B,T,H,D)), dm += dkm[d0] k[d0] + dVm[d0] v[d0] at the fractional edge d0 = floor(m).
#define D_   @D@
#define M_   @M@
#define LD   (D_ + 8)            // padded smem row (bf16 elements): conflict-free fragment loads
#define NT   256
#define NW   8
#define DW   (D_ / NW)           // dims per warp in the value / gradient products
#define NTW  (DW / 8)            // n-tiles (8 wide) per warp
#define KCL  ((D_ / 8 + 31) / 32) // 8-element chunks per lane per fact row (lanes past D_/8 idle when D_ < 256)
#define NEGF (-1e30f)
#ifndef SKIP
#define SKIP @SKIP@
#endif

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Load FT facts of the compact list (from position p0) into KU / VM (stride LD); per fact: kn, token (-1 empty), m.
template <int FT>
__device__ __forceinline__ void load_facts(const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ Lcp,
                                           const float* __restrict__ mcp, int p0, int pend, long kbase, long hstride,
                                           bf* KU, bf* VM, float* s_kn, int* s_tok, float* s_m, int w, int lane) {
    for (int f = w; f < FT; f += NW) {
        const int p = p0 + f;
        const int tok = (p < pend) ? Lcp[p] : -1;
        const float m = (tok >= 0) ? mcp[p] : 0.f;
        float kv[KCL][8], vv[KCL][8];
        float s = 0.f;
        #pragma unroll
        for (int c = 0; c < KCL; c++) {
            const int d = (c * 32 + lane) * 8;
            U16 uk, uv;
            if (tok >= 0 && d < D_) {
                uk.f = *(const float4*)(K + kbase + (long)tok * hstride + d);
                uv.f = *(const float4*)(V + kbase + (long)tok * hstride + d);
            } else { uk.f = make_float4(0.f, 0.f, 0.f, 0.f); uv.f = uk.f; }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const float2 a = __bfloat1622float2(uk.h[e]), b2 = __bfloat1622float2(uv.h[e]);
                const float2 fc = mfac(m, d + 2 * e);
                kv[c][2 * e] = a.x * fc.x; kv[c][2 * e + 1] = a.y * fc.y;
                vv[c][2 * e] = b2.x * fc.x; vv[c][2 * e + 1] = b2.y * fc.y;
                s += kv[c][2 * e] * kv[c][2 * e] + kv[c][2 * e + 1] * kv[c][2 * e + 1];
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float kn = fmaxf(sqrtf(s), 1e-6f), inv = 1.f / kn;
        #pragma unroll
        for (int c = 0; c < KCL; c++) {
            const int d = (c * 32 + lane) * 8;
            if (d >= D_) continue;
            U16 ok, ov;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                ok.h[e] = __floats2bfloat162_rn(kv[c][2 * e] * inv, kv[c][2 * e + 1] * inv);
                ov.h[e] = __floats2bfloat162_rn(vv[c][2 * e], vv[c][2 * e + 1]);
            }
            *(float4*)(KU + f * LD + d) = ok.f;
            *(float4*)(VM + f * LD + d) = ov.f;
        }
        if (lane == 0) { s_kn[f] = kn; s_tok[f] = tok; s_m[f] = m; }
    }
}

// ============================================ forward ============================================
#define FTF 32
extern "C" __global__ void __launch_bounds__(NT, 1) read_fwd(
    const bf* __restrict__ q, const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ Lc,
    const float* __restrict__ mc, const float* __restrict__ ts, const float* __restrict__ e_ptr, int has_ts,
    bf* __restrict__ out, float* __restrict__ lse, int NB, int H, int T, int G, int NF, int Vcap)
{
    extern __shared__ __align__(16) unsigned char sm_[];
    bf* Q  = (bf*)sm_;                       // [M_][LD]
    bf* KU = Q + M_ * LD;                    // [FTF][LD]
    bf* VM = KU + FTF * LD;                  // [FTF][LD]
    float* Ss = (float*)(VM + FTF * LD);     // [M_][FTF + 1]
    bf* PB = (bf*)(Ss + M_ * (FTF + 1));     // [M_][FTF]
    __shared__ float s_kn[FTF], s_m[FTF], s_rm[M_], s_rl[M_], s_sc[M_], s_ets[M_];
    __shared__ int s_tok[FTF];
    // grid order: blocks fastest (late, heavy blocks first) within one (b, h): the CTAs in flight share one head's K / V /
    // dK / dV, which stay in L2
    const int pid = blockIdx.x, j = NB - 1 - pid % NB, h = (pid / NB) % H, b = pid / (H * NB);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, i2 = lane & 3;
    const size_t qb = ((size_t)b * NB + j) * H + h;
    const long hstride = (long)H * D_, kbase = ((long)b * T * H + h) * D_;
    const int* Lcp = Lc + qb * Vcap;
    const float* mcp = mc + qb * Vcap;
    const float e = e_ptr[0];
    const int pend = min(Vcap, min(NF, j * G));
    for (int i = tid; i < M_ * D_ / 8; i += NT) { const int r = i / (D_ / 8), c = (i % (D_ / 8)) * 8; *(float4*)(Q + r * LD + c) = *(const float4*)(q + qb * M_ * D_ + r * D_ + c); }
    if (tid < M_) { s_rm[tid] = NEGF; s_rl[tid] = 0.f; s_ets[tid] = e * (has_ts ? ts[qb * M_ + tid] : 1.f); }
    float acc[2][NTW][4];
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int n = 0; n < NTW; n++) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
    __syncthreads();
    for (int p0 = 0; p0 < pend; p0 += FTF) {
        if (!(SKIP & 4) || p0 == 0) load_facts<FTF>(K, V, Lcp, mcp, p0, pend, kbase, hstride, KU, VM, s_kn, s_tok, s_m, w, lane);
        __syncthreads();
        {   // scores: warp w -> rows (w/4)*16.., facts (w%4)*8..
            const int mt = w >> 2, ntl = w & 3;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            unsigned a[4], bb[2];
            #pragma unroll 4
            for (int kk = 0; kk < D_ / 16; kk++) {
                ldA(Q, LD, mt * 16, kk * 16, g, i2, a);
                ldBT(KU, LD, ntl * 8, kk * 16, g, i2, bb);
                mma(c, a, bb);
            }
            cstore(Ss + (mt * 16) * (FTF + 1) + ntl * 8, FTF + 1, g, i2, c);
        }
        __syncthreads();
        // online softmax: warp w owns rows 4w..4w+3, lane = fact
        for (int r = w * 4; r < w * 4 + 4; r++) {
            const bool ok = s_tok[lane] >= 0;
            const float lg = ok ? bfr(Ss[r * (FTF + 1) + lane]) * s_ets[r] : NEGF;
            float mx = lg;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = s_rm[r], mn = fmaxf(mo, mx);
            const float p = ok ? __expf(lg - mn) : 0.f;
            float sp = p;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            PB[r * FTF + lane] = __float2bfloat16_rn(p);
            if (lane == 0) {
                const float sc = (mo == NEGF) ? 0.f : __expf(mo - mn);
                s_sc[r] = sc; s_rl[r] = s_rl[r] * sc + sp; s_rm[r] = mn;
            }
        }
        __syncthreads();
        // O = O * sc + P . VM   (warp w owns dims w*DW .. +DW)
        #pragma unroll
        for (int mt = 0; mt < 2 && !(SKIP & 8); mt++) {
            const float sc0 = s_sc[mt * 16 + g], sc8 = s_sc[mt * 16 + g + 8];
            unsigned a0[4], a1[4];
            ldA(PB, FTF, mt * 16, 0, g, i2, a0);
            ldA(PB, FTF, mt * 16, 16, g, i2, a1);
            #pragma unroll
            for (int n = 0; n < NTW; n++) {
                float* c = acc[mt][n];
                c[0] *= sc0; c[1] *= sc0; c[2] *= sc8; c[3] *= sc8;
                unsigned bb[2];
                ldBK(VM, LD, 0, w * DW + n * 8, g, i2, bb); mma(c, a0, bb);
                ldBK(VM, LD, 16, w * DW + n * 8, g, i2, bb); mma(c, a1, bb);
            }
        }
        __syncthreads();
    }
    bf* op = out + qb * M_ * D_;
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        const int r0 = mt * 16 + g;
        const float l0 = s_rl[r0], l8 = s_rl[r0 + 8];
        #pragma unroll
        for (int n = 0; n < NTW; n++) {
            const int d = w * DW + n * 8 + 2 * i2;
            *(unsigned*)(op + r0 * D_ + d) = (l0 > 0.f) ? pkf(acc[mt][n][0] / l0, acc[mt][n][1] / l0) : 0u;
            *(unsigned*)(op + (r0 + 8) * D_ + d) = (l8 > 0.f) ? pkf(acc[mt][n][2] / l8, acc[mt][n][3] / l8) : 0u;
        }
    }
    if (tid < M_) lse[qb * M_ + tid] = (s_rl[tid] > 0.f) ? s_rm[tid] + __logf(s_rl[tid]) : 0.f;
}

// ============================================ backward ============================================
#define FTB 16
extern "C" __global__ void __launch_bounds__(NT, 1) read_bwd(
    const bf* __restrict__ q, const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ Lc,
    const float* __restrict__ mc, const float* __restrict__ ts, const float* __restrict__ e_ptr, int has_ts,
    const bf* __restrict__ out, const float* __restrict__ lse, const bf* __restrict__ gout,
    bf* __restrict__ dq, float* __restrict__ dK, float* __restrict__ dV, float* __restrict__ dmc,
    float* __restrict__ dts, float* __restrict__ de, int NB, int H, int T, int G, int NF, int Vcap, float* __restrict__ delta_out,
    const int* __restrict__ Lidx, int dense)
{
    extern __shared__ __align__(16) unsigned char sm_[];
    bf* Q  = (bf*)sm_;                       // [M_][LD]
    bf* GO = Q + M_ * LD;                    // [M_][LD]  dO
    bf* KU = GO + M_ * LD;                   // [FTB][LD]
    bf* VM = KU + FTB * LD;                  // [FTB][LD]
    float* Sa = (float*)(VM + FTB * LD);     // [M_][FTB + 1]  scores
    float* Pa = Sa + M_ * (FTB + 1);         // [M_][FTB + 1]  dP
    bf* PB = (bf*)(Pa + M_ * (FTB + 1));     // [M_][FTB]  bf16 P
    bf* DS = PB + M_ * FTB;                  // [M_][FTB]  bf16 dsc
    __shared__ float s_kn[FTB], s_m[FTB], s_lse[M_], s_del[M_], s_ets[M_], s_ts[M_], s_dts[M_], s_red[FTB][NW], s_de[NW];
    __shared__ int s_tok[FTB], s_li[FTB];
    // grid order: blocks fastest (late, heavy blocks first) within one (b, h): the CTAs in flight share one head's K / V /
    // dK / dV, which stay in L2
    const int pid = blockIdx.x, j = NB - 1 - pid % NB, h = (pid / NB) % H, b = pid / (H * NB);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, i2 = lane & 3;
    const size_t qb = ((size_t)b * NB + j) * H + h;
    const long hstride = (long)H * D_, kbase = ((long)b * T * H + h) * D_;
    const int* Lcp = Lc + qb * Vcap;
    const float* mcp = mc + qb * Vcap;
    // dm goes to the compact list (dense == 0: dmc is (.., Vcap)) or straight into the dense snapshot layout
    // (dense == 1: dmc is (.., NF), entry Lidx[p]); every (j, slot) belongs to this CTA alone
    float* dmp = dmc + qb * (dense ? NF : Vcap);
    const int* Lip = Lidx + qb * Vcap;
    const float e = e_ptr[0];
    const int pend = min(Vcap, min(NF, j * G));
    for (int i = tid; i < M_ * D_ / 8; i += NT) {
        const int r = i / (D_ / 8), c = (i % (D_ / 8)) * 8;
        *(float4*)(Q + r * LD + c) = *(const float4*)(q + qb * M_ * D_ + r * D_ + c);
        *(float4*)(GO + r * LD + c) = *(const float4*)(gout + qb * M_ * D_ + r * D_ + c);
    }
    // Delta_m = dO . O, warp per row
    for (int r = w; r < M_; r += NW) {
        float s = 0.f;
        for (int d = lane * 2; d < D_; d += 64) {
            const float2 a = up2(*(const unsigned*)(gout + (qb * M_ + r) * D_ + d)), o = up2(*(const unsigned*)(out + (qb * M_ + r) * D_ + d));
            s += a.x * o.x + a.y * o.y;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            s_del[r] = s; s_lse[r] = lse[qb * M_ + r]; delta_out[qb * M_ + r] = s;
            s_ts[r] = has_ts ? ts[qb * M_ + r] : 1.f; s_ets[r] = e * s_ts[r]; s_dts[r] = 0.f;
        }
    }
    float accq[2][NTW][4];
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int n = 0; n < NTW; n++) accq[a][n][0] = accq[a][n][1] = accq[a][n][2] = accq[a][n][3] = 0.f;
    float de_l = 0.f;
    __syncthreads();
    for (int p0 = 0; p0 < pend; p0 += FTB) {
        load_facts<FTB>(K, V, Lcp, mcp, p0, pend, kbase, hstride, KU, VM, s_kn, s_tok, s_m, w, lane);
        if (tid < FTB) s_li[tid] = dense ? ((p0 + tid < pend) ? Lip[p0 + tid] : 0) : (p0 + tid);
        __syncthreads();
        {   // warps 0-3: S = Q . KU^T ; warps 4-7: dP = dO . VM^T.  tile (mt, nt) = ((w&3)>>1, w&1)
            const int mt = (w & 3) >> 1, ntl = w & 1;
            const bf* A = (w < 4) ? Q : GO;
            const bf* Bm = (w < 4) ? KU : VM;
            float* dst = (w < 4) ? Sa : Pa;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            unsigned a[4], bb[2];
            #pragma unroll 4
            for (int kk = 0; kk < D_ / 16; kk++) {
                ldA(A, LD, mt * 16, kk * 16, g, i2, a);
                ldBT(Bm, LD, ntl * 8, kk * 16, g, i2, bb);
                mma(c, a, bb);
            }
            cstore(dst + (mt * 16) * (FTB + 1) + ntl * 8, FTB + 1, g, i2, c);
        }
        __syncthreads();
        // elementwise: 32 x 16 entries, 2 per thread
        for (int i = tid; i < M_ * FTB; i += NT) {
            const int r = i / FTB, f = i % FTB;
            float p = 0.f, dl = 0.f, s = 0.f;
            if (s_tok[f] >= 0) {
                s = bfr(Sa[r * (FTB + 1) + f]);
                p = __expf(s * s_ets[r] - s_lse[r]);
                dl = p * (Pa[r * (FTB + 1) + f] - s_del[r]);
            }
            PB[r * FTB + f] = __float2bfloat16_rn(p);
            DS[r * FTB + f] = __float2bfloat16_rn(dl * s_ets[r]);
            de_l += dl * s * s_ts[r];
            Sa[r * (FTB + 1) + f] = dl * s * e;            // dts contribution, summed per row below
        }
        __syncthreads();
        if (tid < M_) { float s = 0.f; for (int f = 0; f < FTB; f++) s += Sa[tid * (FTB + 1) + f]; s_dts[tid] += s; }
        // dq += DS . KU   (k = 16 facts, one k-step)
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            unsigned a[4];
            ldA(DS, FTB, mt * 16, 0, g, i2, a);
            #pragma unroll
            for (int n = 0; n < NTW; n++) { unsigned bb[2]; ldBK(KU, LD, 0, w * DW + n * 8, g, i2, bb); mma(accq[mt][n], a, bb); }
        }
        // dVm = PB^T . dO  (16 facts x DW dims per warp, k = 32 queries); scatter dV and the value part of dm
        if (!(SKIP & 1)) {
            unsigned a0[4], a1[4];
            ldAT(PB, FTB, 0, 0, g, i2, a0);
            ldAT(PB, FTB, 0, 16, g, i2, a1);
            #pragma unroll
            for (int n = 0; n < NTW; n++) {
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                unsigned bb[2];
                ldBK(GO, LD, 0, w * DW + n * 8, g, i2, bb); mma(c, a0, bb);
                ldBK(GO, LD, 16, w * DW + n * 8, g, i2, bb); mma(c, a1, bb);
                #pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    const int f = g + 8 * hf, tok = s_tok[f];
                    if (tok < 0) continue;
                    const float m = s_m[f];
                    const int d = w * DW + n * 8 + 2 * i2;
                    const float2 fc = mfac(m, d);
                    if (SKIP & 16) { if (tok >= T || d + 1 >= D_ + 1 || p0 + f >= Vcap) { printf("dV oob tok %d d %d p %d T %d\n", tok, d, p0 + f, T); __trap(); } }
                    float* vp = dV + kbase + (long)tok * hstride + d;
                    if (fc.x > 0.f) atomicAdd(vp, c[2 * hf] * fc.x);
                    if (fc.y > 0.f) atomicAdd(vp + 1, c[2 * hf + 1] * fc.y);
                    const int d0 = (int)m;
                    if ((m - (float)d0) > 0.f && (d0 == d || d0 == d + 1)) {
                        const float vv = __bfloat162float(V[kbase + (long)tok * hstride + d0]);
                        atomicAdd(dmp + s_li[f], (d0 == d ? c[2 * hf] : c[2 * hf + 1]) * vv);
                    }
                }
            }
        }
        // dKu = DS^T . Q, then the key prep adjoint.  km/kn is taken as the bf16 unit key KU (relative error 2^-9):
        //   dkm = (gu - (gu . KU) KU) / kn;  only the fractional edge reads the raw key (for dm).
        if (!(SKIP & 2)) {
            unsigned a0[4], a1[4];
            ldAT(DS, FTB, 0, 0, g, i2, a0);
            ldAT(DS, FTB, 0, 16, g, i2, a1);
            float c[NTW][4];
            float sg[2] = {0.f, 0.f};
            #pragma unroll
            for (int n = 0; n < NTW; n++) {
                c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
                unsigned bb[2];
                ldBK(Q, LD, 0, w * DW + n * 8, g, i2, bb); mma(c[n], a0, bb);
                ldBK(Q, LD, 16, w * DW + n * 8, g, i2, bb); mma(c[n], a1, bb);
                const int d = w * DW + n * 8 + 2 * i2;
                #pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    const float2 ku = up2(*(const unsigned*)(KU + (g + 8 * hf) * LD + d));
                    sg[hf] += c[n][2 * hf] * ku.x + c[n][2 * hf + 1] * ku.y;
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
                const int f = g + 8 * hf, tok = s_tok[f];
                if (tok < 0) continue;
                float sgk = 0.f;
                #pragma unroll
                for (int x = 0; x < NW; x++) sgk += s_red[f][x];
                const float m = s_m[f], ik = 1.f / s_kn[f];
                const int d0 = (int)m;
                const bool edge = (m - (float)d0) > 0.f;
                #pragma unroll
                for (int n = 0; n < NTW; n++) {
                    const int d = w * DW + n * 8 + 2 * i2;
                    const float2 fc = mfac(m, d);
                    if (fc.x <= 0.f) continue;
                    const float2 ku = up2(*(const unsigned*)(KU + f * LD + d));
                    const float dk0 = (c[n][2 * hf] - sgk * ku.x) * ik, dk1 = (c[n][2 * hf + 1] - sgk * ku.y) * ik;
                    float* kp = dK + kbase + (long)tok * hstride + d;
                    atomicAdd(kp, dk0 * fc.x);
                    if (fc.y > 0.f) atomicAdd(kp + 1, dk1 * fc.y);
                    if (edge && (d0 == d || d0 == d + 1)) {
                        const float kr = __bfloat162float(K[kbase + (long)tok * hstride + d0]);
                        atomicAdd(dmp + s_li[f], (d0 == d ? dk0 : dk1) * kr);
                    }
                }
            }
        }
        __syncthreads();
    }
    // dq out (bf16), dts, de
    bf* qp = dq + qb * M_ * D_;
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        const int r0 = mt * 16 + g;
        #pragma unroll
        for (int n = 0; n < NTW; n++) {
            const int d = w * DW + n * 8 + 2 * i2;
            *(unsigned*)(qp + r0 * D_ + d) = pkf(accq[mt][n][0], accq[mt][n][1]);
            *(unsigned*)(qp + (r0 + 8) * D_ + d) = pkf(accq[mt][n][2], accq[mt][n][3]);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) de_l += __shfl_xor_sync(0xffffffffu, de_l, o);
    if (lane == 0) s_de[w] = de_l;
    __syncthreads();
    if (tid < M_ && has_ts) dts[qb * M_ + tid] = s_dts[tid];
    if (tid == 0) { float s = 0.f; for (int x = 0; x < NW; x++) s += s_de[x]; atomicAdd(de, s); }
}
