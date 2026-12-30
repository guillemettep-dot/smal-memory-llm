// reader_g.cu -- the pool memory reader for 128-dim keys, GROUPED: one CTA per (b, group of J_ consecutive query
// blocks, head).  Its MQ = J_ * 32 queries read ONE fact list (compact_g: token, m, a bitmask of the group's blocks
// that see the entry), in tiles of FT = 32 entries.  Against the per-block kernels (reader.cu): a fact is loaded and
// normalised once per group, every barrier covers J_ times the work, and in the backward a fact's dK / dV is added
// (atomically) once per group instead of once per block.  Same maths:
//   unit key  Ku = bf16(k*mask(m) / max(|k*mask(m)|, 1e-6)),  masked value Vm = bf16(v*mask(m))
//   s = bf16(q . Ku),  logit = s * e * ts_q,  att = softmax over the entries valid for the query's block,  out = att . Vm
// Backward (recomputes the tiles from lse):  P = exp(logit - lse), dP = dO . Vm^T, Delta = dO . O,
//   dl = P (dP - Delta), de += dl s ts, dts_q += dl s e, dsc = bf16(dl e ts)
//   dq += dsc . Ku,  dVm = bf16(P)^T . dO,  gu = dsc^T . q,  dkm = (gu - sgk Ku) / kn with sgk = sum_q dsc S (= gu . Ku)
//   dK += dkm*mask, dV += dVm*mask (fp32 atomics into (B,T,H,D), once per group and entry)
//   dm(block, slot) = dVm_blk[d0] v[d0] + dkm_blk[d0] k[d0] at the fractional edge d0 = floor(m), the sums restricted
//   to the block's own queries, written straight into the dense snapshot layout.
// @D@ @J@ @SF@ substituted.  D_ = 128 (shared memory: 77 KB forward, 137 KB backward).
// gqa56 SF = 1 (sh_signfill; user, 22 Dec 2026: "put rest as sign in the model. one bit for the sign, not 2"): the dims a
// fact was cut off are not deleted but stored as ONE BIT, their sign, times one scale per fact:
//   km_d = mask_d k_d + (1 - mask_d) sk sgn(k_d),   sk = sum_d (1 - mask_d)|k_d| / sum_d (1 - mask_d)   (value: the same, sv)
// sgn(x) = +1 if x >= 0 else -1 (never 0: one bit).  Backward: the scale is held fixed and the sign is passed straight
// through (d km_d / d k_d = 1 on every dim), so dK = dkm and dV = dVm on ALL dims; the fractional edge's dm uses
// (k_d0 - sk sgn(k_d0)) and (v_d0 - sv sgn(v_d0)) in place of k_d0 / v_d0.  SF = 0: the gqa55 kernels, unchanged.
// gqa57 RG = 1 (sh_rgate; user, 27 Dec 2026: "a soft gate to make a fact disappear and not be retrieved without having to
// use a lot of dim to hide it in a corner ... 0.7 will be 1, and 0 will be 0"): every fact carries f in [0, 1] (written by
// its token: f = clamp(sigmoid(.) / 0.7, 0, 1), from fg (B,T,H) fp32), and its score is multiplied by it before the
// sharpness:  logit = (s f) e ts_q.  Backward: dsc = bf16(dl e ts f), de += dl s f ts, dts_q += dl s f e, and
// df(token) += sum over the group's queries of dl s e ts (one fp32 atomic per group and entry into dfg (B,T,H)).
// The key normalisation, the fill and the dK / dV / dm algebra are unchanged (they take dsc).  RG = 0: gqa56 exactly.
#define SF   @SF@
#define RG   @RG@
#define D_   @D@
#define J_   @J@
#define M_   32                  // queries per block
#define MQ   (J_ * M_)           // query rows of a CTA
#define MT   (MQ / 16)           // m-tiles of the query rows
#define LD   (D_ + 8)            // padded smem row (bf16 elements)
#define FT   32                  // entries per tile (= one warp of lanes in the softmax)
#define LPF  ((D_ / 8 < 32) ? (D_ / 8) : 32)   // lanes per entry in the loader
#define KCL  (D_ / 8 / LPF)      // 8-element chunks per lane
#define FPW  (32 / LPF)          // entries per warp iteration
#define NEGF (-1e30f)
#define PS   40                   // row stride (bf16 elements) of P and dsc: with 32, an ldmatrix costs 86 ns instead of 22
#define SLD  (FT * 4 + 4)         // backward: fp32 row stride of the staged dV / dK products ([FT][D_] in the S / dP regions)
#define GSKIP @GSKIP@             // debug: 1 no dV atomics, 2 no dK atomics, 4 no dV/dK products
static_assert(D_ == 128 && MQ % 16 == 0 && (FT == 32) && LD % 8 == 0 && PS % 8 == 0 && PS >= FT, "reader_g: D_ = 128");

#define GT(r) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r))
#define PMARK(i) if (PRF) { GT(pt1); pacc[i] += pt1 - pt0; pt0 = pt1; }
// ---- tensor-core operands by ldmatrix: ONE instruction per fragment (the scalar loaders of common.h take 12-24, and a
// warp issues only ~one instruction per 10 ns).  Lane l supplies the address of row (l & 7) of 8x8 bf16 matrix (l >> 3);
// rows are 16 bytes, 16-byte aligned (row strides LD / FT and column offsets are multiples of 8 elements).
__device__ __forceinline__ unsigned smp(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldm4(unsigned* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm4t(unsigned* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm2(unsigned* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldm2t(unsigned* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
// the same fragments as ldA / ldBT / ldBK / ldAT of common.h
__device__ __forceinline__ void mA(const bf* base, int ld, int r0, int c0, int lane, unsigned* a) {    // A row-major
    ldm4(a, smp(base + (r0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * ld + c0 + 8 * (lane >> 4)));
}
__device__ __forceinline__ void mBT(const bf* base, int ld, int r0, int c0, int lane, unsigned* b) {   // B stored n-major
    ldm2(b, smp(base + (r0 + (lane & 7)) * ld + c0 + 8 * ((lane >> 3) & 1)));
}
__device__ __forceinline__ void mBK(const bf* base, int ld, int k0, int n0, int lane, unsigned* b) {   // B stored k-major
    ldm2t(b, smp(base + (k0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * ld + n0));
}
__device__ __forceinline__ void mAT(const bf* base, int ld, int m0, int n0, int lane, unsigned* a) {   // A[m][k] = base[n0 + k][m0 + m]
    ldm4t(a, smp(base + (n0 + (lane & 7) + 8 * (lane >> 4)) * ld + m0 + 8 * ((lane >> 3) & 1)));
}

// exp by ex2.approx (2 ulp): P is rounded to bf16 right after, and the forward and the backward use the same one
__device__ __forceinline__ float fexp(float x) {
    const float t = x * 1.4426950408889634f; float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(t));
    return r;
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// The loader, in two steps so that a tile's global loads are in flight while the previous tile is computed:
//   fetch_g: NP passes per warp (FPW entries each): the list entry (token, m, slot/bits) and the raw key / value chunks
//            of the tile at p0, into registers.
//   prep_g:  from those registers: mask, norm, Ku / Vm into shared memory (stride LD); per entry kn, token (-1 empty),
//            m, (slot << 8) | bits, and the raw key / value at the fractional edge dim (0 when there is none).
#define NPASS(nw) (FT / ((nw) * FPW))
template <int NP>
__device__ __forceinline__ void fetch_g(const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ Ltp,
        const float* __restrict__ Lmp, const int* __restrict__ Lsbp, int p0, int pend, long kbase, long hstride,
        int w, int lane, int nw, int* tok, float* m, int* sb, U16 (*uk)[KCL], U16 (*uv)[KCL],
        const float* __restrict__ fgp, int H, float* fv)
{
    const int sub = lane % LPF, fo = lane / LPF;
    #pragma unroll
    for (int ps = 0; ps < NP; ps++) {
        const int p = p0 + (w + ps * nw) * FPW + fo;
        const int t = (p < pend) ? Ltp[p] : -1;
        tok[ps] = t;
        m[ps] = (t >= 0) ? Lmp[p] : 0.f;
        sb[ps] = (t >= 0) ? Lsbp[p] : 0;
        if (RG) fv[ps] = (t >= 0) ? fgp[(long)t * H] : 0.f;
        #pragma unroll
        for (int c = 0; c < KCL; c++) {
            const int d = (c * LPF + sub) * 8;
            if (t >= 0) {
                uk[ps][c].f = *(const float4*)(K + kbase + (long)t * hstride + d);
                uv[ps][c].f = *(const float4*)(V + kbase + (long)t * hstride + d);
            } else { uk[ps][c].f = make_float4(0.f, 0.f, 0.f, 0.f); uv[ps][c].f = uk[ps][c].f; }
        }
    }
}
template <int NP>
__device__ __forceinline__ void prep_g(const int* tok_, const float* m_, const int* sb_, U16 (*uk)[KCL], U16 (*uv)[KCL],
        bf* KU, bf* VM, float* s_kn, float* s_ik, int* s_tok, float* s_m, int* s_sb, float* s_k0, float* s_v0, int w, int lane, int nw,
        const float* fv_, float* s_f)
{
    const int sub = lane % LPF, fo = lane / LPF;
    #pragma unroll
    for (int ps = 0; ps < NP; ps++) {
        const int f = (w + ps * nw) * FPW + fo;
        const int tok = tok_[ps];
        const float m = m_[ps];
        const int d0 = (int)m;
        const bool edge = tok >= 0 && (m - (float)d0) > 0.f;
        float kv[KCL][8], vv[KCL][8];
        float s = 0.f, k0 = 0.f, v0 = 0.f;
        bool mine = false;
        float sk = 0.f, sv = 0.f;            // SF: the fact's scales (mean |k| / |v| over its cut dims)
        if (SF) {
            float ak = 0.f, av = 0.f, aw = 0.f;
            #pragma unroll
            for (int c = 0; c < KCL; c++) {
                const int d = (c * LPF + sub) * 8;
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float2 a = __bfloat1622float2(uk[ps][c].h[e]), b2 = __bfloat1622float2(uv[ps][c].h[e]);
                    const float2 fc = mfac(m, d + 2 * e);
                    const float wx = 1.f - fc.x, wy = 1.f - fc.y;
                    ak += fabsf(a.x) * wx + fabsf(a.y) * wy; av += fabsf(b2.x) * wx + fabsf(b2.y) * wy; aw += wx + wy;
                }
            }
            #pragma unroll
            for (int o = LPF / 2; o > 0; o >>= 1) {
                ak += __shfl_xor_sync(0xffffffffu, ak, o); av += __shfl_xor_sync(0xffffffffu, av, o); aw += __shfl_xor_sync(0xffffffffu, aw, o);
            }
            if (aw > 0.f) { sk = ak / aw; sv = av / aw; }
        }
        #pragma unroll
        for (int c = 0; c < KCL; c++) {
            const int d = (c * LPF + sub) * 8;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const float2 a = __bfloat1622float2(uk[ps][c].h[e]), b2 = __bfloat1622float2(uv[ps][c].h[e]);
                const float2 fc = mfac(m, d + 2 * e);
                kv[c][2 * e] = a.x * fc.x; kv[c][2 * e + 1] = a.y * fc.y;
                vv[c][2 * e] = b2.x * fc.x; vv[c][2 * e + 1] = b2.y * fc.y;
                if (SF) {
                    const float gkx = a.x >= 0.f ? sk : -sk, gky = a.y >= 0.f ? sk : -sk;      // sk sgn(k)
                    const float gvx = b2.x >= 0.f ? sv : -sv, gvy = b2.y >= 0.f ? sv : -sv;
                    kv[c][2 * e] += (1.f - fc.x) * gkx; kv[c][2 * e + 1] += (1.f - fc.y) * gky;
                    vv[c][2 * e] += (1.f - fc.x) * gvx; vv[c][2 * e + 1] += (1.f - fc.y) * gvy;
                    if (edge && d0 == d + 2 * e)     { k0 = a.x - gkx; v0 = b2.x - gvx; mine = true; }
                    if (edge && d0 == d + 2 * e + 1) { k0 = a.y - gky; v0 = b2.y - gvy; mine = true; }
                } else {
                    if (edge && d0 == d + 2 * e)     { k0 = a.x; v0 = b2.x; mine = true; }
                    if (edge && d0 == d + 2 * e + 1) { k0 = a.y; v0 = b2.y; mine = true; }
                }
                s += kv[c][2 * e] * kv[c][2 * e] + kv[c][2 * e + 1] * kv[c][2 * e + 1];
            }
        }
        #pragma unroll
        for (int o = LPF / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float kn = fmaxf(sqrtf(s), 1e-6f), inv = 1.f / kn;
        #pragma unroll
        for (int c = 0; c < KCL; c++) {
            const int d = (c * LPF + sub) * 8;
            U16 ok, ov;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                ok.h[e] = __floats2bfloat162_rn(kv[c][2 * e] * inv, kv[c][2 * e + 1] * inv);
                ov.h[e] = __floats2bfloat162_rn(vv[c][2 * e], vv[c][2 * e + 1]);
            }
            *(float4*)(KU + f * LD + d) = ok.f;
            *(float4*)(VM + f * LD + d) = ov.f;
        }
        if (sub == 0) {
            s_kn[f] = kn; s_ik[f] = inv; s_tok[f] = tok; s_m[f] = m; s_sb[f] = sb_[ps];
            if (RG) s_f[f] = fv_[ps];
            if (!edge) { s_k0[f] = 0.f; s_v0[f] = 0.f; }
        }
        if (mine) { s_k0[f] = k0; s_v0[f] = v0; }
    }
}

// ============================================ forward ============================================
#define NTF  256
#define NWF  8
#define DWF  (D_ / NWF)          // dims per warp in the value product
#define NTWF (DWF / 8)           // n-tiles (8 wide) per warp
extern "C" __global__ void __launch_bounds__(NTF, 1) read_fwd_g(
    const bf* __restrict__ q, const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ Lt,
    const float* __restrict__ Lm, const int* __restrict__ Lsb, const int* __restrict__ ecnt, const float* __restrict__ ts,
    const float* __restrict__ e_ptr, int has_ts, bf* __restrict__ out, float* __restrict__ lse,
    int NB, int H, int T, int NG, int Ecap, const float* __restrict__ fg, float* __restrict__ prof, int do_prof)
{
    const bool PRF = do_prof && threadIdx.x == 0 && blockIdx.x == (unsigned)(NG / 2);     // a mid-sequence group of (b0, h0)
    unsigned long long pacc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, pt0 = 0, pt1; int ptiles = 0;
    if (PRF) GT(pt0);
    extern __shared__ __align__(16) unsigned char sm_[];
    bf* Q  = (bf*)sm_;                       // [MQ][LD]
    bf* KU = Q + MQ * LD;                    // [FT][LD]
    bf* VM = KU + FT * LD;                   // [FT][LD]
    float* Ss = (float*)(VM + FT * LD);      // [MQ][FT + 1]
    bf* PB = (bf*)(Ss + MQ * (FT + 1));      // [MQ][PBL]
    __shared__ float s_kn[FT], s_ik[FT], s_m[FT], s_k0[FT], s_v0[FT], s_rm[MQ], s_rl[MQ], s_sc[MQ], s_ets[MQ];
    __shared__ float s_f[RG ? FT : 1];      // RG: the entries' gates
    __shared__ int s_tok[FT], s_sb[FT];
    __shared__ unsigned s_okm[J_];           // bit f: entry f of the tile is valid for block jj of the group
    // grid order: groups fastest (late, heavy groups first) within one (b, h)
    const int pid = blockIdx.x, gi = NG - 1 - pid % NG, h = (pid / NG) % H, b = pid / (H * NG);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, i2 = lane & 3;
    const int j0 = gi * J_, nj = min(J_, NB - j0);
    const size_t lb = ((size_t)b * NG + gi) * H + h;
    const int* Ltp = Lt + lb * Ecap; const float* Lmp = Lm + lb * Ecap; const int* Lsbp = Lsb + lb * Ecap;
    const int pend = min(ecnt[lb], Ecap);
    const long hstride = (long)H * D_, kbase = ((long)b * T * H + h) * D_;
    const float* fgp = RG ? fg + (long)b * T * H + h : fg;
    const float e = e_ptr[0];
#define ROWA(r) ((((size_t)b * NB + j0 + (r) / M_) * H + h) * M_ + (r) % M_)     // row r of the CTA -> global query row
    for (int i = tid; i < MQ * D_ / 8; i += NTF) {
        const int r = i / (D_ / 8), c = (i % (D_ / 8)) * 8;
        *(float4*)(Q + r * LD + c) = (r / M_ < nj) ? *(const float4*)(q + ROWA(r) * D_ + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < MQ) { s_rm[tid] = NEGF; s_rl[tid] = 0.f; s_ets[tid] = e * ((has_ts && tid / M_ < nj) ? ts[ROWA(tid)] : 1.f); }
    float acc[MT][NTWF][4];
    #pragma unroll
    for (int a = 0; a < MT; a++)
        #pragma unroll
        for (int n = 0; n < NTWF; n++) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
    int n_tok[NPASS(NWF)], n_sb[NPASS(NWF)];
    float n_m[NPASS(NWF)], n_f[NPASS(NWF)];
    U16 n_uk[NPASS(NWF)][KCL], n_uv[NPASS(NWF)][KCL];
    fetch_g<NPASS(NWF)>(K, V, Ltp, Lmp, Lsbp, 0, pend, kbase, hstride, w, lane, NWF, n_tok, n_m, n_sb, n_uk, n_uv, fgp, H, n_f);
    __syncthreads();
    PMARK(0)
    for (int p0 = 0; p0 < pend; p0 += FT) {
        if (PRF) ptiles++;
        prep_g<NPASS(NWF)>(n_tok, n_m, n_sb, n_uk, n_uv, KU, VM, s_kn, s_ik, s_tok, s_m, s_sb, s_k0, s_v0, w, lane, NWF, n_f, s_f);
        fetch_g<NPASS(NWF)>(K, V, Ltp, Lmp, Lsbp, p0 + FT, pend, kbase, hstride, w, lane, NWF, n_tok, n_m, n_sb, n_uk, n_uv, fgp, H, n_f);   // the next tile, in flight
        __syncthreads();
        PMARK(1)
        if (w < J_) {                        // lane = entry: one ballot gives block w's validity mask
            const unsigned bm = __ballot_sync(0xffffffffu, s_tok[lane] >= 0 && ((s_sb[lane] >> w) & 1));
            if (lane == 0) s_okm[w] = bm;
        }
        // scores: warp w -> m-tile(s) w, w + NWF, ..; all FT / 8 n-tiles (the A fragment is shared by them)
        for (int mt = w; mt < MT; mt += NWF) {
            float c[FT / 8][4];
            #pragma unroll
            for (int n = 0; n < FT / 8; n++) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
            #pragma unroll 2
            for (int kk = 0; kk < D_ / 16; kk++) {
                unsigned a[4];
                mA(Q, LD, mt * 16, kk * 16, lane, a);
                #pragma unroll
                for (int n = 0; n < FT / 8; n++) { unsigned bb[2]; mBT(KU, LD, n * 8, kk * 16, lane, bb); mma(c[n], a, bb); }
            }
            #pragma unroll
            for (int n = 0; n < FT / 8; n++) cstore(Ss + (mt * 16) * (FT + 1) + n * 8, FT + 1, g, i2, c[n]);
        }
        __syncthreads();
        PMARK(2)
        // online softmax over ALL warps: two threads per query row (lane = 2 * row-in-warp + half), 8 entry PAIRS each,
        // taken in an order rotated by the row (the lanes of a warp then store into different banks).  The rounded
        // logits stay in registers between the max pass and the exp pass; P is stored as packed bf16 pairs.
        {
            const int rl = lane >> 1, hh = lane & 1, r = w * (MQ / NWF) + rl, jj = r / M_;
            const float ets = s_ets[r], mo = s_rm[r];
            const unsigned okw = s_okm[jj] >> (hh * (FT / 2));
            float lg[FT / 2];
            float mx = NEGF;
            #pragma unroll
            for (int ip = 0; ip < FT / 4; ip++) {
                const int pi = (ip + (rl >> 1)) & (FT / 4 - 1), f0 = hh * (FT / 2) + 2 * pi;
                const float2 sv = make_float2(Ss[r * (FT + 1) + f0], Ss[r * (FT + 1) + f0 + 1]);     // (odd rows are not 8-byte aligned)
                const float sg0 = RG ? bfr(sv.x) * s_f[f0] : bfr(sv.x), sg1 = RG ? bfr(sv.y) * s_f[f0 + 1] : bfr(sv.y);   // RG: gated score
                lg[2 * ip]     = ((okw >> (2 * pi)) & 1)     ? sg0 * ets : NEGF;
                lg[2 * ip + 1] = ((okw >> (2 * pi + 1)) & 1) ? sg1 * ets : NEGF;
                mx = fmaxf(mx, fmaxf(lg[2 * ip], lg[2 * ip + 1]));
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float mn = fmaxf(mo, mx);
            float sp = 0.f;
            #pragma unroll
            for (int ip = 0; ip < FT / 4; ip++) {
                const int pi = (ip + (rl >> 1)) & (FT / 4 - 1), f0 = hh * (FT / 2) + 2 * pi;
                const float p0 = ((okw >> (2 * pi)) & 1) ? fexp(lg[2 * ip] - mn) : 0.f, p1 = ((okw >> (2 * pi + 1)) & 1) ? fexp(lg[2 * ip + 1] - mn) : 0.f;
                sp += p0 + p1;
                *(bf2*)(PB + r * PS + f0) = __floats2bfloat162_rn(p0, p1);
            }
            sp += __shfl_xor_sync(0xffffffffu, sp, 1);
            if (hh == 0) {
                const float sc = (mo == NEGF) ? 0.f : fexp(mo - mn);
                s_sc[r] = sc; s_rl[r] = s_rl[r] * sc + sp; s_rm[r] = mn;
            }
        }
        __syncthreads();
        PMARK(3)
        // O = O * sc + P . VM   (warp w owns dims w * DWF .. + DWF; all MT m-tiles; k = FT entries).  The Vm fragments
        // do not depend on the m-tile: loaded once per tile.
        {
            unsigned bV[NTWF][FT / 16][2];
            #pragma unroll
            for (int n = 0; n < NTWF; n++)
                #pragma unroll
                for (int kk = 0; kk < FT / 16; kk++) mBK(VM, LD, kk * 16, w * DWF + n * 8, lane, bV[n][kk]);
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const float sc0 = s_sc[mt * 16 + g], sc8 = s_sc[mt * 16 + g + 8];
                unsigned a[FT / 16][4];
                #pragma unroll
                for (int kk = 0; kk < FT / 16; kk++) mA(PB, PS, mt * 16, kk * 16, lane, a[kk]);
                #pragma unroll
                for (int n = 0; n < NTWF; n++) {
                    float* c = acc[mt][n];
                    c[0] *= sc0; c[1] *= sc0; c[2] *= sc8; c[3] *= sc8;
                    #pragma unroll
                    for (int kk = 0; kk < FT / 16; kk++) mma(c, a[kk], bV[n][kk]);
                }
            }
        }
        __syncthreads();
        PMARK(4)
    }
    if (PRF) { for (int i = 0; i < 5; i++) prof[i] = (float)(pacc[i] * 1e-3); prof[7] = (float)ptiles; }
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        const int r0 = mt * 16 + g, r8 = r0 + 8;
        const float l0 = s_rl[r0], l8 = s_rl[r8];
        #pragma unroll
        for (int n = 0; n < NTWF; n++) {
            const int d = w * DWF + n * 8 + 2 * i2;
            if (r0 / M_ < nj) *(unsigned*)(out + ROWA(r0) * D_ + d) = (l0 > 0.f) ? pkf(acc[mt][n][0] / l0, acc[mt][n][1] / l0) : 0u;
            if (r8 / M_ < nj) *(unsigned*)(out + ROWA(r8) * D_ + d) = (l8 > 0.f) ? pkf(acc[mt][n][2] / l8, acc[mt][n][3] / l8) : 0u;
        }
    }
    if (tid < MQ && tid / M_ < nj) lse[ROWA(tid)] = (s_rl[tid] > 0.f) ? s_rm[tid] + __logf(s_rl[tid]) : 0.f;
}

// ============================================ backward ============================================
#define NTB  256
#define NWB  8
#define DWB  (D_ / NWB)          // dims per warp in the gradient products
#define NTWB (DWB / 8)
static_assert(MQ + FT * J_ <= NTB && MT == NWB && FT * SLD <= MQ * (FT + 1), "reader_g backward: thread roles; the staged products fit the S / dP regions");
extern "C" __global__ void __launch_bounds__(NTB, 1) read_bwd_g(
    const bf* __restrict__ q, const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ Lt,
    const float* __restrict__ Lm, const int* __restrict__ Lsb, const int* __restrict__ ecnt, const float* __restrict__ ts,
    const float* __restrict__ e_ptr, int has_ts, const bf* __restrict__ out, const float* __restrict__ lse,
    const bf* __restrict__ gout, bf* __restrict__ dq, float* __restrict__ dK, float* __restrict__ dV,
    float* __restrict__ dms, float* __restrict__ dts, float* __restrict__ de,
    int NB, int H, int T, int NG, int Ecap, int NF, const float* __restrict__ fg, float* __restrict__ dfg,
    float* __restrict__ prof, int do_prof)
{
    const bool PRF = do_prof && threadIdx.x == 0 && blockIdx.x == (unsigned)(NG / 2);     // a mid-sequence group of (b0, h0)
    unsigned long long pacc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, pt0 = 0, pt1; int ptiles = 0;
    if (PRF) GT(pt0);
    extern __shared__ __align__(16) unsigned char sm_[];
    bf* Q  = (bf*)sm_;                       // [MQ][LD]
    bf* GO = Q + MQ * LD;                    // [MQ][LD]  dO
    bf* KU = GO + MQ * LD;                   // [FT][LD]
    bf* VM = KU + FT * LD;                   // [FT][LD]
    float* Sa = (float*)(VM + FT * LD);      // [MQ][FT + 1]  scores (unrounded)
    float* Pa = Sa + MQ * (FT + 1);          // [MQ][FT + 1]  dP, then the dts terms
    bf* PB = (bf*)(Pa + MQ * (FT + 1));      // [MQ][FT]  bf16 P
    bf* DS = PB + MQ * PS;                   // [MQ][PS]  bf16 dsc
    __shared__ float s_kn[FT], s_ik[FT], s_m[FT], s_k0[FT], s_v0[FT], s_lse[MQ], s_del[MQ], s_ets[MQ], s_ts[MQ], s_dts[MQ], s_C[FT][J_], s_de[NWB];
    __shared__ float s_f[RG ? FT : 1], s_dfw[RG ? NWB : 1][FT];      // RG: the entries' gates; per-warp partial df
    __shared__ int s_tok[FT], s_sb[FT];
    const int pid = blockIdx.x, gi = NG - 1 - pid % NG, h = (pid / NG) % H, b = pid / (H * NG);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, i2 = lane & 3;
    const int j0 = gi * J_, nj = min(J_, NB - j0);
    const size_t lb = ((size_t)b * NG + gi) * H + h;
    const int* Ltp = Lt + lb * Ecap; const float* Lmp = Lm + lb * Ecap; const int* Lsbp = Lsb + lb * Ecap;
    const int pend = min(ecnt[lb], Ecap);
    const long hstride = (long)H * D_, kbase = ((long)b * T * H + h) * D_;
    const float* fgp = RG ? fg + (long)b * T * H + h : fg;
    const float e = e_ptr[0];
    for (int i = tid; i < MQ * D_ / 8; i += NTB) {
        const int r = i / (D_ / 8), c = (i % (D_ / 8)) * 8;
        const bool okr = r / M_ < nj;
        *(float4*)(Q + r * LD + c) = okr ? *(const float4*)(q + ROWA(r) * D_ + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        *(float4*)(GO + r * LD + c) = okr ? *(const float4*)(gout + ROWA(r) * D_ + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    // Delta_q = dO . O, warp per row
    for (int r = w; r < MQ; r += NWB) {
        const bool okr = r / M_ < nj;
        float s = 0.f;
        if (okr)
            for (int d = lane * 2; d < D_; d += 64) {
                const float2 a = up2(*(const unsigned*)(gout + ROWA(r) * D_ + d)), o = up2(*(const unsigned*)(out + ROWA(r) * D_ + d));
                s += a.x * o.x + a.y * o.y;
            }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            s_del[r] = s; s_lse[r] = okr ? lse[ROWA(r)] : 0.f;
            s_ts[r] = (has_ts && okr) ? ts[ROWA(r)] : 1.f; s_ets[r] = e * s_ts[r]; s_dts[r] = 0.f;
        }
    }
    float accq[MT][NTWB][4];
    #pragma unroll
    for (int a = 0; a < MT; a++)
        #pragma unroll
        for (int n = 0; n < NTWB; n++) accq[a][n][0] = accq[a][n][1] = accq[a][n][2] = accq[a][n][3] = 0.f;
    float de_l = 0.f;
    int n_tok[NPASS(NWB)], n_sb[NPASS(NWB)];
    float n_m[NPASS(NWB)], n_f[NPASS(NWB)];
    U16 n_uk[NPASS(NWB)][KCL], n_uv[NPASS(NWB)][KCL];
    fetch_g<NPASS(NWB)>(K, V, Ltp, Lmp, Lsbp, 0, pend, kbase, hstride, w, lane, NWB, n_tok, n_m, n_sb, n_uk, n_uv, fgp, H, n_f);
    __syncthreads();
    PMARK(0)
    for (int p0 = 0; p0 < pend; p0 += FT) {
        if (PRF) ptiles++;
        prep_g<NPASS(NWB)>(n_tok, n_m, n_sb, n_uk, n_uv, KU, VM, s_kn, s_ik, s_tok, s_m, s_sb, s_k0, s_v0, w, lane, NWB, n_f, s_f);
        fetch_g<NPASS(NWB)>(K, V, Ltp, Lmp, Lsbp, p0 + FT, pend, kbase, hstride, w, lane, NWB, n_tok, n_m, n_sb, n_uk, n_uv, fgp, H, n_f);   // the next tile, in flight
        __syncthreads();
        PMARK(1)
        // warp w: S = Q . Ku^T, then dP = dO . Vm^T, for m-tile w; all FT / 8 n-tiles
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const bf* A = half ? GO : Q;
            const bf* Bm = half ? VM : KU;
            float* dst = half ? Pa : Sa;
            float c[FT / 8][4];
            #pragma unroll
            for (int n = 0; n < FT / 8; n++) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
            #pragma unroll 2
            for (int kk = 0; kk < D_ / 16; kk++) {
                unsigned a[4];
                mA(A, LD, w * 16, kk * 16, lane, a);
                #pragma unroll
                for (int n = 0; n < FT / 8; n++) { unsigned bb[2]; mBT(Bm, LD, n * 8, kk * 16, lane, bb); mma(c[n], a, bb); }
            }
            #pragma unroll
            for (int n = 0; n < FT / 8; n++) cstore(dst + (w * 16) * (FT + 1) + n * 8, FT + 1, g, i2, c[n]);
        }
        __syncthreads();
        PMARK(2)
        // elementwise, MQ x FT entries: a thread owns the entry pair (2 pi, 2 pi + 1) for the rows rb, rb + 16, ..
        // (a warp covers two rows of one block per step); P and dsc are stored as packed bf16 pairs
        {
            const int f0 = 2 * (lane & 15), rb = tid >> 4;
            const int tk0 = s_tok[f0], tk1 = s_tok[f0 + 1], sb0 = s_sb[f0], sb1 = s_sb[f0 + 1];
            const float fz0 = RG ? s_f[f0] : 1.f, fz1 = RG ? s_f[f0 + 1] : 1.f;
            float dfa0 = 0.f, dfa1 = 0.f;            // RG: partial df of the pair over this thread's rows
            #pragma unroll
            for (int k = 0; k < MQ / 16; k++) {
                const int r = rb + 16 * k, jj = r / M_;
                const bool ok0 = tk0 >= 0 && ((sb0 >> jj) & 1), ok1 = tk1 >= 0 && ((sb1 >> jj) & 1);
                const float ets = s_ets[r], ls = s_lse[r], del = s_del[r];
                const float2 sv = make_float2(Sa[r * (FT + 1) + f0], Sa[r * (FT + 1) + f0 + 1]), pv = make_float2(Pa[r * (FT + 1) + f0], Pa[r * (FT + 1) + f0 + 1]);
                const float s0 = ok0 ? bfr(sv.x) : 0.f, s1 = ok1 ? bfr(sv.y) : 0.f;
                const float g0 = RG ? s0 * fz0 : s0, g1 = RG ? s1 * fz1 : s1;           // RG: gated scores (= the forward's)
                const float p0 = ok0 ? fexp(g0 * ets - ls) : 0.f, p1 = ok1 ? fexp(g1 * ets - ls) : 0.f;
                const float dl0 = p0 * (pv.x - del), dl1 = p1 * (pv.y - del);
                *(bf2*)(PB + r * PS + f0) = __floats2bfloat162_rn(p0, p1);
                if (RG) *(bf2*)(DS + r * PS + f0) = __floats2bfloat162_rn(dl0 * ets * fz0, dl1 * ets * fz1);
                else    *(bf2*)(DS + r * PS + f0) = __floats2bfloat162_rn(dl0 * ets, dl1 * ets);
                if (RG) { dfa0 += dl0 * s0 * ets; dfa1 += dl1 * s1 * ets; }
                de_l += (dl0 * g0 + dl1 * g1) * s_ts[r];
                Pa[r * (FT + 1) + f0] = dl0 * g0 * e; Pa[r * (FT + 1) + f0 + 1] = dl1 * g1 * e;      // dts terms, summed per row below
            }
            if (RG) {                                // the warp's two row sets share the pair: lanes l and l + 16
                dfa0 += __shfl_xor_sync(0xffffffffu, dfa0, 16); dfa1 += __shfl_xor_sync(0xffffffffu, dfa1, 16);
                if (lane < 16) { s_dfw[w][f0] = dfa0; s_dfw[w][f0 + 1] = dfa1; }
            }
        }
        __syncthreads();
        PMARK(3)
        if (tid < MQ) { float s = 0.f; for (int f = 0; f < FT; f++) s += Pa[tid * (FT + 1) + f]; s_dts[tid] += s; }
        if (RG && tid < FT && s_tok[tid] >= 0) {     // df: one atomic per (group, entry)
            float s = 0.f;
            #pragma unroll
            for (int x = 0; x < NWB; x++) s += s_dfw[x][tid];
            atomicAdd(dfg + ((long)b * T + s_tok[tid]) * H + h, s);
        }
        // per (entry, block of the group): C = sum over the block's queries of dsc S (the key-norm term), and the
        // fractional-edge dm from the block's own queries, written dense.  Threads NTB - FT * J_ ..: lane = entry.
        if (tid >= NTB - FT * J_) {
            const int x = tid - (NTB - FT * J_), f = x % FT, jj = x / FT;
            const int tok = s_tok[f];
            const bool live = tok >= 0 && jj < nj && ((s_sb[f] >> jj) & 1);
            const float m = s_m[f];
            const int d0 = (int)m;
            const bool edge = live && (m - (float)d0) > 0.f;
            float C = 0.f, A = 0.f, Bq = 0.f;
            if (live)
                for (int qq = 0; qq < M_; qq++) {
                    const int r = jj * M_ + qq;
                    const float dsf = __bfloat162float(DS[r * PS + f]);
                    C += dsf * Sa[r * (FT + 1) + f];
                    if (edge) {
                        A += __bfloat162float(PB[r * PS + f]) * __bfloat162float(GO[r * LD + d0]);
                        Bq += dsf * __bfloat162float(Q[r * LD + d0]);
                    }
                }
            s_C[f][jj] = C;
            if (edge) {
                const float ku0 = __bfloat162float(KU[f * LD + d0]), ik = s_ik[f];
                dms[(((size_t)b * NB + j0 + jj) * H + h) * NF + (s_sb[f] >> 8)] = A * s_v0[f] + (Bq - C * ku0) * ik * s_k0[f];
            }
        }
        // dq += dsc . Ku   (warp w owns dims w * DWB ..; all MT m-tiles; k = FT entries); the Ku fragments once per tile
        {
            unsigned bK[NTWB][FT / 16][2];
            #pragma unroll
            for (int n = 0; n < NTWB; n++)
                #pragma unroll
                for (int kk = 0; kk < FT / 16; kk++) mBK(KU, LD, kk * 16, w * DWB + n * 8, lane, bK[n][kk]);
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                unsigned a[FT / 16][4];
                #pragma unroll
                for (int kk = 0; kk < FT / 16; kk++) mA(DS, PS, mt * 16, kk * 16, lane, a[kk]);
                #pragma unroll
                for (int n = 0; n < NTWB; n++)
                    #pragma unroll
                    for (int kk = 0; kk < FT / 16; kk++) mma(accq[mt][n], a[kk], bK[n][kk]);
            }
        }
        __syncthreads();
        PMARK(4)
        // dVm = bf16(P)^T . dO and gu = dsc^T . Q  (FT entries x the warp's dims, k = MQ queries).  Queries outermost:
        // per 16 queries every fragment is loaded once and feeds all the (entry tile, dim tile) products.
        {
            float cv[FT / 16][NTWB][4], ck[FT / 16][NTWB][4];
            #pragma unroll
            for (int mt = 0; mt < FT / 16; mt++)
                #pragma unroll
                for (int n = 0; n < NTWB; n++)
                    #pragma unroll
                    for (int x = 0; x < 4; x++) { cv[mt][n][x] = 0.f; ck[mt][n][x] = 0.f; }
            #pragma unroll 2
            for (int kq = 0; kq < MQ / 16; kq++) {
                unsigned aV[FT / 16][4], aK[FT / 16][4], bV[NTWB][2], bK[NTWB][2];
                #pragma unroll
                for (int mt = 0; mt < FT / 16; mt++) { mAT(PB, PS, mt * 16, kq * 16, lane, aV[mt]); mAT(DS, PS, mt * 16, kq * 16, lane, aK[mt]); }
                #pragma unroll
                for (int n = 0; n < NTWB; n++) { mBK(GO, LD, kq * 16, w * DWB + n * 8, lane, bV[n]); mBK(Q, LD, kq * 16, w * DWB + n * 8, lane, bK[n]); }
                #pragma unroll
                for (int mt = 0; mt < FT / 16; mt++)
                    #pragma unroll
                    for (int n = 0; n < NTWB; n++) { mma(cv[mt][n], aV[mt], bV[n]); mma(ck[mt][n], aK[mt], bK[n]); }
            }
            // the masked products go to shared memory (the S / dP regions are free now), row = entry
            #pragma unroll
            for (int mt = 0; mt < FT / 16; mt++)
                #pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    const int f = mt * 16 + g + 8 * hf;
                    const bool okf = s_tok[f] >= 0;
                    const float m = s_m[f], ik = s_ik[f];
                    float sgk = 0.f;
                    #pragma unroll
                    for (int jj = 0; jj < J_; jj++) sgk += s_C[f][jj];
                    #pragma unroll
                    for (int n = 0; n < NTWB; n++) {
                        const int d = w * DWB + n * 8 + 2 * i2;
                        const float2 fc = SF ? make_float2(1.f, 1.f) : mfac(m, d);      // SF: straight through on every dim
                        const float2 ku = up2(*(const unsigned*)(KU + f * LD + d));
                        const float v0 = okf ? cv[mt][n][2 * hf] * fc.x : 0.f, v1 = okf ? cv[mt][n][2 * hf + 1] * fc.y : 0.f;
                        const float k0 = okf ? (ck[mt][n][2 * hf] - sgk * ku.x) * ik * fc.x : 0.f;
                        const float k1 = okf ? (ck[mt][n][2 * hf + 1] - sgk * ku.y) * ik * fc.y : 0.f;
                        *(float2*)(Sa + f * SLD + d) = make_float2(v0, v1);
                        *(float2*)(Pa + f * SLD + d) = make_float2(k0, k1);
                    }
                }
        }
        __syncthreads();
        // the scatter, coalesced: one warp instruction adds 32 consecutive dims of ONE token's row (the fragment layout
        // above would scatter each instruction over 8 rows, ~7x slower per add).  Once per (group, entry, dim).
        for (int it = w; it < FT * (D_ / 32); it += NWB) {
            const int f = it / (D_ / 32), c = it % (D_ / 32), tok = s_tok[f];
            if (tok < 0) continue;
            const float m = s_m[f];
            if (!SF && (float)(c * 32) >= m) continue;            // the whole chunk is masked off (SF: no dim is)
            const int d = c * 32 + lane;
            if (SF || (float)d < m) {
                const long o = kbase + (long)tok * hstride + d;
                if (!(GSKIP & 1)) atomicAdd(dV + o, Sa[f * SLD + d]);
                if (!(GSKIP & 2)) atomicAdd(dK + o, Pa[f * SLD + d]);
            }
        }
        __syncthreads();
        PMARK(5)
    }
    if (PRF) { for (int i = 0; i < 6; i++) prof[i] = (float)(pacc[i] * 1e-3); prof[7] = (float)ptiles; }
    // dq out (bf16), dts, de
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        const int r0 = mt * 16 + g, r8 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < NTWB; n++) {
            const int d = w * DWB + n * 8 + 2 * i2;
            if (r0 / M_ < nj) *(unsigned*)(dq + ROWA(r0) * D_ + d) = pkf(accq[mt][n][0], accq[mt][n][1]);
            if (r8 / M_ < nj) *(unsigned*)(dq + ROWA(r8) * D_ + d) = pkf(accq[mt][n][2], accq[mt][n][3]);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) de_l += __shfl_xor_sync(0xffffffffu, de_l, o);
    if (lane == 0) s_de[w] = de_l;
    __syncthreads();
    if (tid < MQ && has_ts && tid / M_ < nj) dts[ROWA(tid)] = s_dts[tid];
    if (tid == 0) { float s = 0.f; for (int x = 0; x < NWB; x++) s += s_de[x]; atomicAdd(de, s); }
}
