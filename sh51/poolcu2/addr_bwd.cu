// addr_bwd.cu -- backward of the straight-through write-address scalar (_AddrSTBlocks.backward), fused.
// One block (256 threads = 8 warps) per (b, block j, head), j >= 1.  The G <= 8 tokens of block j are scored
// against the live facts of snapshot j (compact list Lc / mc / Lidx):
//   unit_v = (k_v * mask(m_v)) / max(|k_v * mask(m_v)|, 1e-6)          (fp32 from the bf16 key)
//   cos[t][v] = qn_t . unit_v,  qn_t = q_t / max(|q_t|, 1e-6)          (fp32)
//   rs[t][n] = max over the row's facts (0 for an empty row); z = temp * rs - fr * occ, the first empty row 0,
//   other empty rows -inf; a = softmax_n(z); dz_n = gst * a_R * ([n == R] - a_n)
//   dtemp += sum dz * rs;  dfr_t = -sum dz * occ;  dqn_t = sum over facts that attain their row's max of dz_n temp unit_v
//   dq_t = (dqn - qn (qn . dqn)) / |q_t|
// Arithmetic as the PyTorch reference (fp32 everywhere); sums in another order.  @D@ @N@ @F@ @G@ @VCAP@ @COSR@ @FRT@ substituted.
// v2 (gqa52), for D_ <= 256: the fact list (token, m, row) is preloaded into shared memory; phase 1 is ONE THREAD PER
// FACT (the key streamed in chunks, 8 running dots, no shuffles); phase 4 is fact-major: warp w takes the facts
// v = w mod 8 that attain a row max for some token, converts / masks / scales the key once (lane owns DL consecutive
// dims) and adds it into the tokens' register accumulators; the warps' partial sums are then added in warp order.
// Same terms as v1 (addr_bwd_v1.cu, still used for D_ > 256), summed in another order.
#define D_   @D@
#define N_   @N@
#define F_   @F@
#define G_   @G@
#define VCAP @VCAP@
#define FRT  @FRT@
#define COSR @COSR@
#define EANY @EANY@                          // gqa55 block write: the chosen row R may be ANY row that is empty in the snapshot
#define NT   256
#define NW   8
#define CHD  (D_ / 8)                         // 8-element chunks per key
#define DL   (D_ / 32)                        // dims per lane in phase 4: lane owns dims lane * DL .. + DL
#define NEGF (-1e30f)
static_assert(D_ % 64 == 0 && D_ <= 256 && G_ <= NW && COSR >= N_ + D_, "addr_bwd v2: D_ a multiple of 64 up to 256; G_ <= 8");
__device__ __forceinline__ unsigned ford(float x) { unsigned u = __float_as_uint(x); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float iord(unsigned u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }

extern "C" __global__ void __launch_bounds__(NT, 2) addr_bwd(
    const float* __restrict__ q, const bf* __restrict__ K, const int* __restrict__ Lc, const float* __restrict__ mc,
    const int* __restrict__ Lidx, const int* __restrict__ R, const float* __restrict__ fr, const float* __restrict__ temp_p,
    const float* __restrict__ gst, float* __restrict__ dq, float* __restrict__ dfr, float* __restrict__ dtemp,
    int T, int H, int NB, float* __restrict__ prof, int do_prof)
{
    const bool PRF = do_prof && threadIdx.x == 0 && blockIdx.x == (unsigned)(H * (NB / 2));   // a mid-sequence block
    unsigned long long pacc[6] = {0, 0, 0, 0, 0, 0}, pt0 = 0, pt1;
#define GT(r) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r))
#define PMARK(i) if (PRF) { GT(pt1); pacc[i] += pt1 - pt0; pt0 = pt1; }
    if (PRF) GT(pt0);
    extern __shared__ __align__(16) unsigned char sm_[];
    float* qn   = (float*)sm_;                    // [G_][D_]
    float* cosv = qn + G_ * D_;                   // [G_][COSR]  (later: dz [G_][N_])
    float* kn   = cosv + G_ * COSR;               // [VCAP]
    unsigned* rmx = (unsigned*)(kn + VCAP);       // [G_][N_]  ordered-uint row max
    int* occ    = (int*)(rmx + G_ * N_);          // [N_]
    int* s_tok  = occ + N_;                       // [VCAP]  token of the fact (-1 empty)
    float* s_m  = (float*)(s_tok + VCAP);         // [VCAP]  its allocation
    short* s_n  = (short*)(s_m + VCAP);           // [VCAP]  its row
    unsigned char* bits = (unsigned char*)(s_n + VCAP);   // [VCAP]  tokens (bit t) whose row max the fact attains
    __shared__ float s_qnorm[G_], s_frv[G_], s_dt[NW];
    __shared__ int s_fe;

    const int pid = blockIdx.x, h = pid % H, j = (pid / H) % NB, b = pid / (H * NB);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int t0 = j * G_;
    const int nt = min(G_, T - t0);
    if (nt <= 0) return;
    if (j == 0) {                                   // no snapshot to read: dq = 0, no fr / temp gradient
        for (int i = tid; i < nt * D_; i += NT) { const int t = i / D_, d = i % D_; dq[(((size_t)b * T + t0 + t) * H + h) * D_ + d] = 0.f; }
        if (FRT) for (int t = tid; t < nt; t += NT) dfr[((size_t)b * T + t0 + t) * H + h] = 0.f;
        return;
    }
    const float temp = temp_p[0];
    const size_t cb = (((size_t)b * NB + j) * H + h) * VCAP;
    const int* Lcp = Lc + cb; const float* mcp = mc + cb; const int* Lip = Lidx + cb;
    const int pend = min(VCAP, j * G_);              // the live facts are the first entries; at most j * G_ of them
    const bf* Kb = K + ((size_t)b * T * H + h) * D_;  // token tok's key: Kb + tok * H * D_
    const size_t hs = (size_t)H * D_;

    // ---- the fact list into shared memory (all loads in flight)
    for (int v = tid; v < pend; v += NT) {
        const int tok = Lcp[v];
        s_tok[v] = tok; s_m[v] = mcp[v]; s_n[v] = (short)((tok >= 0) ? Lip[v] / F_ : 0);
    }
    // ---- queries: qn = q / max(|q|, 1e-6), one warp per token
    for (int t = w; t < G_; t += NW) {
        float ss = 0.f;
        if (t < nt) {
            const float* qp = q + (((size_t)b * T + t0 + t) * H + h) * D_;
            for (int d = lane; d < D_; d += 32) { const float x = qp[d]; qn[t * D_ + d] = x; ss += x * x; }
        } else for (int d = lane; d < D_; d += 32) qn[t * D_ + d] = 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float nrm = fmaxf(sqrtf(ss), 1e-6f);
        if (lane == 0) { s_qnorm[t] = nrm; s_frv[t] = (t < nt) ? (FRT ? fr[((size_t)b * T + t0 + t) * H + h] : fr[0]) : 0.f; }
        __syncwarp();
        for (int d = lane; d < D_; d += 32) qn[t * D_ + d] = qn[t * D_ + d] / nrm;
    }
    for (int i = tid; i < G_ * N_; i += NT) rmx[i] = 0u;           // 0 < ford(any float): "no fact yet"
    for (int i = tid; i < N_; i += NT) occ[i] = 0;
    if (tid == 0) s_fe = N_;
    __syncthreads();
    PMARK(0)

    // ---- phase 1: one thread per fact.  The key is streamed in 8-element chunks: masked, its squared norm and the
    //      G_ running dots with the queries (the lanes of a warp read the same query words: broadcast).
    for (int v = tid; v < pend; v += NT) {
        const int tok = s_tok[v];
        if (tok < 0) { kn[v] = 0.f; bits[v] = 0; continue; }
        const float m = s_m[v];
        const int n = s_n[v];
        const bf* kp = Kb + (size_t)tok * hs;
        float dot[G_];
        #pragma unroll
        for (int t = 0; t < G_; t++) dot[t] = 0.f;
        float s = 0.f;
        #pragma unroll 4
        for (int c = 0; c < CHD; c++) {
            U16 u; u.f = *(const float4*)(kp + c * 8);
            float km[8];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const float2 x = __bfloat1622float2(u.h[e]);
                const float2 fc = mfac(m, c * 8 + 2 * e);
                km[2 * e] = x.x * fc.x; km[2 * e + 1] = x.y * fc.y;
                s += km[2 * e] * km[2 * e] + km[2 * e + 1] * km[2 * e + 1];
            }
            #pragma unroll
            for (int t = 0; t < G_; t++) {
                const float4 a = *(const float4*)(qn + t * D_ + c * 8), bq = *(const float4*)(qn + t * D_ + c * 8 + 4);
                dot[t] += a.x * km[0] + a.y * km[1] + a.z * km[2] + a.w * km[3]
                        + bq.x * km[4] + bq.y * km[5] + bq.z * km[6] + bq.w * km[7];
            }
        }
        const float knv = fmaxf(sqrtf(s), 1e-6f);
        #pragma unroll
        for (int t = 0; t < G_; t++) {
            const float cs = dot[t] / knv;
            cosv[t * VCAP + v] = cs;
            if (t < nt) atomicMax(rmx + t * N_ + n, ford(cs));
        }
        kn[v] = knv; occ[n] = 1;
    }
    __syncthreads();
    PMARK(1)

    // ---- phase 2: which facts attain their row's max, per token; the first empty row
    for (int v = tid; v < pend; v += NT) {
        if (s_tok[v] < 0) continue;
        const int n = s_n[v];
        unsigned char bt = 0;
        #pragma unroll
        for (int t = 0; t < G_; t++) if (t < nt && cosv[t * VCAP + v] == iord(rmx[t * N_ + n])) bt |= (unsigned char)(1u << t);
        bits[v] = bt;
    }
    for (int n = tid; n < N_; n += NT) if (!occ[n]) atomicMin(&s_fe, n);
    __syncthreads();
    PMARK(2)

    // ---- phase 3: softmax over the rows per token (warp per token); dz into the cos region
    float* dz = cosv;                                // [G_][N_]  (cos is no longer needed)
    float dtl = 0.f;
    for (int t = w; t < nt; t += NW) {
        const float frv = s_frv[t], gs = gst[((size_t)b * T + t0 + t) * H + h];
        const int Rt = R[((size_t)b * T + t0 + t) * H + h];
        const int fe = s_fe;
        float mx = NEGF;
        for (int n = lane; n < N_; n += 32) {
            const float z = occ[n] ? (temp * iord(rmx[t * N_ + n]) - frv) : (n == fe ? 0.f : NEGF);
            mx = fmaxf(mx, z);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float se = 0.f;
        for (int n = lane; n < N_; n += 32) {
            const float z = occ[n] ? (temp * iord(rmx[t * N_ + n]) - frv) : (n == fe ? 0.f : NEGF);
            se += (z == NEGF) ? 0.f : __expf(z - mx);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
        const float zR = occ[Rt] ? (temp * iord(rmx[t * N_ + Rt]) - frv) : ((EANY || Rt == fe) ? 0.f : NEGF);
        const float aR = (zR == NEGF) ? 0.f : __expf(zR - mx) / se;
        float sdt = 0.f, sfr = 0.f;
        for (int n = lane; n < N_; n += 32) {
            const float z = occ[n] ? (temp * iord(rmx[t * N_ + n]) - frv) : (n == fe ? 0.f : NEGF);
            const float a = (z == NEGF) ? 0.f : __expf(z - mx) / se;
            const float d = gs * aR * ((n == Rt ? 1.f : 0.f) - a);
            dz[t * N_ + n] = d;
            if (occ[n]) { sdt += d * iord(rmx[t * N_ + n]); sfr += d; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) { sdt += __shfl_xor_sync(0xffffffffu, sdt, o); sfr += __shfl_xor_sync(0xffffffffu, sfr, o); }
        dtl += sdt;
        if (lane == 0) {
            if (FRT) dfr[((size_t)b * T + t0 + t) * H + h] = -sfr;
            else atomicAdd(dfr, -sfr);
        }
    }
    if (lane == 0) s_dt[w] = dtl;
    __syncthreads();
    if (tid == 0) { float s = 0.f; for (int i = 0; i < NW; i++) s += s_dt[i]; atomicAdd(dtemp, s); }
    PMARK(3)

    // ---- phase 4: fact-major.  Warp w takes the facts v = w (mod 8) with any bit; lane owns dims lane * DL .. + DL
    //      (one coalesced load per fact, the next fact's already in flight); unit = k mask / kn once per fact, then
    //      acc[t] += dz[t][row] temp unit for the tokens whose row max the fact attains.
    float acc[G_][DL];
    #pragma unroll
    for (int t = 0; t < G_; t++)
        #pragma unroll
        for (int i = 0; i < DL; i++) acc[t][i] = 0.f;
    {
        unsigned nx[DL / 2];
        int v = w;
        while (v < pend && !bits[v]) v += NW;
        if (v < pend) {
            const bf* kp = Kb + (size_t)s_tok[v] * hs + lane * DL;
            #pragma unroll
            for (int i = 0; i < DL / 2; i++) nx[i] = *(const unsigned*)(kp + 2 * i);
        }
        while (v < pend) {
            const int vc = v;
            unsigned cu[DL / 2];
            #pragma unroll
            for (int i = 0; i < DL / 2; i++) cu[i] = nx[i];
            v += NW;
            while (v < pend && !bits[v]) v += NW;
            if (v < pend) {
                const bf* kp = Kb + (size_t)s_tok[v] * hs + lane * DL;
                #pragma unroll
                for (int i = 0; i < DL / 2; i++) nx[i] = *(const unsigned*)(kp + 2 * i);
            }
            const unsigned bt = bits[vc];
            const float m = s_m[vc], inv = temp / kn[vc];
            const int n = s_n[vc];
            float u[DL];
            #pragma unroll
            for (int i = 0; i < DL / 2; i++) {
                const float2 x = up2(cu[i]);
                const int d = lane * DL + 2 * i;
                u[2 * i] = x.x * mfac1(m, d) * inv; u[2 * i + 1] = x.y * mfac1(m, d + 1) * inv;
            }
            #pragma unroll
            for (int t = 0; t < G_; t++) if (bt & (1u << t)) {
                const float wt = dz[t * N_ + n];
                #pragma unroll
                for (int i = 0; i < DL; i++) acc[t][i] += wt * u[i];
            }
        }
    }
    // the warps' partial sums, added in warp order (the dq scratch sits after dz in the cos region: COSR >= N_ + D_)
    __syncthreads();
    float* dqs = cosv + G_ * N_;                     // [G_][D_]
    for (int ww = 0; ww < NW; ww++) {
        if (w == ww) {
            #pragma unroll
            for (int t = 0; t < G_; t++)
                #pragma unroll
                for (int i = 0; i < DL; i++) {
                    float* p = dqs + t * D_ + lane * DL + i;
                    *p = (ww == 0 ? 0.f : *p) + acc[t][i];
                }
        }
        __syncthreads();
    }
    // dq = (dqn - qn (qn . dqn)) / |q|, one warp per token
    for (int t = w; t < nt; t += NW) {
        float s = 0.f;
        for (int d = lane; d < D_; d += 32) s += qn[t * D_ + d] * dqs[t * D_ + d];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float nrm = s_qnorm[t];
        float* dp = dq + (((size_t)b * T + t0 + t) * H + h) * D_;
        for (int d = lane; d < D_; d += 32) dp[d] = (dqs[t * D_ + d] - qn[t * D_ + d] * s) / nrm;
    }
    PMARK(4)
    if (PRF) for (int i = 0; i < 5; i++) prof[i] = (float)(pacc[i] * 1e-3);
}
