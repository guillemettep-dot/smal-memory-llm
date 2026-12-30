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
// COSR = max(VCAP, N + D): the cos region is reused for dz [G][N] and the dq scratch [G][D].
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
#define CH   ((D_ / 8 + 31) / 32) // 16-byte chunks (8 bf16) per lane per fact row (lanes past D_/8 idle: D_ < 256)
#define DPW  (D_ / NW)           // dims per warp in the dq phase
#define DPL  ((DPW + 31) / 32)   // dims per lane in the dq phase (lanes past DPW idle)
#define NEGF (-1e30f)

__device__ __forceinline__ unsigned ford(float x) { unsigned u = __float_as_uint(x); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float iord(unsigned u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }

extern "C" __global__ void __launch_bounds__(NT, 1) addr_bwd(
    const float* __restrict__ q, const bf* __restrict__ K, const int* __restrict__ Lc, const float* __restrict__ mc,
    const int* __restrict__ Lidx, const int* __restrict__ R, const float* __restrict__ fr, const float* __restrict__ temp_p,
    const float* __restrict__ gst, float* __restrict__ dq, float* __restrict__ dfr, float* __restrict__ dtemp,
    int T, int H, int NB)
{
    extern __shared__ __align__(16) unsigned char sm_[];
    float* qn   = (float*)sm_;                    // [G_][D_]
    float* cosv = qn + G_ * D_;                   // [G_][VCAP]  (later: dz [G_][N_])
    float* kn   = cosv + G_ * COSR;               // [VCAP]
    unsigned* rmx = (unsigned*)(kn + VCAP);       // [G_][N_]  ordered-uint row max
    int* occ    = (int*)(rmx + G_ * N_);          // [N_]
    unsigned char* bits = (unsigned char*)(occ + N_);   // [VCAP]
    __shared__ float s_qnorm[G_], s_frv[G_], s_red[NW], s_dt[NW];
    __shared__ int s_fe, s_nv;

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
    if (tid == 0) s_nv = 0;
    __syncthreads();

    // ---- phase 1: one warp per fact; masked key, its norm, the cosines with the G_ queries; row max and occupancy
    for (int v = w; v < VCAP; v += NW) {
        const int tok = Lcp[v];
        if (tok < 0) { if (lane == 0) kn[v] = 0.f; continue; }
        const float m = mcp[v];
        const bf* kp = K + (((size_t)b * T + tok) * H + h) * D_;
        float km[CH][8];
        float s = 0.f;
        #pragma unroll
        for (int c = 0; c < CH; c++) {
            const int d = (c * 32 + lane) * 8;
            U16 u; u.f = (d < D_) ? *(const float4*)(kp + d) : make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const float2 x = __bfloat1622float2(u.h[e]);
                const float2 fc = mfac(m, d + 2 * e);
                km[c][2 * e] = x.x * fc.x; km[c][2 * e + 1] = x.y * fc.y;
                s += km[c][2 * e] * km[c][2 * e] + km[c][2 * e + 1] * km[c][2 * e + 1];
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float knv = fmaxf(sqrtf(s), 1e-6f);
        const int n = Lip[v] / F_;
        #pragma unroll
        for (int t = 0; t < G_; t++) {
            float dot = 0.f;
            #pragma unroll
            for (int c = 0; c < CH; c++) {
                const int d = (c * 32 + lane) * 8;
                if (d >= D_) continue;
                const float4 a = *(const float4*)(qn + t * D_ + d), bq = *(const float4*)(qn + t * D_ + d + 4);
                dot += a.x * km[c][0] + a.y * km[c][1] + a.z * km[c][2] + a.w * km[c][3]
                     + bq.x * km[c][4] + bq.y * km[c][5] + bq.z * km[c][6] + bq.w * km[c][7];
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float cs = dot / knv;
            if (lane == t) { cosv[t * VCAP + v] = cs; if (t < nt) atomicMax(rmx + t * N_ + n, ford(cs)); }
        }
        if (lane == 0) { kn[v] = knv; occ[n] = 1; }
    }
    __syncthreads();

    // ---- phase 2: which facts attain their row's max, per token (bit t)
    for (int v = tid; v < VCAP; v += NT) {
        unsigned char bt = 0;
        const int tok = Lcp[v];
        if (tok >= 0) {
            const int n = Lip[v] / F_;
            #pragma unroll
            for (int t = 0; t < G_; t++) if (t < nt && cosv[t * VCAP + v] == iord(rmx[t * N_ + n])) bt |= (unsigned char)(1u << t);
        }
        bits[v] = bt;
    }
    if (tid == 0) { int fe = N_; for (int n = 0; n < N_; n++) if (!occ[n]) { fe = n; break; } s_fe = fe; }
    __syncthreads();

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

    // ---- phase 4: dqn[t][d] = sum over max-attaining facts of dz temp unit; warp w owns dims [w*DPW, (w+1)*DPW)
    float acc[G_][DPL];
    #pragma unroll
    for (int t = 0; t < G_; t++)
        #pragma unroll
        for (int i = 0; i < DPL; i++) acc[t][i] = 0.f;
    for (int v = 0; v < VCAP; v++) {
        const unsigned bt = bits[v];
        if (!bt) continue;
        const int tok = Lcp[v];
        const float m = mcp[v], inv = temp / kn[v];
        const int n = Lip[v] / F_;
        const bf* kp = K + (((size_t)b * T + tok) * H + h) * D_;
        float u[DPL];
        #pragma unroll
        for (int i = 0; i < DPL; i++) { const int d = w * DPW + i * 32 + lane; u[i] = (i * 32 + lane < DPW) ? __bfloat162float(kp[d]) * mfac1(m, d) * inv : 0.f; }
        #pragma unroll
        for (int t = 0; t < G_; t++) if (bt & (1u << t)) {
            const float wt = dz[t * N_ + n];
            #pragma unroll
            for (int i = 0; i < DPL; i++) acc[t][i] += wt * u[i];
        }
    }
    // dq = (dqn - qn (qn . dqn)) / |q|: the dot needs all dims -> reduce across warps through shared memory
    __syncthreads();
    float* dqs = cosv + G_ * N_;                     // [G_][D_] scratch after dz (fits: COSR >= N_ + D_)
    #pragma unroll
    for (int t = 0; t < G_; t++)
        #pragma unroll
        for (int i = 0; i < DPL; i++) if (i * 32 + lane < DPW) dqs[t * D_ + w * DPW + i * 32 + lane] = acc[t][i];
    __syncthreads();
    for (int t = w; t < nt; t += NW) {
        float s = 0.f;
        for (int d = lane; d < D_; d += 32) s += qn[t * D_ + d] * dqs[t * D_ + d];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float nrm = s_qnorm[t];
        float* dp = dq + (((size_t)b * T + t0 + t) * H + h) * D_;
        for (int d = lane; d < D_; d += 32) dp[d] = (dqs[t * D_ + d] - qn[t * D_ + d] * s) / nrm;
    }
}
