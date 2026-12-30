// scan2.cu -- the pool memory's discrete write scan, PIPELINED.  @NF@ @N@ @F@ @D@ @SPL@ @FRT@ are substituted in Python.
// SPL blocks per (b, h) scan, sequential over the tokens.  Block 0 is the WRITER (it also scores stride 0 of the
// compact list of live facts); blocks 1.. are SCORERS (strides 1..).  Per token the row score is the best
// z = temp * cos - fr over the row's facts (bf16 cos of the unit write query and the unit key), the best occupied row
// wins (equal z -> the smaller row) against the first empty row (z = 0); the writer puts the fact into that row
// (first invalid lane, else the lane with the smallest weight) and recomputes the row's allocations and unit keys.
//
// scan.cu did score -> exchange -> write strictly in turn.  Here the scoring of token t overlaps the write of t-1:
//   * only the row written at t-1 differs between "after write t-2" and "after write t-1".  A scorer therefore
//     starts on token t as soon as write t-2 is complete; whatever it reads of write t-1 (old, new or half-written
//     keys, a list one entry longer or not) lies in that one row.  It publishes its best fact AND its best fact
//     outside that fact's row;
//   * the writer drops the row written at t-1 from every stride's pair (its own too) and scores that row's facts
//     (at most F) itself, from the unit keys it has just computed and kept in shared memory;
//   * the first empty row is a counter (an empty row is only ever chosen when it is the first one, so the rows
//     become occupied in order); the snapshots are the writer's.
// Every score is computed exactly as in scan.cu (same lane split, same reductions): the same L / R.
#define NF_ @NF@
#define N_  @N@
#define F_  @F@
#define D_  @D@
#define NT  384
#define TPR 8
#define NG  (NT / TPR)
#define CH_ (D_ / 8)
#define NJ_ (CH_ / TPR)
#define SPL @SPL@
#define FRT @FRT@
#define BIGI 0x7fffffff
#define LPB (32 / F_)
#define TPF 8                 // lanes per fact in the scoring pass (CH_ % TPF == 0: D_ % 64 == 0)
#define KPL ((CH_ + 31) / 32)   // write step: 8-element chunks per lane (lanes past CH_ idle when D_ < 256)
#define NLOC ((NF_ + SPL - 1) / SPL)   // facts of one stride, at most
static_assert(F_ <= 8 && NT >= 288 && CH_ % TPF == 0 && CH_ % TPR == 0, "write step: one warp per fact lane (F_ <= 8), warp 8 for the row; D_ % 64 == 0");

__device__ __forceinline__ void xpublish(int* flag, int seq) { __threadfence(); atomicExch(flag, seq); }
__device__ __forceinline__ void xwait(int* flag, int seq) {
    long long it = 0;
    while (*((volatile int*)flag) < seq) { if (++it > (1LL << 34)) __trap(); }
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ float bfr_(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// one lane's share (chunks sub, sub + TPF, ..) of the dot of a unit key with the unit query; TPF lanes are then added
__device__ __forceinline__ float sdot(const bf* kr, const unsigned* s_qn, int sub) {
    float4 a[CH_ / TPF];
    #pragma unroll
    for (int j = 0; j < CH_ / TPF; j++) a[j] = *(const float4*)(kr + (sub + j * TPF) * 8);
    float dot = 0.f;
    #pragma unroll
    for (int j = 0; j < CH_ / TPF; j++) {
        const int ch = sub + j * TPF;
        const unsigned k8[4] = { *(unsigned*)&a[j].x, *(unsigned*)&a[j].y, *(unsigned*)&a[j].z, *(unsigned*)&a[j].w };
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const float2 x = up2(s_qn[ch * 4 + u]), y = up2(k8[u]);
            dot += x.x * y.x + x.y * y.y;
        }
    }
    return dot;
}
// a fact's score as an ordered key: larger z first, then the smaller row.  0 = no fact.
__device__ __forceinline__ unsigned long long zkey(float dot, float temp, float frv, int row) {
    const float cosv = bfr_(dot);                                    // the reference's bf16 einsum output
    // the reference computes z in bf16 when fr is a scalar (0-dim tensors do not promote)
    const float z = FRT ? (temp * cosv - frv) : bfr_(bfr_(temp * cosv) - frv);
    const int ii = __float_as_int(z);
    const unsigned ord = ((unsigned)((ii >= 0) ? ii : (ii ^ 0x7fffffff))) ^ 0x80000000u;   // order-preserving uint
    return ((unsigned long long)ord << 32) | (unsigned)(N_ - row);
}

// scratch per (b, h): kraw (NF,D) bf16 | kunit (NF,D) bf16 | wts (NF) f | m (NF) f | valid (NF) i | lid (NF) i
//                    | occ (N) i | flist (NF) i | nval (1) i
extern "C" __global__ void __launch_bounds__(NT, 1) scan_fwd(
    const float* __restrict__ q, const bf* __restrict__ k, const float* __restrict__ gate, const float* __restrict__ fr,
    const float* __restrict__ temp_p, bf* __restrict__ kraw, bf* __restrict__ kunit, float* __restrict__ wts,
    float* __restrict__ ms, int* __restrict__ valid, int* __restrict__ lid, int* __restrict__ occ, int* __restrict__ flist,
    int* __restrict__ nval, int* __restrict__ L, int* __restrict__ R, int T, int H, int G, int NB, int add, int dbg,
    float* __restrict__ xdat, int* __restrict__ xflg, int* __restrict__ uflg)
{
    const int part = blockIdx.x % SPL, pid = blockIdx.x / SPL, b = pid / H, h = pid % H;
    const int tid = threadIdx.x, grp = tid / TPR, c = tid % TPR;
    const int lane = tid & 31, w = tid >> 5;
    __shared__ unsigned long long s_best, s_best2, s_bestr;            // best fact; best outside its row; best of the last written row
    __shared__ unsigned long long s_zk[NLOC];                          // this stride's keys
    __shared__ unsigned s_qn[CH_ * 4];                                 // the unit write query, bf16
    __shared__ unsigned long long x_k1[SPL], x_k2[SPL];                // the strides' pairs (writer)
    __shared__ float s_wm[F_];
    __shared__ int s_wv[F_], s_wsel, s_nv;
    __shared__ int s_fe, s_amp;                                        // writer: the first empty row; the row written at t-1 (-1: none)
    __shared__ __align__(16) bf s_rowk[F_ * D_];                       // writer: that row's unit keys, as stored
    __shared__ int s_rowv[F_];
    __shared__ float s_wts[NF_];                                       // writer: the facts' write weights
    __shared__ unsigned char s_val[NF_];                               //         and valid flags (only the writer reads them)
    const size_t bh = (size_t)b * H + h;
    bf* kraw_ = kraw + bh * NF_ * D_;
    bf* kunit_ = kunit + bh * NF_ * D_;
    int* lid_ = lid + bh * NF_;
    int* flist_ = flist + bh * NF_;
    int* nval_ = nval + bh;

    // start-up state (empty rows, lid -1, nval 0, an all-zero list) is written by the launcher BEFORE the launch
    if (tid == 0) { s_fe = 0; s_amp = -1; }
    if (tid < F_) s_rowv[tid] = 0;
    if (part == 0) for (int i = tid; i < NF_; i += NT) { s_wts[i] = 0.f; s_val[i] = 0; }
    __syncthreads();
    const float temp = temp_p[0];
    float frv = FRT ? 0.f : fr[0];
    const size_t qb = (size_t)b * T * H + h;            // token t lives at qb + t * H

    const bool PRF = (dbg == 1000002) && pid == 0 && part < 2 && tid == 0;
    unsigned long long pacc[6] = {0, 0, 0, 0, 0, 0}, pt0 = PRF ? gtime() : 0, pt1;
#define PMARK(i) if (PRF) { pt1 = gtime(); pacc[i] += pt1 - pt0; pt0 = pt1; }
    // the raw query of the NEXT token is loaded one token ahead (qx); the writer also has the token's gate and new key
    // in registers before the row is known
    float qx[NJ_][8];
    #pragma unroll
    for (int j = 0; j < NJ_; j++) {
        const float4 a = *(const float4*)(q + qb * D_ + (c + j * TPR) * 8), bb = *(const float4*)(q + qb * D_ + (c + j * TPR) * 8 + 4);
        qx[j][0] = a.x; qx[j][1] = a.y; qx[j][2] = a.z; qx[j][3] = a.w; qx[j][4] = bb.x; qx[j][5] = bb.y; qx[j][6] = bb.z; qx[j][7] = bb.w;
    }
    for (int t = 0; t < T; t++) {
        if (t >= dbg) return;
#if SPL > 1
        if (part != 0 && t >= 2) { if (tid == 0) xwait(uflg + pid, t - 1); __syncthreads(); }    // write t-2 is complete
#endif
        PMARK(0)
        if (part == 0 && t % G == 0) {                      // the snapshot: the writer's own, consistent table
            int* Lp = L + ((size_t)(b * NB + t / G) * H + h) * NF_;
            for (int e = tid; e < NF_; e += NT) Lp[e] = lid_[e];
        }
        if (FRT) frv = fr[qb + (size_t)t * H];
        const size_t ix = qb + (size_t)t * H;
        // ---- the unit write query, bf16 as the reference; lane c holds chunks c, c + TPR, .. (NJ_ chunks of 8)
        float qq = 0.f;
        float qn[NJ_][8];
        #pragma unroll
        for (int j = 0; j < NJ_; j++) {                          // this token's query was loaded during the previous token
            #pragma unroll
            for (int x = 0; x < 8; x++) qn[j][x] = qx[j][x];
            qq += qn[j][0] * qn[j][0] + qn[j][1] * qn[j][1] + qn[j][2] * qn[j][2] + qn[j][3] * qn[j][3]
                + qn[j][4] * qn[j][4] + qn[j][5] * qn[j][5] + qn[j][6] * qn[j][6] + qn[j][7] * qn[j][7];
        }
        if (t + 1 < T) {
            const size_t ixn = ix + H;
            #pragma unroll
            for (int j = 0; j < NJ_; j++) {
                const float4 a = *(const float4*)(q + ixn * D_ + (c + j * TPR) * 8), bb = *(const float4*)(q + ixn * D_ + (c + j * TPR) * 8 + 4);
                qx[j][0] = a.x; qx[j][1] = a.y; qx[j][2] = a.z; qx[j][3] = a.w; qx[j][4] = bb.x; qx[j][5] = bb.y; qx[j][6] = bb.z; qx[j][7] = bb.w;
            }
        }
        float gpre = 0.f;                                        // writer: the gate (warp 8) and the new key (warps 0..F_-1)
        float4 knew[KPL];
        if (part == 0 && w == 8) gpre = gate[ix];
        if (part == 0 && w < F_) {
            #pragma unroll
            for (int j = 0; j < KPL; j++) knew[j] = (lane + 32 * j < CH_) ? *(const float4*)(k + ix * D_ + (lane + 32 * j) * 8) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) qq += __shfl_xor_sync(0xffffffffu, qq, off);
        const float qinv = 1.f / fmaxf(sqrtf(qq), 1e-6f);
        unsigned qnb[NJ_][4];
        for (int j = 0; j < NJ_; j++)
            #pragma unroll
            for (int u = 0; u < 4; u++) qnb[j][u] = pkf(qn[j][2 * u] * qinv, qn[j][2 * u + 1] * qinv);
        for (int j = 0; j < NJ_; j++)
            #pragma unroll
            for (int u = 0; u < 4; u++) s_qn[(c + j * TPR) * 4 + u] = qnb[j][u];
        if (tid == 0) { s_best = 0ULL; s_best2 = 0ULL; s_bestr = 0ULL; s_nv = *((volatile int*)nval_); }   // ONE read of the count per block
        __syncthreads();
        PMARK(1)
        const int nv = s_nv;
        const int nloc = (nv > part) ? (nv - part + SPL - 1) / SPL : 0;
        // ---- score this part's stride of the compact live-fact list: TPF lanes per fact, all chunk loads in flight.
        //      A scorer may read a list entry or keys of the write in progress: such a fact is in the row the writer drops.
        {
            const int sub = tid % TPF, slot = tid / TPF, NS = NT / TPF;
            for (int l0 = 0; l0 < nloc; l0 += NS) {                       // uniform trip count: the shuffles need whole warps
                const int li = l0 + slot;
                const bool act = li < nloc;
                float dot = 0.f;
                int idf = 0;
                if (act) { idf = flist_[part + li * SPL]; dot = sdot(kunit_ + (size_t)idf * D_, s_qn, sub); }
                #pragma unroll
                for (int off = TPF / 2; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (act && sub == 0) {
                    const unsigned long long key = zkey(dot, temp, frv, idf / F_);
                    s_zk[li] = key;
                    atomicMax(&s_best, key);
                }
            }
        }
        // ---- the writer: the facts of the row written at t-1, from the unit keys it has just computed (warps 0, 1)
        if (part == 0 && tid < 64) {
            const int f = tid / TPF, sub = tid % TPF;
            const bool act = f < F_ && s_amp >= 0 && s_rowv[f < F_ ? f : 0];
            float dot = act ? sdot(s_rowk + f * D_, s_qn, sub) : 0.f;
            #pragma unroll
            for (int off = TPF / 2; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (act && sub == 0) atomicMax(&s_bestr, zkey(dot, temp, frv, s_amp));
        }
        __syncthreads();
        // ---- the best fact outside the best fact's row
        {
            const unsigned r1 = (unsigned)(s_best & 0xffffffffULL);
            for (int li = tid; li < nloc; li += NT) {
                const unsigned long long kk = s_zk[li];
                if ((unsigned)(kk & 0xffffffffULL) != r1) atomicMax(&s_best2, kk);
            }
        }
        __syncthreads();
        PMARK(2)
        const unsigned long long k1 = s_best, k2 = s_best2;
#if SPL > 1
        if (part != 0) {                                                  // a scorer publishes its pair and goes on
            if (tid == 0) {
                unsigned long long* me = (unsigned long long*)(xdat + ((size_t)(pid * SPL + part) * 2 + (t & 1)) * 4);
                me[0] = k1; me[1] = k2;
                xpublish(xflg + pid * SPL + part, t + 1);
            }
            continue;
        }
        if (tid < SPL) {                                                  // the writer gathers: one thread per stride, the waits overlap
            const int p = tid;
            if (p == 0) { x_k1[0] = k1; x_k2[0] = k2; }
            else {
                xwait(xflg + pid * SPL + p, t + 1);
                const volatile unsigned long long* o2 = (const volatile unsigned long long*)(xdat + ((size_t)(pid * SPL + p) * 2 + (t & 1)) * 4);
                x_k1[p] = o2[0]; x_k2[p] = o2[1];
            }
        }
        __syncthreads();
#else
        if (tid == 0) { x_k1[0] = k1; x_k2[0] = k2; }
        __syncthreads();
#endif
        // ---- decide: every stride without the row written at t-1, that row's fresh score, the first empty row (z = 0)
        const int amp = s_amp;
        unsigned long long kb = s_bestr;
        for (int p = 0; p < SPL; p++) {
            const unsigned long long a1 = x_k1[p];
            const unsigned long long cand = (a1 != 0ULL && (N_ - (int)(unsigned)(a1 & 0xffffffffULL)) == amp) ? x_k2[p] : a1;
            if (cand > kb) kb = cand;
        }
        float bz = NEG; int bi = BIGI;
        if (kb != 0ULL) {
            const int o = (int)((unsigned)(kb >> 32) ^ 0x80000000u);
            const int ii = (o >= 0) ? o : (o ^ 0x7fffffff);
            bz = __int_as_float(ii); bi = N_ - (int)(unsigned)(kb & 0xffffffffULL);
        }
        const int ei = (s_fe < N_) ? s_fe : BIGI;
        PMARK(3)
        int am = bi;
        if (ei != BIGI && (bi == BIGI || 0.f > bz || (0.f == bz && ei < bi))) am = ei;    // the first empty row scores z = 0
        if (am < 0 || am >= N_) { if (tid == 0) R[ix] = -7; return; }   // cannot happen: every live fact is a candidate
        if (tid == 0) R[ix] = am;
        __syncthreads();
        // ---- apply the write.  Block 0 only.  Warp 8 picks the lane and does the row's bookkeeping while warps 0..F_-1
        //      (one per fact lane of the row) load that lane's raw key and the new key; one barrier; then each of those
        //      warps refreshes its lane's unit key (masked norm by shuffles).  Every load is one round trip.
        //      lane = first invalid, else the valid lane with the smallest weight.
        {
            float4 kold[KPL];
            if (w < F_) {
                #pragma unroll
                for (int j = 0; j < KPL; j++) {
                    const bool okc = lane + 32 * j < CH_;
                    kold[j] = okc ? *(const float4*)(kraw_ + (size_t)(am * F_ + w) * D_ + (lane + 32 * j) * 8) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            } else if (w == 8) {
                const float g = gpre;
                // the row: lane f < F_ loads fact lane f, everyone gathers it by shuffles
                int vv = 0; float ww = 0.f;
                if (lane < F_) { vv = s_val[am * F_ + lane]; ww = s_wts[am * F_ + lane]; }
                int first_inv = BIGI; float wmin = 1e30f; int warg = 0;
                #pragma unroll
                for (int f = 0; f < F_; f++) {
                    const int vf = __shfl_sync(0xffffffffu, vv, f); const float wf = __shfl_sync(0xffffffffu, ww, f);
                    if (!vf) { if (first_inv == BIGI) first_inv = f; }
                    else if (wf < wmin) { wmin = wf; warg = f; }
                }
                const int lsel = (first_inv != BIGI) ? first_inv : warg;
                const int idf = am * F_ + lsel;
                const bool append = (__shfl_sync(0xffffffffu, vv, lsel) == 0);
                // a fact is in the live list exactly when its lane is valid (lanes are only ever replaced, never cleared),
                // so 'not yet valid' == 'not yet listed': no search of the list
                if (lane == lsel) { vv = 1; ww = g; }
                float sw = 0.f; int n = 0;                                     // the row AFTER the write, summed in lane order
                #pragma unroll
                for (int f = 0; f < F_; f++) {
                    const int vf = __shfl_sync(0xffffffffu, vv, f); const float wf = __shfl_sync(0xffffffffu, ww, f);
                    if (vf) { sw += wf; n++; }
                }
                sw = fmaxf(sw, 1e-6f);
                const float P = (float)D_ + (float)add * (float)max(n - 1, 0);
                const float msv = vv ? fminf(fmaxf(P * ww / sw, 0.f), (float)D_) : 0.f;
                if (lane < F_) { s_wm[lane] = vv ? msv : 1.f; s_wv[lane] = vv; }
                if (lane == 0) {
                    s_wsel = lsel;
                    s_wts[idf] = g; s_val[idf] = 1; lid_[idf] = t;
                    if (append) { flist_[nv] = idf; *nval_ = nv + 1; }   // (a scorer that sees the count before the entry reads the launcher's 0: fact 0, a duplicate)
                    if (am == s_fe) s_fe = am + 1;              // the first empty row was taken: the next one is first now
                    s_amp = am;
                    __threadfence();                                // this lane made the global stores
                }
            }
            __syncthreads();
            if (w < F_) {
                const int idf2 = am * F_ + w;
                const bool isnew = (w == s_wsel);
                const float m = s_wm[w];
                const int vld = s_wv[w];
                float ss = 0.f;
                #pragma unroll
                for (int j = 0; j < KPL; j++) {
                    const int d = (lane + 32 * j) * 8;
                    if (d >= D_) continue;
                    U16 u; u.f = isnew ? knew[j] : kold[j];
                    if (isnew) *(float4*)(kraw_ + (size_t)idf2 * D_ + d) = knew[j];
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        const float2 x = __bfloat1622float2(u.h[jj]), fc = mfac(m, d + 2 * jj);
                        ss += (x.x * fc.x) * (x.x * fc.x) + (x.y * fc.y) * (x.y * fc.y);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
                const float inv = 1.f / fmaxf(sqrtf(ss), 1e-6f);
                if (vld) {
                    #pragma unroll
                    for (int j = 0; j < KPL; j++) {
                        const int d = (lane + 32 * j) * 8;
                        if (d >= D_) continue;
                        U16 u; u.f = isnew ? knew[j] : kold[j];
                        bf2 o[4];
                        #pragma unroll
                        for (int jj = 0; jj < 4; jj++) {
                            const float2 x = __bfloat1622float2(u.h[jj]), fc = mfac(m, d + 2 * jj);
                            o[jj] = __floats2bfloat162_rn(x.x * fc.x * inv, x.y * fc.y * inv);
                        }
                        *(float4*)(kunit_ + (size_t)idf2 * D_ + d) = *(float4*)o;
                        *(float4*)(s_rowk + w * D_ + d) = *(float4*)o;         // kept for the next token's row score
                    }
                }
                if (lane == 0) s_rowv[w] = vld;
                __threadfence();
            }
            __syncthreads();
            if (tid == 0 && SPL > 1) atomicExch(uflg + pid, t + 1);    // every storing thread has fenced (warp 8 lane 0; warps 0..F_-1)
        }
        PMARK(4)
    }
    if (PRF) for (int i = 0; i < 5; i++) xdat[4096 + part * 8 + i] = (float)(pacc[i] * 1e-3);   // microseconds
}
