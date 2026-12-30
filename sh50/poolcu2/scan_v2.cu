// scan.cu -- the pool memory's discrete write scan.  @NF@ @N@ @F@ @D@ @SPL@ @FRT@ are substituted in Python.
// One SPL blocks per (b, h) scan, sequential over the tokens.  Every token: all blocks score their stride
// of the COMPACT list of live facts (unit write query against the unit keys), take the best occupied row
// (z = temp * max cos - fr; equal z -> the smaller row) and the first empty row (z = 0), exchange the
// partials through global flags, and block 0 applies the write to the winning row / lane and republishes
// the unit keys of that row.  Snapshots of the dense (row, lane) -> token-id table at every block start.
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

__device__ __forceinline__ void xpublish(int* flag, int seq) { __threadfence(); atomicExch(flag, seq); }
__device__ __forceinline__ void xwait(int* flag, int seq) {
    long long it = 0;
    while (*((volatile int*)flag) < seq) { if (++it > (1LL << 34)) __trap(); }
    __threadfence();
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ float xld(const float* p) { return *((const volatile float*)p); }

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
    __shared__ unsigned long long s_best;
    __shared__ int s_fe;
    __shared__ unsigned s_qn[CH_ * 4];                                 // the unit write query, bf16
    __shared__ float x_z[SPL], x_ez[SPL];
    __shared__ int x_r[SPL], x_e[SPL];
    const int NPB = (N_ + SPL - 1) / SPL;
    const size_t bh = (size_t)b * H + h;
    bf* kraw_ = kraw + bh * NF_ * D_;
    bf* kunit_ = kunit + bh * NF_ * D_;
    float* wts_ = wts + bh * NF_;
    float* ms_ = ms + bh * NF_;
    int* valid_ = valid + bh * NF_;
    int* lid_ = lid + bh * NF_;
    int* occ_ = occ + bh * N_;
    int* flist_ = flist + bh * NF_;
    int* nval_ = nval + bh;

    // start-up state (empty rows, lid -1, nval 0) is written by the launcher BEFORE the launch: zeroing it here
    // raced with the other parts of the same scan (a late part could read garbage or wipe token 0's write).
    __syncthreads();
    const float temp = temp_p[0];
    float frv = FRT ? 0.f : fr[0];
    const size_t qb = (size_t)b * T * H + h;            // token t lives at qb + t * H

    const bool PRF = (dbg == 1000002) && pid == 0 && part < 2 && tid == 0;
    unsigned long long pacc[6] = {0, 0, 0, 0, 0, 0}, pt0 = PRF ? gtime() : 0, pt1;
#define PMARK(i) if (PRF) { pt1 = gtime(); pacc[i] += pt1 - pt0; pt0 = pt1; }
    for (int t = 0; t < T; t++) {
        if (t >= dbg) return;
        if (part != 0) { if (tid == 0) xwait(uflg + pid, t); __syncthreads(); }     // token t-1's write is applied
        PMARK(0)
        if (t % G == 0) {
            int* Lp = L + ((size_t)(b * NB + t / G) * H + h) * NF_;
            for (int r = part * NPB; r < (part + 1) * NPB && r < N_; r++)
                for (int f = c; f < F_; f += TPR) Lp[r * F_ + f] = lid_[r * F_ + f];
        }
        if (FRT) frv = fr[qb + (size_t)t * H];
        const size_t ix = qb + (size_t)t * H;
        // ---- the unit write query, bf16 as the reference; lane c holds chunks c, c + TPR, .. (NJ_ chunks of 8)
        float qq = 0.f;
        float qn[NJ_][8];
        for (int j = 0; j < NJ_; j++) {                          // fp32 query: a chunk of 8 elements is two float4
            const float4 a = *(const float4*)(q + ix * D_ + (c + j * TPR) * 8), bb = *(const float4*)(q + ix * D_ + (c + j * TPR) * 8 + 4);
            qn[j][0] = a.x; qn[j][1] = a.y; qn[j][2] = a.z; qn[j][3] = a.w; qn[j][4] = bb.x; qn[j][5] = bb.y; qn[j][6] = bb.z; qn[j][7] = bb.w;
            qq += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + bb.x * bb.x + bb.y * bb.y + bb.z * bb.z + bb.w * bb.w;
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
        __syncthreads();                                                // block 0's write of token t-1 is complete
        PMARK(1)
        if (tid == 0) { s_best = 0ULL; s_fe = BIGI; }
        const int nv = *nval_;
        __syncthreads();
        // ---- score this part's stride of the compact live-fact list: TPF lanes per fact, all chunk loads in flight
        {
            const int sub = tid % TPF, slot = tid / TPF, NS = NT / TPF;
            for (int it = 0; part + it * NS * SPL < nv; it++) {            // uniform trip count: the shuffles need whole warps
                const int p = part + (slot + it * NS) * SPL;
                const bool act = p < nv;
                float dot = 0.f;
                int idf = 0;
                if (act) {
                    idf = flist_[p];
                    const bf* kr = kunit_ + (size_t)idf * D_;
                    float4 a[CH_ / TPF];
                    #pragma unroll
                    for (int j = 0; j < CH_ / TPF; j++) a[j] = *(const float4*)(kr + (sub + j * TPF) * 8);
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
                }
                #pragma unroll
                for (int off = TPF / 2; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (act && sub == 0) {
                    const float cosv = __bfloat162float(__float2bfloat16_rn(dot));     // the reference's bf16 einsum output
                    // the reference computes z in bf16 when fr is a scalar (0-dim tensors do not promote): equal z -> first row
                    const float z = FRT ? (temp * cosv - frv)
                                         : __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(temp * cosv)) - frv));
                    const int ii = __float_as_int(z);
                    const unsigned ord = ((unsigned)((ii >= 0) ? ii : (ii ^ 0x7fffffff))) ^ 0x80000000u;   // order-preserving uint
                    const unsigned long long key = ((unsigned long long)ord << 32) | (unsigned)(N_ - (idf / F_));
                    atomicMax(&s_best, key);
                }
            }
        }
        for (int r = part + tid * SPL; r < N_; r += NT * SPL) if (occ_[r] == 0) atomicMin(&s_fe, r);
        __syncthreads();
        float bz = NEG; int bi = BIGI; int ei = s_fe;
        const unsigned long long kb = s_best;
        if (kb != 0ULL) {
            const int o = (int)((unsigned)(kb >> 32) ^ 0x80000000u);
            const int ii = (o >= 0) ? o : (o ^ 0x7fffffff);
            bz = __int_as_float(ii); bi = N_ - (int)(kb & 0xffffffffu);
        }
        PMARK(2)
#if SPL > 1
        {
            const int seq = t + 1, pb = t & 1;
            float* me = xdat + ((size_t)(pid * SPL + part) * 2 + pb) * 3;
            if (tid == 0) {
                me[0] = bz; me[1] = __int_as_float(bi); me[2] = __int_as_float(ei);
                xpublish(xflg + pid * SPL + part, seq);
            }
            __syncwarp();
            if (tid < SPL) {                                              // one thread per part: the waits overlap
                const int p = tid;
                if (p == part) { x_z[p] = bz; x_r[p] = bi; x_e[p] = ei; }
                else {
                    xwait(xflg + pid * SPL + p, seq);
                    const float* o2 = xdat + ((size_t)(pid * SPL + p) * 2 + pb) * 3;
                    x_z[p] = xld(o2); x_r[p] = __float_as_int(xld(o2 + 1)); x_e[p] = __float_as_int(xld(o2 + 2));
                }
            }
            __syncthreads();
            bz = NEG; bi = BIGI; ei = BIGI;
            for (int p = 0; p < SPL; p++) {
                if (x_r[p] != BIGI && (x_z[p] > bz || (x_z[p] == bz && x_r[p] < bi))) { bz = x_z[p]; bi = x_r[p]; }
                if (x_e[p] < ei) ei = x_e[p];
            }
        }
#endif
        PMARK(3)
        int am = bi;
        if (ei != BIGI && (bi == BIGI || 0.f > bz || (0.f == bz && ei < bi))) am = ei;    // the first empty row scores z = 0
        if (am < 0 || am >= N_) { if (tid == 0 && part == 0) R[ix] = -7; return; }   // cannot happen: every live fact is a candidate
        if (tid == 0 && part == 0) R[ix] = am;
        __syncthreads();
        // ---- apply the write.  Block 0 only, and inside it warp 0 only (no block-wide barriers on the critical path):
        //      lane = first invalid, else the valid lane with the smallest weight; the new fact's key, gate and token
        //      id go into that lane; the row's allocations are recomputed and the unit keys of its valid lanes.
        if (part == 0 && tid < 32 && dbg != 1000001) {      // dbg 1000001: timing probe without the write
            const int lane = tid & 31;
            const float g = gate[ix];
            // the row: lane f < F_ loads fact lane f (all loads in flight at once), everyone gathers it by shuffles
            int vv = 0; float ww = 0.f;
            if (lane < F_) { vv = valid_[am * F_ + lane]; ww = wts_[am * F_ + lane]; }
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
            for (int ch = lane; ch < CH_; ch += 32) *(float4*)(kraw_ + (size_t)idf * D_ + ch * 8) = *(const float4*)(k + ix * D_ + ch * 8);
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
            if (lane < F_) ms_[am * F_ + lane] = msv;
            if (lane == 0) {
                wts_[idf] = g; lid_[idf] = t;
                if (append) { valid_[idf] = 1; occ_[am] += 1; flist_[nv] = idf; *nval_ = nv + 1; }
            }
            const float m_sh = vv ? msv : 1.f;
            __syncwarp();
            // unit keys: LPB lanes per fact lane (masked norm by shuffles, then the scale)
            const int f = lane / LPB, k = lane % LPB;                  // LPB = 32 / F_
            const int idf2 = am * F_ + f;
            if (f < F_) {                                                 // every lane: the shuffles need the whole warp
                const float m = __shfl_sync(0xffffffffu, m_sh, f);
                const int vld = __shfl_sync(0xffffffffu, vv, f);
                float ss = 0.f;
                const int CPL = CH_ / LPB;
                #pragma unroll 8
                for (int ci = 0; ci < CPL; ci++) {
                    const int d = (k + ci * LPB) * 8;
                    U16 u; u.f = *(const float4*)(kraw_ + (size_t)idf2 * D_ + d);
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 x = __bfloat1622float2(u.h[j]), fc = mfac(m, d + 2 * j);
                        ss += (x.x * fc.x) * (x.x * fc.x) + (x.y * fc.y) * (x.y * fc.y);
                    }
                }
                #pragma unroll
                for (int off = LPB / 2; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
                const float inv = 1.f / fmaxf(sqrtf(ss), 1e-6f);
                if (vld)
                #pragma unroll 8
                for (int ci = 0; ci < CPL; ci++) {
                    const int d = (k + ci * LPB) * 8;
                    U16 u; u.f = *(const float4*)(kraw_ + (size_t)idf2 * D_ + d);
                    bf2 o[4];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 x = __bfloat1622float2(u.h[j]), fc = mfac(m, d + 2 * j);
                        o[j] = __floats2bfloat162_rn(x.x * fc.x * inv, x.y * fc.y * inv);
                    }
                    *(float4*)(kunit_ + (size_t)idf2 * D_ + d) = *(float4*)o;
                }
            }
            __syncwarp();
            if (lane == 0 && SPL > 1) xpublish(uflg + pid, t + 1);
        } else if (part == 0 && tid == 0 && SPL > 1 && dbg == 1000001) xpublish(uflg + pid, t + 1);   // probe: no write, still release the other parts
        PMARK(4)
    }
    if (PRF) for (int i = 0; i < 5; i++) xdat[4096 + part * 8 + i] = (float)(pacc[i] * 1e-3);   // microseconds
}
