// scanb.cu (gqa55, 20 Dec 2026) -- the pool memory's discrete write scan, BLOCK-PARALLEL ("write every 32 tokens: it still
// writes every token, but each 32 tokens in parallel").  @NF@ @N@ @F@ @D@ @W@ @FRT@ are substituted in Python.
//
// The tokens are taken W at a time.  Every token of a block is ADDRESSED against the memory as it stood when the block
// began: unit write query against the unit keys of the facts alive then, z = temp * bf16(cos) - fr, the best occupied row
// (equal z -> the smaller row) against an empty row (z = 0).  The W searches do not depend on each other, so they are one
// tensor-core product (W queries x live facts x D).  The W writes are then applied in token order:
//   * a token that takes an empty row gets the next empty row (rows fill in order, as in scan.cu); when none is left it
//     takes its best occupied row; (a memory with fewer rows than one block: row = index in the block mod N);
//   * the lane is the first unused one of the row, else the one with the smallest weight, on the row as the earlier
//     tokens of the SAME block left it;
//   * at the end of the block the rows that were written get their allocations (P = D + add (n - 1), split by weight,
//     capped at D) and unit keys (masked prefix / norm, bf16) recomputed: the arithmetic of scan.cu's write step.
// The snapshots L (one per G tokens, as before) show the memory at the start of the token's W-block, so the readers and
// the address backward see exactly the state the forward addressed against.  With W = 1 this is scan.cu's function.
// One CTA of 512 threads per (b, h); the row / lane table, the weights and the live list stay in shared memory.
#define NF_ @NF@
#define N_  @N@
#define F_  @F@
#define D_  @D@
#define W_  @W@
#define FRT @FRT@
#define NT  512
#define NWP (NT / 32)
#define MT_ ((W_ + 15) / 16)       // m16 tiles of queries
#define QR_ (16 * MT_)             // query rows held (W_ rounded up to 16)
#define KS_ (D_ / 16)              // k16 steps of one product
#define CH_ (D_ / 8)               // 8-element chunks per key
#define FPW (32 / CH_)             // facts per warp in the unit-key step (lane = fact * CH_ + chunk)
#define DL_ (D_ / 32)              // query dims per lane in the normalisation
#define BIGI 0x7fffffff
static_assert(W_ >= 1 && W_ <= 32 && (D_ == 64 || D_ == 128 || D_ == 256) && F_ >= 1 && F_ <= 8 && NF_ == N_ * F_ && NF_ <= 65535,
              "scanb: W <= 32 (two m16 tiles), D in 64/128/256, F <= 8, at most 65535 facts");
static_assert(8 * NF_ + 4 * N_ * 2 + 2 * NF_ + 2 * QR_ * D_ + 2048 <= 48 * 1024, "scanb: the state must fit 48 KB of shared memory");

__device__ __forceinline__ unsigned long long gtime() { unsigned long long r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ float bfr_(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ unsigned ford(float x) { const int i = __float_as_int(x); return ((unsigned)((i >= 0) ? i : (i ^ 0x7fffffff))) ^ 0x80000000u; }
__device__ __forceinline__ float iord(unsigned u) { const int o = (int)(u ^ 0x80000000u); return __int_as_float((o >= 0) ? o : (o ^ 0x7fffffff)); }

extern "C" __global__ void __launch_bounds__(NT, 1) scan_blk(
    const float* __restrict__ q, const bf* __restrict__ k, const float* __restrict__ gate, const float* __restrict__ fr,
    const float* __restrict__ temp_p, bf* __restrict__ kunit, int* __restrict__ L, int* __restrict__ R,
    int T, int H, int G, int NB, int add, float* __restrict__ prof, int do_prof)
{
    const int b = blockIdx.x / H, h = blockIdx.x % H;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    __shared__ float s_wts[NF_];                 // weight (write gate) of every (row, lane)
    __shared__ int s_lid[NF_];                   // token held by every (row, lane), -1 = none
    __shared__ int s_cnt[N_];                    // lanes in use per row (lanes fill in order and are never freed)
    __shared__ int s_stamp[N_];                  // block that last wrote the row (+1)
    __shared__ unsigned short s_fl[NF_];         // the live facts, in the order they appeared: row * F + lane
    __shared__ __align__(16) bf s_q[QR_ * D_];   // the block's unit write queries, bf16, row-major (read as 32-bit pairs)
    __shared__ unsigned long long s_key[QR_];    // per query: best (z, smaller row) over the live facts; 0 = none
    __shared__ float s_fr[QR_], s_g[QR_];
    __shared__ int s_r[QR_], s_tr[32];
    __shared__ float s_tm[32 * F_];              // allocations of the rows written in this block (-1: lane not in use)
    __shared__ int s_nv, s_nocc, s_ntr;
    bf* kunit_ = kunit + (size_t)blockIdx.x * NF_ * D_;
    const size_t qb = (size_t)b * T * H + h;     // token t lives at qb + t * H

    for (int e = tid; e < NF_; e += NT) { s_wts[e] = 0.f; s_lid[e] = -1; }
    for (int e = tid; e < N_; e += NT) { s_cnt[e] = 0; s_stamp[e] = 0; }
    if (tid == 0) { s_nv = 0; s_nocc = 0; s_ntr = 0; }
    __syncthreads();
    const float temp = temp_p[0];
    const bool PRF = do_prof && blockIdx.x == 0 && tid == 0;
    unsigned long long pacc[5] = {0, 0, 0, 0, 0}, pt0 = PRF ? gtime() : 0, pt1;
#define PMARK(i) if (PRF) { pt1 = gtime(); pacc[i] += pt1 - pt0; pt0 = pt1; }

    for (int t0 = 0; t0 < T; t0 += W_) {
        const int wn = min(W_, T - t0);
        // ---- snapshots: every G-block that starts inside this W-block shows the memory as the block began
        for (int j = (t0 + G - 1) / G; j * G < t0 + wn; j++) {
            int* Lp = L + ((size_t)(b * NB + j) * H + h) * NF_;
            for (int e = tid; e < NF_; e += NT) Lp[e] = s_lid[e];
        }
        // ---- the block's unit write queries (bf16, as the reference): one warp per query, lane owns DL_ dims
        for (int i = w; i < QR_; i += NWP) {
            float x[DL_], qq = 0.f;
            #pragma unroll
            for (int j = 0; j < DL_; j++) {
                x[j] = (i < wn) ? q[(qb + (size_t)(t0 + i) * H) * D_ + lane * DL_ + j] : 0.f;
                qq += x[j] * x[j];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qq += __shfl_xor_sync(0xffffffffu, qq, off);
            const float qinv = 1.f / fmaxf(sqrtf(qq), 1e-6f);
            #pragma unroll
            for (int j = 0; j < DL_; j++) s_q[i * D_ + lane * DL_ + j] = __float2bfloat16_rn(x[j] * qinv);
            if (lane == 0) {
                s_key[i] = 0ULL;
                s_fr[i] = (i < wn) ? (FRT ? fr[qb + (size_t)(t0 + i) * H] : fr[0]) : 0.f;
                s_g[i] = (i < wn) ? gate[qb + (size_t)(t0 + i) * H] : 0.f;
            }
        }
        __syncthreads();
        PMARK(0)
        // ---- address: W queries x the facts alive at the block start.  A warp takes tiles of 8 facts; lane (g, c) holds
        //      fact g of the tile (B fragment) and gets the scores of queries g, g + 8 (per m16 tile) against facts 2c, 2c + 1
        const int nv = s_nv;
        {
            const int g = lane >> 2, c = lane & 3;
            float bz[2 * MT_], frq[2 * MT_]; int br[2 * MT_];
            #pragma unroll
            for (int s = 0; s < 2 * MT_; s++) { bz[s] = NEG; br[s] = BIGI; frq[s] = s_fr[(s >> 1) * 16 + (s & 1) * 8 + g]; }
            const int ntile = (nv + 7) >> 3;
            for (int tile = w; tile < ntile; tile += NWP) {
                const int p = tile * 8 + g;
                const bool act = p < nv;
                const bf* kp = kunit_ + (size_t)(act ? (int)s_fl[p] : 0) * D_;
                float acc[MT_][4];
                #pragma unroll
                for (int mt = 0; mt < MT_; mt++) { acc[mt][0] = 0.f; acc[mt][1] = 0.f; acc[mt][2] = 0.f; acc[mt][3] = 0.f; }
                #pragma unroll
                for (int s = 0; s < KS_; s++) {
                    unsigned bb[2];
                    bb[0] = act ? *(const unsigned*)(kp + 16 * s + 2 * c) : 0u;
                    bb[1] = act ? *(const unsigned*)(kp + 16 * s + 8 + 2 * c) : 0u;
                    #pragma unroll
                    for (int mt = 0; mt < MT_; mt++) { unsigned a[4]; ldA(s_q, D_, 16 * mt, 16 * s, g, c, a); mma(acc[mt], a, bb); }
                }
                const int p0 = tile * 8 + 2 * c;
                const int r0 = (p0 < nv) ? (int)s_fl[p0] / F_ : -1, r1 = (p0 + 1 < nv) ? (int)s_fl[p0 + 1] / F_ : -1;
                #pragma unroll
                for (int s = 0; s < 2 * MT_; s++) {
                    const int mt = s >> 1, hh = s & 1;
                    if (r0 >= 0) {
                        const float z = temp * bfr_(acc[mt][2 * hh]) - frq[s];
                        if (z > bz[s] || (z == bz[s] && r0 < br[s])) { bz[s] = z; br[s] = r0; }
                    }
                    if (r1 >= 0) {
                        const float z = temp * bfr_(acc[mt][2 * hh + 1]) - frq[s];
                        if (z > bz[s] || (z == bz[s] && r1 < br[s])) { bz[s] = z; br[s] = r1; }
                    }
                }
            }
            #pragma unroll
            for (int s = 0; s < 2 * MT_; s++) {
                #pragma unroll
                for (int off = 1; off < 4; off <<= 1) {
                    const float oz = __shfl_xor_sync(0xffffffffu, bz[s], off); const int orow = __shfl_xor_sync(0xffffffffu, br[s], off);
                    if (oz > bz[s] || (oz == bz[s] && orow < br[s])) { bz[s] = oz; br[s] = orow; }
                }
                if (c == 0 && br[s] != BIGI)
                    atomicMax(&s_key[(s >> 1) * 16 + (s & 1) * 8 + g], ((unsigned long long)ford(bz[s] + 0.f) << 32) | (unsigned)(N_ - br[s]));   // + 0.f: -0 and +0 are one value
            }
        }
        __syncthreads();
        PMARK(1)
        // ---- the W writes, in token order (one thread: a row / lane choice and three stores per token)
        if (tid == 0) {
            int nocc = s_nocc, nvv = nv, ntr = 0;
            for (int i = 0; i < wn; i++) {
                const unsigned long long kb = s_key[i];
                float bzv = NEG; int bi = BIGI;
                if (kb != 0ULL) { bzv = iord((unsigned)(kb >> 32)); bi = N_ - (int)(kb & 0xffffffffu); }
                int am;
                if (nocc < N_ && (bi == BIGI || 0.f > bzv || (0.f == bzv && nocc < bi))) am = nocc++;    // an empty row scores z = 0
                else if (bi != BIGI) am = bi;
                else am = i % N_;
                const int cn = s_cnt[am];
                int lsel = 0;
                if (cn < F_) { lsel = cn; s_cnt[am] = cn + 1; s_fl[nvv++] = (unsigned short)(am * F_ + lsel); }
                else {
                    float wmin = 1e30f;
                    #pragma unroll
                    for (int f = 0; f < F_; f++) { const float wf = s_wts[am * F_ + f]; if (wf < wmin) { wmin = wf; lsel = f; } }
                }
                s_wts[am * F_ + lsel] = s_g[i]; s_lid[am * F_ + lsel] = t0 + i;
                s_r[i] = am;
                if (s_stamp[am] != t0 + 1) { s_stamp[am] = t0 + 1; s_tr[ntr++] = am; }
            }
            s_nocc = nocc; s_nv = nvv; s_ntr = ntr;
        }
        __syncthreads();
        PMARK(2)
        const int ntr = s_ntr;
        if (tid < wn) R[qb + (size_t)(t0 + tid) * H] = s_r[tid];
        // ---- allocations of the written rows: one thread per row, summed in lane order (scan.cu's write step)
        if (tid < ntr) {
            const int row = s_tr[tid], cn = s_cnt[row];
            float sw = 0.f;
            #pragma unroll
            for (int f = 0; f < F_; f++) if (f < cn) sw += s_wts[row * F_ + f];
            sw = fmaxf(sw, 1e-6f);
            const float P = (float)D_ + (float)add * (float)max(cn - 1, 0);
            #pragma unroll
            for (int f = 0; f < F_; f++) s_tm[tid * F_ + f] = (f < cn) ? fminf(fmaxf(P * s_wts[row * F_ + f] / sw, 0.f), (float)D_) : -1.f;
        }
        __syncthreads();
        // ---- unit keys of the written rows: FPW facts per warp, lane = fact * CH_ + chunk of 8 dims
        for (int k0 = w * FPW; k0 < ntr * F_; k0 += NWP * FPW) {
            const int kx = k0 + lane / CH_, ch = lane % CH_;
            const bool act = kx < ntr * F_ && s_tm[kx] >= 0.f;
            float ss = 0.f, m = 0.f; U16 u; u.f = make_float4(0.f, 0.f, 0.f, 0.f);
            int idf = 0;
            if (act) {
                idf = s_tr[kx / F_] * F_ + kx % F_;
                m = s_tm[kx];
                u.f = *(const float4*)(k + (qb + (size_t)s_lid[idf] * H) * D_ + ch * 8);
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const float2 x = __bfloat1622float2(u.h[jj]), fc = mfac(m, ch * 8 + 2 * jj);
                    ss += (x.x * fc.x) * (x.x * fc.x) + (x.y * fc.y) * (x.y * fc.y);
                }
            }
            #pragma unroll
            for (int off = CH_ / 2; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (act) {
                const float inv = 1.f / fmaxf(sqrtf(ss), 1e-6f);
                U16 o;
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const float2 x = __bfloat1622float2(u.h[jj]), fc = mfac(m, ch * 8 + 2 * jj);
                    o.h[jj] = __floats2bfloat162_rn(x.x * fc.x * inv, x.y * fc.y * inv);
                }
                *(float4*)(kunit_ + (size_t)idf * D_ + ch * 8) = o.f;
            }
        }
        __threadfence();
        __syncthreads();
        PMARK(3)
    }
    if (PRF) { for (int i = 0; i < 4; i++) prof[i] = (float)pacc[i] * 1e-3f; }     // microseconds per phase, CTA 0
}
