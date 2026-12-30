// read_fwd.cu -- flash-style pool reader on tensor cores.  @D@ @M@ are substituted in Python.
// One block (256 threads, 8 warps) per (b, block j, head).  The block's M queries (rows) are read against
// the live facts of snapshot j in tiles of FT = 32: scores S = Q . Ku^T (mma, A = queries row-major,
// B = unit keys n-major), logits = S * e * ts, an online softmax over the facts, and the values
// O += P . Vm (mma, A = weights row-major, B = masked values k-major).  Warps: 4 per query tile
// (mw = w / 4), each owning DD = D / 4 dims of the output; in the scoring phase each takes one fact column.
#define D_  @D@
#define M_  @M@
#define FT  32
#define NT  256
#define DW  4
#define DD  (D_ / DW)
#define FC_ (FT / 4)
extern "C" __global__ void __launch_bounds__(NT, 1) read_fwd(
    const bf* __restrict__ q, const bf* __restrict__ Kver, const bf* __restrict__ Vver, const int* __restrict__ Lc,
    const float* __restrict__ mc, const float* __restrict__ ts, const float* __restrict__ e_ptr, int has_ts,
    bf* __restrict__ out, int NB, int H, int T, int G, int NF, int Vcap)
{
    extern __shared__ __align__(16) unsigned char sm_[];
    bf* Q = (bf*)sm_;                                    // [M_][D_]
    bf* KT = Q + M_ * D_;                                // [FT][D_]  unit keys
    bf* VT = KT + FT * D_;                               // [FT][D_]  masked values
    float* kn = (float*)(VT + FT * D_);                  // [FT]
    float* ssq = kn + FT;                                // [FT]
    float* K0 = ssq + FT; float* V0 = K0 + FT;           // [FT]
    float* Ls = V0 + FT;                                 // [M_][FT]  scores
    bf* Ps = (bf*)(Ls + M_ * FT);                        // [M_][FT]  weights
    const int pid = blockIdx.x, h = pid % H, j = (pid / H) % NB, b = pid / (H * NB);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, i2 = lane & 3;
    const int w = tid >> 5, mw = w / DW, dw = w % DW;
    const int V = min(NF, j * G);
    const size_t qb = ((size_t)b * NB + j) * H + h;
    const bf* qp = q + qb * M_ * D_;
    const long hstride = (long)H * D_;
    const long kbase = ((long)b * T * H + h) * D_;
    const int* Lcp = Lc + qb * Vcap;
    const float* mcp = mc + qb * Vcap;
    const float* tsp = ts + qb * M_;
    const float e = e_ptr[0];
    const int r0 = mw * 16 + g;                         // this thread's two query rows: r0 and r0 + 8
    for (int i = tid; i < M_ * D_ / 8; i += NT) *(float4*)(Q + i * 8) = *(const float4*)(qp + i * 8);
    float mo = NEG, lo = 0.f, mo8 = NEG, lo8 = 0.f;
    float o[DD / 8][2], o8[DD / 8][2];
    #pragma unroll
    for (int i = 0; i < DD / 8; i++) { o[i][0] = o[i][1] = o8[i][0] = o8[i][1] = 0.f; }
    __syncthreads();

    for (int t0 = 0; t0 < V; t0 += FT) {
        const int nv = min(FT, V - t0);
        load_tile<FT, NT>(Kver, Vver, Lcp + t0, mcp + t0, kbase, kbase, hstride, nv, D_, KT, VT, ssq, kn, K0, V0, tid);
        // ---- scores of query tile mw, fact column dw
        unsigned a[4], bb[4];
        float acc[4];
        for (int u = 0; u < 4; u++) acc[u] = 0.f;
        for (int kk = 0; kk < D_ / 16; kk++) {
            ldA(Q, D_, mw * 16, kk * 16, g, i2, a);
            ldBT(KT, D_, dw * 8, kk * 16, g, i2, bb);
            mma(acc, a, bb);
        }
        {
            const int c0 = dw * 8 + 2 * i2;
            acc[0] /= kn[c0]; acc[2] /= kn[c0]; acc[1] /= kn[c0 + 1]; acc[3] /= kn[c0 + 1];
            if (c0 + 1 >= nv) { acc[1] = NEG; acc[3] = NEG; }
            if (c0 >= nv) { acc[0] = NEG; acc[2] = NEG; }
            cstore(Ls + (mw * 16) * FT + dw * 8, FT, g, i2, acc);
        }
        __syncthreads();
        // ---- online softmax over the tile's facts; every warp carries its two rows' running state
        {
            const float ets = e * (has_ts ? tsp[r0] : 1.f), ets8 = e * (has_ts ? tsp[r0 + 8] : 1.f);
            const float* l0 = Ls + r0 * FT + i2 * FC_;
            const float* l8 = Ls + (r0 + 8) * FT + i2 * FC_;
            float rm = NEG, rm8 = NEG, lg[FC_], lg8[FC_];
            for (int u = 0; u < FC_; u++) {
                lg[u] = (l0[u] == NEG) ? NEG : l0[u] * ets;
                lg8[u] = (l8[u] == NEG) ? NEG : l8[u] * ets8;
                rm = fmaxf(rm, lg[u]); rm8 = fmaxf(rm8, lg8[u]);
            }
            #pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, off));
                rm8 = fmaxf(rm8, __shfl_xor_sync(0xffffffffu, rm8, off));
            }
            const float mn = fmaxf(mo, rm), mn8 = fmaxf(mo8, rm8);
            float sum = 0.f, sum8 = 0.f, p[FC_], p8[FC_];
            for (int u = 0; u < FC_; u++) {
                p[u] = (lg[u] == NEG) ? 0.f : __expf(lg[u] - mn);
                p8[u] = (lg8[u] == NEG) ? 0.f : __expf(lg8[u] - mn8);
                sum += p[u]; sum8 += p8[u];
            }
            #pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
                sum8 += __shfl_xor_sync(0xffffffffu, sum8, off);
            }
            const float rs = (mo == NEG) ? 0.f : __expf(mo - mn), rs8 = (mo8 == NEG) ? 0.f : __expf(mo8 - mn8);
            lo = lo * rs + sum; lo8 = lo8 * rs8 + sum8; mo = mn; mo8 = mn8;
            bf* p0 = Ps + r0 * FT + i2 * FC_;
            bf* p8 = Ps + (r0 + 8) * FT + i2 * FC_;
            for (int u = 0; u < FC_; u++) { p0[u] = __float2bfloat16_rn(p[u]); p8[u] = __float2bfloat16_rn(p8[u]); }
            #pragma unroll
            for (int i = 0; i < DD / 8; i++) { o[i][0] *= rs; o[i][1] *= rs; o8[i][0] *= rs8; o8[i][1] *= rs8; }
        }
        __syncthreads();
        // ---- values: P (16 x FT) . Vm (FT x D) on this warp's DD dims
        for (int nt = 0; nt < DD / 8; nt++) {
            float acc2[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kt = 0; kt < FT / 16; kt++) {
                ldA(Ps, FT, mw * 16, kt * 16, g, i2, a);
                ldBK(VT, D_, kt * 16, dw * DD + nt * 8, g, i2, bb);
                mma(acc2, a, bb);
            }
            o[nt][0] += acc2[0]; o[nt][1] += acc2[1]; o8[nt][0] += acc2[2]; o8[nt][1] += acc2[3];
        }
        __syncthreads();
    }
    bf* op = out + qb * M_ * D_;
    #pragma unroll
    for (int nt = 0; nt < DD / 8; nt++) {
        const int d = dw * DD + nt * 8 + 2 * i2;
        *(unsigned*)(op + r0 * D_ + d) = (lo > 0.f) ? pkf(o[nt][0] / lo, o[nt][1] / lo) : 0u;
        *(unsigned*)(op + (r0 + 8) * D_ + d) = (lo8 > 0.f) ? pkf(o8[nt][0] / lo8, o8[nt][1] / lo8) : 0u;
    }
}
