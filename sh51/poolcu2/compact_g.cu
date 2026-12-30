// compact_g.cu -- per (b, group of J_ consecutive blocks, head): ONE list of the facts the group's snapshots hold.
// An entry is a (token, allocation m) pair living in one slot, with a bitmask of the group's blocks whose snapshot
// holds exactly that pair (bit jj <-> block j0 + jj).  A slot whose row is rewritten inside the group gives several
// entries (new m, or a new token).  @NF@ @J@ substituted.
//   L, msnap (B,NB,H,NF) -> Lt (token, -1 unused), Lm (m), Lsb ((slot << 8) | bits)  (B,NG,H,Ecap);  ecnt (B,NG,H).
// At most min(NF, j0 G) entries start at the group's first block and G F per later block (a slot changes only when
// its row is written): Ecap = min(NF, (NB-1) G) + (J_-1) G F is never exceeded.
#define NF_ @NF@
#define J_  @J@
#define NT  256
extern "C" __global__ void __launch_bounds__(NT, 1) compact_g(const int* __restrict__ L, const float* __restrict__ msnap,
    int* __restrict__ Lt, float* __restrict__ Lm, int* __restrict__ Lsb, int* __restrict__ ecnt, int NB, int H, int NG, int Ecap)
{
    const int pid = blockIdx.x, h = pid % H, gi = (pid / H) % NG, b = pid / (H * NG);
    const int tid = threadIdx.x;
    const int j0 = gi * J_, nj = min(J_, NB - j0);
    __shared__ int s_cnt[NT];
    int* Lt_ = Lt + (size_t)pid * Ecap; float* Lm_ = Lm + (size_t)pid * Ecap; int* Lsb_ = Lsb + (size_t)pid * Ecap;
    for (int v = tid; v < Ecap; v += NT) Lt_[v] = -1;
    const size_t base = (((size_t)b * NB + j0) * H + h) * NF_, bstep = (size_t)H * NF_;    // block j0 + jj: base + jj * bstep
    int cnt = 0;
    for (int s = tid; s < NF_; s += NT) {
        int ct = -1; unsigned cm = 0u;
        for (int jj = 0; jj < nj; jj++) {
            const size_t ix = base + jj * bstep + s;
            const int t = L[ix];
            if (t < 0) { ct = -1; continue; }
            const unsigned mb = __float_as_uint(msnap[ix]);
            if (ct == t && cm == mb) continue;
            ct = t; cm = mb; cnt++;
        }
    }
    s_cnt[tid] = cnt;
    __syncthreads();
    int o = 0;
    for (int i = 0; i < tid; i++) o += s_cnt[i];
    if (tid == NT - 1) ecnt[pid] = min(o + cnt, Ecap);
    for (int s = tid; s < NF_; s += NT) {
        int ct = -1; unsigned cm = 0u; int cur = -1, bits = 0;
        for (int jj = 0; jj < nj; jj++) {
            const size_t ix = base + jj * bstep + s;
            const int t = L[ix];
            const unsigned mb = (t >= 0) ? __float_as_uint(msnap[ix]) : 0u;
            if (t >= 0 && ct == t && cm == mb) { bits |= (1 << jj); continue; }
            if (cur >= 0) Lsb_[cur] = (s << 8) | bits;          // the run ends: write its bits
            cur = -1; ct = -1;
            if (t < 0) continue;
            ct = t; cm = mb; bits = (1 << jj);
            if (o < Ecap) { cur = o; Lt_[o] = t; Lm_[o] = __uint_as_float(mb); o++; }
        }
        if (cur >= 0) Lsb_[cur] = (s << 8) | bits;
    }
}
