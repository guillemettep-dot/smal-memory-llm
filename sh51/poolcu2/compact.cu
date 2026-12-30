// compact.cu -- per (b, block j, head): the live facts of snapshot j in (n, f) order.
// L, msnap (B,NB,H,N*F); Lc, mc, Lidx (B,NB,H,Vcap).  V = min(N*F, j*G) live facts at block j.
#define NF_ @NF@
extern "C" __global__ void __launch_bounds__(128, 1) compact(const int* __restrict__ L, const float* __restrict__ msnap,
    int* __restrict__ Lc, float* __restrict__ mc, int* __restrict__ Lidx, int NB, int H, int G, int Vcap) {
    const int pid = blockIdx.x, j = (pid / H) % NB;
    const int tid = threadIdx.x;
    __shared__ int s_cnt[129];
    const int V = min(NF_, j * G);
    int* Lc_ = Lc + (size_t)pid * Vcap; float* mc_ = mc + (size_t)pid * Vcap; int* Li_ = Lidx + (size_t)pid * Vcap;
    for (int v = tid; v < Vcap; v += 128) Lc_[v] = -1;
    const int* Lp = L + (size_t)pid * NF_; const float* Mp = msnap + (size_t)pid * NF_;
    int cnt = 0;
    for (int e = tid; e < NF_; e += 128) cnt += (Lp[e] >= 0) ? 1 : 0;
    s_cnt[tid] = cnt;
    if (tid == 0) s_cnt[128] = 0;
    __syncthreads();
    int run = 0;
    for (int i = 0; i <= tid; i++) run += s_cnt[i];
    int o = run - cnt;
    for (int e = tid; e < NF_; e += 128) {
        if (Lp[e] >= 0 && o < V) { Lc_[o] = Lp[e]; mc_[o] = Mp[e]; Li_[o] = e; o++; }
    }
}
