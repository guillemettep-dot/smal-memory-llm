// snaps_bwd.cu -- backward of _pool_snaps_alloc (the snapshot allocations m from the token ids L and the write gates g).
// @F@ @D@ substituted.  One thread per snapshot row (b, j, h, n); a row with no fact returns at once.  Forward, per row:
//   w_f = g[tok_f] (0 for an empty lane), sw = max(sum_f w_f, 1e-6), P = D + add * max(nv - 1, 0), x_f = P w_f / sw,
//   m_f = clamp(x_f, 0, D) for the valid lanes.
// Backward as autograd does it (clamp passes the gradient on [0, D] inclusive, clamp_min on sum >= 1e-6):
//   dx_f = dm_f [valid, 0 <= x_f <= D];  gsw = -sum_f dx_f (P w_f) / sw^2 (0 when the sum was clamped);
//   dg[tok_f] += dx_f / sw * P + gsw.
// PyTorch does this as a scatter_add of every (row, lane) slot, the empty ones all colliding on index 0.
#define F_ @F@
#define D_ @D@
extern "C" __global__ void snaps_bwd(const int* __restrict__ L, const float* __restrict__ g, const float* __restrict__ dm,
                                     float* __restrict__ dg, int T, int H, int NB, int N, long long nrows, int add)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    long long qd = r / N;
    const int h = (int)(qd % H);
    const int b = (int)(qd / H / NB);
    const int* Lp = L + r * F_;
    int tok[F_];
    int nv = 0;
    #pragma unroll
    for (int f = 0; f < F_; f++) { tok[f] = Lp[f]; nv += (tok[f] >= 0); }
    if (nv == 0) return;
    const float* gp = g + (size_t)b * T * H + h;           // token t: gp[t * H]
    float w[F_], d[F_];
    float sw = 0.f;
    #pragma unroll
    for (int f = 0; f < F_; f++) {
        const bool ok = tok[f] >= 0;
        w[f] = ok ? gp[(size_t)tok[f] * H] : 0.f;
        d[f] = ok ? dm[r * F_ + f] : 0.f;
        sw += w[f];
    }
    const float swc = fmaxf(sw, 1e-6f);
    const float P = (float)D_ + (float)add * (float)max(nv - 1, 0);
    float gsw = 0.f;
    #pragma unroll
    for (int f = 0; f < F_; f++) {
        if (tok[f] < 0) continue;
        const float u = P * w[f], x = u / swc;
        const float dx = (x >= 0.f && x <= (float)D_) ? d[f] : 0.f;
        d[f] = dx;
        gsw -= dx * u / (swc * swc);
    }
    if (!(sw >= 1e-6f)) gsw = 0.f;
    float* dgp = dg + (size_t)b * T * H + h;
    #pragma unroll
    for (int f = 0; f < F_; f++)
        if (tok[f] >= 0) atomicAdd(dgp + (size_t)tok[f] * H, d[f] / swc * P + gsw);
}

// snaps_fwd (gqa57b, 27 Dec 2026, speed fork B): the FORWARD of _pool_snaps_alloc, fused (PyTorch runs it as ~10 passes over the
// (B,NB,H,N,F) tensors).  One thread per snapshot row.  Same operations as the PyTorch function, element for element:
//   w_f = valid ? g[tok_f] : 0, sw = clamp_min(SUM, 1e-6) with SUM in the order SUMORD (0: sequential f = 0..F-1;
//   1: pairwise ((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7)); 2: PyTorch's ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7)), F = 8), P = D + add * max(nv - 1, 0) (nv summed as floats),
//   m_f = valid ? clamp((P * w_f) / sw, 0, D) : 0.   Writes m (B,NB,H,N,F) fp32.
#define SUMORD @SUMORD@
extern "C" __global__ void snaps_fwd(const int* __restrict__ L, const float* __restrict__ g, float* __restrict__ m,
                                     int T, int H, int NB, int N, long long nrows, int add)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    long long qd = r / N;
    const int h = (int)(qd % H);
    const int b = (int)(qd / H / NB);
    const int* Lp = L + r * F_;
    const float* gp = g + (size_t)b * T * H + h;
    int tok[F_];
    float w[F_];
    float nvf = 0.f;
    #pragma unroll
    for (int f = 0; f < F_; f++) {
        tok[f] = Lp[f];
        const bool ok = tok[f] >= 0;
        w[f] = ok ? gp[(size_t)tok[f] * H] : 0.f;
        nvf += ok ? 1.f : 0.f;
    }
    float sw;
    if (SUMORD == 2 && F_ == 8) sw = ((w[0] + w[4]) + (w[2] + w[6])) + ((w[1] + w[5]) + (w[3] + w[7]));   // PyTorch's reduce order (sumord.py)
    else if (SUMORD == 1 && F_ == 8) sw = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
    else { sw = 0.f;
        #pragma unroll
        for (int f = 0; f < F_; f++) sw += w[f]; }
    sw = fmaxf(sw, 1e-6f);
    const float P = (float)D_ + (float)add * fmaxf(nvf - 1.f, 0.f);
    float* mp = m + r * F_;
    #pragma unroll
    for (int f = 0; f < F_; f++) {
        const float x = __fdiv_rn(__fmul_rn(P, w[f]), sw);
        mp[f] = tok[f] >= 0 ? fminf(fmaxf(x, 0.f), (float)D_) : 0.f;
    }
}
