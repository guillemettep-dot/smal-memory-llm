"""slotkern_cuda_fc -- the CUDA slot scan with a FAST ADDRESS CHAIN in the forward (and slotkern_cuda_pb's parallel
address backward).                                                                                        3 Dec 2026

WHY.  addr_fwd, the one kernel of the write that must run token by token, recomputes for EVERY token the norm of all
N rows and their dot product with the query: N x D = 49,152 multiply-adds per step on one SM, 15-26 us a step, 45 ms of
a 491 ms training micro-step (three memories, 2 x 1,024 tokens).  But a step changes ONE row, and what the next tokens
need from a row is one number each: its dot product with their own query.  So:

    A[s, t]   = k_s . (q_t / |q_t|)      for all pairs at once: ONE batched matmul, before the chain (parallel)
    S[n, t]   = K_n . (q_t / |q_t|)      kept up to date for every row n and every FUTURE token t:
                                         a write of token s into row a is  S[a, t] <- (1 - g) S[a, t] + g A[s, t],  t > s
    kinv[n]   = 1 / max(|K_n|, 1e-6)     changes for the written row only (its key is kept, D floats)
    step t    : z_n = temp * S[n, t] * kinv[n] - fr_t [o_n >= eps]   ->   the SAME rule as addr_fwd (occupied rows and
                the first free row compete, largest z, lowest index on ties)

The chain is still sequential -- token t's row depends on what tokens < t wrote -- but a step is now N scalar scores,
one argmax and one row update (T - t scalars + D floats) instead of N x D multiply-adds: one block per (b, h), no
cross-block spin-waits, so any batch size keeps every scan resident.

The key snapshots, the old key rows and the final keys come from val_fwd run on the keys (the row-parallel replay that
already produces them for the values): the same arithmetic per element as addr_fwd's.

SAME FUNCTION, DIFFERENT ROUNDING.  z is the same expression mathematically; addr_fwd sums D products of normalised
vectors, this sums the same products in another order (cuBLAS for A, a running blend for S).  Two rows whose scores tie
to within float32 rounding can therefore be picked differently -- exactly the caveat slotkern_cuda already carries
against the Triton kernel.  test_fc.py measures how often, and checks that every row either kernel picks is within
rounding of the exact best row.
"""
import os
import torch

import slotkern_cuda as _C
from slotkern_cuda_pb import addr_adjoint

_SRC = r"""
#define N_   {N}
#define D_   {D}
#define EPT  8
#define TPR  (D_ / EPT)
#define NT   {NT}
#define NWA  {NWA}
#define EPS  {EPS}f
#define OCCB {OCCB}
#define FRT  {FRT}
#define FULL 0xffffffffu
#define BIGI 0x7fffffff
#define INFINITY __int_as_float(0x7f800000)

__device__ __forceinline__ float rsum(float v) {{       // sum over the TPR lanes of one row (same tree as addr_fwd)
#pragma unroll
    for (int off = TPR / 2; off > 0; off >>= 1) v += __shfl_xor_sync(FULL, v, off);
    return v;
}}
__device__ __forceinline__ void ld8(float* d, const float* s) {{
    float4 a = *reinterpret_cast<const float4*>(s), b = *reinterpret_cast<const float4*>(s + 4);
    d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w; d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
}}
__device__ __forceinline__ void st8(float* d, const float* s) {{
    *reinterpret_cast<float4*>(d) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(s[4], s[5], s[6], s[7]);
}}
// occupied candidate (z, i): larger z wins, equal z -> smaller index
__device__ __forceinline__ void best(float& z, int& i, float z2, int i2) {{
    if (z2 > z || (z2 == z && i2 < i)) {{ z = z2; i = i2; }}
}}

// one block per (b, h); thread n owns row n in the scoring phase and element t + 1 + n of the written row's S in the update
extern "C" __global__ void __launch_bounds__(NT) addr_chain(
    const float* __restrict__ A, const float* __restrict__ k, const float* __restrict__ gate,
    const float* __restrict__ fr, const float* __restrict__ temp_p,
    float* __restrict__ S, float* __restrict__ Kc,
    int* __restrict__ am_out, float* __restrict__ oold, float* __restrict__ ofin, int T, int H)
{{
    const int pid = blockIdx.x, b = pid / H, h = pid % H;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float s_kinv[N_], s_o[N_];
    __shared__ float s_z[NWA], s_ez[NWA];
    __shared__ int s_i[NWA], s_e[NWA];
    __shared__ int s_am;
    for (int n = tid; n < N_; n += NT) {{ s_kinv[n] = 1e6f; s_o[n] = 0.f; }}      // 1 / max(|0|, 1e-6)
    __syncthreads();
    float* Sp = S + (size_t)pid * N_ * T;
    const float* Ap = A + (size_t)pid * T * T;
    float* Kp = Kc + (size_t)pid * N_ * D_;
    const float temp = temp_p[0];
    const float fr0 = FRT ? 0.f : fr[0];
    for (int t = 0; t < T; t++) {{
        const size_t ix = ((size_t)b * T + t) * H + h;
        const float g = gate[ix];
        const float frv = FRT ? fr[ix] : fr0;
        // ---- score every row against token t, reduce within each warp
        if (warp < NWA) {{
            float bz = -INFINITY; int bi = BIGI; int ei = BIGI; float ez = 0.f;
            for (int n = tid; n < N_; n += NT) {{
                const float o = s_o[n];
                const float s = temp * (Sp[(size_t)n * T + t] * s_kinv[n]);
                const float z = OCCB ? (s - frv * (o >= EPS ? 1.f : 0.f)) : (s - frv * o);
                if (o < EPS) {{ if (n < ei) {{ ei = n; ez = z; }} }}
                else best(bz, bi, z, n);
            }}
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {{
                float z2 = __shfl_xor_sync(FULL, bz, off); int i2 = __shfl_xor_sync(FULL, bi, off);
                int e2 = __shfl_xor_sync(FULL, ei, off); float ez2 = __shfl_xor_sync(FULL, ez, off);
                best(bz, bi, z2, i2);
                if (e2 < ei) {{ ei = e2; ez = ez2; }}
            }}
            if (lane == 0) {{ s_z[warp] = bz; s_i[warp] = bi; s_e[warp] = ei; s_ez[warp] = ez; }}
        }}
        __syncthreads();
        // ---- warp 0 reduces across warps and picks the row
        if (warp == 0) {{
            float bz = -INFINITY; int bi = BIGI; int ei = BIGI; float ez = 0.f;
            if (lane < NWA) {{ bz = s_z[lane]; bi = s_i[lane]; ei = s_e[lane]; ez = s_ez[lane]; }}
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {{
                float z2 = __shfl_xor_sync(FULL, bz, off); int i2 = __shfl_xor_sync(FULL, bi, off);
                int e2 = __shfl_xor_sync(FULL, ei, off); float ez2 = __shfl_xor_sync(FULL, ez, off);
                best(bz, bi, z2, i2);
                if (e2 < ei) {{ ei = e2; ez = ez2; }}
            }}
            if (lane == 0) {{
                int am = bi;
                if (ei != BIGI && (bi == BIGI || ez > bz || (ez == bz && ei < bi))) am = ei;
                s_am = am;
                am_out[ix] = am;
                oold[ix] = s_o[am];
            }}
        }}
        __syncthreads();
        // ---- the write: one row's scores against the future tokens, its key, its norm, its occupancy
        const int am = s_am;
        const float omw = 1.f - g;
        {{
            float* Sa = Sp + (size_t)am * T;
            const float* At = Ap + (size_t)t * T;
            for (int tp = t + 1 + tid; tp < T; tp += NT) Sa[tp] = omw * Sa[tp] + g * At[tp];
        }}
        if (warp == 0) {{
            float kk = 0.f;
            if (lane < TPR) {{
                float K[EPT], kt[EPT];
                ld8(K, Kp + (size_t)am * D_ + lane * EPT);
                ld8(kt, k + ix * D_ + lane * EPT);
#pragma unroll
                for (int j = 0; j < EPT; j++) K[j] = omw * K[j] + g * kt[j];
                st8(Kp + (size_t)am * D_ + lane * EPT, K);
#pragma unroll
                for (int j = 0; j < EPT; j++) kk += K[j] * K[j];
            }}
            kk = rsum(kk);
            if (lane == 0) {{ s_kinv[am] = 1.f / fmaxf(sqrtf(kk), 1e-6f); s_o[am] = omw * s_o[am] + g; }}
        }}
        __syncthreads();
    }}
    for (int n = tid; n < N_; n += NT) ofin[(size_t)pid * N_ + n] = s_o[n];
}}
// =====================================================================================================
// addr_chain2: the same chain with the scattered read taken out of the step.  Thread n owns row n (needs N_ <= NT) and
// keeps in REGISTERS its row's occupancy, 1/|K|, and its scores against the next W_ tokens; the written row's owner
// updates its own registers.  The S table in memory is touched once per W_ tokens: the block's writes are applied to the
// tokens beyond the block (in write order), then every owner loads its next W_ scores.  Two barriers per token.
#define W_    {W}
#define KWARP (NT / 32 - 1)
extern "C" __global__ void __launch_bounds__(NT) addr_chain2(
    const float* __restrict__ A, const float* __restrict__ k, const float* __restrict__ gate,
    const float* __restrict__ fr, const float* __restrict__ temp_p,
    float* __restrict__ S, float* __restrict__ Kc,
    int* __restrict__ am_out, float* __restrict__ oold, float* __restrict__ ofin, int T, int H)
{{
    const int pid = blockIdx.x, b = pid / H, h = pid % H;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool own = tid < N_;
    __shared__ float s_z[NWA], s_ez[NWA];
    __shared__ int s_i[NWA], s_e[NWA];
    __shared__ float s_newkinv;
    __shared__ int s_wam[W_];
    __shared__ float s_wg[W_];
    float o = 0.f, kinv = 1e6f;                         // 1 / max(|0|, 1e-6)
    float c[W_];
#pragma unroll
    for (int j = 0; j < W_; j++) c[j] = 0.f;
    float* Sp = S + (size_t)pid * N_ * T;
    const float* Ap = A + (size_t)pid * T * T;
    float* Kp = Kc + (size_t)pid * N_ * D_;
    const float temp = temp_p[0];
    const float fr0 = FRT ? 0.f : fr[0];
    for (int t0 = 0; t0 < T; t0 += W_) {{
#pragma unroll
        for (int w = 0; w < W_; w++) {{
            const int t = t0 + w;
            if (t < T) {{
                const size_t ix = ((size_t)b * T + t) * H + h;
                const float g = gate[ix];
                const float frv = FRT ? fr[ix] : fr0;
                float kt[EPT];
                if (warp == KWARP && lane < TPR) ld8(kt, k + ix * D_ + lane * EPT);      // ahead of the pick
                float bz = -INFINITY; int bi = BIGI; int ei = BIGI; float ez = 0.f;
                if (warp < NWA) {{
                    if (own) {{
                        const float s = temp * (c[w] * kinv);
                        const float z = OCCB ? (s - frv * (o >= EPS ? 1.f : 0.f)) : (s - frv * o);
                        if (o < EPS) {{ ei = tid; ez = z; }} else {{ bz = z; bi = tid; }}
                    }}
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {{
                        float z2 = __shfl_xor_sync(FULL, bz, off); int i2 = __shfl_xor_sync(FULL, bi, off);
                        int e2 = __shfl_xor_sync(FULL, ei, off); float ez2 = __shfl_xor_sync(FULL, ez, off);
                        best(bz, bi, z2, i2);
                        if (e2 < ei) {{ ei = e2; ez = ez2; }}
                    }}
                    if (lane == 0) {{ s_z[warp] = bz; s_i[warp] = bi; s_e[warp] = ei; s_ez[warp] = ez; }}
                }}
                __syncthreads();
                // every warp reduces the NWA partials itself: no barrier to learn the row
                bz = -INFINITY; bi = BIGI; ei = BIGI; ez = 0.f;
                if (lane < NWA) {{ bz = s_z[lane]; bi = s_i[lane]; ei = s_e[lane]; ez = s_ez[lane]; }}
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {{
                    float z2 = __shfl_xor_sync(FULL, bz, off); int i2 = __shfl_xor_sync(FULL, bi, off);
                    int e2 = __shfl_xor_sync(FULL, ei, off); float ez2 = __shfl_xor_sync(FULL, ez, off);
                    best(bz, bi, z2, i2);
                    if (e2 < ei) {{ ei = e2; ez = ez2; }}
                }}
                int am = bi;
                if (ei != BIGI && (bi == BIGI || ez > bz || (ez == bz && ei < bi))) am = ei;
                const float omw = 1.f - g;
                if (tid == am) {{                        // the written row's owner: log, occupancy, the rest of its block
                    am_out[ix] = am;
                    oold[ix] = o;
                    o = omw * o + g;
                    const float* At = Ap + (size_t)t * T + t0;
#pragma unroll
                    for (int w2 = w + 1; w2 < W_; w2++) if (t0 + w2 < T) c[w2] = omw * c[w2] + g * At[w2];
                }}
                if (tid == 0) {{ s_wam[w] = am; s_wg[w] = g; }}
                if (warp == KWARP) {{                    // the written row's key and its norm
                    float kk = 0.f;
                    if (lane < TPR) {{
                        float K[EPT];
                        ld8(K, Kp + (size_t)am * D_ + lane * EPT);
#pragma unroll
                        for (int j = 0; j < EPT; j++) K[j] = omw * K[j] + g * kt[j];
                        st8(Kp + (size_t)am * D_ + lane * EPT, K);
#pragma unroll
                        for (int j = 0; j < EPT; j++) kk += K[j] * K[j];
                    }}
                    kk = rsum(kk);
                    if (lane == 0) s_newkinv = 1.f / fmaxf(sqrtf(kk), 1e-6f);
                }}
                __syncthreads();
                if (tid == am) kinv = s_newkinv;
            }}
        }}
        const int t1 = t0 + W_;
        if (t1 < T) {{
            for (int tp = t1 + tid; tp < T; tp += NT) {{
#pragma unroll
                for (int w = 0; w < W_; w++) {{
                    const float g = s_wg[w];
                    float* Sa = Sp + (size_t)s_wam[w] * T;
                    Sa[tp] = (1.f - g) * Sa[tp] + g * Ap[(size_t)(t0 + w) * T + tp];
                }}
            }}
            __syncthreads();
            if (own) {{
#pragma unroll
                for (int j = 0; j < W_; j++) c[j] = (t1 + j < T) ? Sp[(size_t)tid * T + t1 + j] : 0.f;
            }}
        }}
    }}
    if (own) ofin[(size_t)pid * N_ + tid] = o;
}}
"""

_cache = {}


def _mode(N, nt):
    """2 = addr_chain2 (row owners keep their state in registers; needs N <= threads), 1 = addr_chain."""
    m = int(os.environ.get("KV_FC_MODE", "2"))
    return 2 if (m == 2 and N <= nt) else 1


def _chain(N, D, occb, frt, eps, nt, mode=1, w=16):
    key = (N, D, bool(occb), bool(frt), float(eps), int(nt), int(mode), int(w))
    if key not in _cache:
        assert D % 8 == 0 and 32 % (D // 8) == 0 and D % 32 == 0, D
        assert nt % 32 == 0 and 32 <= nt <= 1024, nt
        assert mode == 1 or N <= nt, (N, nt)
        nwa = (min(N, nt) + 31) // 32
        src = _SRC.format(N=N, D=D, NT=nt, NWA=nwa, EPS=repr(float(eps)), OCCB=int(bool(occb)), FRT=int(bool(frt)), W=int(w))
        _cache[key] = torch.cuda._compile_kernel(src, "addr_chain2" if mode == 2 else "addr_chain")
    return _cache[key]


def chain_attrs(N, D, occb=True, frt=True, eps=1e-4, nt=512, mode=2, w=16):
    """(registers, local-memory bytes per thread = spills) of the compiled chain kernel."""
    import ctypes
    kern = _chain(N, D, occb, frt, eps, nt, mode, w)
    lib = torch.cuda._utils._get_gpu_runtime_library()
    vals = []
    for attr in (4, 3):     # CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        v = ctypes.c_int()
        lib.cuFuncGetAttribute(ctypes.byref(v), attr, kern.func)
        vals.append(v.value)
    return tuple(vals)


def _nt():
    return int(os.environ.get("KV_FC_NT", "512"))


def _w():
    return int(os.environ.get("KV_FC_W", "16"))


def scan_forward(k, q, v, g, fr, temp, N, G, eps, occ_bin, frt, keep=None):
    """The forward of the scan on float32 contiguous inputs.  Returns everything _KVScanC.forward computes:
    kbuf, vbuf, am, kold, vold, oold, kfin, vfin, ofin.  keep: an optional dict that receives the chain's scratch (tests)."""
    B, T, H, D = k.shape
    BH = B * H
    NB = (T + G - 1) // G
    dev = k.device
    with torch.autocast(device_type="cuda", enabled=False):
        qh = q * (1.0 / q.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-6))
        _tf = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False                    # address scores in full float32, as addr_fwd
        try:
            A = torch.matmul(k.transpose(1, 2), qh.permute(0, 2, 3, 1)).reshape(BH, T, T).contiguous()   # A[p, s, t] = k_s . qh_t
        finally:
            torch.backends.cuda.matmul.allow_tf32 = _tf
    assert A.dtype == torch.float32
    e = lambda *s, dt=torch.float32: torch.empty(*s, device=dev, dtype=dt)
    S = torch.zeros(BH, N, T, device=dev, dtype=torch.float32)
    Kc = torch.zeros(BH, N, D, device=dev, dtype=torch.float32)
    am = e(B, T, H, dt=torch.int32)
    oold, ofin = e(B, T, H), e(BH, N)
    nt = _nt()
    _chain(N, D, occ_bin, frt, eps, nt, _mode(N, nt), _w())(grid=(BH, 1, 1), block=(nt, 1, 1),
                                                           args=[A, k, g, fr, temp, S, Kc, am, oold, ofin, T, H])
    spl = _C._split(BH, N)
    ks, c = _C._kernels(N, D, occ_bin, frt, eps, spl)
    kbuf, vbuf = e(B, NB, H, N, D), e(B, NB, H, N, D)
    kold, vold = e(B, T, H, D), e(B, T, H, D)
    kfin, vfin = e(BH, N, D), e(BH, N, D)
    grid = (BH, (N + c["RB"] - 1) // c["RB"], 1); block = (c["RB"] * (D // 8), 1, 1)
    ks["val_fwd"](grid=grid, block=block, args=[k, g, am, kbuf, kold, kfin, T, H, G, NB], shared_mem=8 * T)
    ks["val_fwd"](grid=grid, block=block, args=[v, g, am, vbuf, vold, vfin, T, H, G, NB], shared_mem=8 * T)
    if keep is not None:
        keep.update(A=A, S=S, Kc=Kc)
    return kbuf, vbuf, am, kold, vold, oold, kfin, vfin, ofin, spl


class _KVScanCFC(torch.autograd.Function):
    """slotkern_cuda._KVScanC with the fast address chain in the forward and the parallel address adjoint in the backward."""

    @staticmethod
    def forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin):
        B, T, H, D = k.shape
        assert v.shape[-1] == D, "the CUDA scan needs DK == DV"
        f = lambda x: x.contiguous().to(torch.float32)
        k, q, v = f(k), f(q), f(v)
        g = (gate > 0.5).to(torch.float32).contiguous() if hard_gate else f(gate)
        frt = fr.dim() == 3
        if frt:
            assert fr.shape == gate.shape, (fr.shape, gate.shape)
            fr = f(fr)
        else:
            fr = fr.to(torch.float32).reshape(1).contiguous()
        temp = torch.as_tensor(temp, dtype=torch.float32, device=k.device).reshape(1).contiguous()
        kbuf, vbuf, am, kold, vold, oold, kfin, vfin, ofin, spl = scan_forward(k, q, v, g, fr, temp, N, int(G), float(eps), bool(occ_bin), frt)
        ctx.save_for_backward(k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin)
        ctx.meta = (N, int(G), (T + G - 1) // G, frt, float(eps), bool(occ_bin), spl)
        ctx.mark_non_differentiable(am)
        return kbuf, vbuf, am

    @staticmethod
    def backward(ctx, dkbuf, dvbuf, _dam=None):
        N, G, NB, frt, eps, occ_bin, spl = ctx.meta
        if not occ_bin:                                                  # dO is not zero there: the recurrence is real
            return _C._KVScanC.backward(ctx, dkbuf, dvbuf, _dam)
        k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin = ctx.saved_tensors
        B, T, H, D = k.shape
        ks, c = _C._kernels(N, D, occ_bin, frt, eps, spl)
        dev = k.device
        dkbuf = torch.zeros(B, NB, H, N, D, device=dev) if dkbuf is None else dkbuf.contiguous().float()
        dvbuf = torch.zeros(B, NB, H, N, D, device=dev) if dvbuf is None else dvbuf.contiguous().float()
        dk = torch.empty_like(k); dv = torch.empty_like(v)
        Dn = torch.empty(B * H, T, N, device=dev, dtype=torch.float32)
        ks["rows_bwd"](grid=(B * H, (N + c["RB"] - 1) // c["RB"], 1), block=(c["RB"] * (D // 8), 1, 1),
                       args=[k, v, g, am, kold, vold, kfin, vfin, dkbuf, dvbuf, dk, dv, Dn, T, H, G, NB],
                       shared_mem=8 * T)
        dq, dg, dfr, dtemp = addr_adjoint(q, k, g, fr, temp, am, kold, oold, Dn, N, eps, frt)
        return dk, dq, dv, dg, dfr, dtemp.reshape(()), None, None, None, None, None


def kv_scan_c_fc(k, v, gate, fr, N, temp, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                 nw=None, nwb=None, occ_bin=False, return_am=False):
    """Drop-in for slotkern_cuda.kv_scan_c: fast address chain forward + parallel address backward when the scan is
    hard, address-detached, binary-occupancy and DK == DV in (64, 128); anything else is slotkern_cuda's own path."""
    if not (hard and detach_addr and occ_bin and k.shape[-1] == v.shape[-1] and k.shape[-1] in (64, 128)):
        return _C.kv_scan_c(k, v, gate, fr, N, temp, G=G, hard=hard, hard_gate=hard_gate, eps=eps, detach_addr=detach_addr,
                            q=q, nw=nw, nwb=nwb, occ_bin=occ_bin, return_am=return_am)
    kbuf, vbuf, am = _KVScanCFC.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, bool(occ_bin))
    return (kbuf, vbuf, am) if return_am else (kbuf, vbuf)
