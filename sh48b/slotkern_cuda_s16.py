"""slotkern_cuda_s16 -- the CUDA slot scan handing the model its snapshots DIRECTLY IN BF16, with the key norms.   3 Dec 2026

WHY.  Around the scan kernels the model does plain tensor work on the snapshot tensors (128 copies of the 384-row table
per 1,024 tokens: 576 MiB of float32 keys and 576 MiB of float32 values per memory at the trainer's 4,096-token batch):
    forward   kbuf.to(bf16), buf.to(bf16), kbuf.pow(2).sum(-1)          (the readers only ever see bf16 and the norms)
    backward  the readers' bf16 gradients cast back to float32, and the norm's gradient 2 * kbuf * dnsq built as a
              third full-size tensor and added
Measured (snapcost.py, shared card): casts 14.5 ms + norms 7.4 ms of a 685 ms micro-step, before the backward of the norm.
None of it needs to exist: the row-parallel kernels already hold every row at every snapshot time in registers.

    val_fwd16   = val_fwd, but stores each snapshot as bf16 (round-to-nearest-even, the same bits torch's cast gives)
                  and, for the keys, the squared norm of the float32 row (one float per row per snapshot)
    rows_bwd16  = rows_bwd, but reads the bf16 gradients as they are and adds the norm's gradient from the row it has
                  in registers:  dK += float(dkbuf16) + dnsq * (2 * K)      -- autograd's own formula, element by element

The address chain (addr_chain / addr_chain2) and the address adjoint are slotkern_cuda_fc's and slotkern_cuda_pb's.
Float32 snapshots and their float32 gradients are never materialised: about 2.3 GiB less per memory at 4,096 tokens.

SAME FUNCTION:  the bf16 snapshots are bitwise torch's cast of the float32 ones; the squared norm is summed in another
order than torch.sum (agrees to float32 rounding); given the same incoming gradients the backward is the float32 path's
element by element (no fused multiply-add where autograd has none).  test_s16.py checks all three.
"""
import os
import torch

import slotkern_cuda as _C
import slotkern_cuda_fc as _FC
from slotkern_cuda_pb import addr_adjoint

_SRC = r"""
#define N_   {N}
#define D_   {D}
#define EPT  8
#define TPR  (D_ / EPT)
#define RB   {RB}
#define NTR  (RB * TPR)
#define FULL 0xffffffffu

__device__ __forceinline__ float rsum(float v) {{       // sum over the TPR lanes of one row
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
// float32 -> bf16, round to nearest even: c10::detail::round_to_nearest_even without its NaN branch (rows are finite)
__device__ __forceinline__ unsigned f2bf(float x) {{
    unsigned u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}}
__device__ __forceinline__ void st8h(unsigned short* d, const float* s) {{
    *reinterpret_cast<uint4*>(d) = make_uint4(f2bf(s[0]) | (f2bf(s[1]) << 16), f2bf(s[2]) | (f2bf(s[3]) << 16),
                                              f2bf(s[4]) | (f2bf(s[5]) << 16), f2bf(s[6]) | (f2bf(s[7]) << 16));
}}
__device__ __forceinline__ void ld8h(float* d, const unsigned short* s) {{    // bf16 -> float32 is exact
    const uint4 w = *reinterpret_cast<const uint4*>(s);
    d[0] = __uint_as_float((w.x & 0xffffu) << 16); d[1] = __uint_as_float((w.x >> 16) << 16);
    d[2] = __uint_as_float((w.y & 0xffffu) << 16); d[3] = __uint_as_float((w.y >> 16) << 16);
    d[4] = __uint_as_float((w.z & 0xffffu) << 16); d[5] = __uint_as_float((w.z >> 16) << 16);
    d[6] = __uint_as_float((w.w & 0xffffu) << 16); d[7] = __uint_as_float((w.w >> 16) << 16);
}}

// one thread-group of TPR lanes per row, RB rows per block, grid (B*H, ceil(N/RB)); the log lives in shared memory
extern "C" __global__ void __launch_bounds__(NTR) val_fwd16(
    const float* __restrict__ v, const float* __restrict__ gate, const int* __restrict__ am,
    unsigned short* __restrict__ vbuf, float* __restrict__ nsq, float* __restrict__ vold, float* __restrict__ vfin,
    int T, int H, int G, int NB, int want_nsq)
{{
    extern __shared__ unsigned char sm_[];
    int* s_am = reinterpret_cast<int*>(sm_);
    float* s_g = reinterpret_cast<float*>(sm_ + sizeof(int) * T);
    const int pid = blockIdx.x, b = pid / H, h = pid % H;
    const int tid = threadIdx.x, r = tid / TPR, c = tid % TPR, n0 = blockIdx.y * RB + r;
    const bool live = n0 < N_;
    const int n = live ? n0 : 0;           // dead rows still run the shuffles; they write nothing
    for (int t = tid; t < T; t += NTR) {{ size_t ix = ((size_t)b * T + t) * H + h; s_am[t] = am[ix]; s_g[t] = gate[ix]; }}
    __syncthreads();
    float V[EPT];
#pragma unroll
    for (int j = 0; j < EPT; j++) V[j] = 0.f;
    for (int t = 0; t < T; t++) {{
        if (t % G == 0) {{
            const size_t so = ((size_t)(b * NB + t / G) * H + h) * N_ + n;
            if (live) st8h(vbuf + so * D_ + c * EPT, V);
            if (want_nsq) {{
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < EPT; j++) s += V[j] * V[j];
                s = rsum(s);
                if (live && c == 0) nsq[so] = s;
            }}
        }}
        if (live && s_am[t] == n) {{
            const size_t ix = ((size_t)b * T + t) * H + h;
            const float g = s_g[t], omw = 1.f - g;
            float vv[EPT];
            ld8(vv, v + ix * D_ + c * EPT);
            st8(vold + ix * D_ + c * EPT, V);
#pragma unroll
            for (int j = 0; j < EPT; j++) V[j] = omw * V[j] + g * vv[j];
        }}
    }}
    if (live) st8(vfin + ((size_t)pid * N_ + n) * D_ + c * EPT, V);
}}

extern "C" __global__ void __launch_bounds__(NTR) rows_bwd16(
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ gate, const int* __restrict__ am,
    const float* __restrict__ kold, const float* __restrict__ vold, const float* __restrict__ kfin,
    const float* __restrict__ vfin, const unsigned short* __restrict__ dkbuf, const unsigned short* __restrict__ dvbuf,
    const float* __restrict__ dnsq,
    float* __restrict__ dk, float* __restrict__ dv, float* __restrict__ Dout, int T, int H, int G, int NB, int has_nsq)
{{
    extern __shared__ unsigned char sm_[];
    int* s_am = reinterpret_cast<int*>(sm_);
    float* s_g = reinterpret_cast<float*>(sm_ + sizeof(int) * T);
    const int pid = blockIdx.x, b = pid / H, h = pid % H;
    const int tid = threadIdx.x, r = tid / TPR, c = tid % TPR, n0 = blockIdx.y * RB + r;
    const bool live = n0 < N_;
    const int n = live ? n0 : 0;           // dead rows still run the shuffles; they read row 0 and write nothing
    for (int t = tid; t < T; t += NTR) {{ size_t ix = ((size_t)b * T + t) * H + h; s_am[t] = am[ix]; s_g[t] = gate[ix]; }}
    __syncthreads();
    float K[EPT], V[EPT], dK[EPT], dV[EPT];
    ld8(K, kfin + ((size_t)pid * N_ + n) * D_ + c * EPT);
    ld8(V, vfin + ((size_t)pid * N_ + n) * D_ + c * EPT);
#pragma unroll
    for (int j = 0; j < EPT; j++) {{ dK[j] = 0.f; dV[j] = 0.f; }}
    float ka[EPT], va[EPT];
    {{ size_t ix = ((size_t)b * T + (T - 1)) * H + h; ld8(ka, k + ix * D_ + c * EPT); ld8(va, v + ix * D_ + c * EPT); }}
    for (int t = T - 1; t >= 0; t--) {{
        const size_t ix = ((size_t)b * T + t) * H + h;
        float kt[EPT], vv[EPT];
#pragma unroll
        for (int j = 0; j < EPT; j++) {{ kt[j] = ka[j]; vv[j] = va[j]; }}
        if (t > 0) {{ size_t ix2 = ix - H; ld8(ka, k + ix2 * D_ + c * EPT); ld8(va, v + ix2 * D_ + c * EPT); }}
        const bool hit = live && (s_am[t] == n);
        if (hit) {{ ld8(K, kold + ix * D_ + c * EPT); ld8(V, vold + ix * D_ + c * EPT); }}
        float p = 0.f, pv = 0.f;
#pragma unroll
        for (int j = 0; j < EPT; j++) p += (kt[j] - K[j]) * dK[j];
#pragma unroll
        for (int j = 0; j < EPT; j++) pv += (vv[j] - V[j]) * dV[j];
        p = rsum(p); pv = rsum(pv);
        if (live && c == 0) Dout[((size_t)pid * T + t) * N_ + n] = p + pv;
        if (hit) {{
            const float g = s_g[t], omw = 1.f - g;
            float a[EPT], bb[EPT];
#pragma unroll
            for (int j = 0; j < EPT; j++) {{ a[j] = g * dK[j]; bb[j] = g * dV[j]; dK[j] = omw * dK[j]; dV[j] = omw * dV[j]; }}
            st8(dk + ix * D_ + c * EPT, a); st8(dv + ix * D_ + c * EPT, bb);
        }}
        if (live && t % G == 0) {{
            // K is the row as the snapshot at t holds it (the write at t is already undone above)
            const size_t sr = ((size_t)(b * NB + t / G) * H + h) * N_ + n;
            float a[EPT], bb[EPT];
            ld8h(a, dkbuf + sr * D_ + c * EPT); ld8h(bb, dvbuf + sr * D_ + c * EPT);
            if (has_nsq) {{
                const float dn = dnsq[sr];
#pragma unroll
                for (int j = 0; j < EPT; j++) a[j] = __fadd_rn(a[j], __fmul_rn(dn, __fmul_rn(2.f, K[j])));   // as autograd: no fma
            }}
#pragma unroll
            for (int j = 0; j < EPT; j++) {{ dK[j] += a[j]; dV[j] += bb[j]; }}
        }}
    }}
}}
"""

_cache = {}


def _kern16(N, D):
    key = (N, D)
    if key not in _cache:
        assert D % 8 == 0 and 32 % (D // 8) == 0 and D % 32 == 0, D
        rb = _C._cfg(N, D)["RB"]
        src = _SRC.format(N=N, D=D, RB=rb)
        _cache[key] = ({n: torch.cuda._compile_kernel(src, n) for n in ("val_fwd16", "rows_bwd16")}, rb)
    return _cache[key]


class _KVScanS16(torch.autograd.Function):
    """Outputs: key snapshots (B,NB,H,N,D) bf16, value snapshots bf16, squared key norms (B,NB,H,N) float32, rows written."""

    @staticmethod
    def forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin):
        B, T, H, D = k.shape
        assert v.shape[-1] == D, "the CUDA scan needs DK == DV"
        BH = B * H; NB = (T + G - 1) // G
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
        dev = k.device
        # ---- the address chain, exactly slotkern_cuda_fc.scan_forward's
        with torch.autocast(device_type="cuda", enabled=False):
            qh = q * (1.0 / q.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-6))
            _tf = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                A = torch.matmul(k.transpose(1, 2), qh.permute(0, 2, 3, 1)).reshape(BH, T, T).contiguous()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = _tf
        e = lambda *s, dt=torch.float32: torch.empty(*s, device=dev, dtype=dt)
        S = torch.zeros(BH, N, T, device=dev, dtype=torch.float32)
        Kc = torch.zeros(BH, N, D, device=dev, dtype=torch.float32)
        am = e(B, T, H, dt=torch.int32)
        oold, ofin = e(B, T, H), e(BH, N)
        nt = _FC._nt()
        _FC._chain(N, D, occ_bin, frt, eps, nt, _FC._mode(N, nt), _FC._w())(grid=(BH, 1, 1), block=(nt, 1, 1),
                                                                         args=[A, k, g, fr, temp, S, Kc, am, oold, ofin, T, H])
        # ---- the rows, replayed in parallel: bf16 snapshots, the key norms, the log the backward needs
        ks, rb = _kern16(N, D)
        kb16, vb16 = e(B, NB, H, N, D, dt=torch.bfloat16), e(B, NB, H, N, D, dt=torch.bfloat16)
        nsq = e(B, NB, H, N)
        kold, vold = e(B, T, H, D), e(B, T, H, D)
        kfin, vfin = e(BH, N, D), e(BH, N, D)
        grid = (BH, (N + rb - 1) // rb, 1); block = (rb * (D // 8), 1, 1)
        ks["val_fwd16"](grid=grid, block=block, args=[k, g, am, kb16, nsq, kold, kfin, T, H, G, NB, 1], shared_mem=8 * T)
        ks["val_fwd16"](grid=grid, block=block, args=[v, g, am, vb16, nsq, vold, vfin, T, H, G, NB, 0], shared_mem=8 * T)
        ctx.save_for_backward(k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin)
        ctx.meta = (N, int(G), NB, frt, float(eps), bool(occ_bin))
        ctx.mark_non_differentiable(am)
        return kb16, vb16, nsq, am

    @staticmethod
    def backward(ctx, dkb, dvb, dnsq, _dam=None):
        N, G, NB, frt, eps, occ_bin = ctx.meta
        assert occ_bin
        k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin = ctx.saved_tensors
        B, T, H, D = k.shape
        dev = k.device
        zb = lambda: torch.zeros(B, NB, H, N, D, device=dev, dtype=torch.bfloat16)
        dkb = zb() if dkb is None else dkb.contiguous().to(torch.bfloat16)
        dvb = zb() if dvb is None else dvb.contiguous().to(torch.bfloat16)
        has = dnsq is not None
        dnsq = dnsq.contiguous().to(torch.float32) if has else torch.zeros(1, device=dev, dtype=torch.float32)
        ks, rb = _kern16(N, D)
        dk = torch.empty_like(k); dv = torch.empty_like(v)
        Dn = torch.empty(B * H, T, N, device=dev, dtype=torch.float32)
        ks["rows_bwd16"](grid=(B * H, (N + rb - 1) // rb, 1), block=(rb * (D // 8), 1, 1),
                         args=[k, v, g, am, kold, vold, kfin, vfin, dkb, dvb, dnsq, dk, dv, Dn, T, H, G, NB, int(has)],
                         shared_mem=8 * T)
        dq, dg, dfr, dtemp = addr_adjoint(q, k, g, fr, temp, am, kold, oold, Dn, N, eps, frt)
        return dk, dq, dv, dg, dfr, dtemp.reshape(()), None, None, None, None, None


def eligible(k, v, hard, detach_addr, occ_bin):
    return bool(hard and detach_addr and occ_bin and k.is_cuda and k.shape[-1] == v.shape[-1] and k.shape[-1] in (64, 128))


def kv_scan_c_s16(k, v, gate, fr, N, temp, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                  occ_bin=False, return_am=False):
    """(key snapshots bf16, value snapshots bf16, squared key norms float32[, rows]).  Only for the hard, address-detached,
    binary-occupancy scan with DK == DV in (64, 128): the caller checks eligible() and keeps the old path otherwise."""
    assert eligible(k, v, hard, detach_addr, occ_bin), "kv_scan_c_s16: not the hard / detached / binary-occupancy scan"
    kb16, vb16, nsq, am = _KVScanS16.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, True)
    return (kb16, vb16, nsq, am) if return_am else (kb16, vb16, nsq)
