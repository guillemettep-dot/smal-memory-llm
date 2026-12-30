"""slotkern_cuda_adj -- the address adjoint of the write as a KERNEL fed by what the forward chain already knows.   3 Dec 2026

WHY.  slotkern_cuda_pb.addr_adjoint (the parallel address backward) is plain tensor code: it REBUILDS, for every token t
and row n, the cosine of the query with the row as it was at t (one T x T product + a gather), the row's occupancy (a
gather), who wrote the row last (a scatter + a cumulative max over int64), the competing set (a cumulative sum), then
runs the softmax adjoint in ~12 elementwise passes over (B*H, T, N) tensors: 6-7 ms of the ~21 ms a write costs at
4 x 1,024 tokens (prof_write.py), with ~0.75 GiB of temporaries.  But the forward chain HAD all of it in registers at the
moment it picked the row: the cosine it scored (S * 1/|K|), the occupancy, the first free row, and each row owner knows
when its row was last written.

    addr_chain3  = slotkern_cuda_fc's addr_chain2 + three stores per token: zc[t, n] the cosine, lo[t, n] = (last writer
                   + 1) with the occupancy in the top bit (uint16), ei[t] the first free row.  The row it picks is
                   computed by the SAME expressions as addr_chain2 (generated from its source text, asserted).
    addr_adj     : one WARP per (scan, token): 12 rows a lane, softmax over the competing set and its adjoint by warp
                   shuffles (no barriers), dz scattered straight into version space (column = last writer), plus the
                   gate / free-row / sharpness partials.
    then, as before:  dq = temp * (DZV @ unit versions), projected off q  -- one T x T product.

Same formulas as addr_adjoint line by line.  The cosine is the chain's (a running blend) instead of a fresh product and
the softmax sums in another order, so dq / dfr / dtemp agree to float32 rounding (dgate is a pure gather: bitwise).
Falls back to addr_adjoint when N is not a multiple of 32, T > 32,766, or the chain kernel is not addr_chain2's family.
test_adj.py.
"""
import os
import torch

import slotkern_cuda as _C
import slotkern_cuda_fc as _FC
import slotkern_cuda_s16 as _S
from slotkern_cuda_pb import addr_adjoint

# ---- addr_chain3: addr_chain2's source with the three stores added -----------------------------------------------
_a = _FC._SRC.index('extern "C" __global__ void __launch_bounds__(NT) addr_chain2(')
_c2 = _FC._SRC[_a:]
_c2 = _c2[:_c2.rindex("}}") + 2]


def _rep(src, old, new):
    assert src.count(old) == 1, (src.count(old), old[:70])
    return src.replace(old, new)


_c3 = _rep(_c2, "addr_chain2(", "addr_chain3(")
_c3 = _rep(_c3, "int* __restrict__ am_out, float* __restrict__ oold, float* __restrict__ ofin, int T, int H)",
           "int* __restrict__ am_out, float* __restrict__ oold, float* __restrict__ ofin, int T, int H,\n"
           "    float* __restrict__ zc, unsigned short* __restrict__ lo, int* __restrict__ ei_out)")
_c3 = _rep(_c3, "    float c[W_];\n", "    float c[W_];\n    int lw = -1;                                         // the last token that wrote this thread's row\n")
_c3 = _rep(_c3, "                    if (own) {{\n                        const float s = temp * (c[w] * kinv);\n",
           "                    if (own) {{\n"
           "                        const size_t lg = ((size_t)pid * T + t) * N_ + tid;\n"
           "                        zc[lg] = c[w] * kinv;                            // cos(query t, this row as token t sees it)\n"
           "                        lo[lg] = (unsigned short)((lw + 1) | (o >= EPS ? 0x8000 : 0));\n"
           "                        const float s = temp * (c[w] * kinv);\n")
_c3 = _rep(_c3, "                const float omw = 1.f - g;\n                if (tid == am) {{",
           "                if (tid == 0) ei_out[ix] = (ei == BIGI) ? -1 : ei;      // the first free row (it competes), or none\n"
           "                const float omw = 1.f - g;\n                if (tid == am) {{")
_c3 = _rep(_c3, "                    oold[ix] = o;\n", "                    oold[ix] = o;\n                    lw = t;\n")

_ADJ = r"""
// =====================================================================================================
// addr_adj: one warp per (scan, token).  lane l owns rows l, l + 32, ...  (N_ a multiple of 32).
#define APW (N_ / 32)
extern "C" __global__ void __launch_bounds__(256) addr_adj(
    const float* __restrict__ zc, const unsigned short* __restrict__ lo, const int* __restrict__ ei_in,
    const float* __restrict__ Dn, const float* __restrict__ gate, const float* __restrict__ fr,
    const float* __restrict__ temp_p, const int* __restrict__ am,
    float* __restrict__ dzv, float* __restrict__ dg, float* __restrict__ dfr_t, float* __restrict__ dtemp_t,
    int T, int H, int BHT)
{{
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wid >= BHT) return;                              // the whole warp
    const int pid = wid / T, t = wid % T, b = pid / H, h = pid % H;
    const size_t ix = ((size_t)b * T + t) * H + h;
    const size_t base = (size_t)wid * N_;
    const float temp = temp_p[0], g = gate[ix], frv = FRT ? fr[ix] : fr[0];
    const int ei = ei_in[ix];
    float cs[APW], zz[APW], dn[APW];
    unsigned lz[APW];
    float M = -INFINITY;
#pragma unroll
    for (int i = 0; i < APW; i++) {{
        const int n = lane + 32 * i;
        cs[i] = zc[base + n]; lz[i] = lo[base + n]; dn[i] = Dn[base + n];
        const bool occ = (lz[i] >> 15) != 0;
        zz[i] = (occ || n == ei) ? (temp * cs[i] - frv * (occ ? 1.f : 0.f)) : -INFINITY;
        M = fmaxf(M, zz[i]);
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(FULL, M, off));
    float S = 0.f;
#pragma unroll
    for (int i = 0; i < APW; i++) {{ zz[i] = (zz[i] == -INFINITY) ? 0.f : expf(zz[i] - M); S += zz[i]; }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
    const float Sinv = 1.f / S;
    float SA = 0.f;
#pragma unroll
    for (int i = 0; i < APW; i++) {{ zz[i] *= Sinv; dn[i] = g * dn[i]; SA += zz[i] * dn[i]; }}    // zz = asoft, dn = g * dw
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) SA += __shfl_xor_sync(FULL, SA, off);
    float pt = 0.f, pf = 0.f;
    float* dzr = dzv + ((size_t)wid) * T;
#pragma unroll
    for (int i = 0; i < APW; i++) {{
        const float dz = zz[i] * (dn[i] - SA);
        pt += dz * cs[i];
        if (lz[i] >> 15) pf += dz;
        const int L = (int)(lz[i] & 0x7fffu) - 1;
        if (L >= 0) dzr[L] = dz;                         // rows have distinct last writers: no two lanes share a column
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{ pt += __shfl_xor_sync(FULL, pt, off); pf += __shfl_xor_sync(FULL, pf, off); }}
    if (lane == 0) {{
        dtemp_t[ix] = pt;
        dfr_t[ix] = -pf;
        dg[ix] = Dn[base + am[ix]];
    }}
}}
"""

_cache = {}
_DEBUG = None        # tests: a dict that receives the chain's log of the last forward


def _kern(N, D, occb, frt, eps, nt, w):
    key = (N, D, bool(occb), bool(frt), float(eps), int(nt), int(w))
    if key not in _cache:
        assert N % 32 == 0 and N <= nt and nt % 32 == 0
        nwa = (min(N, nt) + 31) // 32
        src = (_FC._SRC[:_a] + _c3 + _ADJ).format(N=N, D=D, NT=nt, NWA=nwa, EPS=repr(float(eps)), OCCB=int(bool(occb)), FRT=int(bool(frt)), W=int(w))
        _cache[key] = {n: torch.cuda._compile_kernel(src, n) for n in ("addr_chain3", "addr_adj")}
    return _cache[key]


def usable(N, T, nt):
    return N % 32 == 0 and N <= nt and T <= 32766 and os.environ.get("KV_FC_MODE", "2") == "2"


def adjoint_fast(q, k, g, fr, temp, am, kold, Dn, zc, lo, ei, N, eps, frt, kern):
    """addr_adjoint's results from the chain's log.  q, k, kold (B,T,H,D); g, am (B,T,H); Dn, zc, lo (B*H, T, N); ei (B,T,H)."""
    B, T, H, D = k.shape
    BH = B * H
    dev, dt = k.device, k.dtype
    P = lambda x: x.transpose(1, 2).reshape(BH, T, *x.shape[3:])
    q_, k_, kold_, g_ = P(q), P(k), P(kold), P(g)
    temp = torch.as_tensor(temp, dtype=dt, device=dev).reshape(1).contiguous()
    omw = 1.0 - g_
    KV = omw.unsqueeze(-1) * kold_ + g_.unsqueeze(-1) * k_                  # row content after token s's write
    KVh = KV * (1.0 / KV.pow(2).sum(-1).sqrt().clamp_min(1e-6)).unsqueeze(-1)
    qnorm = q_.pow(2).sum(-1).sqrt()
    qinv = 1.0 / qnorm.clamp_min(1e-6)
    qh = q_ * qinv.unsqueeze(-1)
    dzv = torch.zeros(BH, T, T, dtype=dt, device=dev)
    dg = torch.empty(B, T, H, dtype=dt, device=dev); dfr_t = torch.empty(B, T, H, dtype=dt, device=dev); dtemp_t = torch.empty(B, T, H, dtype=dt, device=dev)
    kern["addr_adj"](grid=((BH * T + 7) // 8, 1, 1), block=(256, 1, 1),
                     args=[zc, lo, ei, Dn, g, fr, temp, am, dzv, dg, dfr_t, dtemp_t, T, H, BH * T])
    _tf = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        pq = temp * (dzv @ KVh)                                             # temp * sum_n dz_n * unit key of row n
    finally:
        torch.backends.cuda.matmul.allow_tf32 = _tf
    pr = (pq * qh).sum(-1, keepdim=True)
    dq = torch.where((qnorm < 1e-6).unsqueeze(-1), qinv.unsqueeze(-1) * pq, qinv.unsqueeze(-1) * (pq - qh * pr))
    dq = dq.reshape(B, H, T, D).transpose(1, 2).contiguous()
    return dq, dg, (dfr_t if frt else dfr_t.sum().reshape(1)), dtemp_t.sum().reshape(1)


class _KVScanS16A(torch.autograd.Function):
    """slotkern_cuda_s16._KVScanS16 with the logging chain and the adjoint kernel.  Same outputs, same interface."""

    @staticmethod
    def forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin):
        B, T, H, D = k.shape
        nt = _FC._nt()
        if not usable(N, T, nt):
            ctx.fast = False
            return _S._KVScanS16.forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin)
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
        zc = e(BH, T, N); lo = e(BH, T, N, dt=torch.int16); ei = e(B, T, H, dt=torch.int32)
        kern = _kern(N, D, occ_bin, frt, eps, nt, _FC._w())
        kern["addr_chain3"](grid=(BH, 1, 1), block=(nt, 1, 1), args=[A, k, g, fr, temp, S, Kc, am, oold, ofin, T, H, zc, lo, ei])
        ks, rb = _S._kern16(N, D)
        kb16, vb16 = e(B, NB, H, N, D, dt=torch.bfloat16), e(B, NB, H, N, D, dt=torch.bfloat16)
        nsq = e(B, NB, H, N)
        kold, vold = e(B, T, H, D), e(B, T, H, D)
        kfin, vfin = e(BH, N, D), e(BH, N, D)
        grid = (BH, (N + rb - 1) // rb, 1); block = (rb * (D // 8), 1, 1)
        ks["val_fwd16"](grid=grid, block=block, args=[k, g, am, kb16, nsq, kold, kfin, T, H, G, NB, 1], shared_mem=8 * T)
        ks["val_fwd16"](grid=grid, block=block, args=[v, g, am, vb16, nsq, vold, vfin, T, H, G, NB, 0], shared_mem=8 * T)
        ctx.save_for_backward(k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin)
        ctx.meta = (N, int(G), NB, frt, float(eps), bool(occ_bin))
        ctx.fast = True; ctx.log = (zc, lo, ei, nt)
        if _DEBUG is not None:
            _DEBUG.update(zc=zc, lo=lo, ei=ei, am=am, kold=kold, oold=oold, g=g)
        ctx.mark_non_differentiable(am)
        return kb16, vb16, nsq, am

    @staticmethod
    def backward(ctx, dkb, dvb, dnsq, _dam=None):
        if not ctx.fast:
            return _S._KVScanS16.backward(ctx, dkb, dvb, dnsq, _dam)
        N, G, NB, frt, eps, occ_bin = ctx.meta
        assert occ_bin
        k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin = ctx.saved_tensors
        zc, lo, ei, nt = ctx.log
        B, T, H, D = k.shape
        dev = k.device
        zb = lambda: torch.zeros(B, NB, H, N, D, device=dev, dtype=torch.bfloat16)
        dkb = zb() if dkb is None else dkb.contiguous().to(torch.bfloat16)
        dvb = zb() if dvb is None else dvb.contiguous().to(torch.bfloat16)
        has = dnsq is not None
        dnsq = dnsq.contiguous().to(torch.float32) if has else torch.zeros(1, device=dev, dtype=torch.float32)
        ks, rb = _S._kern16(N, D)
        dk = torch.empty_like(k); dv = torch.empty_like(v)
        Dn = torch.empty(B * H, T, N, device=dev, dtype=torch.float32)
        ks["rows_bwd16"](grid=(B * H, (N + rb - 1) // rb, 1), block=(rb * (D // 8), 1, 1),
                         args=[k, v, g, am, kold, vold, kfin, vfin, dkb, dvb, dnsq, dk, dv, Dn, T, H, G, NB, int(has)],
                         shared_mem=8 * T)
        dq, dg, dfr, dtemp = adjoint_fast(q, k, g, fr, temp, am, kold, Dn, zc, lo, ei, N, eps, frt, _kern(N, D, occ_bin, frt, eps, nt, _FC._w()))
        return dk, dq, dv, dg, dfr, dtemp.reshape(()), None, None, None, None, None


def kv_scan_c_s16a(k, v, gate, fr, N, temp, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                   occ_bin=False, return_am=False):
    """slotkern_cuda_s16.kv_scan_c_s16 with the logging chain + adjoint kernel."""
    assert _S.eligible(k, v, hard, detach_addr, occ_bin), "kv_scan_c_s16a: not the hard / detached / binary-occupancy scan"
    kb16, vb16, nsq, am = _KVScanS16A.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, True)
    return (kb16, vb16, nsq, am) if return_am else (kb16, vb16, nsq)
