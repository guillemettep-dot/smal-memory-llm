"""slotkern_cuda_vr -- the slot scan handing its readers ROW VERSIONS instead of laid-out copies of the table.   4 Dec 2026

WHY.  slotkern_cuda_s16 writes, for the readers, a full copy of the N-row table every G tokens (sh47r: N 384, G 8 -> 128
copies per 1,024 tokens, 49,152 rows per head; 432 MiB of bf16 per 1,024-token sequence over three memories).  Between
two copies at most G rows changed, so the copies hold nothing a list of the WRITTEN rows does not: one new row content
per token ("version"), plus, per copy time and row, which version the row held.  That is the size of an attention K/V
cache of the same dimensions (T rows per head) and is all the forward ever needs.  User, 4 Dec 2026: "they only need the
final one, plus the one that change, so one per token so it should = the kv cache".

WHAT.   val_fwd16v = slotkern_cuda_s16.val_fwd16 with its stores changed:
          per WRITE (token t into row n)   ver[b, h, t]   = the row's new content, bf16 (round-to-nearest-even)
          per copy time j*G and row n      L[b, j, h, n]  = the token whose write the row holds (T = never written)
                                           nsq[b, j, h, n] = squared norm of the float32 key row       (as val_fwd16)
        The version store has T + 1 slots per (batch, head); slot T is never written and stays ZERO: the never-written
        row.  So  ver[b, h, L[b, j, h, n]]  is bit for bit the row n of val_fwd16's copy j (test_vr.py).
        The log the backward needs (old row per token, final table, rows written) is val_fwd16's, unchanged.

THE READ (memlm_sh.SharedMixer._read, KV_VREAD=1) scores every query against all T + 1 versions in ONE product per head
and gathers the N live columns of its block with L; the read weights are scattered back onto the versions for ONE product
with the value versions.  Scores, weights and what is read have the shapes they always had, so the per-reader zero slots
and the gradient factors of slotkern_cuda_gacc carry over unchanged.

THE BACKWARD is slotkern_cuda_gacc's + slotkern_cuda_s16's / slotkern_cuda_adj's, call for call: the readers' gradient
factors -> one product per memory -> the per-row, per-copy gradient (still that size: the write learns its address from
it) -> rows_bwd16 -> the address adjoint.  Given the same factors the gradients are those of the copy path bit for bit.

TWO WAYS TO USE THE VERSIONS (memlm_sh, KV_VREAD):
  1  the version read above: no copy ever exists.  Exact to the rounding of one bf16 product, but each reader builds a
     (queries x versions) table and pays gather / scatter passes over it: measured slower than the copy read at 1,024 tokens.
  2  "copies only while they are read" (kv_scan_c_vc, val_fwd16c): the scan ALSO lays out the copies, exactly as
     slotkern_cuda_s16 does, and the readers of the memory use them in the forward as they always did -- but nothing keeps
     them for the backward.  They are dropped after the memory's last reader; each reader's backward lays its copy out
     again from the versions (a row gather) for the two products it needs.  Between forward and backward only the versions,
     the index and the log exist.  Forward and backward are the copy path's bit for bit.

Needs the hard / address-detached / binary-occupancy scan with DK == DV in (64, 128), like slotkern_cuda_s16.
KV_ADJ=1 selects the logging chain + adjoint kernel (slotkern_cuda_adj) when it is usable, as in slotkern_cuda_gacc.
"""
import os

import torch

import slotkern_cuda as _C
import slotkern_cuda_fc as _FC
import slotkern_cuda_s16 as _S
import slotkern_cuda_adj as _A

_USE_ADJ = os.environ.get("KV_ADJ", "0") == "1"

_VSRC = r"""
// val_fwd16 with the copies replaced by one bf16 store per write and one index per copy time and row (see the module text)
extern "C" __global__ void __launch_bounds__(NTR) val_fwd16v(
    const float* __restrict__ v, const float* __restrict__ gate, const int* __restrict__ am,
    unsigned short* __restrict__ ver, long long* __restrict__ L, float* __restrict__ nsq, float* __restrict__ vold,
    float* __restrict__ vfin, int T, int H, int G, int NB, int want_nsq)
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
    int last = T;                          // the version this row holds; T = never written = the zero slot
    for (int t = 0; t < T; t++) {{
        if (want_nsq && t % G == 0) {{
            const size_t so = ((size_t)(b * NB + t / G) * H + h) * N_ + n;
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < EPT; j++) s += V[j] * V[j];
            s = rsum(s);
            if (live && c == 0) {{ nsq[so] = s; L[so] = (long long)last; }}
        }}
        if (live && s_am[t] == n) {{
            const size_t ix = ((size_t)b * T + t) * H + h;
            const float g = s_g[t], omw = 1.f - g;
            float vv[EPT];
            ld8(vv, v + ix * D_ + c * EPT);
            st8(vold + ix * D_ + c * EPT, V);
#pragma unroll
            for (int j = 0; j < EPT; j++) V[j] = omw * V[j] + g * vv[j];
            st8h(ver + ((size_t)pid * (T + 1) + t) * D_ + c * EPT, V);
            last = t;
        }}
    }}
    if (live) st8(vfin + ((size_t)pid * N_ + n) * D_ + c * EPT, V);
}}

// val_fwd16 and val_fwd16v in one pass: the bf16 copies every G tokens AND the versions + index
extern "C" __global__ void __launch_bounds__(NTR) val_fwd16c(
    const float* __restrict__ v, const float* __restrict__ gate, const int* __restrict__ am,
    unsigned short* __restrict__ vbuf, unsigned short* __restrict__ ver, long long* __restrict__ L, float* __restrict__ nsq,
    float* __restrict__ vold, float* __restrict__ vfin, int T, int H, int G, int NB, int want_nsq)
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
    int last = T;
    for (int t = 0; t < T; t++) {{
        if (t % G == 0) {{
            const size_t so = ((size_t)(b * NB + t / G) * H + h) * N_ + n;
            if (live) st8h(vbuf + so * D_ + c * EPT, V);
            if (want_nsq) {{
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < EPT; j++) s += V[j] * V[j];
                s = rsum(s);
                if (live && c == 0) {{ nsq[so] = s; L[so] = (long long)last; }}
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
            st8h(ver + ((size_t)pid * (T + 1) + t) * D_ + c * EPT, V);
            last = t;
        }}
    }}
    if (live) st8(vfin + ((size_t)pid * N_ + n) * D_ + c * EPT, V);
}}
"""

_cache = {}


def _kernv(N, D):
    key = (N, D)
    if key not in _cache:
        assert D % 8 == 0 and 32 % (D // 8) == 0 and D % 32 == 0, D
        rb = _C._cfg(N, D)["RB"]
        src = (_S._SRC + _VSRC).format(N=N, D=D, RB=rb)
        _cache[key] = ({n: torch.cuda._compile_kernel(src, n) for n in ("val_fwd16v", "val_fwd16c")}, rb)
    return _cache[key]


class _KVScanVR(torch.autograd.Function):
    """Outputs: key versions (B,H,T+1,D) bf16, value versions (B,H,T+1,D) bf16, the version each row holds at each copy
    time (B,NB,H,N) int64, squared key norms (B,NB,H,N) float32, rows written (B,T,H), R score slots, R read slots."""

    COPIES = False

    @classmethod
    def forward(cls, ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin, R, M, hold):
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
        # ---- the address chain: slotkern_cuda_adj's logging chain when usable, else slotkern_cuda_fc's (as slotkern_cuda_s16)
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
        fast = _USE_ADJ and _A.usable(N, T, nt)
        if fast:
            zc = e(BH, T, N); lo = e(BH, T, N, dt=torch.int16); ei = e(B, T, H, dt=torch.int32)
            _A._kern(N, D, occ_bin, frt, eps, nt, _FC._w())["addr_chain3"](
                grid=(BH, 1, 1), block=(nt, 1, 1), args=[A, k, g, fr, temp, S, Kc, am, oold, ofin, T, H, zc, lo, ei])
        else:
            _FC._chain(N, D, occ_bin, frt, eps, nt, _FC._mode(N, nt), _FC._w())(
                grid=(BH, 1, 1), block=(nt, 1, 1), args=[A, k, g, fr, temp, S, Kc, am, oold, ofin, T, H])
        # ---- the rows, replayed in parallel: one version per write, the version each row holds at each copy time, the
        #      key norms, and the log the backward needs.  Slot T of the version stores is never written: it stays zero.
        kv, rb = _kernv(N, D)
        kver = torch.zeros(B, H, T + 1, D, device=dev, dtype=torch.bfloat16)
        vver = torch.zeros(B, H, T + 1, D, device=dev, dtype=torch.bfloat16)
        L = e(B, NB, H, N, dt=torch.int64); nsq = e(B, NB, H, N)
        kold, vold = e(B, T, H, D), e(B, T, H, D)
        kfin, vfin = e(BH, N, D), e(BH, N, D)
        grid = (BH, (N + rb - 1) // rb, 1); block = (rb * (D // 8), 1, 1)
        if cls.COPIES:
            kb16, vb16 = e(B, NB, H, N, D, dt=torch.bfloat16), e(B, NB, H, N, D, dt=torch.bfloat16)
            kv["val_fwd16c"](grid=grid, block=block, args=[k, g, am, kb16, kver, L, nsq, kold, kfin, T, H, G, NB, 1], shared_mem=8 * T)
            kv["val_fwd16c"](grid=grid, block=block, args=[v, g, am, vb16, vver, L, nsq, vold, vfin, T, H, G, NB, 0], shared_mem=8 * T)
        else:
            kv["val_fwd16v"](grid=grid, block=block, args=[k, g, am, kver, L, nsq, kold, kfin, T, H, G, NB, 1], shared_mem=8 * T)
            kv["val_fwd16v"](grid=grid, block=block, args=[v, g, am, vver, L, nsq, vold, vfin, T, H, G, NB, 0], shared_mem=8 * T)
        ctx.save_for_backward(k, q, v, g, fr, temp, am, kold, vold, oold, kfin, vfin, ofin)
        ctx.meta = (N, int(G), NB, frt, float(eps), bool(occ_bin))
        ctx.fast = fast
        if fast:
            ctx.log = (zc, lo, ei, nt)
        # ---- per reader two zero slots (scores, read), one element each: slotkern_cuda_gacc's
        z = lambda *s: torch.zeros((), device=dev, dtype=torch.bfloat16).expand(*s)
        sK = tuple(z(B, NB, H, M, N) for _ in range(R))
        sV = tuple(z(B, NB, H, M, D) for _ in range(R))
        ctx.g = (int(R), int(M), hold, (B, NB, H, N, D))
        ctx.set_materialize_grads(False)
        if cls.COPIES:
            ctx.mark_non_differentiable(kver, vver, L, am, kb16, vb16)
            return (kver, vver, L, nsq, am, kb16, vb16) + sK + sV
        ctx.mark_non_differentiable(kver, vver, L, am)
        return (kver, vver, L, nsq, am) + sK + sV

    @classmethod
    def backward(cls, ctx, _dkv, _dvv, _dL, dnsq, _dam, *ds):
        if cls.COPIES:
            ds = ds[2:]                                     # the copies carry no gradient: it comes back through the slots
        R, M, hold, (B, NB, H, N, D) = ctx.g
        assert len(ds) == 2 * R
        dsK, dsV = ds[:R], ds[R:]
        BJH = B * NB * H
        fac = {}
        for (r, qd, att) in hold:
            assert r not in fac, "a reader appended its factors twice"
            fac[r] = (qd, att)

        def one(left, right):
            """sum over readers of left_r^T @ right_r, as one product: (BJH, N, RM) @ (BJH, RM, X).  slotkern_cuda_gacc's."""
            Lf = left[0] if len(left) == 1 else torch.cat(left, 1)
            Rt = right[0] if len(right) == 1 else torch.cat(right, 1)
            return torch.bmm(Lf.transpose(1, 2), Rt)

        dkb = dvb = None
        rk = [r for r in range(R) if dsK[r] is not None]
        if rk:
            assert all(r in fac for r in rk), "a reader's score gradient arrived without its queries"
            dkb = one([dsK[r].reshape(BJH, M, N) for r in rk], [fac[r][0].reshape(BJH, M, D) for r in rk]).view(B, NB, H, N, D)
        rv = [r for r in range(R) if dsV[r] is not None]
        if rv:
            assert all(r in fac for r in rv), "a reader's read gradient arrived without its weights"
            dvb = one([fac[r][1].reshape(BJH, M, N) for r in rv], [dsV[r].reshape(BJH, M, D) for r in rv]).view(B, NB, H, N, D)
        hold.clear()                                        # the factors are not needed again; let them go with the graph
        # rows_bwd16 + the address adjoint, exactly the copy path's (dispatches on ctx.fast)
        out = _A._KVScanS16A.backward(ctx, dkb, dvb, dnsq, None)
        return out + (None, None, None)                     # R, M, hold


def kv_scan_c_vr(k, v, gate, fr, N, temp, R, M, hold, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                 occ_bin=False, return_am=False):
    """(key versions, value versions, live version per copy time and row, squared key norms, score slots, read slots[, rows]).
    R readers, M = queries per copy block (stride x queries per token), hold = the list the readers append
    (reader index, queries, read weights) to.  See memlm_sh.SharedMixer._read (ver is not None)."""
    assert _S.eligible(k, v, hard, detach_addr, occ_bin), "kv_scan_c_vr: not the hard / detached / binary-occupancy scan"
    assert R >= 1 and isinstance(hold, list) and len(hold) == 0
    out = _KVScanVR.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, True, R, M, hold)
    kver, vver, L, nsq, am = out[:5]
    sK, sV = tuple(out[5:5 + R]), tuple(out[5 + R:5 + 2 * R])
    return (kver, vver, L, nsq, sK, sV, am) if return_am else (kver, vver, L, nsq, sK, sV)


class _KVScanVC(_KVScanVR):
    """_KVScanVR + the laid-out copies: outputs (kver, vver, L, nsq, am, kb16, vb16) + R score slots + R read slots.
    The copies are slotkern_cuda_s16's bit for bit and carry no gradient."""
    COPIES = True


def lay(ver, Lf):
    """The copies, laid out from the versions: ver (B,H,T+1,D), Lf (B,NB,H,N) = FLAT row index into ver.view(-1, D)
    (flat_index() of the scan's L) -> (B,NB,H,N,D).  A row gather; bit for bit the scan's own copy."""
    return ver.reshape(-1, ver.shape[-1]).index_select(0, Lf.reshape(-1)).view(*Lf.shape, ver.shape[-1])


def flat_index(L, T1):
    """L (B,NB,H,N) = version held by each row at each copy time, per (batch, head) -> the row in ver.view(-1, D)."""
    B, NB, H, N = L.shape
    off = (torch.arange(B, device=L.device).view(B, 1, 1, 1) * H + torch.arange(H, device=L.device).view(1, 1, H, 1)) * T1
    return L + off


def kv_scan_c_vc(k, v, gate, fr, N, temp, R, M, hold, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                 occ_bin=False, return_am=False):
    """(copies of the keys, copies of the values, key versions, value versions, FLAT live-version index, squared key norms,
    score slots, read slots[, rows]).  The copies are for the forward only: see memlm_sh.SharedMixer._read (KV_VREAD=2)."""
    assert _S.eligible(k, v, hard, detach_addr, occ_bin), "kv_scan_c_vc: not the hard / detached / binary-occupancy scan"
    assert R >= 1 and isinstance(hold, list) and len(hold) == 0
    out = _KVScanVC.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, True, R, M, hold)
    kver, vver, L, nsq, am, kb16, vb16 = out[:7]
    sK, sV = tuple(out[7:7 + R]), tuple(out[7 + R:7 + 2 * R])
    Lf = flat_index(L, kver.shape[2])
    return (kb16, vb16, kver, vver, Lf, nsq, sK, sV, am) if return_am else (kb16, vb16, kver, vver, Lf, nsq, sK, sV)
