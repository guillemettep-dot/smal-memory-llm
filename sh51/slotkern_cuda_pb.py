"""slotkern_cuda_pb -- the CUDA slot scan (slotkern_cuda.kv_scan_c) with a PARALLEL address backward.        3 Dec 2026

WHY.  Measured on the A100 (prof_ops.py, sh47r's shape, 2 x 1,024 tokens, three memories): of a 557 ms training micro-step
the scan's two SEQUENTIAL kernels take 133 ms -- addr_fwd 45 ms and addr_bwd 88 ms -- against 54 ms for all sixteen layers of
full attention in the control.  addr_bwd walks the sequence backwards one token at a time only to REBUILD the key memory
each token saw; the adjoint it then computes for token t uses nothing from any other token:

    with binary occupancy (occ_bin, sh47r's setting) the occupancy gradient dO is identically zero (it starts at zero and is
    only ever multiplied), so  dw[t, n] = D[t, n]  and the softmax adjoint of step t depends on step t alone.

So the same numbers can be computed for all tokens at once from what the forward already logged:
    version s   = the content of row am[s] just after token s wrote it = (1 - g_s) kold[s] + g_s k_s      (keys)
                                                                        (1 - g_s) oold[s] + g_s           (occupancy)
    L[t, n]     = the last token before t that wrote row n (or none)      -> row n at time t IS version L[t, n]
    cos[t, n]   = (q_t / |q_t|) . (version / |version|)                    -> one T x T matmul, then a gather
    dq[t]       = temp * sum_n dz[t, n] * (version / |version|)            -> a scatter into version space, one T x T matmul
Same formulas as addr_bwd line by line (clamps, the first-free-row rule, the hard-row gate gradient); sums are taken in a
different order, so results agree to rounding.  The forward and the row kernels (addr_fwd, val_fwd, rows_bwd) are
slotkern_cuda's, untouched.  Anything but occ_bin falls back to slotkern_cuda's own backward.

test_pb.py checks addr_adjoint against autograd through the float64 reference (slotkern_kv.ref_scan_kv) on the CPU and
kv_scan_c_pb against kv_scan_c on the GPU."""
import torch


def addr_adjoint(q, k, g, fr, temp, am, kold, oold, Dn, N, eps, frt):
    """The address adjoint of the hard, address-detached, binary-occupancy slot scan, for every token at once.
    q, k, kold (B,T,H,D); g, oold (B,T,H); am (B,T,H) integer; fr (B,T,H) if frt else (1,); temp (1,) or scalar;
    Dn (B*H, T, N) = d loss / d (soft write weight of row n at token t), as rows_bwd emits it.
    Returns dq (B,T,H,D), dg (B,T,H), dfr ((B,T,H) if frt else (1,)), dtemp (1,)."""
    B, T, H, D = k.shape
    BH = B * H
    dev, dt = k.device, k.dtype
    P = lambda x: x.transpose(1, 2).reshape(BH, T, *x.shape[3:])           # (B,T,H,..) -> (B*H,T,..), program id = b * H + h
    q_, k_, kold_ = P(q), P(k), P(kold)
    g_, oold_ = P(g), P(oold)
    am_ = P(am).long()
    temp = torch.as_tensor(temp, dtype=dt, device=dev).reshape(())
    frv = P(fr).unsqueeze(-1) if frt else fr.reshape(())                    # (BH,T,1) or scalar
    omw = 1.0 - g_
    KV = omw.unsqueeze(-1) * kold_ + g_.unsqueeze(-1) * k_                  # (BH,T,D) row content after token s's write
    OV = omw * oold_ + g_                                                   # (BH,T)   its occupancy
    KVh = KV * (1.0 / KV.pow(2).sum(-1).sqrt().clamp_min(1e-6)).unsqueeze(-1)
    qnorm = q_.pow(2).sum(-1).sqrt()
    qinv = 1.0 / qnorm.clamp_min(1e-6)
    qh = q_ * qinv.unsqueeze(-1)
    # L[t, n]: the last writer of row n strictly before t (-1 = never written): the PRE-write memory token t addressed
    ar = torch.arange(T, device=dev)
    Lw = torch.full((BH, T + 1, N), -1, dtype=torch.long, device=dev)
    Lw[:, 1:].scatter_(2, am_.unsqueeze(-1), ar.view(1, T, 1).expand(BH, T, 1))
    L = torch.cummax(Lw, dim=1).values[:, :T]                               # (BH,T,N)
    has = L >= 0
    Lc = L.clamp_min(0)
    _tf = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False                           # address logits in full fp32, as the kernel
    try:
        Gm = qh @ KVh.transpose(1, 2)                                       # (BH,T,T): cos(q_t, version s)
        cosv = Gm.gather(2, Lc) * has                                       # (BH,T,N): cos(q_t, row n at time t); 0 if never written
        del Gm
        o = OV.gather(1, Lc.reshape(BH, T * N)).reshape(BH, T, N) * has
        occ = o >= eps
        free = ~occ
        part = occ | (free & (free.to(torch.int32).cumsum(-1) == 1))        # occupied rows and the FIRST free row compete
        occf = occ.to(dt)
        zv = temp * cosv - frv * occf
        asoft = torch.softmax(zv.masked_fill(~part, float("-inf")), dim=-1)
        gd = g_.unsqueeze(-1) * Dn
        sa = (asoft * gd).sum(-1, keepdim=True)                             # sum_n asoft_n * g * dw_n
        dz = asoft * (gd - sa)                                              # d loss / d address logit; 0 outside the competing set
        dg = Dn.gather(2, am_.unsqueeze(-1)).squeeze(-1)                    # the row actually written
        dtemp = (dz * cosv).sum().reshape(1)
        dfr = -(dz * occf).sum(-1)                                          # (BH,T)
        DZV = torch.zeros(BH, T, T + 1, dtype=dt, device=dev).scatter_add_(2, L + 1, dz)[:, :, 1:]
        pq = temp * (DZV @ KVh)                                             # (BH,T,D) = temp * sum_n dz_n * unit key of row n
        del DZV
    finally:
        torch.backends.cuda.matmul.allow_tf32 = _tf
    pr = (pq * qh).sum(-1, keepdim=True)
    dq = torch.where((qnorm < 1e-6).unsqueeze(-1), qinv.unsqueeze(-1) * pq, qinv.unsqueeze(-1) * (pq - qh * pr))
    U = lambda x: x.reshape(B, H, T, *x.shape[2:]).transpose(1, 2).contiguous()   # back to (B,T,H,..)
    return U(dq), U(dg), (U(dfr) if frt else dfr.sum().reshape(1)), dtemp


try:
    import slotkern_cuda as _C
except Exception as _e:                                                      # the CPU test imports addr_adjoint only
    _C = None
    _C_ERR = _e

if _C is not None:
    class _KVScanCPB(torch.autograd.Function):
        """slotkern_cuda._KVScanC with the address adjoint computed in parallel (addr_adjoint) instead of by addr_bwd."""

        @staticmethod
        def forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin):
            return _C._KVScanC.forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin)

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

    def kv_scan_c_pb(k, v, gate, fr, N, temp, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                     nw=None, nwb=None, occ_bin=False, return_am=False):
        """Drop-in for slotkern_cuda.kv_scan_c: the same forward, the parallel address backward when occ_bin is set."""
        if not (hard and detach_addr and occ_bin and k.shape[-1] == v.shape[-1] and k.shape[-1] in (64, 128)):
            return _C.kv_scan_c(k, v, gate, fr, N, temp, G=G, hard=hard, hard_gate=hard_gate, eps=eps, detach_addr=detach_addr,
                                q=q, nw=nw, nwb=nwb, occ_bin=occ_bin, return_am=return_am)
        kbuf, vbuf, am = _KVScanCPB.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, bool(occ_bin))
        return (kbuf, vbuf, am) if return_am else (kbuf, vbuf)
