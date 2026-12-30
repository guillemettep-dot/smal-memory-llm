"""poolkern.py -- Triton kernels for the gqa50 multi-fact pool memory.

prep_fwd: gather a block's fact version rows, mask each to its allocated prefix m,
          normalize keys over the active prefix (unit keys Ku) and mask values Vm.
prep_bwd: gradients for prep_fwd: to the version key/value arrays (atomic-add into an
          fp32 flat buffer with layout (B*H, T, D)) and to the per-fact allocation m.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _prep_fwd_k(Kver, Vver, L, Msc, Ku, Vm, T, H, N, F, C,
                D: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    f = pid % F
    t1 = pid // F
    n = t1 % N
    t2 = t1 // N
    h = t2 % H
    t3 = t2 // H
    c = t3 % C
    b = t3 // C
    lidx = ((((b * C + c) * H + h) * N + n) * F + f)
    l = tl.load(L + lidx)
    if l >= 0:
        mval = tl.load(Msc + lidx).to(tl.float32)
        nlim = tl.minimum((mval + 0.999999).to(tl.int32), D)
        if nlim > 0:
            tok = l
            kb = ((b * T + tok) * H + h) * D
            ob = lidx.to(tl.int64) * D
            total = 0.0
            for off in range(0, nlim, BLOCK_D):
                d = off + tl.arange(0, BLOCK_D)
                dm = d < nlim
                k = tl.load(Kver + kb + d, mask=dm, other=0.0).to(tl.float32)
                msk = tl.minimum(tl.maximum(mval - d.to(tl.float32), 0.0), 1.0)
                msk = tl.where(dm, msk, 0.0)
                kk = k * msk
                total += tl.sum(kk * kk, axis=0)
            kn = tl.maximum(tl.sqrt(tl.maximum(total, 1e-12)), 1e-6)
            for off in range(0, nlim, BLOCK_D):
                d = off + tl.arange(0, BLOCK_D)
                dm = d < nlim
                k = tl.load(Kver + kb + d, mask=dm, other=0.0).to(tl.float32)
                v = tl.load(Vver + kb + d, mask=dm, other=0.0).to(tl.float32)
                msk = tl.minimum(tl.maximum(mval - d.to(tl.float32), 0.0), 1.0)
                msk = tl.where(dm, msk, 0.0)
                ku = (k * msk / kn).to(Ku.dtype.element_ty)
                vm = (v * msk).to(Vm.dtype.element_ty)
                tl.store(Ku + ob + d, ku, mask=dm)
                tl.store(Vm + ob + d, vm, mask=dm)


def prep_fwd(Kver, Vver, Lc, mc, D):
    """Kver/Vver: (B,T,H,D); Lc: (B,C,H,N,F) int32; mc same float32. Returns Ku, Vm (B,C,H,N,F,D)."""
    B, C, H, N, F = Lc.shape
    T = Kver.shape[1]
    Ku = torch.zeros(B, C, H, N, F, D, device=Kver.device, dtype=Kver.dtype)
    Vm = torch.zeros(B, C, H, N, F, D, device=Vver.device, dtype=Vver.dtype)
    nrows = B * C * H * N * F
    BLOCK_D = 128
    _prep_fwd_k[(nrows,)](Kver, Vver, Lc, mc, Ku, Vm, T, H, N, F, C, D=D, BLOCK_D=BLOCK_D,
                          num_warps=4)
    return Ku, Vm


@triton.jit
def _prep_bwd_k(Kver, Vver, L, Msc, Gu, Gv, dKv, dVv, dM, T, H, N, F, C,
                D: tl.constexpr, BLOCK_D: tl.constexpr):
    """dKv/dVv: fp32 flat (B*H*T, D) atomic-add targets; dM: (B,C,H,N,F) output."""
    pid = tl.program_id(0)
    f = pid % F
    t1 = pid // F
    n = t1 % N
    t2 = t1 // N
    h = t2 % H
    t3 = t2 // H
    c = t3 % C
    b = t3 // C
    lidx = ((((b * C + c) * H + h) * N + n) * F + f)
    l = tl.load(L + lidx)
    if l >= 0:
        mval = tl.load(Msc + lidx).to(tl.float32)
        nlim = tl.minimum((mval + 0.999999).to(tl.int32), D)
        if nlim > 0:
            tok = l
            kb = ((b * T + tok) * H + h) * D
            ob = lidx.to(tl.int64) * D
            vb = (b * H + h) * T + tok
            total = 0.0
            dinv = 0.0
            for off in range(0, nlim, BLOCK_D):
                d = off + tl.arange(0, BLOCK_D)
                dm = d < nlim
                k = tl.load(Kver + kb + d, mask=dm, other=0.0).to(tl.float32)
                gu = tl.load(Gu + ob + d, mask=dm, other=0.0).to(tl.float32)
                msk = tl.minimum(tl.maximum(mval - d.to(tl.float32), 0.0), 1.0)
                msk = tl.where(dm, msk, 0.0)
                km = k * msk
                total += tl.sum(km * km, axis=0)
                dinv += tl.sum(gu * km, axis=0)
            kn = tl.maximum(tl.sqrt(tl.maximum(total, 1e-12)), 1e-6)
            inv = 1.0 / kn
            dkn = dinv * (-inv * inv)
            dmacc = 0.0
            for off in range(0, nlim, BLOCK_D):
                d = off + tl.arange(0, BLOCK_D)
                dm = d < nlim
                k = tl.load(Kver + kb + d, mask=dm, other=0.0).to(tl.float32)
                v = tl.load(Vver + kb + d, mask=dm, other=0.0).to(tl.float32)
                gu = tl.load(Gu + ob + d, mask=dm, other=0.0).to(tl.float32)
                gv = tl.load(Gv + ob + d, mask=dm, other=0.0).to(tl.float32)
                msk = tl.minimum(tl.maximum(mval - d.to(tl.float32), 0.0), 1.0)
                msk = tl.where(dm, msk, 0.0)
                km = k * msk
                dkm = gu * inv + dkn * (km / kn)
                dKraw = dkm * msk
                dVraw = gv * msk
                ind = tl.where((mval - d.to(tl.float32) > 0.0) & (mval - d.to(tl.float32) < 1.0), 1.0, 0.0)
                dmacc += tl.sum((dkm * k + gv * v) * ind, axis=0)
                tl.atomic_add(dKv + vb * D + d, dKraw, mask=dm)
                tl.atomic_add(dVv + vb * D + d, dVraw, mask=dm)
            tl.store(dM + lidx, dmacc)


def prep_bwd(Kver, Vver, Lc, mc, Gu, Gv, dKv, dVv, D):
    """Accumulate version gradients into dKv/dVv (flat fp32 (B*H*T,D)); returns dM (B,C,H,N,F)."""
    B, C, H, N, F = Lc.shape
    T = Kver.shape[1]
    dM = torch.zeros(B, C, H, N, F, device=Kver.device, dtype=torch.float32)
    nrows = B * C * H * N * F
    _prep_bwd_k[(nrows,)](Kver, Vver, Lc, mc, Gu, Gv, dKv, dVv, dM, T, H, N, F, C,
                          D=D, BLOCK_D=128, num_warps=4)
    return dM


import triton
import triton.language as tl


@triton.jit
def _pool_scan_k(KK, QQ, GATE, FR, TEMP_P, Kraw, Kunit, Wts, Valid, Lid, Lout, Rout,
                 T, N, H, NB, G, ADD, D: tl.constexpr, F: tl.constexpr, BF: tl.constexpr, BN: tl.constexpr,
                 BD: tl.constexpr, IS_BF16: tl.constexpr):
    bh = tl.program_id(0)
    b = bh // H
    h = bh % H
    NF = N * F
    sbase = bh.to(tl.int64) * NF
    sk = bh.to(tl.int64) * NF * D
    f_tile = tl.arange(0, BF)
    rn = tl.arange(0, BN)
    d_tile = tl.arange(0, BD)
    best_r = tl.full([], -1, tl.int32)
    for t in range(0, T):
        if t % G == 0:
            j = t // G
            lo = (((b * NB + j) * H + h) * NF)
            for off in range(0, NF, 512):
                ii = off + tl.arange(0, 512)
                mm = ii < NF
                lv = tl.load(Lid + sbase + ii, mask=mm, other=-1)
                tl.store(Lout + lo + ii, lv, mask=mm)
        qb = ((b * T + t) * H + h) * D
        ss = 0.0
        for d0 in range(0, D, BD):
            dd = d0 + d_tile
            dm = dd < D
            qv = tl.load(QQ + qb + dd, mask=dm, other=0.0).to(tl.float32)
            ss += tl.sum(qv * qv, axis=0)
        invq = 1.0 / tl.sqrt(tl.maximum(ss, 1e-12))
        gval = tl.load(GATE + (b * T + t) * H + h).to(tl.float32)
        frval = tl.load(FR + (b * T + t) * H + h).to(tl.float32)
        tempv = tl.load(TEMP_P).to(tl.float32)
        best_z = tl.full([], -1e30, tl.float32)
        first_empty = tl.full([], 0, tl.int32) + N
        for n0 in range(0, N, BN):
            rows = n0 + rn
            rmask = rows < N
            acc = tl.zeros([BN, BF], dtype=tl.float32)
            for d0 in range(0, D, BD):
                dd = d0 + d_tile
                dm = dd < D
                qv = tl.load(QQ + qb + dd, mask=dm, other=0.0).to(tl.float32) * invq
                if IS_BF16:
                    qv = qv.to(tl.bfloat16).to(tl.float32)
                idx3 = sk + (rows[:, None, None] * F + f_tile[None, :, None]) * D + dd[None, None, :]
                m3 = rmask[:, None, None] & (f_tile[None, :, None] < F) & dm[None, None, :]
                kv = tl.load(Kunit + idx3, mask=m3, other=0.0).to(tl.float32)
                acc += tl.sum(kv * qv[None, None, :], axis=2)
            if IS_BF16:
                acc = acc.to(tl.bfloat16).to(tl.float32)
            idx2 = sbase + (rows[:, None] * F + f_tile[None, :])
            m2 = rmask[:, None] & (f_tile[None, :] < F)
            vv = tl.load(Valid + idx2, mask=m2, other=0).to(tl.int32)
            vmask = vv != 0
            sacc = tl.where(vmask, acc, -1e30)
            rowmax = tl.max(sacc, axis=1)
            anyv = tl.max(vmask.to(tl.int32), axis=1) > 0
            z = tempv * rowmax - frval
            z = tl.where(anyv & rmask, z, -1e30)
            tb_z = tl.max(z, axis=0)
            tb_i = tl.argmax(z, axis=0)
            better = tb_z > best_z
            best_z = tl.where(better, tb_z, best_z)
            best_r = tl.where(better, n0 + tb_i, best_r)
            emp = rmask & (~anyv)
            cand = tl.min(tl.where(emp, rows, N), axis=0)
            first_empty = tl.minimum(first_empty, cand)
        choose_empty = (first_empty < N) & (best_z < 0.0)
        r = tl.where(choose_empty, first_empty, best_r)
        r = tl.where(best_r < 0, first_empty, r)
        rf = r * F + f_tile
        fmask = f_tile < F
        rvalid = tl.load(Valid + sbase + rf, mask=fmask, other=0).to(tl.int32)
        rwts = tl.load(Wts + sbase + rf, mask=fmask, other=0.0).to(tl.float32)
        inv_lane = ((rvalid == 0) & fmask).to(tl.int32)
        has_inv = tl.sum(inv_lane, axis=0) > 0
        lane_inv = tl.min(tl.where(inv_lane != 0, f_tile, BF), axis=0)
        wmask = tl.where(rvalid != 0, rwts, 1e30)
        lane_min = tl.argmin(tl.where(fmask, wmask, 1e30), axis=0)
        lane = tl.where(has_inv, lane_inv, lane_min)
        sel = (f_tile == lane) & fmask
        w_new = tl.where(sel, gval, rwts)
        val_new = ((rvalid != 0) | sel) & fmask
        tl.store(Wts + sbase + rf, w_new, mask=fmask)
        tl.store(Valid + sbase + rf, val_new.to(tl.int32), mask=fmask)
        lidr = tl.load(Lid + sbase + rf, mask=fmask, other=-1)
        lidr_new = tl.where(sel, t, lidr)
        tl.store(Lid + sbase + rf, lidr_new, mask=fmask)
        for d0 in range(0, D, BD):
            dd = d0 + d_tile
            dm = dd < D
            kv = tl.load(KK + qb + dd, mask=dm, other=0.0).to(tl.float32)
            if IS_BF16:
                kv = kv.to(tl.bfloat16).to(tl.float32)
            tl.store(Kraw + sk + (r * F + lane) * D + dd, kv, mask=dm)
        wv = tl.where(val_new, w_new, 0.0)
        nvalid = tl.sum(val_new.to(tl.float32), axis=0)
        sumw = tl.sum(wv, axis=0)
        P = D + ADD * tl.maximum(nvalid - 1.0, 0.0)
        mrow = tl.minimum(tl.maximum(P * wv / tl.maximum(sumw, 1e-6), 0.0), float(D))
        mrow = tl.where(val_new, mrow, 0.0)
        n2 = tl.zeros([BF], dtype=tl.float32)
        for d0 in range(0, D, BD):
            dd = d0 + d_tile
            dm = dd < D
            kb = tl.load(Kraw + sk + (r * F + f_tile[:, None]) * D + dd[None, :],
                         mask=fmask[:, None] & dm[None, :], other=0.0).to(tl.float32)
            kk_new = tl.load(KK + qb + dd, mask=dm, other=0.0).to(tl.float32)
            kb = tl.where(sel[:, None], kk_new[None, :], kb)
            msk = tl.minimum(tl.maximum(mrow[:, None] - dd[None, :].to(tl.float32), 0.0), 1.0)
            msk = tl.where(fmask[:, None] & dm[None, :], msk, 0.0)
            kb = kb * msk
            n2 += tl.sum(kb * kb, axis=1)
        kn = tl.maximum(tl.sqrt(tl.maximum(n2, 1e-12)), 1e-6)
        for d0 in range(0, D, BD):
            dd = d0 + d_tile
            dm = dd < D
            kb = tl.load(Kraw + sk + (r * F + f_tile[:, None]) * D + dd[None, :],
                         mask=fmask[:, None] & dm[None, :], other=0.0).to(tl.float32)
            kk_new = tl.load(KK + qb + dd, mask=dm, other=0.0).to(tl.float32)
            kb = tl.where(sel[:, None], kk_new[None, :], kb)
            msk = tl.minimum(tl.maximum(mrow[:, None] - dd[None, :].to(tl.float32), 0.0), 1.0)
            msk = tl.where(fmask[:, None] & dm[None, :], msk, 0.0)
            ku = kb * msk / kn[:, None]
            if IS_BF16:
                ku = ku.to(tl.bfloat16).to(tl.float32)
            tl.store(Kunit + sk + (r * F + f_tile[:, None]) * D + dd[None, :], ku,
                     mask=fmask[:, None] & dm[None, :])
        tl.store(Rout + (b * T + t) * H + h, r)


def scan_fwd(kk, g, qq, fr, temp, N, F, G, add_dim, D):
    """Pool write scan (discrete forward) via Triton.  Returns (L, R) matching _pool_scan_fast_impl."""
    with torch.no_grad():
        B, T, H, _ = kk.shape
        NB = (T + G - 1) // G
        NF = N * F
        BH = B * H
        dev = kk.device
        Kraw = torch.zeros(BH, NF, D, device=dev, dtype=torch.float32)
        Kunit = torch.zeros_like(Kraw)
        Wts = torch.zeros(BH, NF, device=dev, dtype=torch.float32)
        Valid = torch.zeros(BH, NF, device=dev, dtype=torch.int32)
        Lid = torch.full((BH, NF), -1, device=dev, dtype=torch.int32)
        Lout = torch.zeros(B, NB, H, N, F, device=dev, dtype=torch.int32)
        Rout = torch.zeros(B, T, H, device=dev, dtype=torch.int32)
        fr3 = fr if fr.dim() == 3 else fr.expand(B, T, H)
        BF = triton.next_power_of_2(max(F, 1))
        _pool_scan_k[(BH,)](kk, qq, g.float(), fr3.float(), temp.float().reshape(1).contiguous(),
                            Kraw, Kunit, Wts, Valid, Lid, Lout, Rout,
                            T, N, H, NB, int(G), int(add_dim),
                            D=int(D), F=int(F), BF=int(BF), BN=8, BD=128,
                        IS_BF16=(kk.dtype == torch.bfloat16), num_warps=4)
        return Lout, Rout
