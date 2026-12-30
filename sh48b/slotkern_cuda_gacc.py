"""slotkern_cuda_gacc -- ONE gradient product per memory for all its readers (on top of slotkern_cuda_s16).   3 Dec 2026

WHY.  A reader's gradient w.r.t. the snapshots is a product of two small factors,
        dK = dsc^T q        (dsc: gradient of its scores, (M x N) per block and head;  q: its queries, (M x D))
        dV = att^T drd      (att: its read weights, (M x N);  drd: gradient of what it read, (M x Dv))
but autograd materialises each reader's product as a full snapshot-size tensor (288 MiB of bf16 at 4,096 tokens) and
ADDS them one reader at a time: for sh47r's 3 / 4 / 4 readers per memory, 22 products and 16 additions per micro-step.
Measured (accbench2.py, shared card): R products + R - 1 additions 5.2-5.9 ms per snapshot tensor; the same sum as ONE
product over the readers' factors laid side by side (M -> R x M), copies included, 2.2-3.2 ms.  (Accumulating with
baddbmm_ instead gains nothing: it moves the same bytes.  accbench.py.)

HOW, with no custom read and nothing hidden from torch.compile.  The scan hands every reader two extra tensors that are
ZERO, have the shape of its scores / of what it reads, and occupy one element each (a zero expanded with stride 0):
        sc = q . kbuf_detached + slotK_r          rd = att . buf_detached + slotV_r
Adding zero changes nothing in the forward, and the gradient autograd computes for a slot IS the factor (dsc, drd).  The
snapshots themselves are read detached, so no reader builds a snapshot-size gradient.  The forward factors (q, att) are
appended by each reader to a list the scan's context also holds.  In its backward the scan lays the factors of all the
readers of its memory side by side and does one product for the keys and one for the values.

NUMBERS.  The forward is slotkern_cuda_s16's bit for bit.  The summed gradient is rounded to bf16 ONCE instead of once
per reader and once more per addition, so it differs from today's by up to that accumulated bf16 rounding (measured
4-7e-3 of the largest value on random factors) -- towards the exact sum.  test_gacc.py.
"""
import os

import torch

import slotkern_cuda_s16 as _S

# the scan underneath: slotkern_cuda_s16's, or with KV_ADJ=1 slotkern_cuda_adj's (logging chain + adjoint kernel; same interface)
_BASE = _S._KVScanS16
if os.environ.get("KV_ADJ", "0") == "1":
    import slotkern_cuda_adj as _A
    _BASE = _A._KVScanS16A


class _KVScanS16G(torch.autograd.Function):
    """_KVScanS16 + per-reader zero slots.  Outputs: kb16, vb16, nsq, am, R score slots, R read slots."""

    @staticmethod
    def forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin, R, M, hold):
        kb16, vb16, nsq, am = _BASE.forward(ctx, k, q, v, gate, fr, temp, N, G, hard_gate, eps, occ_bin)
        B, NB, H, _, D = kb16.shape
        z = lambda *s: torch.zeros((), device=kb16.device, dtype=torch.bfloat16).expand(*s)
        sK = tuple(z(B, NB, H, M, N) for _ in range(R))
        sV = tuple(z(B, NB, H, M, D) for _ in range(R))
        ctx.g = (int(R), int(M), hold, (B, NB, H, N, D))
        ctx.set_materialize_grads(False)
        return (kb16, vb16, nsq, am) + sK + sV

    @staticmethod
    def backward(ctx, dkb, dvb, dnsq, _dam, *ds):
        R, M, hold, (B, NB, H, N, D) = ctx.g
        assert len(ds) == 2 * R
        dsK, dsV = ds[:R], ds[R:]
        BJH = B * NB * H
        fac = {}
        for (r, qd, att) in hold:
            assert r not in fac, "a reader appended its factors twice"
            fac[r] = (qd, att)

        def one(left, right):
            """sum over readers of left_r^T @ right_r, as one product: (BJH, N, RM) @ (BJH, RM, X)."""
            L = left[0] if len(left) == 1 else torch.cat(left, 1)
            Rt = right[0] if len(right) == 1 else torch.cat(right, 1)
            return torch.bmm(L.transpose(1, 2), Rt)

        rk = [r for r in range(R) if dsK[r] is not None]
        if rk:
            assert all(r in fac for r in rk), "a reader's score gradient arrived without its queries"
            gK = one([dsK[r].reshape(BJH, M, N) for r in rk], [fac[r][0].reshape(BJH, M, D) for r in rk]).view(B, NB, H, N, D)
            dkb = gK if dkb is None else dkb + gK
        rv = [r for r in range(R) if dsV[r] is not None]
        if rv:
            assert all(r in fac for r in rv), "a reader's read gradient arrived without its weights"
            gV = one([fac[r][1].reshape(BJH, M, N) for r in rv], [dsV[r].reshape(BJH, M, D) for r in rv]).view(B, NB, H, N, D)
            dvb = gV if dvb is None else dvb + gV
        hold.clear()                                        # the factors are not needed again; let them go with the graph
        out = _BASE.backward(ctx, dkb, dvb, dnsq, _dam)
        return out + (None, None, None)                     # R, M, hold


def kv_scan_c_s16g(k, v, gate, fr, N, temp, R, M, hold, G=16, hard=False, hard_gate=False, eps=1e-4, detach_addr=False, q=None,
                   occ_bin=False, return_am=False):
    """(kb16, vb16, nsq, score slots, read slots[, rows]).  R readers, M = queries per snapshot block (stride x queries per
    token), hold = the list the readers append (reader index, queries, read weights) to.  The readers must use the
    snapshots DETACHED and add their slots; see memlm_sh.SharedMixer._read."""
    assert _S.eligible(k, v, hard, detach_addr, occ_bin), "kv_scan_c_s16g: not the hard / detached / binary-occupancy scan"
    assert R >= 1 and isinstance(hold, list) and len(hold) == 0
    out = _KVScanS16G.apply(k, k if q is None else q, v, gate, fr, temp, N, G, hard_gate, eps, True, R, M, hold)
    kb16, vb16, nsq, am = out[:4]
    sK, sV = tuple(out[4:4 + R]), tuple(out[4 + R:4 + 2 * R])
    return (kb16, vb16, nsq, sK, sV, am) if return_am else (kb16, vb16, nsq, sK, sV)
