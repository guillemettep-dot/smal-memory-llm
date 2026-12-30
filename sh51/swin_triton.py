"""swin_triton.py (gqa57a, 27 Dec 2026; user: "try to make it go faster ... swarm it"): sliding-window causal attention for the
sh51 window, written for its exact shape.  Keys / values (B, H, T, D) bf16 (any strides with a unit last dim, e.g. transposed views
of one fused projection), R = 1 or 2 query sets per key head given as SEPARATE tensors q1, q2 (B, H, T, D) (no stacking copy),
query t sees keys t-W+1 .. t (W = 64), head dim D = 128, softmax scale 1/sqrt(D).  Same maths as
flex_attention(q_r, k, v, block_mask=band W) for each r: fp32 scores, softmax and accumulators, bf16 in / out.
  forward:  per (query block of W, b, h, r): the key blocks at m0-W and m0 (2 tile products; flex does masked 128-wide tiles)
  dq:       per (query block of BM = 32 rows, b, h, r): its 3 key tiles of 32; also writes Delta = rowsum(dO * O) for dkv
  dkv:      per (key block of W, b, h): the query blocks n0 and n0+W of every r, dK / dV in registers (no atomics)
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q1, Q2, K, V, O, L, s1b, s1h, s1t, s2b, s2h, s2t, skb, skh, skt, svb, svh, svt, sob, soh, sor, sot, T, H, R, scale,
         W: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0); pb = tl.program_id(1)
    b = pb // (H * R); h = (pb // R) % H; r = pb % R
    m0 = pm * W
    offs_m = m0 + tl.arange(0, W); offs_d = tl.arange(0, D)
    mq = offs_m[:, None] < T
    if r == 0:
        q = tl.load(Q1 + b * s1b + h * s1h + offs_m[:, None] * s1t + offs_d[None, :], mask=mq, other=0.)
    else:
        q = tl.load(Q2 + b * s2b + h * s2h + offs_m[:, None] * s2t + offs_d[None, :], mask=mq, other=0.)
    mi = tl.full([W], -float("inf"), tl.float32); li = tl.zeros([W], tl.float32); acc = tl.zeros([W, D], tl.float32)
    for j in tl.static_range(2):
        n0 = m0 - W + j * W
        offs_n = n0 + tl.arange(0, W)
        kv_ok = (offs_n >= 0) & (offs_n < T)
        k = tl.load(K + b * skb + h * skh + offs_n[:, None] * skt + offs_d[None, :], mask=kv_ok[:, None], other=0.)
        v = tl.load(V + b * svb + h * svh + offs_n[:, None] * svt + offs_d[None, :], mask=kv_ok[:, None], other=0.)
        s = tl.dot(q, tl.trans(k)) * scale
        ok = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] - offs_n[None, :] < W) & kv_ok[None, :]
        s = tl.where(ok, s, -float("inf"))
        mn = tl.maximum(mi, tl.max(s, 1))
        ms = tl.where(mn == -float("inf"), 0., mn)            # a row with no visible key yet (first key block): no NaN
        p = tl.exp(s - ms[:, None])
        alpha = tl.exp(mi - ms)
        li = li * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        mi = mn
    o = acc / li[:, None]
    tl.store(O + b * sob + h * soh + r * sor + offs_m[:, None] * sot + offs_d[None, :], o.to(O.dtype.element_ty), mask=mq)
    tl.store(L + pb * T + offs_m, mi + tl.log(li), mask=offs_m < T)


@triton.jit
def _bwd_dq(Q1, Q2, K, V, O, DO, L, DL, DQ1, DQ2, s1b, s1h, s1t, s2b, s2h, s2t, skb, skh, skt, svb, svh, svt,
            sob, soh, sor, sot, sgb, sgh, sgr, sgt, d1b, d1h, d1t, d2b, d2h, d2t, T, H, R, scale,
            W: tl.constexpr, D: tl.constexpr, BM: tl.constexpr):
    # BM query rows; their keys span [m0 - W + 1, m0 + BM - 1]: (W + BM) / BM tiles of BM keys starting at m0 - W
    pm = tl.program_id(0); pb = tl.program_id(1)
    b = pb // (H * R); h = (pb // R) % H; r = pb % R
    m0 = pm * BM
    offs_m = m0 + tl.arange(0, BM); offs_d = tl.arange(0, D)
    mq = offs_m < T
    if r == 0:
        q = tl.load(Q1 + b * s1b + h * s1h + offs_m[:, None] * s1t + offs_d[None, :], mask=mq[:, None], other=0.)
    else:
        q = tl.load(Q2 + b * s2b + h * s2h + offs_m[:, None] * s2t + offs_d[None, :], mask=mq[:, None], other=0.)
    oo = b * sob + h * soh + r * sor + offs_m[:, None] * sot + offs_d[None, :]
    go = b * sgb + h * sgh + r * sgr + offs_m[:, None] * sgt + offs_d[None, :]
    do = tl.load(DO + go, mask=mq[:, None], other=0.)
    o = tl.load(O + oo, mask=mq[:, None], other=0.)
    dl = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)       # Delta = rowsum(dO * O), fp32
    tl.store(DL + pb * T + offs_m, dl, mask=mq)
    lse = tl.load(L + pb * T + offs_m, mask=mq, other=0.)
    dq = tl.zeros([BM, D], tl.float32)
    for j in tl.static_range((W + BM) // BM):
        n0 = m0 - W + j * BM
        offs_n = n0 + tl.arange(0, BM)
        kv_ok = (offs_n >= 0) & (offs_n < T)
        k = tl.load(K + b * skb + h * skh + offs_n[:, None] * skt + offs_d[None, :], mask=kv_ok[:, None], other=0.)
        v = tl.load(V + b * svb + h * svh + offs_n[:, None] * svt + offs_d[None, :], mask=kv_ok[:, None], other=0.)
        s = tl.dot(q, tl.trans(k)) * scale
        ok = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] - offs_n[None, :] < W) & kv_ok[None, :]
        p = tl.where(ok, tl.exp(s - lse[:, None]), 0.)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
    dq = dq * scale
    if r == 0:
        tl.store(DQ1 + b * d1b + h * d1h + offs_m[:, None] * d1t + offs_d[None, :], dq.to(DQ1.dtype.element_ty), mask=mq[:, None])
    else:
        tl.store(DQ2 + b * d2b + h * d2h + offs_m[:, None] * d2t + offs_d[None, :], dq.to(DQ2.dtype.element_ty), mask=mq[:, None])


@triton.jit
def _bwd_dkv(Q1, Q2, K, V, DO, L, DL, DK, DV, s1b, s1h, s1t, s2b, s2h, s2t, skb, skh, skt, svb, svh, svt,
             sgb, sgh, sgr, sgt, sdb, sdh, sdt, T, H, R, scale, W: tl.constexpr, D: tl.constexpr, RC: tl.constexpr):
    pn = tl.program_id(0); pb = tl.program_id(1)          # pb over B * H
    b = pb // H; h = pb % H
    n0 = pn * W
    offs_n = n0 + tl.arange(0, W); offs_d = tl.arange(0, D)
    kv_ok = offs_n < T
    k = tl.load(K + b * skb + h * skh + offs_n[:, None] * skt + offs_d[None, :], mask=kv_ok[:, None], other=0.)
    v = tl.load(V + b * svb + h * svh + offs_n[:, None] * svt + offs_d[None, :], mask=kv_ok[:, None], other=0.)
    dk = tl.zeros([W, D], tl.float32); dv = tl.zeros([W, D], tl.float32)
    for r in tl.static_range(RC):
        lb = (b * H + h) * R + r
        for j in tl.static_range(2):
            m0 = n0 + j * W
            offs_m = m0 + tl.arange(0, W)
            mq = offs_m < T
            if r == 0:
                q = tl.load(Q1 + b * s1b + h * s1h + offs_m[:, None] * s1t + offs_d[None, :], mask=mq[:, None], other=0.)
            else:
                q = tl.load(Q2 + b * s2b + h * s2h + offs_m[:, None] * s2t + offs_d[None, :], mask=mq[:, None], other=0.)
            do = tl.load(DO + b * sgb + h * sgh + r * sgr + offs_m[:, None] * sgt + offs_d[None, :], mask=mq[:, None], other=0.)
            lse = tl.load(L + lb * T + offs_m, mask=mq, other=0.)
            dl = tl.load(DL + lb * T + offs_m, mask=mq, other=0.)
            s = tl.dot(q, tl.trans(k)) * scale                 # [W(m), W(n)]
            ok = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] - offs_n[None, :] < W) & mq[:, None] & kv_ok[None, :]
            p = tl.where(ok, tl.exp(s - lse[:, None]), 0.)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - dl[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    go = b * sdb + h * sdh + offs_n[:, None] * sdt + offs_d[None, :]
    tl.store(DK + go, (dk * scale).to(DK.dtype.element_ty), mask=kv_ok[:, None])
    tl.store(DV + go, dv.to(DV.dtype.element_ty), mask=kv_ok[:, None])


def _s3(x):
    return x.stride(0), x.stride(1), x.stride(2)


class SWin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q1, q2, k, v, W):
        R = 1 if q2 is None else 2
        q2_ = q1 if q2 is None else q2
        assert q1.stride(-1) == 1 and q2_.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
        B, H, T, D = q1.shape
        o = torch.empty(B, R, T, H, D, device=q1.device, dtype=q1.dtype).permute(0, 3, 1, 2, 4)   # (B,H,R,T,D) view: o[:, :, r].transpose(1, 2) is contiguous
        lse = torch.empty(B * H * R, T, device=q1.device, dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        _fwd[(triton.cdiv(T, W), B * H * R)](q1, q2_, k, v, o, lse, *_s3(q1), *_s3(q2_), *_s3(k), *_s3(v),
                                            o.stride(0), o.stride(1), o.stride(2), o.stride(3), T, H, R, scale,
                                            W=W, D=D, num_warps=4, num_stages=1)
        ctx.save_for_backward(q1, q2_, k, v, o, lse)
        ctx.W, ctx.R = W, R
        return o

    @staticmethod
    def backward(ctx, do):
        q1, q2, k, v, o, lse = ctx.saved_tensors
        W, R = ctx.W, ctx.R
        B, H, T, D = q1.shape
        if do.stride(-1) != 1:
            do = do.contiguous()
        dl = torch.empty(B * H * R, T, device=q1.device, dtype=torch.float32)
        # gradients in (B, T, H, D) order, viewed (B, H, T, D): the producers' transpose / reshape backward become free views
        _g = lambda: torch.empty(B, T, H, D, device=q1.device, dtype=q1.dtype).transpose(1, 2)
        dq1 = _g(); dq2 = _g() if R == 2 else dq1
        dk = _g(); dv = _g()
        q1c, q2c = q1, (q2 if R == 2 else q1)
        scale = 1.0 / math.sqrt(D)
        BMQ = 32
        _bwd_dq[(triton.cdiv(T, BMQ), B * H * R)](q1c, q2c, k, v, o, do, lse, dl, dq1, dq2, *_s3(q1c), *_s3(q2c), *_s3(k), *_s3(v),
                                                 o.stride(0), o.stride(1), o.stride(2), o.stride(3),
                                                 do.stride(0), do.stride(1), do.stride(2), do.stride(3), *_s3(dq1), *_s3(dq2), T, H, R, scale,
                                                 W=W, D=D, BM=BMQ, num_warps=4, num_stages=1)
        _bwd_dkv[(triton.cdiv(T, W), B * H)](q1c, q2c, k, v, do, lse, dl, dk, dv, *_s3(q1c), *_s3(q2c), *_s3(k), *_s3(v),
                                            do.stride(0), do.stride(1), do.stride(2), do.stride(3), *_s3(dk), T, H, R, scale,
                                            W=W, D=D, RC=R, num_warps=8, num_stages=1)
        return dq1, (dq2 if R == 2 else None), dk, dv, None


def swin(q1, q2, k, v, W=64):
    """q1, q2 (B,H,T,D) (q2 may be None), k / v (B,H,T,D), bf16, unit last stride: sliding-window causal attention,
    query t sees t-W+1..t.  Returns (B,H,R,T,D)."""
    return SWin.apply(q1, q2, k, v, W)


# ---- torch.library custom op (gqa57a): opaque to inductor but NO graph break inside a compiled block, so the neighbours
# (rope, transposes, the output projection) stay fused.  R = 2 only (sh51: kv_nq 2).
def _fwd_impl(q1, q2, k, v, W):
    B, H, T, D = q1.shape
    o = torch.empty(B, 2, T, H, D, device=q1.device, dtype=q1.dtype).permute(0, 3, 1, 2, 4)
    lse = torch.empty(B * H * 2, T, device=q1.device, dtype=torch.float32)
    _fwd[(triton.cdiv(T, W), B * H * 2)](q1, q2, k, v, o, lse, *_s3(q1), *_s3(q2), *_s3(k), *_s3(v),
                                        o.stride(0), o.stride(1), o.stride(2), o.stride(3), T, H, 2, 1.0 / math.sqrt(D),
                                        W=W, D=D, num_warps=4, num_stages=1)
    return o, lse


def _u(x):                      # the kernels need a unit last stride
    return x if x.stride(-1) == 1 else x.contiguous()


@torch.library.custom_op("swin::fwd", mutates_args=())
def swin_fwd_op(q1: torch.Tensor, q2: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _fwd_impl(_u(q1), _u(q2), _u(k), _u(v), W)


@swin_fwd_op.register_fake
def _(q1, q2, k, v, W):
    B, H, T, D = q1.shape
    return (q1.new_empty(B, 2, T, H, D).permute(0, 3, 1, 2, 4), q1.new_empty(B * H * 2, T, dtype=torch.float32))


@torch.library.custom_op("swin::bwd", mutates_args=())
def swin_bwd_op(q1: torch.Tensor, q2: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor,
                do: torch.Tensor, W: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q1, q2, k, v, do = _u(q1), _u(q2), _u(k), _u(v), _u(do)
    B, H, T, D = q1.shape
    dl = torch.empty(B * H * 2, T, device=q1.device, dtype=torch.float32)
    _g = lambda: torch.empty(B, T, H, D, device=q1.device, dtype=q1.dtype).transpose(1, 2)
    dq1, dq2, dk, dv = _g(), _g(), _g(), _g()
    scale = 1.0 / math.sqrt(D); BMQ = 32
    _bwd_dq[(triton.cdiv(T, BMQ), B * H * 2)](q1, q2, k, v, o, do, lse, dl, dq1, dq2, *_s3(q1), *_s3(q2), *_s3(k), *_s3(v),
                                             o.stride(0), o.stride(1), o.stride(2), o.stride(3),
                                             do.stride(0), do.stride(1), do.stride(2), do.stride(3), *_s3(dq1), *_s3(dq2), T, H, 2, scale,
                                             W=W, D=D, BM=BMQ, num_warps=4, num_stages=1)
    _bwd_dkv[(triton.cdiv(T, W), B * H)](q1, q2, k, v, do, lse, dl, dk, dv, *_s3(q1), *_s3(q2), *_s3(k), *_s3(v),
                                        do.stride(0), do.stride(1), do.stride(2), do.stride(3), *_s3(dk), T, H, 2, scale,
                                        W=W, D=D, RC=2, num_warps=8, num_stages=1)
    return dq1, dq2, dk, dv


@swin_bwd_op.register_fake
def _(q1, q2, k, v, o, lse, do, W):
    B, H, T, D = q1.shape
    _g = lambda: q1.new_empty(B, T, H, D).transpose(1, 2)
    return _g(), _g(), _g(), _g()


def _setup(ctx, inputs, output):
    q1, q2, k, v, W = inputs
    o, lse = output
    ctx.save_for_backward(q1, q2, k, v, o, lse)
    ctx.W = W


def _backward(ctx, do, dlse):
    q1, q2, k, v, o, lse = ctx.saved_tensors
    dq1, dq2, dk, dv = swin_bwd_op(q1, q2, k, v, o, lse, do, ctx.W)
    return dq1, dq2, dk, dv, None


swin_fwd_op.register_autograd(_backward, setup_context=_setup)


def swin2(q1, q2, k, v, W=64):
    """Custom-op version for 2 query sets (traceable by torch.compile without a graph break).  Returns (B,H,2,T,D)."""
    return swin_fwd_op(q1, q2, k, v, W)[0]
