"""FUSEDCE: one-pass Triton cross-entropy over bf16 logits rows (forward) and one-pass in-place dlogits (backward).

Replaces the per-chunk  .float() copy -> log_softmax -> gather  (forward) and
log_softmax -> exp -> mul -> neg -> scatter_add -> copy  (backward) of train_sh._ChunkedCE: each logits row is read
once in the forward and read + written once in the backward.  Maths: fp32 online log-sum-exp per row; dlogits =
softmax * g - g at the target, cast to the logits dtype (bf16) in place -- the same quantity the old path wrote.
ignore_index = -100 rows give ce = 0 and zero gradient, as F.cross_entropy(reduction="none")."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd(L, TGT, CE, LSE, stride, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = L + row.to(tl.int64) * stride
    offs = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for off in range(0, V, BLOCK):
        idx = off + offs
        x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
        mn = tl.maximum(m, x)
        safe = tl.where(mn == float("-inf"), 0.0, mn)          # all-masked lane so far: avoid -inf - -inf
        s = s * tl.exp(m - safe) + tl.exp(x - safe)
        m = mn
    mx = tl.max(m, 0)
    tot = tl.sum(s * tl.exp(m - mx), 0)
    lse = mx + tl.log(tot)
    t = tl.load(TGT + row)
    valid = t != -100
    tc = tl.where(valid, t, 0)
    xt = tl.load(base + tc).to(tl.float32)
    tl.store(CE + row, tl.where(valid, lse - xt, 0.0))
    tl.store(LSE + row, lse)


@triton.jit
def _ce_bwd(L, TGT, LSE, G, stride, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = L + row.to(tl.int64) * stride
    offs = tl.arange(0, BLOCK)
    t = tl.load(TGT + row)
    g = tl.load(G + row).to(tl.float32)
    g = tl.where(t != -100, g, 0.0)
    lse = tl.load(LSE + row)
    for off in range(0, V, BLOCK):
        idx = off + offs
        msk = idx < V
        x = tl.load(base + idx, mask=msk, other=0.0).to(tl.float32)
        d = tl.exp(x - lse) * g
        d = tl.where(idx == t, d - g, d)
        tl.store(base + idx, d.to(L.dtype.element_ty), mask=msk)


def ce_forward(lg, tgt):
    """lg (N, V) contiguous logits (any float dtype), tgt (N,) int64 -> ce (N,) fp32, lse (N,) fp32."""
    N, V = lg.shape
    ce = torch.empty(N, device=lg.device, dtype=torch.float32)
    lse = torch.empty(N, device=lg.device, dtype=torch.float32)
    _ce_fwd[(N,)](lg, tgt, ce, lse, lg.stride(0), V, BLOCK=4096, num_warps=16)
    return ce, lse


def ce_backward_inplace(lg, tgt, lse, dce):
    """Overwrite lg with d(sum_i dce_i * ce_i)/d logits."""
    N, V = lg.shape
    _ce_bwd[(N,)](lg, tgt, lse, dce.contiguous(), lg.stride(0), V, BLOCK=4096, num_warps=16)
    return lg
