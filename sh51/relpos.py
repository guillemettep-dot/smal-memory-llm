"""sh43 (asked 19-20 Nov 2026): RELATIVE position for the shared memories.  The user's idea ("for each new token written
to a row there is a new set of numbers ... take the relative distance minus the distance the model put in ... if one
lands close, you make its similarity boost"), with the three changes agreed on 19 Nov: the write time is stored as an
exact integer (not digits), the reader asks for a LOG-distance with a tolerance and a strength (smooth, precise close
by, fuzzy far away), and each row keeps only its last K write times.

STORAGE (no gradient, nothing learned).  The scan already records which row every token wrote (the hard address).
For the pre-write snapshot at t = jG every row gets
    tau[i]   the times of its K most recent writes with gate > gmin, most recent first (-1 = none), and
    logc[i]  the log of the share of the row's CONTENT that write still holds at the snapshot:
             log g_e + sum over every later write e' to the same row (any gate) of log(1 - g_e'), because a write is
             row <- (1 - g) row + g new, MINUS the log of the row's occupancy 1 - prod(1 - g) (the read normalises
             the key, so a faintly written row counts in full).  A stamp whose content was overwritten fades with it.
             Measured on sh42 at update 10,000: the encoder memory writes with gates of ~0.08 (0.3% above 0.5), the
             main memory with 39% above 0.5 -- hence the relative share and the low default threshold.

READ.  A reader token at position t, per (head, read query), emits a log-distance mu, a precision p and a strength s.
    boost[row] = s * max_i exp(logc[i] - p/2 (log(t - tau[i]) - mu)^2)
is ADDED to the row's read logit before the softmax.  The keys and the queries are untouched.  s starts at exactly 0
(zero weight and bias), so the model is the no-position model bitwise at step 0 / at a switch.

Two implementations of the same function: plain torch (rel_boost_ref, autograd; _boost_parts, the K loop used on CPU)
and two CUDA kernels (rel_fwd / rel_bwd).  test_rel.py checks them against each other and against a naive loop."""
import math
import os
import torch

_BIG = 1.0e4      # log-distance of a missing stamp: exp(-p/2 * 1e8) == 0 exactly in fp32, and (l - mu) stays finite


def rel_stamps(am, g, G, N, K, gmin=0.05):
    """am (B,T,H) integer: the row written at step t.  g (B,T,H): the gate that write used.
    Returns tau (B,NB,H,N,K) int32 and logc (B,NB,H,N,K) float32 for the PRE-write snapshots at t = 0, G, 2G, ..."""
    B, T, H = am.shape
    NB = (T + G - 1) // G
    dev = am.device
    with torch.no_grad():
        row = am.long().transpose(1, 2)                                   # (B,H,T)
        gf = g.detach().float().transpose(1, 2).clamp(0.0, 1.0 - 1e-6)    # (B,H,T)
        t = torch.arange(T, device=dev)
        skey, order = torch.sort(row * T + t, dim=-1)                     # events ordered by (row, time); keys are unique
        srow = torch.div(skey, T, rounding_mode="floor")
        st = skey - srow * T                                              # (B,H,T) time of each sorted event
        sg = gf.gather(-1, order)
        S = torch.cumsum(torch.log1p(-sg.double()), -1)                   # inclusive; differences WITHIN a row are used
        valid = sg > gmin
        vr = torch.cumsum(valid.long(), -1)                               # inclusive count of valid events
        ar = torch.arange(T, device=dev).expand(B, H, T)
        posv = torch.zeros(B, H, T + 1, dtype=torch.long, device=dev)     # sorted position of the valid event of rank r >= 1
        posv.scatter_(-1, torch.where(valid, vr, torch.zeros_like(vr)), ar)   # slot 0 collects the invalid ones, never read
        # events of row n before t = jG
        cnt = torch.zeros(B, H, N * NB, dtype=torch.long, device=dev)
        cnt.scatter_add_(-1, srow * NB + torch.div(st, G, rounding_mode="floor"), torch.ones_like(srow))
        cnt = cnt.view(B, H, N, NB)
        c = torch.cumsum(cnt, -1) - cnt                                   # exclusive over blocks: events with t < jG
        tot = cnt.sum(-1)                                                 # (B,H,N)
        start = torch.cumsum(tot, -1) - tot                               # sorted position of the row's first event
        has = c > 0
        el = (start.unsqueeze(-1) + c - 1).clamp_min(0)                   # the row's last event before jG
        flat = lambda z: z.reshape(B, H, N * NB)
        V = vr.gather(-1, flat(el)).view(B, H, N, NB)                     # valid events up to and including it
        V0 = torch.where(start > 0, vr.gather(-1, (start - 1).clamp_min(0)), torch.zeros_like(start))   # in earlier rows
        S_last = S.gather(-1, flat(el)).view(B, H, N, NB)
        # the row's occupancy at the snapshot, 1 - prod(1 - g) over ALL its writes so far: the shares are reported
        # RELATIVE to it, because the read normalises the key (a faintly written row is read at full strength)
        S_pre = torch.where(start > 0, S.gather(-1, (start - 1).clamp_min(0)), torch.zeros(B, H, N, dtype=S.dtype, device=dev))   # (B,H,N)
        logo = torch.log((-torch.expm1(S_last - S_pre.unsqueeze(-1))).clamp_min(1e-12))                        # (B,H,N,NB)
        taus, logcs = [], []
        for i in range(K):
            r = V - i
            ok = has & (r > V0.unsqueeze(-1))
            e = posv.gather(-1, flat(torch.where(ok, r, torch.zeros_like(r))))            # (B,H,N*NB)
            tv = st.gather(-1, e).view(B, H, N, NB)
            lc = (torch.log(sg.gather(-1, e).double()) + (flat(S_last) - S.gather(-1, e))).view(B, H, N, NB) - logo
            taus.append(torch.where(ok, tv, torch.full_like(tv, -1)))
            logcs.append(torch.where(ok, lc, torch.zeros_like(lc)))
        tau = torch.stack(taus, -1).permute(0, 3, 1, 2, 4).contiguous().to(torch.int32)    # (B,NB,H,N,K)
        logc = torch.stack(logcs, -1).permute(0, 3, 1, 2, 4).contiguous().to(torch.float32)
    return tau, logc


def rel_stamps_naive(am, g, G, N, K, gmin=0.05):
    """The definition, as a loop.  Tests only."""
    B, T, H = am.shape
    NB = (T + G - 1) // G
    tau = torch.full((B, NB, H, N, K), -1, dtype=torch.int32)
    logc = torch.zeros(B, NB, H, N, K, dtype=torch.float32)
    gc = g.detach().float().clamp(0.0, 1.0 - 1e-6)        # the same fp32 clamp as rel_stamps (1 - 1e-6 is not a float32)
    for b in range(B):
        for h in range(H):
            ev = [[] for _ in range(N)]                     # per row: [time, log share] of the stamped writes, oldest first
            lfree = [0.0] * N                               # per row: log prod(1 - g) over all its writes = log(1 - occupancy)
            for t in range(T):
                if t % G == 0:
                    j = t // G
                    for n in range(N):
                        for i, (tt, lc) in enumerate(reversed(ev[n][-K:])):
                            tau[b, j, h, n, i] = tt
                            logc[b, j, h, n, i] = lc - math.log(max(-math.expm1(lfree[n]), 1e-12))
                n = int(am[b, t, h])
                gg = float(gc[b, t, h])
                for x in ev[n]:
                    x[1] += math.log1p(-gg)
                lfree[n] += math.log1p(-gg)
                if gg > gmin:
                    ev[n].append([t, math.log(gg)])
    return tau, logc


def _tpos(NB, G, NQ, device, dtype=torch.float32):
    """(NB, G*NQ): the absolute position of the reader token behind read column m = g*NQ + q of block j."""
    j = torch.arange(NB, device=device)[:, None] * G
    gi = torch.arange(G, device=device).repeat_interleave(NQ)[None, :]
    return (j + gi).to(dtype)


def rel_boost_ref(mu, p, s, tau, logc, G, NQ):
    """Plain autograd version.  mu, p, s (B,NB,H,M) with M = G*NQ; tau, logc (B,NB,H,N,K).  Returns (B,NB,H,M,N)."""
    NB = mu.shape[1]
    tp = _tpos(NB, G, NQ, mu.device, mu.dtype)[None, :, None, :, None, None]        # (1,NB,1,M,1,1)
    tv = tau[:, :, :, None, :, :]                                                   # (B,NB,H,1,N,K)
    l = torch.log((tp - tv.to(mu.dtype)).clamp_min(1.0))
    d = l - mu[..., None, None]
    e = -0.5 * p[..., None, None] * d * d + logc[:, :, :, None, :, :].to(mu.dtype)
    e = e.masked_fill(tv < 0, float("-inf"))
    best = e.max(-1).values
    return s[..., None] * torch.exp(best)


def _boost_parts(mu, p, tau, logc, G, NQ):
    """(shape, d_best), each (B,NB,H,M,N) fp32: shape = max_i exp(logc_i - p/2 d_i^2), d_best = the winning log(t - tau) - mu.
    A K loop, so nothing of size (.., N, K) is ever materialised.  No autograd (called inside a Function)."""
    NB = mu.shape[1]
    tp = _tpos(NB, G, NQ, mu.device)[None, :, None, :, None]                        # (1,NB,1,M,1)
    mu_, p_ = mu[..., None], (-0.5 * p)[..., None]
    best = bd = None
    for i in range(tau.shape[-1]):
        tv = tau[..., i][:, :, :, None, :]                                          # (B,NB,H,1,N)
        d = torch.log((tp - tv.float()).clamp_min(1.0)) - mu_
        e = p_ * d * d + logc[..., i][:, :, :, None, :]
        e = e.masked_fill(tv < 0, float("-inf"))
        if best is None:
            best, bd = e, d
        else:
            up = e > best
            best = torch.where(up, e, best)
            bd = torch.where(up, d, bd)
    return torch.exp(best), bd


_SRC = r"""
#define NEGINF (-__int_as_float(0x7f800000))
extern "C" __global__ void rel_fwd(float* lg, const float* mu, const float* pr, const float* s, const int* tau, const float* logc,
                                   int B, int NB, int H, int M, int N, int K, int G, int NQ)
{
    long long total = (long long)B * NB * H * M * N;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int n = (int)(idx % N); long long r = idx / N;          // r = (b, j, h, m)
    float sv = s[r];
    if (sv == 0.0f) return;                                  // strength 0: the logit is left bitwise untouched
    int m = (int)(r % M); long long r2 = r / M;              // r2 = (b, j, h)
    int j = (int)((r2 / H) % NB);
    float t = (float)(j * G + m / NQ);
    const int* tp = tau + (r2 * N + n) * K;
    const float* cp = logc + (r2 * N + n) * K;
    float muv = mu[r], hp = -0.5f * pr[r];
    float best = NEGINF;
    for (int i = 0; i < K; i++) {
        int tv = tp[i];
        if (tv < 0) continue;
        float d = logf(fmaxf(t - (float)tv, 1.0f)) - muv;
        float e = hp * d * d + cp[i];
        if (e > best) best = e;
    }
    if (best > NEGINF) lg[idx] += sv * expf(best);
}

extern "C" __global__ void rel_bwd(const float* dl, const float* mu, const float* pr, const float* s, const int* tau, const float* logc,
                                   float* ds, float* dmu, float* dp, int B, int NB, int H, int M, int N, int K, int G, int NQ)
{
    long long R = (long long)B * NB * H * M;
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    int m = (int)(r % M); long long r2 = r / M;
    int j = (int)((r2 / H) % NB);
    float t = (float)(j * G + m / NQ);
    float muv = mu[r], pv = pr[r], sv = s[r], hp = -0.5f * pv;
    const float* dlp = dl + r * N;
    const int* tp = tau + r2 * N * K;
    const float* cp = logc + r2 * N * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int n = 0; n < N; n++) {
        float best = NEGINF, bd = 0.0f;
        for (int i = 0; i < K; i++) {
            int tv = tp[n * K + i];
            if (tv < 0) continue;
            float d = logf(fmaxf(t - (float)tv, 1.0f)) - muv;
            float e = hp * d * d + cp[n * K + i];
            if (e > best) { best = e; bd = d; }
        }
        if (best > NEGINF) {
            float w = dlp[n] * expf(best);
            a0 += w; a1 += w * bd; a2 += w * bd * bd;
        }
    }
    ds[r] = a0; dmu[r] = sv * pv * a1; dp[r] = -0.5f * sv * a2;
}
"""
_kern = None


def _kernels():
    global _kern
    if _kern is None:
        if "CUDA_HOME" not in os.environ:
            import nvidia
            for _d in ("cu13", "cuda_runtime"):
                _cu = os.path.join(list(nvidia.__path__)[0], _d)
                if os.path.isdir(os.path.join(_cu, "include")):
                    os.environ["CUDA_HOME"] = _cu
                    break
        _kern = {n: torch.cuda._compile_kernel(_SRC, n) for n in ("rel_fwd", "rel_bwd")}
    return _kern


def _use_cuda(x):
    return x.is_cuda and os.environ.get("REL_CUDA", "1") == "1"


def add_boost_(lg, mu, p, s, tau, logc, G, NQ):
    """lg (B,NB,H,M,N) fp32 contiguous, modified IN PLACE: lg += s * shape."""
    B, NB, H, M, N = lg.shape
    K = tau.shape[-1]
    if _use_cuda(lg):
        tot = B * NB * H * M * N
        _kernels()["rel_fwd"](grid=((tot + 255) // 256, 1, 1), block=(256, 1, 1),
                              args=[lg, mu.contiguous(), p.contiguous(), s.contiguous(), tau, logc, B, NB, H, M, N, K, G, NQ])
    else:
        sh, _ = _boost_parts(mu, p, tau, logc, G, NQ)
        lg += s[..., None] * sh
    return lg


def boost_grads(dl, mu, p, s, tau, logc, G, NQ):
    """dl (B,NB,H,M,N) fp32 = d loss / d logit.  Returns (ds, dmu, dp), each (B,NB,H,M)."""
    B, NB, H, M, N = dl.shape
    K = tau.shape[-1]
    if _use_cuda(dl):
        ds, dmu, dp = torch.empty_like(mu), torch.empty_like(mu), torch.empty_like(mu)
        R = B * NB * H * M
        _kernels()["rel_bwd"](grid=((R + 127) // 128, 1, 1), block=(128, 1, 1),
                              args=[dl.contiguous(), mu.contiguous(), p.contiguous(), s.contiguous(), tau, logc, ds, dmu, dp,
                                    B, NB, H, M, N, K, G, NQ])
        return ds, dmu, dp
    sh, bd = _boost_parts(mu, p, tau, logc, G, NQ)
    w = dl * sh
    return w.sum(-1), s * p * (w * bd).sum(-1), -0.5 * s * (w * bd * bd).sum(-1)


class ReadSoftmaxRel(torch.autograd.Function):
    """memlm_sh._ReadSoftmax with the relative-position boost added to the logits:
    att = softmax(mask(sc * kscale * tscale + s * shape)) * any_valid, returned in sc.dtype.
    Saves the bf16 scores and the small per-token / per-row tensors only; the boost is recomputed in the backward."""
    @staticmethod
    def forward(ctx, sc, kscale, tscale, valid, mu, p, s, tau, logc, G, NQ):
        has_t = tscale is not None
        mu, p, s = mu.float().contiguous(), p.float().contiguous(), s.float().contiguous()
        att = ReadSoftmaxRel._probs(sc, kscale, tscale, valid, mu, p, s, tau, logc, G, NQ).to(sc.dtype)
        ctx.save_for_backward(sc, kscale, tscale if has_t else kscale.new_empty(0), valid, mu, p, s, tau, logc)
        ctx.has_t, ctx.G, ctx.NQ = has_t, int(G), int(NQ)
        return att

    @staticmethod
    def _probs(sc, kscale, tscale, valid, mu, p, s, tau, logc, G, NQ):
        lg = sc.float() * kscale
        if tscale is not None:
            lg = lg * tscale
        lg = add_boost_(lg.contiguous(), mu, p, s, tau, logc, G, NQ)
        lg = lg.masked_fill(~valid, -1e30)
        return torch.softmax(lg, -1) * valid.any(-1, keepdim=True).to(lg.dtype)

    @staticmethod
    def backward(ctx, gatt):
        sc, kscale, tscale, valid, mu, p, s, tau, logc = ctx.saved_tensors
        ts = tscale if ctx.has_t else None
        a = ReadSoftmaxRel._probs(sc, kscale, ts, valid, mu, p, s, tau, logc, ctx.G, ctx.NQ)
        g = gatt.float()
        dl = a * (g - (g * a).sum(-1, keepdim=True))          # softmax adjoint; 0 where masked (a == 0)
        scf = sc.float()
        if ctx.has_t:
            dsc = (dl * kscale * ts).to(sc.dtype)
            dk = (dl * scf * ts).sum(-2, keepdim=True)
            dt = (dl * scf * kscale).sum(-1, keepdim=True)
        else:
            dsc = (dl * kscale).to(sc.dtype)
            dk = (dl * scf).sum(-2, keepdim=True)
            dt = None
        ds, dmu, dp = boost_grads(dl.contiguous(), mu, p, s, tau, logc, ctx.G, ctx.NQ)
        return dsc, dk, dt, None, dmu, dp, ds, None, None, None, None
