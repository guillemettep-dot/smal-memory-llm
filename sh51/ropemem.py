"""sh44 (asked 21 Nov 2026: "run the new run ... the one with rope"): ROTARY position for the shared memories.

No added position code.  A copy of the first `dr` dimensions of every stored key is ROTATED by its write time, pair by
pair, each pair at its own wavelength (geometric from wmin to wmax tokens), and blended into the row by the same scan
that blends the key (it rides along as extra value channels: row <- (1 - g) row + g new at the same hard address).
A row that received several writes therefore holds each of them at its own angle.

A reader at position t, per (head, read query), emits a distance d and a relative tolerance sigma.  Its `dr` extra
query dimensions are rotated by the angle of t - d.  For one pair of wavelength w the match with a write made at tau is
    |k||q| cos(content angle + 2 pi (t - tau - d) / w)
so over many wavelengths the pairs agree only where t - tau = d: the row lines up at each of its write distances,
weighted by how much of the row that write still holds, and ONLY where the content agrees too (it is a product, not an
added term).  The tolerance damps pair w by exp(-1/2 (2 pi sigma (1 + d) / w)^2) -- exactly what averaging the match
over a Gaussian spread of distances with standard deviation sigma (1 + d) gives -- so a far request leans on the long
wavelengths (fuzzy) and a near one keeps the short ones (precise).

The unrotated key is untouched: the write address and the plain content match are those of sh42."""
import math
import torch

TWO_PI = 2.0 * math.pi


def wavelengths(P, wmin, wmax, sfrom=0.0, smul=1.0, device=None):
    """(P,) fp32, geometric from wmin to wmax tokens.
    gqa53 (19 Dec 2026, sh49: the pairs of 1,000-8,000 tokens turn 60-330 degrees over 1,024 tokens and the needle read
    3% there; stretching the long pairs only, at inference, gave 40% for +0.011 nats of text loss; user: "Yea, switch
    the code"): every pair whose wavelength is >= sfrom tokens is multiplied by smul.  sfrom <= 0 or smul == 1: the
    plain ladder, bit for bit."""
    if P == 1:
        w = torch.tensor([float(wmin)], device=device)
    else:
        w = float(wmin) * (float(wmax) / float(wmin)) ** (torch.arange(P, device=device, dtype=torch.float32) / (P - 1))
    if float(sfrom) > 0.0 and float(smul) != 1.0:
        w = torch.where(w >= float(sfrom), w * float(smul), w)
    return w


def rot(x, ang):
    """Rotate the pairs (x[..., 2i], x[..., 2i+1]) by ang[..., i].  x (..., 2P) fp32, ang broadcastable to (..., P)."""
    P = x.shape[-1] // 2
    xr = x.reshape(*x.shape[:-1], P, 2)
    c, s = torch.cos(ang), torch.sin(ang)
    a, b = xr[..., 0], xr[..., 1]
    return torch.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)


def rot_key(k, wl):
    """k (B,T,H,2P) fp32: the key part written at t = 0..T-1.  Rotated by 2 pi t / w."""
    T = k.shape[1]
    t = torch.arange(T, device=k.device, dtype=torch.float32)
    return rot(k, (TWO_PI * t[:, None] / wl[None, :])[None, :, None, :])


def rot_query(q, d, sigma, wl):
    """q (B,T,H,NQ,2P) fp32: the query part of the reader at t = 0..T-1.  d, sigma (B,T,H,NQ) fp32 (tokens; relative).
    Rotated by 2 pi (t - d) / w and damped by exp(-1/2 (2 pi sigma (1 + d) / w)^2)."""
    T = q.shape[1]
    t = torch.arange(T, device=q.device, dtype=torch.float32)[None, :, None, None]
    iw = (TWO_PI / wl)                                                   # (P,)
    ang = (t - d)[..., None] * iw
    damp = torch.exp(-0.5 * ((sigma * (1.0 + d))[..., None] * iw) ** 2)   # (B,T,H,NQ,P)
    y = rot(q, ang)
    return (y.reshape(*y.shape[:-1], -1, 2) * damp[..., None]).reshape(y.shape)


# the request: raw (..., 2) -> distance in tokens, relative tolerance
D_HALF = 4.25                   # log(1 + d) = D_HALF (1 + tanh(raw / D_HALF)) in (0, 8.5): d in (0, ~4900) tokens
S_MID, S_HALF = math.log(0.05), 2.0     # log sigma = S_MID + S_HALF tanh(raw / S_HALF): sigma in (0.0068, 0.37), 0.05 at raw 0


def request(raw):
    m = D_HALF * (1.0 + torch.tanh(raw[..., 0] / D_HALF))
    d = torch.expm1(m)
    sigma = torch.exp(S_MID + S_HALF * torch.tanh(raw[..., 1] / S_HALF))
    return d, sigma, m


def raw_for_distance(d0):
    """The raw value whose requested distance is d0 (tensor, tokens, 0 < d0 < ~4900)."""
    m = torch.log1p(d0)
    return D_HALF * torch.atanh((m / D_HALF - 1.0).clamp(-0.999999, 0.999999))
