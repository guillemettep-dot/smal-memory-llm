# -*- coding: utf-8 -*-
"""memlm_sh -- ONE shared slot memory, written once, read by every layer at or above the writer.

The DeepSeek-V4.1-Flash idea (arXiv 2609.19969, 'Causal Encoder-Decoder') adapted to this model: there,
a 20-layer encoder is followed by a 20-layer decoder whose global KV is projected ONCE from the hidden
state of layer L/2 and reused by every decoder layer; all layers keep their own sliding window.  memlm_kv gives every one of the 12 layers
its own memory (2 heads x 96 slots x (64+64) each, 294,912 numbers in total) and runs 12 slot scans
in sequence, each occupying 2 of the GPU's 28 SMs.  Here the SAME total budget is spent on a single
memory with more slots per head, written by ONE layer and read by all layers above it:

    layers < sh_write    the 16-token window + MoE only (no long-range memory)
    layer  == sh_write   computes key / value / write gate from ITS input, runs the one slot scan
    layers >= sh_write   read the shared memory with their own queries (sh_nq per head)

WHY ONE WRITER, NOT ALL LAYERS: if every layer wrote into one memory, layer 0 at token t would read
what layer 11 wrote at token t-1 -- a recurrence across BOTH depth and time, which can only be
computed one token at a time, ~T x slower to train.  A single writer keeps the graph a plain DAG
(write once per sequence, every reader above it sees the state from earlier positions), which is
exactly what DeepSeek-V4.1 does with its encoder->decoder split.  It also keeps writes per slot sane:
12 writers would put ~12k writes per head into 192 slots, the regime where this project already
measured every soft-written row converging to the same blend.

Causality: the scan emits the state BEFORE token t's write at position t (see slotkern_kvt), so a
reader at t sees writes from positions < t only -- the same contract the per-layer memory had.

Built as a separate module (MEMLM_MOD=memlm_sh) so memlm_kv, and every checkpoint and battery that
depends on it, is untouched.
"""
import inspect
import math
import os as _os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

import memlm_kv as _K
import memlm_m5 as _M5
from slotkern_kv import scan_kv, ref_scan_kv
import relpos as _R
import ropemem as _RP
try:
    import poolkern as _PK
except Exception:
    _PK = None
# gqa51: custom CUDA pool kernels (scan, compact, reader fwd/bwd, address backward). POOL_CUDA=1 turns them on.
_POOL_CUDA = int(_os.environ.get("POOL_CUDA", "0"))
_PK2 = None
if _POOL_CUDA:
    import sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "poolcu2"))
    import poolk2 as _PK2
try:
    from slotkern_kvg import kv_scan_g
except Exception:          # no triton (CPU-only box): the reference handles any stride
    kv_scan_g = None
# KV_CUDA=1: the CUDA scan (slotkern_cuda.kv_scan_c) -- same contract, hard + detached address in CUDA, every other
# mode falls back to kv_scan_g inside it.  Imported OUTSIDE the try on purpose: a failure here must be loud, not a
# silent fall-back to the reference scan.
if _os.environ.get("KV_CUDA", "0") == "1":
    from slotkern_cuda import kv_scan_c as kv_scan_g
    print("memlm_sh: memory scan = CUDA (slotkern_cuda.kv_scan_c)", flush=True)
# gqa48 (3 Dec 2026), both need KV_CUDA=1 and change no parameter:
# KV_FC=1      the fast address chain + parallel address backward (slotkern_cuda_fc.kv_scan_c_fc) in place of kv_scan_c:
#              same rows, same snapshots, gradients to rounding.
# KV_SNAP16=1  bf16 snapshots and squared key norms straight from the scan kernels (slotkern_cuda_s16), wherever the
#              write is the hard / address-detached / binary-occupancy scan and nothing else touches the snapshots
#              (_s16 in SharedMixer.forward); every other configuration keeps the path below unchanged.
kv_scan16 = None
if _os.environ.get("KV_CUDA", "0") == "1" and _os.environ.get("KV_FC", "0") == "1":
    from slotkern_cuda_fc import kv_scan_c_fc as kv_scan_g
    print("memlm_sh: memory scan = CUDA fast chain (slotkern_cuda_fc.kv_scan_c_fc)", flush=True)
if _os.environ.get("KV_CUDA", "0") == "1" and _os.environ.get("KV_SNAP16", "0") == "1":
    from slotkern_cuda_s16 import kv_scan_c_s16 as kv_scan16
    print("memlm_sh: bf16 snapshots from the scan (slotkern_cuda_s16.kv_scan_c_s16)", flush=True)
    if _os.environ.get("KV_ADJ", "0") == "1":
        # KV_ADJ=1: the forward chain logs its scores and the address adjoint is one kernel (slotkern_cuda_adj);
        #           same rows and snapshots, gradients to float32 rounding.  (slotkern_cuda_gacc reads the same switch.)
        from slotkern_cuda_adj import kv_scan_c_s16a as kv_scan16
        print("memlm_sh: address adjoint kernel (slotkern_cuda_adj.kv_scan_c_s16a)", flush=True)
# KV_GACC=1 (needs KV_SNAP16=1): the readers of a memory hand the write their gradient FACTORS (through two zero slots
#              each) and the write sums them in one product per memory, instead of autograd adding one snapshot-size
#              gradient per reader (slotkern_cuda_gacc).  Same forward; the summed gradient is rounded to bf16 once.
kv_scan16g = None
if kv_scan16 is not None and _os.environ.get("KV_GACC", "0") == "1":
    from slotkern_cuda_gacc import kv_scan_c_s16g as kv_scan16g
    print("memlm_sh: one gradient product per memory for all its readers (slotkern_cuda_gacc.kv_scan_c_s16g)", flush=True)
# gqa49 (4 Dec 2026) KV_VREAD=1 (needs KV_SNAP16=1 and KV_GACC=1): the write hands its readers one bf16 ROW VERSION per
#              token (the written row's new content: an attention K/V cache's size) and, per copy time and row, which
#              version the row holds, instead of a full copy of the table every sh_stride tokens (slotkern_cuda_vr).
#              A reader scores its queries against all versions in one product per head and gathers the live columns of
#              its block.  Same scores / weights / reads to the rounding of one bf16 product; the backward is KV_GACC's.
# KV_VREAD=2   "copies only while they are read": the scan lays the copies out as before AND keeps the versions; the readers
#              use the copies in the forward exactly as before, but keep nothing of them for the backward (_ScoreC / _MixC
#              below lay their copy out again from the versions there), and the copies are dropped after the memory's
#              last reader.  Forward and backward are KV_GACC's bit for bit; between them only the versions exist.
kv_scan_vr = kv_scan_vc = None
if kv_scan16g is not None and _os.environ.get("KV_VREAD", "0") == "1":
    from slotkern_cuda_vr import kv_scan_c_vr as kv_scan_vr
    print("memlm_sh: version read, no laid-out copies of the table (slotkern_cuda_vr.kv_scan_c_vr)", flush=True)
if kv_scan16g is not None and _os.environ.get("KV_VREAD", "0") == "2":
    from slotkern_cuda_vr import kv_scan_c_vc as kv_scan_vc
    print("memlm_sh: copies of the table only while they are read; versions kept for the backward (slotkern_cuda_vr.kv_scan_c_vc)", flush=True)
# KV_FUSE=1    the projections that read a layer's input -- the window's k / q / v (+ the write's value / key / gate), the
#              extra window queries, the read queries -- are ONE product on the concatenated weight matrices instead of
#              up to three.  Same parameters, same outputs to the rounding of one matrix product.
# KV_ROPETAB=1 the rotation tables (cos / sin of position x frequency) are computed once per (length, width) in
#              MemLM.forward and handed to the layers through the memory dictionary; without it every fused kernel
#              recomputes pow / cos / sin for each element.  Same angles, same arithmetic per element.
# Both are module variables read at call time (a test flips them on one model).
_FUSE = _os.environ.get("KV_FUSE", "0") == "1"
_ROPETAB = _os.environ.get("KV_ROPETAB", "0") == "1"
# gqa57a KV_SWIN=1 (27 Dec 2026, "make it go faster"): the 64-token window by swin_triton.py (both query sets in one kernel,
# 2 key tiles per query block, fused dq / dkv backward) instead of two flex_attention calls.  Same maths, fp32 softmax.
_SWIN = _os.environ.get("KV_SWIN", "0") == "1"
if _SWIN:
    import swin_triton as _SWT
    print("memlm_sh: window attention by swin_triton (KV_SWIN=1)", flush=True)


_SWIN_OP = _os.environ.get("KV_SWIN_OP", "1") == "1"      # 1: torch.library custom op (no graph break); 0: compiler.disable


@torch.compiler.disable
def _swin_call_eager(q1, q2, k, v, W):
    return _SWT.swin(q1, q2, k, v, W)


def _swin_call(q1, q2, k, v, W):
    if _SWIN_OP and q2 is not None:
        return _SWT.swin2(q1, q2, k, v, W)
    return _swin_call_eager(q1, q2, k, v, W)
if _FUSE or _ROPETAB:
    print(f"memlm_sh: fused input projections {_FUSE}, cached rotation tables {_ROPETAB}", flush=True)
_TABS = {}


def _tab_window(T, half, device, base=10000.0):
    """memlm_kv._rope's cos / sin, (1, T, 1, half) float32, cached.  Called OUTSIDE compiled code."""
    key = ("w", int(T), int(half), float(base), str(device))
    tab = _TABS.get(key)
    if tab is None:
        freqs = torch.arange(half, device=device, dtype=torch.float32)
        inv = base ** (-freqs / half)
        t = torch.arange(T, device=device, dtype=torch.float32)
        ang = t[:, None] * inv[None, :]
        tab = (ang.cos()[None, :, None, :].contiguous(), ang.sin()[None, :, None, :].contiguous())
        _TABS[key] = tab
    return tab


def _tab_mem(T, P, wmin, wmax, device, sfrom=0.0, smul=1.0):
    """ropemem.rot_key's cos / sin of 2 pi t / wavelength, (1, T, 1, P) float32, cached.  Called OUTSIDE compiled code."""
    key = ("m", int(T), int(P), float(wmin), float(wmax), float(sfrom), float(smul), str(device))
    tab = _TABS.get(key)
    if tab is None:
        wl = _RP.wavelengths(P, wmin, wmax, sfrom, smul, device=device)
        t = torch.arange(T, device=device, dtype=torch.float32)
        ang = (_RP.TWO_PI * t[:, None] / wl[None, :])[None, :, None, :]
        tab = (torch.cos(ang).contiguous(), torch.sin(ang).contiguous())
        _TABS[key] = tab
    return tab


def _rope_tab(x, frac, tab):
    """memlm_kv._rope(x, frac=frac) with the table given: rotate the first R dims of x (B,T,H,D), keep the rest."""
    D = x.shape[-1]
    R = D if frac >= 1.0 else (int(D * frac) // 2) * 2
    if R <= 0:
        return x
    half = R // 2
    cos, sin = tab
    assert cos.shape[-1] == half and cos.shape[1] == x.shape[1], (cos.shape, x.shape, R)
    x1, x2 = x[..., :half].float(), x[..., half:R].float()
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)
    return rot if R == D else torch.cat([rot, x[..., R:]], -1)


def _rot_key_tab(k, tab):
    """ropemem.rot_key(k, wavelengths) with the table given.  k (B,T,H,2P) float32."""
    c, s = tab
    P = k.shape[-1] // 2
    assert c.shape[-1] == P and c.shape[1] == k.shape[1], (c.shape, k.shape)
    xr = k.reshape(*k.shape[:-1], P, 2)
    a, b = xr[..., 0], xr[..., 1]
    return torch.stack([a * c - b * s, a * s + b * c], -1).reshape(k.shape)

_SH_DEFAULTS = dict(sh_write=4, sh_heads=12, sh_slots=192, sh_kdim=64, sh_dv=64, sh_nq=2, sh_stride=16,
                    sh_pool=0, sh_facts=8, sh_pool_add=256,
                    sh_qbits=0, sh_qgroup=16, sh_enc_write=-1, sh_enc_slots=96, sh_enc_heads=0, sh_enc_nq=0,
                    sh_gate_floor=0.0, sh_wq=0, sh_wq_std=0.0, sh_wq_sign=1.0, sh_fr=0.0, sh_nogate=0,
                    kv_nowin_from=-1, sh_pos=0, sh_pos_nfreq=8, sh_pos_wmin=64.0, sh_pos_wmax=4096.0, sh_pos_scale=1.0, sh_vnorm=0,
                    sh_wq_detach=0, sh_occbin=0, sh_frtok=0.0, sh_frmax=2.0, sh_wqk=0, sh_rsharp=0.0, kv_nq=1, sh_writes='',
                    sh_rel=0, sh_rel_k=4, sh_rel_gmin=0.05, sh_rel_smax=10.0, sh_rel_detach=0,
                    sh_rope=0, sh_rope_frac=1.0, sh_rope_wmin=16.0, sh_rope_wmax=2048.0, sh_rope_sfrom=0.0, sh_rope_smul=1.0, sh_pool_mindim=0.0, sh_wblock=0, sh_signfill=0, sh_rgate=0)


class Cfg(_K.Cfg):
    """memlm_kv.Cfg plus the shared-memory shape.  The per-layer memory fields of the base config
    (heads, n_slots, dv, lanes, ...) are accepted and ignored: in this model only the window and the
    shared memory exist."""

    def __init__(self, sh_write=4, sh_heads=12, sh_slots=192, sh_kdim=64, sh_dv=64, sh_nq=2, sh_stride=16,
                 sh_qbits=0, sh_qgroup=16, sh_enc_write=-1, sh_enc_slots=96, sh_enc_heads=0, sh_enc_nq=0,
                 sh_gate_floor=0.0, sh_wq=0, sh_wq_std=0.0, sh_wq_sign=1.0, sh_fr=0.0, sh_nogate=0,
                 kv_nowin_from=-1, sh_pos=0, sh_pos_nfreq=8, sh_pos_wmin=64.0, sh_pos_wmax=4096.0, sh_pos_scale=1.0, sh_vnorm=0,
                 sh_wq_detach=0, sh_occbin=0, sh_frtok=0.0, sh_frmax=2.0, sh_wqk=0, sh_rsharp=0.0, kv_nq=1, sh_writes='',
                 sh_rel=0, sh_rel_k=4, sh_rel_gmin=0.05, sh_rel_smax=10.0, sh_rel_detach=0,
                 sh_rope=0, sh_rope_frac=1.0, sh_rope_wmin=16.0, sh_rope_wmax=2048.0, sh_rope_sfrom=0.0, sh_rope_smul=1.0,
                 sh_pool=0, sh_facts=8, sh_pool_add=256, sh_pool_mindim=0.0, sh_wblock=0, sh_signfill=0, sh_rgate=0, **kw):
        super().__init__(**kw)
        self.sh_write, self.sh_heads, self.sh_slots = int(sh_write), int(sh_heads), int(sh_slots)
        self.sh_kdim, self.sh_dv, self.sh_nq = int(sh_kdim), int(sh_dv), max(1, int(sh_nq))
        assert 0 <= self.sh_write < self.layers, "sh_write must be a layer index"
        # OUTPUT STRIDE.  The memory is copied out every sh_stride tokens and a reader at token t reads
        # the copy from the start of its block, so it is blind to the last <= sh_stride-1 writes.  Those
        # must all fall inside the exact window or a fact would be unreachable for a few tokens.
        self.sh_stride = max(1, int(sh_stride))
        assert self.sh_stride <= self.kv_window, \
            "sh_stride %d > kv_window %d: writes in the gap would be visible to neither path" % (self.sh_stride, self.kv_window)
        # STORAGE PRECISION, trained (QAT) and evaluated alike.  0 = full precision.
        self.sh_qbits, self.sh_qgroup = int(sh_qbits), int(sh_qgroup)
        assert self.sh_qbits in (0, 2, 3, 4, 8), "sh_qbits must be 0 (off) or 2/3/4/8"
        assert self.sh_qbits == 0 or (self.sh_kdim % self.sh_qgroup == 0 and self.sh_dv % self.sh_qgroup == 0), \
            "sh_qgroup must divide sh_kdim and sh_dv"
        # ENCODER MEMORY (DeepSeek-V4.1's encoder layers have long-range attention of their own; with only the
        # 16-token window below layer sh_write, the main writer would build its keys from local context
        # alone).  A second shared memory, same heads/dims, written at layer sh_enc_write and read by layers
        # sh_enc_write .. sh_write-1.  -1 = off (sh1/sh2 behaviour, bit-identical).
        self.sh_enc_write, self.sh_enc_slots = int(sh_enc_write), int(sh_enc_slots)
        # sh27 (2026-11-03): the encoder memory's OWN head count, so the main memory can change shape alone.
        # 0 = same as sh_heads (every earlier run, bit-identical).  Same key/value dims as the main memory.
        self.sh_enc_heads = int(sh_enc_heads) if int(sh_enc_heads) > 0 else self.sh_heads
        self.sh_enc_nq = int(sh_enc_nq) if int(sh_enc_nq) > 0 else self.sh_nq
        assert self.sh_enc_write < self.sh_write, "the encoder memory must be written below the main writer"
        # sh_writes "a,b,c" (sh36, asked 2026-11-15: "18 layer with a memory at layer 4, 8 and 12 ... all the memory the
        # same size as the main"): ANY number of shared memories, ALL of the main memory's shape (sh_heads x sh_slots x
        # (sh_kdim + sh_dv), sh_nq queries per head).  Memory j is written at layer w_j and read by layers
        # w_j .. w_{j+1}-1; the LAST one is read by every layer from its writer up and is called "main" (so sh_write
        # must equal the last entry); layers below the first writer have the window only.  Replaces the encoder
        # memory (sh_enc_write must be -1).  '' = off: the one- or two-memory model above, unchanged.
        self.sh_writes = str(sh_writes or '').strip()
        self.sh_wlist = [int(t) for t in self.sh_writes.split(',')] if self.sh_writes else []
        if self.sh_wlist:
            assert self.sh_enc_write < 0, "sh_writes replaces the encoder memory: leave sh_enc_write at -1"
            assert self.sh_wlist == sorted(set(self.sh_wlist)) and 0 <= self.sh_wlist[0], "sh_writes must be increasing layer indices"
            assert self.sh_wlist[-1] == self.sh_write, "the last entry of sh_writes must equal sh_write (the main memory)"
        # GATE FLOOR: write-gate values below this are zeroed in the FORWARD (the token writes nothing) while the
        # BACKWARD passes the gradient straight through, so a closed token can still learn to open.  With top-1
        # writes (slot_hard) a weak write lands entirely on one slot and overwrites part of a stored fact;
        # measured on sh6 @7000, 82% of tokens wrote more than 0.01.  0 = off.
        self.sh_gate_floor = float(sh_gate_floor)
        # WRITE QUERY (two keys at write time): sh_wq=1 gives each writer its OWN projection used only to
        # CHOOSE the slot (cosine against the stored keys); the stored key stays the key projection.  With one
        # vector doing both jobs, "where should this go" and "what will match this later" fight each other --
        # measured on sh7 @8000 (top-1): 13.5 of 192 slots used, 96.6% of writes overwrite, median life 6 tokens.
        # The write query is initialised as an exact COPY of the key projection, so switching it on does not
        # change the function; it then learns its own job.  Registered LAST in the model (see MemLM) so a resumed
        # optimizer state can be remapped exactly.
        self.sh_wq = int(sh_wq)
        # sh_wq_std > 0: the write query starts as an INDEPENDENT N(0, std) matrix, not a copy of the key.
        # Measured on a fresh model (gate 0.999, T=128): the copy init sends 87% of main-memory writes into an
        # already-used row (9-25 rows per head); random std 0.01 sends 22% (88-112 rows).  A SCALED copy does
        # nothing -- the address is a cosine, so 0.01*copy picks the same rows and only multiplies its gradient
        # by 100.  Only affects a fresh model; a loaded state dict overrides it.
        self.sh_wq_std = float(sh_wq_std)
        # sh_wq_sign (used only when sh_wq_std == 0): the write query starts as sign * the key projection.  -1 points
        # it AWAY from the keys, which share a common direction, so a used row scores below an empty one.  Measured on a
        # fresh model (T=128, gate 0.999): main writes into a used row copy 86.5%, random 0.01 21.7%, -copy 3.3%.
        self.sh_wq_sign = float(sh_wq_sign)
        # sh_fr > 0: the free-row preference fr is FIXED at this value (no gradient).  A used row beats an empty one only
        # if temp*cos > fr*o; with fr/temp > 1 (fr 16, temp 15.9) no cosine can, so a write takes a new row until the
        # memory is full.  Learned fr barely moved in sh9/sh10 (4.48 -> 4.2-4.4) and drifted DOWN.  0 = learned, as before.
        self.sh_fr = float(sh_fr)
        # sh_nogate=1: NO write gate, every token writes with g = 1.  Measured: a learnable gate SHUTS between steps
        # 1000 and 2000 in every run (sh9 soft 0.013, sh10 soft 0.09, sh12 hard: main 0.0% of tokens writing at 1750)
        # before the memory is useful, so nothing is ever stored worth reading.  With sh_fr 16 each token takes its own
        # row, so at T=128 the main memory holds the whole sequence.
        self.sh_nogate = int(sh_nogate)
        # kv_nowin_from L >= 0: layers >= L have NO rolling window -- their only token mixing is the shared-memory read
        # (asked 2026-10-12: decoder layers after the writer read the memory alone).  Layers < L keep the window, and the
        # residual stream carries their local context up.  Readers there still read the block-start snapshot, so the
        # last <= sh_stride-1 tokens reach them only through the residual.  -1 = off (window in every layer).
        self.kv_nowin_from = int(kv_nowin_from)
        # sh_pos=1: ABSOLUTE POSITION for the memories.  Measured 2026-10-12 (linear probe, step 3000): the stored main key
        # of sh5 (recalls) decodes the write position with R2 0.683, sh4 (same architecture, the new training, does not
        # recall) 0.113 -- the model had to COMPUTE position, and did so only under heavy recall pressure, and only at
        # wavelengths 128-256.  Here it is given for free: a fixed sin/cos code added to stored keys and read queries
        # through zero-initialised learned projections (see SharedMixer).  0 = off, no parameters.
        self.sh_pos, self.sh_pos_nfreq = int(sh_pos), int(sh_pos_nfreq)
        self.sh_pos_wmin, self.sh_pos_wmax = float(sh_pos_wmin), float(sh_pos_wmax)
        # sh_pos_scale S: the code is multiplied by S before the projections.  Step-0 function unchanged (projections
        # are zero); the position part learns S x faster.  sh15 (S=1) reached only 1.9% of the query by step 2000.
        self.sh_pos_scale = float(sh_pos_scale)
        # sh_pos with sh_wq: the write query gets its OWN zero-initialised position projection (pos_wq), so it starts as
        # exactly the content-only query and learns how much position to use (added 2026-10-17; before, this was refused).
        # sh_vnorm=1: OCCUPANCY-NORMALISED READ (asked 2026-10-17).  A soft write stores w*v, so a row written once at
        # gate g returns g*v: the read matches it at full cosine (keys are normalised) and gets a faint value back.
        # Measured on sh18 @12000: occupied rows hold o ~0.86 and only ~45 of 192 are used -- strength comes only
        # from MERGING many writes into one row.  Here the writer's value is (sh_dv - 1) learned channels plus a
        # constant 1, which the scan turns into exactly o (sum_t c_tn); each row is read as V / max(o, 0.01) with o
        # itself as the last channel.  A row written once reads at full strength whatever the gate.  0 = off.
        self.sh_vnorm = int(sh_vnorm)
        assert self.sh_vnorm == 0 or self.sh_dv >= 2
        # sh_wq_detach=1 (2026-10-18): the write query reads x.detach().  Measured on sh19 @2000: the top-1 address's
        # straight-through gradient, through the write query INTO the trunk, made layers 0-6 carry 8-10x sh18's
        # gradient (total 13.0 vs 1.7) before the loss turned; detaching only the query's input gave the trunk exactly
        # the gradient of cutting the address entirely, while the query's own weights keep learning.
        # sh_occbin=1 (2026-10-18): the free-row penalty counts a row as taken once written, fr*[o >= 1e-4], not fr*o.
        # With a soft gate o ~ g (median 0.019 at sh19 @2000), so fr*o ~ 0.6 against a write sharpness of 16.
        self.sh_wq_detach, self.sh_occbin = int(sh_wq_detach), int(sh_occbin)
        # sh_frtok c0 > 0 (sh20, asked 2026-10-20): the FREE-ROW PREFERENCE IS DECIDED PER TOKEN.  Each writer head
        # computes fr_t = temp * frmax * sigmoid(w . x_t.detach() + b), w zero-initialised and b set so the ratio
        # fr/temp starts at c0 for every token.  A taken row then beats the first empty row iff its address cosine
        # exceeds fr_t/temp, so a token can MERGE into a matching row while free rows remain (sh19c: fr 32 > temp,
        # so no token could merge until all rows were full).  c0 must sit inside the range of cosines the address
        # actually produces, or the straight-through gradient on fr is ~exp(-temp*(c0-cos)) and it never moves.
        # 0 = off: the scalar fr path, bit-identical.
        self.sh_frtok, self.sh_frmax = float(sh_frtok), float(sh_frmax)
        assert self.sh_frtok == 0 or 0 < self.sh_frtok < self.sh_frmax, "need 0 < sh_frtok < sh_frmax"
        assert self.sh_wq_detach == 0 or self.sh_wq, 'sh_wq_detach needs a write query (sh_wq=1)'
        # sh_wqk=1 (sh21, asked 2026-10-23): the write query takes a LEARNED share of the token's OWN stored key,
        #   q' = q + a * (|q| / |k|) * k.detach(),   a = tanh(w . x.detach() + b)   per token and per head, in (-1, 1).
        # a > 0 aims the write at rows whose key resembles the token's own, a < 0 away from them; the model decides.
        # w and b are ZERO-initialised, so a = 0 exactly and the first step is the sh20 function bit for bit.  k is
        # detached and the (|q|/|k|) scale too: the only new gradient path is into w and b (an address gradient into
        # the trunk is what diverged sh19).  WHY: measured on sh20/sh19c @12k (kvval, kvgate, kvvict): the row a write
        # replaces sits at the 51st percentile by value similarity and 43-46th by key; the decision margin is ~0.016 in
        # cosine; the write query never sees the token's key.
        self.sh_wqk = int(sh_wqk)
        # sh_rsharp C > 0 (sh23, asked 2026-10-25): each reader's score is multiplied by exp(C tanh(s/C)), s = w . x.detach()
        # per (token, head, read query), w zero-init -> x1 exactly at the switch.  One scalar rsel per layer forces every
        # query to the same sharpness; a dot product would give each query its own (|q|) but drops the normalisation that
        # keeps the scores bounded, so the sharpness is learned per query instead, bounded to exp(+-C).  0 = off.
        self.sh_rsharp = float(sh_rsharp)
        assert self.sh_rsharp >= 0, 'sh_rsharp must be >= 0'
        # kv_nq Q > 1 (sh25, asked 2026-10-28): every rolling-window K/V head gets Q queries instead of 1 (grouped-query
        # attention inside the 16-token window), so a layer can pull up to Q x kv_heads distinct recent tokens.  The
        # original query of each K/V head is untouched; the Q-1 extra ones live in MemLM.win_q2 / win_o2 (registered
        # LAST), and win_o2 starts at ZERO, so the model is the kv_nq=1 function exactly at the switch.  1 = off.
        self.kv_nq = int(kv_nq)
        assert self.kv_nq >= 1, 'kv_nq must be >= 1'
        # sh_rel=1 (sh43, asked 19-20 Nov 2026): RELATIVE position for the memories, see relpos.py.  Every row keeps the
        # times of its last sh_rel_k writes with gate > sh_rel_gmin; each reader, per (token, head, read query), emits a
        # log-distance, a precision and a strength (bounded to +-sh_rel_smax) and the read logit of a row gets
        # strength * closeness of one of its stamps to the requested distance.  Keys and queries are untouched; the strength
        # projection starts at ZERO, so the model is the sh_rel=0 function bitwise at step 0.  sh_rel_detach=1 feeds the
        # projection x.detach().  The projections live in MemLM.read_rel, registered LAST.  0 = off.
        self.sh_rel, self.sh_rel_k = int(sh_rel), int(sh_rel_k)
        self.sh_rel_gmin, self.sh_rel_smax, self.sh_rel_detach = float(sh_rel_gmin), float(sh_rel_smax), int(sh_rel_detach)
        assert self.sh_rel == 0 or (self.sh_rel_k >= 1 and 0 <= self.sh_rel_gmin < 1 and self.sh_rel_smax > 0)
        # sh_rope=1 (sh44, asked 21 Nov 2026): ROTARY position for the memories, see ropemem.py.  A copy of the first
        # sh_rope_frac of every stored key is rotated by its write time (pairs, wavelengths geometric sh_rope_wmin..wmax)
        # and blended into the row by the scan as extra value channels; each read query gets as many extra dimensions,
        # rotated by (its position - a distance it emits) and damped by a tolerance it emits.  The unrotated key, hence
        # the write address and the plain content match, is unchanged.  The projections live in MemLM.rope_q / rope_d,
        # registered LAST.  0 = off (the function and the parameters of sh_rope-less code).
        # Defaults measured 21 Nov (random content, 64 pairs, distances < 1000): with wavelengths 16..2048 a wrong
        # distance scores 0 on average (|.| < 0.25 at the 95th percentile) and a row holding 3 writes scores 1.0 at
        # each of them; with 16..8192 the slow pairs never turn and every distance scores +0.14 (+0.46 for 3 writes).
        self.sh_rope, self.sh_rope_frac = int(sh_rope), float(sh_rope_frac)
        # POOL MEMORY (gqa50): each slot row holds up to sh_facts independent facts; each fact gets a
        # prefix of sh_kdim dims; a row with n facts has pool P = D + sh_pool_add*(n-1) dims split by
        # the facts' write-gate weights, each fact capped at D (sh_kdim).
        self.sh_pool, self.sh_facts, self.sh_pool_add = int(sh_pool), int(sh_facts), int(sh_pool_add)
        # gqa54 (19 Dec 2026, user: "make so fact of less than 24 dim are earassed"): after every write, a fact of the row
        # left fewer than sh_pool_mindim dimensions is erased (its lane is free again) and the others are re-allotted by
        # the same rule, until none is under the bar.  0 = never (the function of gqa53, bit for bit).
        self.sh_pool_mindim = float(sh_pool_mindim)
        assert 0.0 <= self.sh_pool_mindim <= float(min(self.sh_pool_add, self.sh_kdim)) or not self.sh_pool, "sh_pool_mindim must not exceed sh_pool_add (a row would empty)"
        if self.sh_pool and self.sh_pool_mindim > 0.0:
            print(f"memlm_sh: pool facts left fewer than {self.sh_pool_mindim:g} dimensions are erased", flush=True)
        # gqa55 (20 Dec 2026, asked: "make it wright every 32 token for more speed, like it still wright every token, but each
        # 32 token in paralelle"): BLOCK WRITE.  The tokens are taken sh_wblock at a time.  Every token of a block is
        # ADDRESSED against the memory as it stood when the block began, so the searches of a block do not depend on each
        # other and run as one product; the block's writes are then applied in token order (a token that takes an empty
        # row gets the next one; the lane is chosen on the row as the earlier tokens of the block left it).  The copies
        # the readers get show the memory at the start of the token's block, so a reader is blind to the last
        # <= sh_wblock - 1 writes: they must fall inside the window.  The address backward then scores a token against
        # exactly the state its forward used, and a token that took ANY empty row counts as having chosen the empty
        # option (token by token, only the first empty row of a copy did).  0 / 1 = off: the token-by-token scan, bit for bit.
        self.sh_wblock = int(sh_wblock)
        assert self.sh_wblock in (0, 1) or (self.sh_pool and 2 <= self.sh_wblock <= 32 and self.sh_wblock <= self.kv_window
                                            and self.sh_wblock % self.sh_stride == 0 and self.sh_pool_mindim == 0.0), \
            "sh_wblock: pool memory only, 2..32, a multiple of sh_stride, at most kv_window, no erase rule"
        if self.sh_pool and self.sh_wblock > 1:
            print(f"memlm_sh: block write, {self.sh_wblock} tokens addressed in parallel against the memory at the block start", flush=True)
        # gqa56 (22 Dec 2026, user: "put rest as sign in the model. one bit for the sign, not 2"): SIGN FILL.  A fact's
        # dimensions past its allocation m are no longer deleted for the READERS: each is read as one bit, its sign (+1 / -1,
        # never 0), times one scale per fact (the mean |x| of the fact's cut dims), for keys and values alike; the kept dims
        # are unchanged.  Backward: straight through the sign, scale held fixed (reader_g.cu SF).  The write address still
        # scores the kept dims only.  Measured before training (sh50 @5,750, 64 trials): +57 needle digits of 768 [+34, +82].
        # 0 = off (gqa55's function).  Needs the grouped CUDA reader (128-dim keys, 32 queries per block).
        self.sh_signfill = int(sh_signfill)
        assert self.sh_signfill in (0, 1) and (self.sh_signfill == 0 or self.sh_pool), "sh_signfill: pool memory only"
        if self.sh_pool and self.sh_signfill:
            print("memlm_sh: sign fill, the cut dims of every fact are read as one bit (sign) times the fact's scale", flush=True)
        # gqa57 (27 Dec 2026, user: "a soft gate to make a fact disappear and not be retrieved without having to use a lot of
        # dim to hide it in a corner. and it is soft, so easy to learn for the ai ... 0.7 will be 1, and 0 will be 0"): READ GATE.
        # The writer's fused input projection gets Hs more outputs (ZERO-initialised) and a per-head bias rg_bias = logit(0.6);
        # per token g = sigmoid(pr + rg_bias), f = clamp(g / 0.7, 0, 1) belongs to the fact that token writes, and every reader
        # multiplies that fact's score (its cosine) by f before the sharpness (reader_g.cu RG).  The write scan does not see f.
        # 0 = off (gqa56's function and parameters, bit for bit).  Needs the grouped CUDA reader.
        self.sh_rgate = int(sh_rgate)
        assert self.sh_rgate in (0, 1) and (self.sh_rgate == 0 or self.sh_pool), "sh_rgate: pool memory only"
        if self.sh_pool and self.sh_rgate:
            print("memlm_sh: read gate, every fact's score is multiplied by its own f = clamp(sigmoid(.) / 0.7, 0, 1)", flush=True)
        self.sh_rope_wmin, self.sh_rope_wmax = float(sh_rope_wmin), float(sh_rope_wmax)
        # gqa53 (19 Dec 2026): the pairs whose wavelength is >= sh_rope_sfrom tokens are multiplied by sh_rope_smul
        # (ropemem.wavelengths).  0 / 1 = the plain geometric ladder, bit for bit.  No parameters.
        self.sh_rope_sfrom, self.sh_rope_smul = float(sh_rope_sfrom), float(sh_rope_smul)
        assert self.sh_rope_sfrom >= 0.0 and self.sh_rope_smul > 0.0
        if int(sh_rope) and self.sh_rope_sfrom > 0.0 and self.sh_rope_smul != 1.0:
            print(f"memlm_sh: rotation pairs of {self.sh_rope_sfrom:g} tokens and more are stretched x{self.sh_rope_smul:g} "
                  f"(ladder {self.sh_rope_wmin:g}..{self.sh_rope_wmax:g})", flush=True)
        # sh_rope=2 (asked 21 Nov, after the cost of mode 1 was measured: +39% per step = 12 points the second scan,
        # 18 the twice-as-wide read, 9 the rotation maths; "doesn't rope just group 2 dim? it doesn't create new dim ...
        # you just need to merge once at the write, and then you merge the q"): ROTATE IN PLACE.  The first
        # sh_rope_frac of the key dimensions are rotated by the write time before the one scan; the same dimensions of
        # every read query are rotated by (position - requested distance).  No copy, no extra dimensions, no second
        # scan.  The write query is ZEROED on the rotated dimensions, so the address is still chosen on content.
        # sh_rope=3 (21 Nov, after the user's questions "isn't that handled by the query itself?" and "one number for 1000
        # position, the ai doesn't have that much precision"): PLAIN rotary, as every model that uses RoPE does it.  As mode 2
        # but the query is rotated by its OWN position only: no requested distance, no tolerance, no extra projection, no
        # new parameters at all.  Positions are exact integers computed outside the network; any offset the model wants
        # lives in the directions of the query and key contents, pair by pair.
        assert self.sh_rope in (0, 1, 2, 3)
        assert self.sh_rope == 0 or (0 < self.sh_rope_frac <= 1 and 0 < self.sh_rope_wmin < self.sh_rope_wmax)
        assert self.sh_rope not in (2, 3) or (self.sh_wq and not self.sh_wqk and self.sh_rope_frac < 1), "sh_rope=2/3 needs the separate write query and some unrotated key dimensions"
        assert not (self.sh_rope and (self.sh_rel or self.sh_pos)), "sh_rope excludes sh_rel / sh_pos"
        assert self.sh_wqk == 0 or self.sh_wq, 'sh_wqk needs a write query (sh_wq=1)'
        assert self.sh_pos == 0 or (self.sh_pos_nfreq >= 1 and 0 < self.sh_pos_wmin <= self.sh_pos_wmax)

    @property
    def shared_state(self):
        if self.sh_wlist:
            return len(self.sh_wlist) * self.sh_heads * self.sh_slots * (self.sh_kdim + self.sh_dv)
        e = self.sh_enc_heads * self.sh_enc_slots if self.sh_enc_write >= 0 else 0
        return (self.sh_heads * self.sh_slots + e) * (self.sh_kdim + self.sh_dv)

    def __repr__(self):
        return (f"SHARED d_model{self.d_model} L{self.layers} write@{self.sh_writes or self.sh_write} "
                f"mem {self.sh_heads}h x {self.sh_slots} slots x ({self.sh_kdim}+{self.sh_dv}) nq{self.sh_nq} G{self.sh_stride} "
                f"{('q%db/g%d ' % (self.sh_qbits, self.sh_qgroup)) if self.sh_qbits else ''}"
                f"{('+ enc mem write@%d %s%d slots ' % (self.sh_enc_write, ('%dh x ' % self.sh_enc_heads) if self.sh_enc_heads != self.sh_heads else '', self.sh_enc_slots)) if self.sh_enc_write >= 0 else ''}"
                f"= {self.shared_state} | window {self.kv_window}x{self.kv_heads or self.heads}x{self.kv_dim}"
                f"{(' x%d queries' % self.kv_nq) if self.kv_nq > 1 else ''}")


# The trainer and the battery build a Cfg by filtering a dict against inspect.signature(Cfg.__init__).
# A **kw passthrough would hide every base parameter from that filter, so publish the FULL signature:
# the base class's explicit parameters followed by the shared-memory ones.
_base_sig = inspect.signature(_K.Cfg.__init__)
_extra = [inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=d) for n, d in _SH_DEFAULTS.items()]
Cfg.__init__.__signature__ = _base_sig.replace(parameters=list(_base_sig.parameters.values()) + _extra)


# STORAGE PRECISION of the shared memory -- the copies the readers see, not the scan's own fp32 state.
# Scheme after DeepSeek-V4.1-Flash's FP4 global KV (one scale per 16 channels), at 3 bits: per group
# of `group` channels, MIDRISE uniform with 2^bits levels at +-(i+0.5)*s, s = absmax/2^(bits-1).  All 8
# codes are used (a midtread -3..3 wastes one), so the step is absmax/4 instead of absmax/3.  A group
# that is exactly zero (a never-written row) stays exactly zero, so `valid` is unchanged.
# Training passes the gradient straight through (QAT); cfg.sh_qbits applies it in train AND eval.
# SH_QBITS=<b> forces a precision at EVAL only -- for scoring a model trained at full precision.
# Bits per stored number: bits + 8/group if the scale is stored fp8 (3 + 0.5 = 3.5 at group 16); the scale
# is kept fp32 here, not rounded to fp8.
_QBITS_EVAL = int(_os.environ.get("SH_QBITS", "0"))

def _fq(x, bits, group):
    sh = x.shape
    xg = x.float().reshape(*sh[:-1], sh[-1] // group, group)
    a = xg.abs().amax(-1, keepdim=True)
    half = 2 ** (bits - 1)
    s = (a / half).clamp_min(1e-30)
    q = ((torch.floor(xg / s).clamp(-half, half - 1) + 0.5) * s)
    q = torch.where(a > 0, q, torch.zeros_like(q)).reshape(sh)
    return x + (q.to(x.dtype) - x).detach()          # straight-through: forward q, gradient identity

def _quantize_mem(kbuf, buf, bits, group):
    kq = _fq(kbuf, bits, group)
    nsq = kq.float().pow(2).sum(-1)
    return kq, _fq(buf, bits, group), torch.rsqrt(nsq.clamp_min(1e-12)), nsq > 1e-12


_VNORM_EPS = 1e-2   # rows with o below this read attenuated: bounds 1/o (and its gradient) at 100x


def _vnorm(buf):
    """buf (..., N, dv) whose LAST channel is the row occupancy o (a constant-1 value channel through the scan).
    Returns the first dv-1 channels divided by max(o, _VNORM_EPS), with o kept as the last channel."""
    o = buf[..., -1:]
    return torch.cat([buf[..., :-1] / o.clamp_min(_VNORM_EPS), o], -1)


def _pos_code(T, device, nfreq, wmin, wmax):
    """(T, 2*nfreq) fp32: sin and cos of 2*pi*t/w for nfreq wavelengths w geometric from wmin to wmax tokens."""
    t = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    if nfreq == 1:
        w = torch.tensor([wmin], device=device)
    else:
        w = wmin * (wmax / wmin) ** (torch.arange(nfreq, device=device, dtype=torch.float32) / (nfreq - 1))
    a = 2 * math.pi * t / w[None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)



class _ReadSoftmax(torch.autograd.Function):
    """BF16READ: att = softmax(mask(sc * kscale * tscale)) * any_valid, returned in sc.dtype (bf16).
    sc (B,NB,Hs,M,N) bf16 raw q.k scores; kscale (B,NB,Hs,1,N) fp32 = kinv * exp(log_rsel);
    tscale (B,NB,Hs,M,1) fp32 = exp(rsharp) or None; valid (B,NB,Hs,1,N) bool.
    Saves only the bf16 scores (+ the small scales and mask); the old path kept fp32 scores AND fp32 probabilities."""
    @staticmethod
    def forward(ctx, sc, kscale, tscale, valid):
        att = _ReadSoftmax._probs(sc, kscale, tscale, valid).to(sc.dtype)
        ctx.save_for_backward(sc, kscale, tscale if tscale is not None else kscale.new_empty(0), valid)
        ctx.has_t = tscale is not None
        return att

    @staticmethod
    def _probs(sc, kscale, tscale, valid):
        lg = sc.float() * kscale
        if tscale is not None:
            lg = lg * tscale
        lg = lg.masked_fill(~valid, -1e30)
        return torch.softmax(lg, -1) * valid.any(-1, keepdim=True).to(lg.dtype)

    @staticmethod
    def backward(ctx, gatt):
        sc, kscale, tscale, valid = ctx.saved_tensors
        # the fp32 probabilities are RECOMPUTED from the saved bf16 scores (bitwise the forward's), so the
        # backward is the fp32 path's exactly; only bf16 scores are stored between forward and backward
        a = _ReadSoftmax._probs(sc, kscale, tscale if ctx.has_t else None, valid); g = gatt.float()
        dl = a * (g - (g * a).sum(-1, keepdim=True))          # softmax adjoint; 0 where masked (a == 0)
        scf = sc.float()
        if ctx.has_t:
            dsc = (dl * kscale * tscale).to(sc.dtype)
            dk = (dl * scf * tscale).sum(-2, keepdim=True)
            dt = (dl * scf * kscale).sum(-1, keepdim=True)
        else:
            dsc = (dl * kscale).to(sc.dtype)
            dk = (dl * scf).sum(-2, keepdim=True)
            dt = None
        return dsc, dk, dt, None


def _lay(ver, Lf):
    """the copies, laid out from the row versions: ver (B,H,T+1,D), Lf (B,NB,H,N) flat row index -> (B,NB,H,N,D)"""
    return ver.reshape(-1, ver.shape[-1]).index_select(0, Lf.reshape(-1)).view(*Lf.shape, ver.shape[-1])


class _ScoreC(torch.autograd.Function):
    """gqa49 KV_VREAD=2: sc = q . copy, with NOTHING of the copy kept for the backward: there it is laid out again from the
    versions (bit for bit the same numbers), for autograd's own product  d q = d sc . copy."""
    @staticmethod
    def forward(ctx, q, kbuf, kver, Lf):
        ctx.save_for_backward(kver, Lf)
        return torch.einsum("bjhmd,bjhnd->bjhmn", q, kbuf)

    @staticmethod
    def backward(ctx, dsc):
        kver, Lf = ctx.saved_tensors
        return torch.einsum("bjhmn,bjhnd->bjhmd", dsc, _lay(kver, Lf)), None, None, None


class _MixC(torch.autograd.Function):
    """gqa49 KV_VREAD=2: rd = att . copy of the values; the backward lays the copy out again:  d att = d rd . copy^T."""
    @staticmethod
    def forward(ctx, att, buf, vver, Lf):
        ctx.save_for_backward(vver, Lf)
        return torch.einsum("bjhmn,bjhnv->bjhmv", att, buf)

    @staticmethod
    def backward(ctx, drd):
        vver, Lf = ctx.saved_tensors
        return torch.einsum("bjhmv,bjhnv->bjhmn", drd, _lay(vver, Lf)), None, None, None


class SharedMixer(nn.Module):
    """One layer's mixing: the exact recent window always; the shared-memory WRITE at layer sh_write;
    a shared-memory READ at every layer >= sh_write."""

    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        D = c.d_model
        self.KVH = int(getattr(c, "kv_heads", 0)) or c.heads
        self.kvd, self.W = c.kv_dim, c.kv_window
        self.Hs, self.N, self.dk, self.dv, self.NQ = c.sh_heads, c.sh_slots, c.sh_kdim, c.sh_dv, c.sh_nq
        # which memory this layer belongs to: "main" (>= sh_write), "enc" (sh_enc_write .. sh_write-1), or none
        enc = getattr(c, "sh_enc_write", -1)
        _wls = list(getattr(c, "sh_wlist", []) or [])
        if _wls:
            # several same-shape memories: this layer reads the one written at the highest writer layer <= it
            _below = [w for w in _wls if w <= layer_idx]
            if _below:
                wl = _below[-1]
                self.mid = "main" if wl == _wls[-1] else "m%d" % wl
            else:
                self.mid, wl = None, None
        elif layer_idx >= c.sh_write:
            self.mid, wl = "main", c.sh_write
        elif enc >= 0 and layer_idx >= enc:
            self.mid, wl, self.N = "enc", enc, c.sh_enc_slots
            self.Hs = int(getattr(c, "sh_enc_heads", 0)) or c.sh_heads
            self.NQ = int(getattr(c, "sh_enc_nq", 0)) or c.sh_nq
        else:
            self.mid, wl = None, None
        self.G = c.sh_stride
        self.qbits, self.qgroup = c.sh_qbits, c.sh_qgroup
        self.gfloor = float(getattr(c, "sh_gate_floor", 0.0))
        self.nogate = bool(int(getattr(c, "sh_nogate", 0)))
        self.is_writer = (self.mid is not None and layer_idx == wl)
        self.is_reader = (self.mid is not None)
        # gqa48 KV_GACC: this layer's index among the readers of its memory, and how many readers that memory has
        if self.mid is None:
            self._gr, self._gR = -1, 0
        else:
            _hi = min([w for w in _wls if w > wl] + [c.layers]) if _wls else (c.layers if self.mid == "main" else c.sh_write)
            self._gr, self._gR = layer_idx - wl, _hi - wl
        _nw = int(getattr(c, "kv_nowin_from", -1))
        self.nowin = _nw >= 0 and layer_idx >= _nw
        self.emit_ckpt = int(c.emit_ckpt)
        self.hard, self.hard_gate = bool(c.slot_hard), bool(c.slot_hard_gate)
        self.kdetach = int(_os.environ.get("KV_DETACH", getattr(c, "kdetach", 0)))
        self.krep, self.krep_tau = float(getattr(c, "krep", 0.0)), float(getattr(c, "krep_tau", 0.85))
        self.free_bias = float(c.free_bias)
        # one fused input GEMM: [window k | window q | window v] (+ [value | key | gate] at the writer)
        self.sizes = [0 if self.nowin else self.KVH * self.kvd] * 3
        if self.is_writer:
            self.vnorm = int(getattr(c, "sh_vnorm", 0)) > 0
            self.wq_detach = int(getattr(c, "sh_wq_detach", 0)) > 0
            self.occbin = int(getattr(c, "sh_occbin", 0)) > 0
            self.sizes += [self.Hs * (self.dv - (1 if self.vnorm else 0)), self.Hs * self.dk, self.Hs]
            self.rgate = int(getattr(c, "sh_rgate", 0)) > 0 and bool(getattr(c, "sh_pool", 0))
            if self.rgate:                                    # gqa57 read gate: Hs more outputs (zeroed by MemLM) + bias
                self.sizes += [self.Hs]
                self.rg_bias = nn.Parameter(torch.full((self.Hs,), math.log(0.6 / 0.4)))
            gi = min(max(float(c.gate_init), 1e-3), 1 - 1e-3)
            self.g_bias = nn.Parameter(torch.full((self.Hs,), math.log(gi / (1 - gi))))
            self.log_wsharp = nn.Parameter(torch.tensor(math.log(16.0)))   # write sharpness, as memlm_kv
            self.fr_fixed = float(getattr(c, "sh_fr", 0.0)) > 0
            _lf = math.log(float(c.sh_fr) / self.free_bias) if self.fr_fixed else 1.5
            self.log_free = nn.Parameter(torch.tensor(_lf))                # free-row preference, as memlm_kv
            self.frtok = float(getattr(c, "sh_frtok", 0.0))
            if self.frtok > 0:
                self.frmax = float(getattr(c, "sh_frmax", 2.0))
                self.fr_proj = nn.Linear(D, self.Hs, bias=False)            # ZEROED by MemLM after its global init
                self.fr_b = nn.Parameter(torch.full((self.Hs,), math.log(self.frtok / (self.frmax - self.frtok))))
            self.fr_c = None                                                # mean fr/temp of the last forward (frtok)
        # a reader with no window has no input columns at all (an empty Linear would reach the 8-bit optimizer)
        self.w_in = nn.Linear(D, sum(self.sizes), bias=False) if sum(self.sizes) > 0 else None
        self.wo_kv = None if self.nowin else nn.Linear(self.KVH * self.kvd, D, bias=False)
        if self.is_reader:
            self.tk_q = nn.Linear(D, self.Hs * self.NQ * self.dk, bias=False)
            self.wo_tk = nn.Linear(self.Hs * self.NQ * self.dv, D, bias=False)
            self.log_rsel = nn.Parameter(torch.tensor(math.log(8.0)))      # read sharpness, as memlm_kv
        # sh_pos: position code -> stored key (writer) / read query (reader).  ZEROED by MemLM after its global init.
        self.pos = int(getattr(c, "sh_pos", 0)) > 0 and self.mid is not None
        if self.pos:
            self.pos_args = (int(c.sh_pos_nfreq), float(c.sh_pos_wmin), float(c.sh_pos_wmax))
            self.pos_scale = float(getattr(c, "sh_pos_scale", 1.0))
            P = 2 * self.pos_args[0]
            if self.is_writer:
                self.pos_k = nn.Linear(P, self.Hs * self.dk, bias=False)
                if int(getattr(c, "sh_wq", 0)):
                    self.pos_wq = nn.Linear(P, self.Hs * self.dk, bias=False)   # position for the write query
            self.pos_q = nn.Linear(P, self.Hs * self.NQ * self.dk, bias=False)
        # attributes MemLM / the trainer collect from every mixer
        self.krep_loss = self.wbud_loss = self.osel_loss = self.xs_loss = None
        self._wq = []          # the write-query Linear lives in MemLM.write_q (registered last); held here unregistered
        self._wqk = []         # sh_wqk: the key-share Linear lives in MemLM.write_qk (registered after write_q)
        self._rsq = []         # sh_rsharp: the read-sharpness Linear lives in MemLM.read_s (registered LAST)
        self._wq2 = []         # kv_nq: [extra-query Linear, its output Linear], in MemLM.win_q2 / win_o2 (after read_s)
        self.kvnq = int(getattr(c, 'kv_nq', 1))
        self.rsharp = float(getattr(c, 'sh_rsharp', 0.0))
        self._rel = []         # sh_rel: the [strength, log-distance, log-precision] Linear lives in MemLM.read_rel (registered LAST)
        self.rel_on = int(getattr(c, 'sh_rel', 0)) > 0 and self.mid is not None
        self.rel_k, self.rel_gmin = int(getattr(c, 'sh_rel_k', 4)), float(getattr(c, 'sh_rel_gmin', 0.05))
        self.rel_smax, self.rel_detach = float(getattr(c, 'sh_rel_smax', 10.0)), int(getattr(c, 'sh_rel_detach', 0)) > 0
        self.rel_a = None      # sh_rel: detached (mean |strength|, mean log-distance, mean log-precision) of the last forward
        self._rope = []        # sh_rope: [extra-query Linear, request Linear], in MemLM.rope_q / rope_d (registered LAST)
        self.rope = int(getattr(c, 'sh_rope', 0)) > 0 and self.mid is not None
        self.rope_inplace = self.rope and int(getattr(c, 'sh_rope', 0)) in (2, 3)
        self.rope_plain = self.rope and int(getattr(c, 'sh_rope', 0)) == 3
        self.rope_dr = 2 * max(1, int(round(float(getattr(c, 'sh_rope_frac', 1.0)) * self.dk / 2))) if self.rope else 0
        assert self.rope_dr <= self.dk
        self.rope_w = (float(getattr(c, 'sh_rope_wmin', 16.0)), float(getattr(c, 'sh_rope_wmax', 2048.0)),
                       float(getattr(c, 'sh_rope_sfrom', 0.0)), float(getattr(c, 'sh_rope_smul', 1.0)))   # gqa53: + stretch (from, factor)
        self.rope_a = None     # sh_rope: detached (mean log(1 + distance), mean tolerance) of the last forward
        self.rs_a = None       # sh_rsharp: detached mean and std of the log-multiplier of the last forward (for the log)
        self.wqk_a = None      # sh_wqk: detached mean |a| and mean a of the last forward (for the log)
        self.pool = int(getattr(c, "sh_pool", 0)) > 0
        self.F, self.pool_add = int(getattr(c, "sh_facts", 8)), int(getattr(c, "sh_pool_add", 256))
        self.pool_mind = float(getattr(c, "sh_pool_mindim", 0.0))            # gqa54: facts under this many dims are erased
        self.wblk = int(getattr(c, "sh_wblock", 0))                          # gqa55: tokens addressed per block (0 / 1 = token by token)
        self.sfill = int(getattr(c, "sh_signfill", 0))                       # gqa56: cut dims read as sign x scale
        if self.pool:
            assert self.dk == self.dv, "pool memory needs sh_kdim == sh_dv"
        self.wrate = self.tk_ent = self.tk_fill = None
        self._masks = {}

    # ---- exact recent window (identical maths to memlm_kv.SlotMixer._window) ----
    def _band(self, T, device):
        key = (T, str(device))
        m = self._masks.get(key)
        if m is None:
            i = torch.arange(T, device=device)
            m = (i[:, None] >= i[None, :]) & ((i[:, None] - i[None, :]) < self.W)
            self._masks[key] = m
        return m

    def _window(self, cq, ck, cv, T):
        if _K._FLEX is not None and cq.is_cuda:
            key = ("flex", T, str(cq.device))
            bm = self._masks.get(key)
            if bm is None:
                W = self.W
                bm = _K._create_block_mask(lambda b, h, qi, ki: (qi >= ki) & (qi - ki < W),
                                           B=None, H=None, Q_LEN=T, KV_LEN=T, device=cq.device)
                self._masks[key] = bm
            return _K._FLEX(cq, ck, cv, block_mask=bm)
        return F.scaled_dot_product_attention(cq, ck, cv, attn_mask=self._band(T, cq.device))

    # ---- shared-memory read, at the memory's output stride ----
    def _read(self, kbuf, buf, kinv, valid, x, rel=None, gacc=None, qpre=None, tabm=None, ver=None):
        """kbuf (B,NB,Hs,N,dk), buf (B,NB,Hs,N,dv): the PRE-write memory at t = 0, G, 2G, ...
        kinv / valid (B,NB,Hs,N): 1/|key| and 'row was ever written', computed ONCE at the writer --
        per reader they were 8 redundant fp32 passes over the whole memory, measured as the bulk of the
        shared model's elementwise time.  The G positions of a block share one copy, so the read is a
        real (G*NQ x dk) @ (dk x N) matmul per (block, head) instead of T*Hs tiny ones.
        gqa49 KV_VREAD (ver is not None): kbuf (B,Hs,T+1,dk), buf (B,Hs,T+1,dv) hold every ROW VERSION once (slot t = the row
        token t wrote, as it stood after that write; slot T = zeros, the never-written row) and ver (B,NB,Hs,N) int64 is
        the version each row holds at each copy time, so kbuf[b, h, ver[b, j, h, n]] is row n of copy j bit for bit."""
        B, T, _ = x.shape
        Hs, NQ, dk, G = self.Hs, self.NQ, self.dk, self.G
        NB = kinv.shape[1]
        Tp = NB * G
        q = self.tk_q(x) if qpre is None else qpre           # gqa48 KV_FUSE: already computed with the layer's other input projections
        if self.pos:
            _pc = _pos_code(T, x.device, *self.pos_args)
            if self.pos_scale != 1.0:
                _pc = _pc * self.pos_scale
            q = q + self.pos_q(_pc.to(self.pos_q.weight.dtype))[None]
        q = q.reshape(B, T, Hs, NQ, dk)
        if self.rope_plain:
            # sh_rope=3: the first dr query dimensions are rotated by the reader's own position, exactly as the keys were
            # by their write time.  Nothing is requested and nothing is learned here.
            dr = self.rope_dr
            q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
            if tabm is not None:                               # gqa48 KV_ROPETAB
                q = torch.cat([_rot_key_tab(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), tabm).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
            else:
                _wl = _RP.wavelengths(dr // 2, *self.rope_w, device=x.device)
                q = torch.cat([_RP.rot_key(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), _wl).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
        elif self._rope and self.rope_inplace:
            # sh_rope=2: the first dr query dimensions are turned to the angle of (t - requested distance) and damped by
            # the requested tolerance; the stored keys carry the angle of their write time on the same dimensions
            dr = self.rope_dr
            q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
            _d, _sg, _m = _RP.request(self._rope[1](x).float().reshape(B, T, Hs, NQ, 2))
            self.rope_a = (_m.detach().mean(), _sg.detach().mean())
            _wl = _RP.wavelengths(dr // 2, *self.rope_w, device=x.device)
            q = torch.cat([_RP.rot_query(q[..., :dr].float(), _d, _sg, _wl).to(q.dtype), q[..., dr:]], -1)
        elif self._rope:
            # sh_rope: dr extra query dimensions; ONE unit vector over content + rotary parts, then the rotary part is
            # turned to the angle of (t - requested distance) and damped by the requested tolerance (ropemem.py)
            dr = self.rope_dr
            assert kbuf.shape[-1] == dk + dr, "sh_rope: the reader got a memory without the rotated key part"
            q = torch.cat([q, self._rope[0](x).reshape(B, T, Hs, NQ, dr)], -1)
            q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
            _d, _sg, _m = _RP.request(self._rope[1](x).float().reshape(B, T, Hs, NQ, 2))
            self.rope_a = (_m.detach().mean(), _sg.detach().mean())
            _wl = _RP.wavelengths(dr // 2, *self.rope_w, device=x.device)
            q = torch.cat([q[..., :dk], _RP.rot_query(q[..., dk:].float(), _d, _sg, _wl).to(q.dtype)], -1)
            dk = dk + dr
        else:
            q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
        if Tp != T:
            q = F.pad(q, (0, 0, 0, 0, 0, 0, 0, Tp - T))
        q = q.reshape(B, NB, G, Hs, NQ, dk).permute(0, 1, 3, 2, 4, 5).reshape(B, NB, Hs, G * NQ, dk)
        if isinstance(ver, tuple):
            sc = _ScoreC.apply(q, kbuf, ver[0], ver[2])                               # KV_VREAD=2: the copy read, nothing kept
        elif ver is not None:
            # every query against every version, one product per head; then the N live columns of the query's block
            _M, _T1 = G * NQ, kbuf.shape[2]
            _ix = ver.unsqueeze(-2).expand(B, NB, Hs, _M, ver.shape[-1])
            sc = torch.matmul(q.transpose(1, 2).reshape(B, Hs, NB * _M, dk), kbuf.transpose(-1, -2))     # (B,Hs,NB*M,T+1) bf16
            sc = sc.view(B, Hs, NB, _M, _T1).transpose(1, 2).gather(-1, _ix)                           # (B,NB,Hs,M,N)
        else:
            sc = torch.einsum("bjhmd,bjhnd->bjhmn", q, kbuf)                          # BF16READ: stays bf16
        if gacc is not None:
            sc = sc + gacc[0]                         # + 0 (one element, stride 0): its gradient is this reader's d(scores)
        _ks = kinv.unsqueeze(-2) * torch.exp(self.log_rsel.float())                     # (B,NB,Hs,1,N) fp32
        _ts = None
        if self._rsq:
            # sh_rsharp: per-token log-multiplier, laid out exactly as q (pad T -> Tp, then (B,NB,Hs,G*NQ)); pad = 0 -> x1
            _s = self._rsq[0](x.detach()).float()
            _s = self.rsharp * torch.tanh(_s / self.rsharp)                     # (B,T,Hs*NQ), |s| < C
            self.rs_a = (_s.detach().mean(), _s.detach().std())
            _s = _s.reshape(B, T, Hs, NQ)
            if Tp != T:
                _s = F.pad(_s, (0, 0, 0, 0, 0, Tp - T))
            _s = _s.reshape(B, NB, G, Hs, NQ).permute(0, 1, 3, 2, 4).reshape(B, NB, Hs, G * NQ)
            _ts = torch.exp(_s).unsqueeze(-1)                                         # (B,NB,Hs,M,1) fp32
        if self._rel:
            # sh_rel: per (token, head, read query) a strength, a log-distance and a log-precision, laid out exactly as q
            # (pad T -> Tp with raw 0 -> strength 0, then (B,NB,Hs,G*NQ)); the boost is added to the logits inside the softmax
            assert rel is not None, "sh_rel: the reader got no stamps from its writer"
            _r = self._rel[0](x.detach() if self.rel_detach else x).float().reshape(B, T, Hs, NQ, 3)
            if Tp != T:
                _r = F.pad(_r, (0, 0, 0, 0, 0, 0, 0, Tp - T))
            _r = _r.reshape(B, NB, G, Hs, NQ, 3).permute(0, 1, 3, 2, 4, 5).reshape(B, NB, Hs, G * NQ, 3)
            _rs = self.rel_smax * torch.tanh(_r[..., 0] / self.rel_smax)           # strength, |s| < smax, 0 at init
            _rm = 4.5 + 5.0 * torch.tanh(_r[..., 1] / 5.0)                         # log-distance in (-0.5, 9.5)
            _rl = 1.0 + 4.0 * torch.tanh(_r[..., 2] / 4.0)                         # log-precision in (-3, 5)
            self.rel_a = (_rs.detach().abs().mean(), _rm.detach().mean(), _rl.detach().mean())
            att = _R.ReadSoftmaxRel.apply(sc, _ks, _ts, valid.unsqueeze(-2), _rm, torch.exp(_rl), _rs, rel[0], rel[1], G, NQ)
        else:
            att = _ReadSoftmax.apply(sc, _ks, _ts, valid.unsqueeze(-2))
        if isinstance(ver, tuple):
            rd = _MixC.apply(att.to(buf.dtype), buf, ver[1], ver[2])                    # KV_VREAD=2
        elif ver is not None:
            # the read weights back onto the versions (a never-written row has weight 0 and value 0), one product per head
            _af = torch.zeros(B, Hs, NB, _M, _T1, device=buf.device, dtype=buf.dtype).scatter(-1, _ix.transpose(1, 2), att.to(buf.dtype).transpose(1, 2))
            rd = torch.matmul(_af.view(B, Hs, NB * _M, _T1), buf).view(B, Hs, NB, _M, buf.shape[-1]).transpose(1, 2)
        else:
            rd = torch.einsum("bjhmn,bjhnv->bjhmv", att.to(buf.dtype), buf)              # (B,NB,Hs,G*NQ,dv)
        if gacc is not None:
            rd = rd + gacc[1]                         # + 0: its gradient is this reader's d(read)
            gacc[2].append((self._gr, q.detach(), att.detach()))
        rd = rd.reshape(B, NB, Hs, G, NQ, self.dv).permute(0, 1, 3, 2, 4, 5).reshape(B, Tp, Hs, NQ, self.dv)
        return rd[:, :T]

    def forward(self, x, mems=None):
        mems = {} if mems is None else mems
        mem = mems.get(self.mid) if self.mid is not None else None
        B, T, D = x.shape
        KVH, kvd = self.KVH, self.kvd
        _tabw, _tabm = mems.get("_tabw"), mems.get("_tabm")          # gqa48 KV_ROPETAB: rotation tables from MemLM.forward, or None
        _q2pre = _qpre = None
        _fq2 = bool(self._wq2) and not self.nowin
        if self.w_in is None:
            parts = pck = pcq = pcv = None
        elif _FUSE and (_fq2 or self.is_reader):
            # gqa48 KV_FUSE: one product for every projection that reads x
            _Ws = [self.w_in.weight]
            if _fq2:
                _Ws.append(self._wq2[0].weight)
            if self.is_reader:
                _Ws.append(self.tk_q.weight)
            _o = F.linear(x, torch.cat(_Ws, 0)).split([w.shape[0] for w in _Ws], -1)
            parts = _o[0].split(self.sizes, -1)
            pck, pcq, pcv = parts[0], parts[1], parts[2]
            if _fq2:
                _q2pre = _o[1]
            if self.is_reader:
                _qpre = _o[-1]
        else:
            parts = self.w_in(x).split(self.sizes, -1)
            pck, pcq, pcv = parts[0], parts[1], parts[2]
        if self.is_writer:
            pv, pk, pg = parts[3], parts[4], parts[5]
            _rgf = None
            if getattr(self, "rgate", False):                 # gqa57: the read gate of the fact each token writes (B,T,Hs) fp32
                _rgf = (torch.sigmoid(parts[6].float() + self.rg_bias.float()) / 0.7).clamp(0.0, 1.0)
                self.rg_f = (_rgf.detach().mean(), (_rgf.detach() < 0.5).float().mean())
            if self.vnorm:
                _pv = pv.reshape(B, T, self.Hs, self.dv - 1)
                v = torch.cat([_pv, torch.ones_like(_pv[..., :1])], -1)            # last channel -> occupancy o
            else:
                v = pv.reshape(B, T, self.Hs, self.dv)
            if self.pos:
                _pc = _pos_code(T, x.device, *self.pos_args)
                if self.pos_scale != 1.0:
                    _pc = _pc * self.pos_scale
                pk = pk + self.pos_k(_pc.to(self.pos_k.weight.dtype))[None]
            kk = pk.reshape(B, T, self.Hs, self.dk)
            if self.rope_inplace:
                # sh_rope=2: the stored key carries its write time as a rotation of its first dr dimensions
                if _tabm is not None:                          # gqa48 KV_ROPETAB
                    kk = torch.cat([_rot_key_tab(kk[..., :self.rope_dr].float(), _tabm).to(kk.dtype), kk[..., self.rope_dr:]], -1)
                else:
                    _wl = _RP.wavelengths(self.rope_dr // 2, *self.rope_w, device=x.device)
                    kk = torch.cat([_RP.rot_key(kk[..., :self.rope_dr].float(), _wl).to(kk.dtype), kk[..., self.rope_dr:]], -1)
            g = torch.sigmoid(pg.float() + self.g_bias.float())                    # (B,T,Hs)
            if self.nogate:
                g = torch.ones_like(g)                                              # every token writes, fully
            if self.krep > 0 and self.training:
                # write-time key repulsion, exactly as memlm_kv: penalise near-duplicate keys only
                _st = 4 if T <= 1024 else 8
                _kr = kk[:, ::_st].float()
                _kr = _kr / _kr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                self.krep_loss = _M5._krep_fn(_kr, g[:, ::_st].float(), self.krep_tau)
            else:
                self.krep_loss = None
            self.wrate = (g > 0.5).float().mean().detach()
            if self.gfloor > 0:
                # forward: exactly 0 below the floor; backward: identity (straight-through)
                g = g + (g * (g >= self.gfloor).to(g.dtype) - g).detach()
            fr = torch.exp(self.log_free.float().detach() if self.fr_fixed else self.log_free.float()) * self.free_bias
            temp = torch.exp(self.log_wsharp.float())
            if self.frtok > 0:
                _c = self.frmax * torch.sigmoid(self.fr_proj(x.detach()).float() + self.fr_b.float())   # (B,T,Hs)
                fr = _c * temp.detach()                                       # threshold ratio is the only thing learned
                self.fr_c = _c.detach().mean()
            qq = self._wq[0](x.detach() if self.wq_detach else x).reshape(B, T, self.Hs, self.dk).float() if self._wq else None   # the address-only key
            if qq is not None and hasattr(self, "pos_wq"):
                qq = qq + self.pos_wq(_pc.to(self.pos_wq.weight.dtype)).reshape(1, T, self.Hs, self.dk).float()
            if self.rope_inplace:
                # the address must not see the write time: the write query is zero on the rotated dimensions
                assert qq is not None and not self._wqk
                qq = torch.cat([torch.zeros_like(qq[..., :self.rope_dr]), qq[..., self.rope_dr:]], -1)
            if qq is not None and self._wqk:
                # sh_wqk: q' = q + a (|q|/|k|) k.detach(); a = 0 exactly at init (tanh(0) = 0, 0 * finite = 0), so q' == q bitwise
                _a = torch.tanh(self._wqk[0](x.detach()).float())                 # (B,T,Hs)
                _kd = kk.detach().float()
                _r = (qq.norm(dim=-1, keepdim=True) / _kd.norm(dim=-1, keepdim=True).clamp_min(1e-6)).detach()
                qq = qq + _a.unsqueeze(-1) * _r * _kd
                self.wqk_a = (_a.detach().abs().mean(), _a.detach().mean())
            if self.pool:
                if kk.is_cuda and not int(_os.environ.get("POOL_REF", "0")):
                    # gqa57 (27 Dec 2026, user: "make it 2 query"): with 2 queries per token the grouped reader needs 16-token
                    # blocks (16 x 2 = its 32 queries per block), but the address kernel (addr_bwd.cu) takes blocks of <= 8.  Under
                    # block write the snapshots only change at W-block starts, so the stride-16 snapshots ARE every other stride-8
                    # one (tested bit-identical, g16test.py): scan / allocation / address at stride _Ga = 8, the reader gets every
                    # _rr-th snapshot at stride G.
                    _Ga = 8 if (self.G > 8 and self.G % 8 == 0 and self.wblk > 1 and self.wblk % self.G == 0 and _PK2 is not None) else self.G
                    _rr = self.G // _Ga
                    _g16 = _rr > 1 and _G16SCAN                # gqa57b speed: scan / allocate at the reader's stride G (half the
                    if self.wblk > 1 and _PK2 is not None:     # snapshots), the address gets the stride-8 lists by duplication
                        with torch.no_grad():                  # gqa55 block write (poolcu2/scanb.cu)
                            _L, _R = _PK2.scan_blk(kk.detach(), g.detach(), qq.detach(), fr.detach(), temp.detach(),
                                                   self.N, self.F, self.G if _g16 else _Ga, self.pool_add, self.dk, self.wblk)
                    elif self.wblk > 1:
                        _L, _R = _pool_scan_blk_impl(kk, v, g, qq, fr, temp, self.N, self.F, self.G, self.pool_add, self.dk, self.wblk)
                    elif _PK2 is not None:
                        with torch.no_grad():
                            _L, _R = _PK2.scan_fwd(kk.detach(), g.detach(), qq.detach(), fr.detach(), temp.detach(),
                                                   self.N, self.F, self.G, self.pool_add, self.dk, self.pool_mind)
                    elif _PK is not None and hasattr(_PK, "scan_fwd") and int(_os.environ.get("POOL_TRITON_SCAN", "0")):
                        assert self.pool_mind == 0.0, "the Triton scan has no erase rule"
                        _L, _R = _PK.scan_fwd(kk, g, qq, fr, temp, self.N, self.F, self.G, self.pool_add, self.dk)
                    else:
                        _L, _R = _pool_scan_fast(kk, v, g, qq, fr, temp, self.N, self.F, self.G, self.pool_add, self.dk, self.pool_mind)
                    _ms = (_SnapsAllocCuda.apply(_L, g, self.pool_add, self.dk) if _PK2 is not None and hasattr(_PK2, "snaps_bwd")
                           else _pool_snaps_alloc(_L, g, self.pool_add, self.dk))
                    if _g16:                                   # stride-8 view for the address kernel: each stride-16 snapshot twice
                        _NBa = (kk.shape[1] + _Ga - 1) // _Ga
                        _cmp = _PK2.compact(_L.repeat_interleave(_rr, dim=1)[:, :_NBa].contiguous(),
                                            _ms.detach().repeat_interleave(_rr, dim=1)[:, :_NBa].contiguous(), _Ga)
                    else:
                        _cmp = _PK2.compact(_L, _ms.detach(), _Ga) if _PK2 is not None else None
                    if _PK2 is not None:
                        _st = _AddrSTCuda.apply(qq, kk, _R, fr, temp, _cmp, self.N, self.F, _Ga, int(self.wblk > 1))
                    else:
                        _st = _AddrSTBlocks.apply(qq, kk, _L, _ms, _R, fr, temp, self.G, int(self.wblk > 1))
                    _Kver = kk
                    _Vver = (v * g.unsqueeze(-1) * _st.unsqueeze(-1)).to(v.dtype)
                    # gqa52: one fact list per 4 consecutive blocks for the grouped reader kernels (128-dim keys)
                    if _rr > 1 and not _g16:                   # the reader's snapshots at stride G (see _Ga above)
                        _L, _ms = _L[:, ::_rr].contiguous(), _ms[:, ::_rr]
                    _gl = (_PK2.compact_g(_L, _ms.detach(), self.G)
                           if _PK2 is not None and hasattr(_PK2, "compact_g") and _PK2.grouped_ok(self.dk, self.G * self.NQ) and self.dv == self.dk else None)
                    if _rr > 1:                                # gqa57b: the stride-G compact list is only read when there is no grouped list
                        _cmp = _PK2.compact(_L, _ms.detach(), self.G) if _gl is None else None
                    mem = ("poolfast", _Kver, _Vver, _L, _ms, _cmp, _gl)
                    if _rgf is not None:
                        assert _gl is not None, "sh_rgate needs the grouped CUDA reader (128-dim keys, 32 queries per block)"
                        mem = mem + (_rgf,)                   # gqa57: the read gate, mem[7]
                else:
                    assert self.pool_mind == 0.0, "the reference scan (CPU / POOL_REF) has no erase rule"
                    assert _rgf is None, "sh_rgate: only the grouped CUDA reader has the read gate"
                    mem = (_pool_scan_ref_blk(kk, v, g, qq, fr, temp, self.N, self.F, self.G, self.pool_add, self.dk, self.wblk) if self.wblk > 1
                           else _pool_scan_ref(kk, v, g, qq, fr, temp, self.N, self.F, self.G, self.pool_add, self.dk))
            else:
                # gqa48 KV_SNAP16: the kernels hand over what the readers use (bf16 snapshots + squared key norms) when no other
                # code path touches the float32 snapshots: no relative stamps, no second (rotated) scan, no value
                # normalisation, no storage quantisation, a bf16 model.
                _s16 = (kv_scan16 is not None and kk.is_cuda and not self.rel_on and bool(self.hard) and bool(self.kdetach)
                        and bool(self.occbin) and not self.vnorm and not (self.qbits or (_QBITS_EVAL if not self.training else 0))
                        and (not self.rope or self.rope_inplace) and x.dtype == torch.bfloat16
                        and self.dk == self.dv and self.dk in (64, 128))
                _am = None
                if self.rel_on and kk.is_cuda:
                    assert kv_scan_g is not None and _os.environ.get("KV_CUDA", "0") == "1", "sh_rel on a GPU needs KV_CUDA=1"
                    kbuf, buf, _am = kv_scan_g(kk.float(), v.float(), g, fr, self.N, temp, G=self.G,
                                               hard=self.hard, hard_gate=self.hard_gate, detach_addr=bool(self.kdetach), q=qq,
                                               occ_bin=self.occbin, return_am=True)
                elif self.rel_on:
                    assert self.hard, "sh_rel needs the hard write address"
                    kbuf, buf, _wd = ref_scan_kv(kk.float(), v.float(), g, fr, self.N, temp, G=self.G,
                                                 hard=self.hard, hard_gate=self.hard_gate, detach_addr=bool(self.kdetach),
                                                 pin=False, q=qq, occ_bin=self.occbin, return_w=True)
                    _am = _wd.detach().argmax(-1)                                      # (B,T,Hs): the row each step wrote
                elif _s16 and kv_scan_vc is not None:
                    # gqa49 KV_VREAD=2: the copies as KV_GACC's, plus the versions and their flat index for the readers' backward
                    _hold = []
                    kbuf, buf, _kver, _vver, _ver, _nsq16, _sK, _sV = kv_scan_vc(kk.float(), v.float(), g, fr, self.N, temp, self._gR, self.G * self.NQ, _hold,
                                                                                 G=self.G, hard=True, hard_gate=self.hard_gate, detach_addr=True, q=qq, occ_bin=True)
                    _ver = (_kver, _vver, _ver)
                elif _s16 and kv_scan_vr is not None:
                    # gqa49 KV_VREAD: kbuf / buf are the bf16 row VERSIONS (B,Hs,T+1,D), _ver the version each row holds at each
                    # copy time; nsq, slots and the factor list are KV_GACC's
                    _hold = []
                    kbuf, buf, _ver, _nsq16, _sK, _sV = kv_scan_vr(kk.float(), v.float(), g, fr, self.N, temp, self._gR, self.G * self.NQ, _hold,
                                                                   G=self.G, hard=True, hard_gate=self.hard_gate, detach_addr=True, q=qq, occ_bin=True)
                elif _s16 and kv_scan16g is not None:
                    # + per reader two zero slots (scores, read) whose gradients are that reader's gradient factors; _hold
                    #   collects the readers' forward factors (queries, read weights) for the write's backward
                    _hold = []
                    kbuf, buf, _nsq16, _sK, _sV = kv_scan16g(kk.float(), v.float(), g, fr, self.N, temp, self._gR, self.G * self.NQ, _hold,
                                                             G=self.G, hard=True, hard_gate=self.hard_gate, detach_addr=True, q=qq, occ_bin=True)
                elif _s16:
                    # kbuf / buf are ALREADY the bf16 snapshots the readers get; _nsq16 is sum(kbuf_float32 ** 2, -1)
                    kbuf, buf, _nsq16 = kv_scan16(kk.float(), v.float(), g, fr, self.N, temp, G=self.G,
                                                  hard=True, hard_gate=self.hard_gate, detach_addr=True, q=qq, occ_bin=True)
                elif kv_scan_g is not None and kk.is_cuda:
                    kbuf, buf = kv_scan_g(kk.float(), v.float(), g, fr, self.N, temp, G=self.G,
                                          hard=self.hard, hard_gate=self.hard_gate, detach_addr=bool(self.kdetach), q=qq,
                                          occ_bin=self.occbin)
                else:
                    # pin=False: compute what the Triton kernel computes.  The reference's default pins the
                    # score of a near-zero row to 0 and the kernel does not -- measured 20% apart on real
                    # inputs at this shape, so a CPU battery would score a model it was never trained as.
                    kbuf, buf = ref_scan_kv(kk.float(), v.float(), g, fr, self.N, temp, G=self.G,
                                            hard=self.hard, hard_gate=self.hard_gate, detach_addr=bool(self.kdetach),
                                            pin=False, q=qq, occ_bin=self.occbin)
                _relst = None
                if self.rel_on:
                    # the gate the scan applied: row <- (1 - g) row + g new
                    _ge = (g > 0.5).to(g.dtype) if self.hard_gate else g
                    _relst = _R.rel_stamps(_am, _ge, self.G, self.N, self.rel_k, self.rel_gmin)
                _kext = None
                if self.rope and not self.rope_inplace:
                    # sh_rope: the first dr key dimensions, rotated by the write time, blended into the rows by a SECOND
                    # run of the same scan as its value input (same keys, write queries and gates -> the same hard addresses;
                    # the CUDA kernel needs DV == DK, so the rotated copy cannot ride the first run as extra channels).
                    # Zero-padded to dk when sh_rope_frac < 1.
                    _wl = _RP.wavelengths(self.rope_dr // 2, *self.rope_w, device=x.device)
                    _kr = _RP.rot_key(kk[..., :self.rope_dr].float(), _wl)
                    if self.rope_dr < self.dk:
                        _kr = F.pad(_kr, (0, self.dk - self.rope_dr))
                    if kv_scan_g is not None and kk.is_cuda:
                        _kb2, _kext = kv_scan_g(kk.float(), _kr, g, fr, self.N, temp, G=self.G,
                                                hard=self.hard, hard_gate=self.hard_gate, detach_addr=bool(self.kdetach), q=qq,
                                                occ_bin=self.occbin)
                    else:
                        _kb2, _kext = ref_scan_kv(kk.float(), _kr, g, fr, self.N, temp, G=self.G,
                                                  hard=self.hard, hard_gate=self.hard_gate, detach_addr=bool(self.kdetach),
                                                  pin=False, q=qq, occ_bin=self.occbin)
                    del _kb2
                    _kext = _kext[..., :self.rope_dr]
                if self.vnorm:
                    buf = _vnorm(buf)
                # NANFIX (memlm_kv): clamp the squared norm BEFORE the sqrt, so a never-written (exactly
                # zero) row has no infinite derivative in the backward.
                qb = self.qbits or (_QBITS_EVAL if not self.training else 0)
                if self.rope and not self.rope_inplace:
                    # the READ key is [key, rotated copy]; one norm over both.  'ever written' stays that of the key itself.
                    # Storage quantisation (sh_qbits / the trainer's QAT phase, which fires at 80% of the run -- probe44b died
                    # there on an assert): the stored state IS [key, rotated copy], so both are quantised, as one key.
                    _rk = torch.cat([kbuf, _kext], -1)
                    if qb:
                        mem = _quantize_mem(_rk, buf, qb, self.qgroup)
                        mem = (mem[0].to(x.dtype), mem[1].to(x.dtype), mem[2], mem[3] & (kbuf.pow(2).sum(-1) > 1e-12))
                    else:
                        mem = (_rk.to(x.dtype), buf.to(x.dtype), torch.rsqrt(_rk.pow(2).sum(-1).clamp_min(1e-12)), kbuf.pow(2).sum(-1) > 1e-12)
                elif qb:
                    # quantised ONCE here, in fp32, then cast: every reader sees the same stored copy
                    mem = _quantize_mem(kbuf, buf, qb, self.qgroup)
                    mem = (mem[0].to(x.dtype), mem[1].to(x.dtype), mem[2], mem[3])
                elif _s16 and (kv_scan_vr is not None or kv_scan_vc is not None):
                    # an 8-tuple.  KV_VREAD=1: versions + the index.  KV_VREAD=2: copies + (key versions, value versions, flat index).
                    # Nothing here is differentiable: the gradient comes back through the slots, as factors.
                    mem = (kbuf, buf, torch.rsqrt(_nsq16.clamp_min(1e-12)), _nsq16 > 1e-12, _sK, _sV, _hold, _ver)
                elif _s16 and kv_scan16g is not None:
                    # the snapshots go to the readers DETACHED: their gradient comes back through the slots, as factors
                    mem = (kbuf.detach(), buf.detach(), torch.rsqrt(_nsq16.clamp_min(1e-12)), _nsq16 > 1e-12, _sK, _sV, _hold)
                elif _s16:
                    mem = (kbuf, buf, torch.rsqrt(_nsq16.clamp_min(1e-12)), _nsq16 > 1e-12)
                else:
                    nsq = kbuf.pow(2).sum(-1)                                          # fp32, once
                    mem = (kbuf.to(x.dtype), buf.to(x.dtype), torch.rsqrt(nsq.clamp_min(1e-12)), nsq > 1e-12)
        # window
        if self.nowin:
            assert self.is_reader, "a layer with no window and no memory read would not mix tokens at all"
            delta = None
        else:
            if _K._ROPE and _tabw is not None:                # gqa48 KV_ROPETAB
                _rp = lambda z: _rope_tab(z, _K._ROPE_FRAC, _tabw)
            else:
                _rp = (lambda z: _K._rope(z, frac=_K._ROPE_FRAC)) if _K._ROPE else (lambda z: z)
            cq = _rp(pcq.reshape(B, T, KVH, kvd)).transpose(1, 2)
            ck = _rp(pck.reshape(B, T, KVH, kvd)).transpose(1, 2)
            cv = pcv.reshape(B, T, KVH, kvd).transpose(1, 2)
            _sw = (_SWIN and cq.is_cuda and self.W % 64 == 0 and self.W == 64 and kvd % 16 == 0
                   and (not self._wq2 or self.kvnq == 2))
            if _sw:                                         # gqa57a KV_SWIN: both query sets in one sliding-window kernel
                cq2 = None
                if self._wq2:
                    _q2l, _o2l = self._wq2
                    cq2 = _rp((_q2l(x) if _q2pre is None else _q2pre).reshape(B, T, KVH, kvd)).transpose(1, 2)
                _ow = _swin_call(cq, cq2, ck, cv, self.W)       # (B, KVH, R, T, kvd)
                delta = self.wo_kv(_ow[:, :, 0].transpose(1, 2).reshape(B, T, KVH * kvd))
                if self._wq2:
                    delta = delta + _o2l(_ow[:, :, 1].transpose(1, 2).reshape(B, T, KVH * kvd))
            else:
                kvr = self._window(cq, ck, cv, T).transpose(1, 2)
                delta = self.wo_kv(kvr.reshape(B, T, KVH * kvd))
            if self._wq2 and not _sw:
                # kv_nq: Q-1 more queries per K/V head, a SEPARATE window call so the original heads' maths is unchanged
                _q2l, _o2l = self._wq2
                _r = self.kvnq - 1
                cq2 = _rp((_q2l(x) if _q2pre is None else _q2pre).reshape(B, T, KVH * _r, kvd)).transpose(1, 2)
                kvr2 = self._window(cq2, ck.repeat_interleave(_r, dim=1), cv.repeat_interleave(_r, dim=1), T).transpose(1, 2)
                delta = delta + _o2l(kvr2.reshape(B, T, KVH * _r * kvd))
        if self.is_reader:
            assert mem is not None, "a reader layer ran before the writer layer"
            if self.pool:
                rd = _pool_read(self, mem, x, _qpre, _tabm if self.rope_plain else None)
            else:
                # gqa48 KV_GACC: a 7-tuple carries this memory's zero slots (one pair per reader) and the factor list
                _ga = (mem[4][self._gr], mem[5][self._gr], mem[6]) if len(mem) >= 7 else None
                kbuf, buf, kinv, valid = mem[:4]
                _vr = mem[7] if len(mem) == 8 else None            # gqa49 KV_VREAD: the row versions' index, or None (laid-out copies)
                # no activation checkpoint: at stride G the read's saved tensors are G x smaller and the
                # recompute would cost more than the memory it frees
                # sh_rel: the writer layer reads the stamps it has just built; later readers get them from mems
                _rst = (_relst if self.is_writer else mems.get(self.mid + "_rel")) if self.rel_on else None
                rd = self._read(kbuf, buf, kinv, valid, x, _rst, _ga, _qpre, _tabm if self.rope_plain else None, _vr)
            _dr = self.wo_tk(rd.reshape(B, T, self.Hs * self.NQ * self.dv))
            delta = _dr if delta is None else delta + _dr
        if self.is_writer:
            mems = dict(mems); mems[self.mid] = mem
        if self.is_reader and len(mem) == 8 and isinstance(mem[7], tuple) and self._gr == self._gR - 1:
            # gqa49 KV_VREAD=2: this was the memory's last reader -- let the copies go (the backward lays them out again)
            mems = dict(mems); mems[self.mid] = None
            if self.rel_on:
                mems[self.mid + "_rel"] = _relst
        return delta, mems


class _PermRows(torch.autograd.Function):
    """y = x[idx] for a PERMUTATION idx; the backward is the inverse gather g[inv].  Autograd's own
    backward for indexing is an atomic bf16 index_add, which does not know idx is a permutation."""
    @staticmethod
    def forward(ctx, x, idx, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        return g.index_select(0, inv), None, None


class ExactMoE(_M5.MoE):
    """memlm_m5.MoE with the SAME maths and none of the padding.

    On this GPU (Ampere) memlm_m5 cannot use torch._grouped_mm (Hopper only) and falls to a fixed
    [E, C, D] capacity buffer with C = cap * N * k / E.  At the trainer's cap 2.0 with 4 experts top-2
    that is C = N: every expert computes ALL N rows while its real load is ~N/2, so half the FFN
    matmul work is padding.  cap 2.0 is also exactly what makes that path zero-drop (no expert can
    receive more than N), so the function computed is: every (token, expert) pair, weighted, summed.
    This computes that same function on the real rows only -- sort the N*k pairs by expert, one
    matmul chain per expert on its own slice, un-sort, sum the k contributions per token -- with both
    permutations as gathers (no atomics).  The four slice sizes need one host sync per layer, and
    vary every call, so this stays OUT of torch.compile."""

    def forward(self, x, route=None):
        """GMMMOE (A100): the sorted path's exact maths (same sort, same per-expert slices, same un-sort and
        k-sum), but the per-expert matmul chains are ONE torch._grouped_mm per weight with the slice offsets
        kept ON THE GPU -- no host sync, no data-dependent shapes, so it compiles inside the block.  Only the
        real (token, expert) rows are computed (unlike DENSEMOE's all-4-experts)."""
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        N = xf.shape[0]
        topi, topv = self.route(xf) if route is None else route
        flat_e = topi.reshape(-1)                                      # (N*k,), token-major
        order = torch.argsort(flat_e, stable=True)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        counts = torch.zeros(self.E, dtype=torch.long, device=x.device).scatter_add_(0, flat_e, torch.ones_like(flat_e))
        offs = torch.cumsum(counts, 0).to(torch.int32)
        xs = _PermRows.apply(xf.repeat_interleave(self.k, 0), order, inv)
        h = F.silu(torch._grouped_mm(xs, self.w1, offs=offs)) * torch._grouped_mm(xs, self.w3, offs=offs)
        ys = torch._grouped_mm(h, self.w2, offs=offs)
        ys = ys * topv.reshape(-1)[order].unsqueeze(-1).to(xs.dtype)
        out = _PermRows.apply(ys, inv, order).view(N, self.k, D).sum(1)
        self.drop = torch.zeros((), device=x.device)
        expected = N * self.k / self.E
        with torch.no_grad():
            c = counts.float()
            self.util = (c / max(N * self.k, 1)).detach()
            self.maxvio = ((c.max() - expected) / expected).detach()
            if self.training:
                self.ebias += self.u * torch.sign(expected - c)
        return out.view(B, T, D)

    @torch.compiler.disable
    def forward_sorted(self, x, route=None):
        if self.use_loop:
            return super().forward(x, route)
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        N = xf.shape[0]
        topi, topv = self.route(xf) if route is None else route
        flat_e = topi.reshape(-1)                                      # (N*k,), token-major
        order = torch.argsort(flat_e, stable=True)
        inv = torch.empty_like(order); inv[order] = torch.arange(order.numel(), device=order.device)
        counts = torch.bincount(flat_e, minlength=self.E)
        sizes = counts.tolist()                                        # the one host sync
        xs = _PermRows.apply(xf.repeat_interleave(self.k, 0), order, inv)
        # unbind, not w1[e]: indexing makes autograd build a FULL-size zero gradient per expert and add
        # the four (measured: the bf16 add went 18 -> 44 ms and a fill kernel appeared); unbind's
        # backward is a single stack
        w1, w3, w2 = self.w1.unbind(0), self.w3.unbind(0), self.w2.unbind(0)
        ys = []
        for e, ch in enumerate(xs.split(sizes, 0)):
            if ch.shape[0] == 0:
                continue
            ys.append((F.silu(ch @ w1[e]) * (ch @ w3[e])) @ w2[e])
        ys = torch.cat(ys, 0) * topv.reshape(-1)[order].unsqueeze(-1).to(xs.dtype)
        out = _PermRows.apply(ys, inv, order).view(N, self.k, D).sum(1)
        self.drop = torch.zeros((), device=x.device)
        expected = N * self.k / self.E
        with torch.no_grad():
            c = counts.float()
            self.util = (c / max(N * self.k, 1)).detach()
            self.maxvio = ((c.max() - expected) / expected).detach()
            if self.training:
                self.ebias += self.u * torch.sign(expected - c)
        return out.view(B, T, D)


class SharedBlock(nn.Module):
    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.mix = SharedMixer(c, layer_idx)
        self.use_moe = bool(c.moe)
        if self.use_moe:
            self.ffn = ExactMoE(c)
        else:
            self.w1 = nn.Linear(c.d_model, c.d_ff, bias=False)
            self.w3 = nn.Linear(c.d_model, c.d_ff, bias=False)
            self.w2 = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x, mem=None):
        d, mem = self.mix(self.n1(x), mem)       # mem: {memory id: (kbuf, buf, kinv, valid)}
        x = x + d
        h = self.n2(x)
        x = x + (self.ffn(h) if self.use_moe else self.w2(F.silu(self.w1(h)) * self.w3(h)))
        return x, mem


class MemLM(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d_model)
        self.pre_blocks = nn.ModuleList([_M5.PreFFN(c) for _ in range(c.pre)])
        self.blocks = nn.ModuleList([SharedBlock(c, i) for i in range(c.layers)])
        self.nf = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.head.weight = self.emb.weight                     # tied, as memlm_kv's default
        self.kdec = self.krep = self.wbud = None
        self.xsel = self.osel = None
        self.util = self.maxvio = self.drop = None
        self.apply(self._init)
        # sh_pos: the position projections start at ZERO (after the global init, which would overwrite them), so the
        # model computes exactly the sh_pos=0 function at step 0 and learns how much position to use.
        for b in self.blocks:
            for _n in ("pos_k", "pos_q", "pos_wq", "fr_proj"):
                if hasattr(b.mix, _n):
                    nn.init.zeros_(getattr(b.mix, _n).weight)
            if getattr(b.mix, "rgate", False):               # gqa57 read gate: its rows of the fused projection start at ZERO
                with torch.no_grad():
                    b.mix.w_in.weight[-b.mix.Hs:].zero_()
        # write queries: registered AFTER everything else so they come last in model.parameters(); each starts as
        # an exact copy of its writer's key projection (same function at the switch)
        if int(getattr(c, "sh_wq", 0)):
            self.write_q = nn.ModuleDict()
            for i, b in enumerate(self.blocks):
                mx = b.mix
                if mx.is_writer:
                    lin = nn.Linear(c.d_model, mx.Hs * mx.dk, bias=False)
                    k0 = sum(mx.sizes[:4]); k1 = k0 + mx.Hs * mx.dk                # the key rows of the fused w_in
                    with torch.no_grad():
                        if float(getattr(c, "sh_wq_std", 0.0)) > 0:
                            lin.weight.normal_(0.0, float(c.sh_wq_std))
                        else:
                            lin.weight.copy_(mx.w_in.weight[k0:k1] * float(getattr(c, "sh_wq_sign", 1.0)))
                    self.write_q[str(i)] = lin
                    mx._wq = [lin]
        # sh_wqk: registered AFTER write_q so its weight is the LAST 2-D parameter and its bias the LAST 1-D one;
        # zero weight AND bias -> a = tanh(0) = 0 for every token: the sh20 function exactly at the switch
        if int(getattr(c, "sh_wqk", 0)):
            assert int(getattr(c, "sh_wq", 0)), "sh_wqk needs sh_wq"
            self.write_qk = nn.ModuleDict()
            for i, b in enumerate(self.blocks):
                mx = b.mix
                if mx.is_writer:
                    lin = nn.Linear(c.d_model, mx.Hs, bias=True)
                    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
                    self.write_qk[str(i)] = lin
                    mx._wqk = [lin]
        # sh_rsharp: registered LAST (after write_q / write_qk) so the new weights are the LAST ids of the decay group and a
        # resumed optimizer state can be re-indexed exactly (convert_rs.py); weight ZERO -> multiplier exp(0) = 1, bitwise
        if float(getattr(c, "sh_rsharp", 0.0)) > 0:
            self.read_s = nn.ModuleDict()
            for i, b in enumerate(self.blocks):
                mx = b.mix
                if mx.is_reader:
                    lin = nn.Linear(c.d_model, mx.Hs * mx.NQ, bias=False)
                    nn.init.zeros_(lin.weight)
                    self.read_s[str(i)] = lin
                    mx._rsq = [lin]
        # kv_nq: registered LAST (after read_s): all q2 weights, then all o2 weights -> the last 2-D ids of the decay group,
        # so a resumed optimizer state can be re-indexed exactly (convert_kvnq.py).  o2 ZERO -> the kv_nq=1 function.
        if int(getattr(c, 'kv_nq', 1)) > 1:
            self.win_q2 = nn.ModuleDict(); self.win_o2 = nn.ModuleDict()
            _wl = [(i, b.mix) for i, b in enumerate(self.blocks) if b.mix.wo_kv is not None]
            for i, mx in _wl:
                lin = nn.Linear(c.d_model, mx.KVH * (c.kv_nq - 1) * mx.kvd, bias=False)
                nn.init.normal_(lin.weight, std=0.02)
                self.win_q2[str(i)] = lin
            for i, mx in _wl:
                lin = nn.Linear(mx.KVH * (c.kv_nq - 1) * mx.kvd, c.d_model, bias=False)
                nn.init.zeros_(lin.weight)
                self.win_o2[str(i)] = lin
                mx._wq2 = [self.win_q2[str(i)], lin]
        # sh_rel: registered LAST (after win_q2 / win_o2).  Output per (head, read query): [strength, log-distance, log-precision].
        # Strength rows: ZERO weight and bias -> boost 0 for every token, the sh_rel=0 function bitwise.  Log-distance bias:
        # the requested distances start spread geometrically from 8 to 512 tokens over the (query, head) pairs.
        # Log-precision bias: precision 1 (a tolerance of a factor e either side).
        if int(getattr(c, 'sh_rel', 0)):
            self.read_rel = nn.ModuleDict()
            for i, b in enumerate(self.blocks):
                mx = b.mix
                if mx.is_reader:
                    nhq = mx.Hs * mx.NQ
                    lin = nn.Linear(c.d_model, nhq * 3, bias=True)
                    with torch.no_grad():
                        lin.weight.normal_(0.0, 0.02)
                        lin.weight.view(nhq, 3, c.d_model)[:, 0].zero_()
                        _b = lin.bias.view(mx.Hs, mx.NQ, 3)
                        _b[..., 0].zero_()
                        _rank = (torch.arange(mx.NQ)[None, :] * mx.Hs + torch.arange(mx.Hs)[:, None]).float() / max(nhq - 1, 1)
                        _mu0 = math.log(8.0) + (math.log(512.0) - math.log(8.0)) * _rank
                        _b[..., 1].copy_(5.0 * torch.atanh((_mu0 - 4.5) / 5.0))
                        _b[..., 2].fill_(4.0 * math.atanh(-0.25))
                    self.read_rel[str(i)] = lin
                    mx._rel = [lin]
        # sh_rope: registered LAST.  rope_q: the dr extra query dimensions per (head, read query), initialised like every
        # other projection.  rope_d: [distance, tolerance] per (head, read query); ZERO weight, so at step 0 the request
        # does not depend on the token: the distances start spread geometrically from 1 to ~500 tokens over the
        # (query, head) pairs -- query 0 near, the last query far -- and the tolerance at 5% of the distance.
        if int(getattr(c, 'sh_rope', 0)) in (1, 2):          # mode 3 (plain rotary) adds no parameters
            self.rope_q = nn.ModuleDict(); self.rope_d = nn.ModuleDict()
            _rl = [(i, b.mix) for i, b in enumerate(self.blocks) if b.mix.is_reader and b.mix.rope and not b.mix.rope_plain]
            for i, mx in _rl:
                if mx.rope_inplace:
                    continue                              # sh_rope=2: no extra query dimensions
                lin = nn.Linear(c.d_model, mx.Hs * mx.NQ * mx.rope_dr, bias=False)
                nn.init.normal_(lin.weight, std=0.02)
                self.rope_q[str(i)] = lin
            for i, mx in _rl:
                nhq = mx.Hs * mx.NQ
                lin = nn.Linear(c.d_model, nhq * 2, bias=True)
                with torch.no_grad():
                    lin.weight.zero_()
                    _b = lin.bias.view(mx.Hs, mx.NQ, 2)
                    _rank = (torch.arange(mx.NQ)[None, :] * mx.Hs + torch.arange(mx.Hs)[:, None]).float() / max(nhq - 1, 1)
                    _b[..., 0].copy_(_RP.raw_for_distance(torch.exp(math.log(512.0) * _rank)))
                    _b[..., 1].zero_()
                self.rope_d[str(i)] = lin
                mx._rope = [None if mx.rope_inplace else self.rope_q[str(i)], lin]

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def set_moe_loop(self, flag: bool):
        if self.c.moe:
            for b in self.blocks:
                b.ffn.use_loop = flag

    def forward(self, idx, states=None, return_states=False, skip_head=False, src=None):
        assert states is None and not return_states, "memlm_sh: no state carry across calls"
        x = self.emb(idx)
        for pb in self.pre_blocks:
            x = pb(x)
        mem = {}
        if _ROPETAB:
            # gqa48: rotation tables for this sequence length, built (once, cached) outside the compiled blocks
            _T = idx.shape[1]; _m0 = self.blocks[0].mix
            if _K._ROPE and not all(b.mix.nowin for b in self.blocks):
                _R0 = _m0.kvd if _K._ROPE_FRAC >= 1.0 else (int(_m0.kvd * _K._ROPE_FRAC) // 2) * 2
                if _R0 > 0:
                    mem["_tabw"] = _tab_window(_T, _R0 // 2, x.device)
            _mr = [b.mix for b in self.blocks if b.mix.rope and b.mix.rope_inplace]
            if _mr:
                assert all(m.rope_dr == _mr[0].rope_dr and m.rope_w == _mr[0].rope_w for m in _mr)
                mem["_tabm"] = _tab_mem(_T, _mr[0].rope_dr // 2, _mr[0].rope_w[0], _mr[0].rope_w[1], x.device, _mr[0].rope_w[2], _mr[0].rope_w[3])
        for b in self.blocks:
            x, mem = b(x, mem)
        if float(getattr(self.c, "krep", 0.0)) > 0:
            _lr = [b.mix.krep_loss for b in self.blocks if b.mix.krep_loss is not None]
            self.krep = torch.stack(_lr).sum() if _lr else None
        else:
            self.krep = None
        x = self.nf(x)
        if not skip_head:
            x = self.head(x)
        if self.c.moe:
            us = [b.ffn.util for b in self.blocks if b.ffn.util is not None]
            self.util = torch.stack(us).mean(0) if us else None
            mv = [b.ffn.maxvio for b in self.blocks if b.ffn.maxvio is not None]
            self.maxvio = torch.stack(mv).max() if mv else None
            dr = [b.ffn.drop for b in self.blocks if b.ffn.drop is not None]
            self.drop = torch.stack(dr).max() if dr else None
        return x


# ============================== gqa50 POOL MEMORY (reference) ==============================
def _pool_mask(m, D):
    """continuous prefix mask: dim d active weight clamp(m - d, 0, 1). m (...) real."""
    ar = torch.arange(D, device=m.device, dtype=torch.float32)
    return (m.unsqueeze(-1).float() - ar).clamp(0.0, 1.0)


def _pool_alloc(weights, valid, D, add):
    """weights (B,H,N,F) fp32, valid bool -> m (B,H,N,F) fp32: pool P=D+add*(n-1), split by weight."""
    w = weights * valid
    sw = w.sum(-1, keepdim=True).clamp_min(1e-6)
    n = valid.to(torch.float32).sum(-1, keepdim=True)
    P = float(D) + float(add) * (n - 1.0).clamp_min(0.0)
    m = (P * w / sw).clamp(min=0.0, max=float(D))
    return torch.where(valid, m, torch.zeros_like(m))


def _pool_scan_ref(kk, vv, g, qq, fr, temp, N, F, G, add_dim, D):
    """Reference multi-fact pool memory write scan. Returns ('pool', keys, vals, m, valid) snapshots at block starts.
    keys / vals: (B,NB,H,N,F,D) ; m: (B,NB,H,N,F) ; valid: (B,NB,H,N,F) bool.
    kk/vv: (B,T,H,D); g/qq: (B,T,H),(B,T,H,D); fr scalar or (B,T,H); temp scalar."""
    B, T, H, _ = kk.shape
    dev = kk.device
    kf = kk.float(); vf = vv.float(); gf = g.float()
    keys = torch.zeros(B, H, N, F, D, device=dev, dtype=torch.float32)
    vals = torch.zeros(B, H, N, F, D, device=dev, dtype=torch.float32)
    wts = torch.zeros(B, H, N, F, device=dev, dtype=torch.float32)
    valid = torch.zeros(B, H, N, F, device=dev, dtype=torch.bool)
    m = torch.zeros(B, H, N, F, device=dev, dtype=torch.float32)
    snaps = []
    NB = (T + G - 1) // G
    for t in range(T):
        if t % G == 0:
            snaps.append((keys, vals, m, valid))
        q = qq[:, t].float() if qq is not None else kf[:, t]
        qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        mask = _pool_mask(m, D)
        km = keys * mask
        kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
        cos = torch.einsum("bhd,bhnfd->bhnf", qn, km) / kn
        cos = torch.where(valid, cos, torch.full_like(cos, -1e30))
        anyv = valid.any(-1)
        rs = cos.max(-1).values
        rs = torch.where(anyv, rs, torch.zeros_like(rs))
        fr_t = fr[:, t].unsqueeze(-1) if fr.dim() == 3 else fr
        occ = anyv.to(rs.dtype)
        z = temp * rs - fr_t * occ
        empty = ~anyv
        first = empty & (empty.to(torch.int32).cumsum(-1) == 1)
        z = torch.where(anyv | first, z, torch.full_like(z, -1e30))
        a_all = torch.softmax(z, -1)
        r = z.argmax(-1)                                  # (B,H)
        a_r = a_all.gather(-1, r.unsqueeze(-1))
        st = 1.0 + a_r - a_r.detach()                     # straight-through scalar for the chosen row

        idxr = r.view(B, H, 1, 1).expand(B, H, 1, F)
        valid_r = valid.gather(2, idxr).squeeze(2)        # (B,H,F)
        wts_r = wts.gather(2, idxr).squeeze(2)
        keys_idx = r.view(B, H, 1, 1, 1).expand(B, H, 1, F, D)
        keys_r = keys.gather(2, keys_idx).squeeze(2)
        valid_r_new = valid_r
        # choose lane: first invalid, else min weight
        inv = ~valid_r
        has_inv = inv.any(-1)
        first_inv = inv & (inv.to(torch.int32).cumsum(-1) == 1)
        lane_inv = first_inv.to(torch.int32).argmax(-1)
        wmask = torch.where(valid_r, wts_r, torch.full_like(wts_r, float("inf")))
        lane_min = wmask.argmin(-1)
        lane = torch.where(has_inv, lane_inv, lane_min)   # (B,H)

        base = r * F + lane                                # (B,H)
        newk = kf[:, t]                                    # (B,H,D)
        newv = vf[:, t] * st * gf[:, t].unsqueeze(-1)
        neww = gf[:, t]

        keys = keys.clone(); vals = vals.clone(); wts = wts.clone(); valid = valid.clone()
        keys.view(B, H, N * F, D).scatter_(2, base.view(B, H, 1, 1).expand(B, H, 1, D), newk.unsqueeze(2))
        vals.view(B, H, N * F, D).scatter_(2, base.view(B, H, 1, 1).expand(B, H, 1, D), newv.unsqueeze(2))
        wts.view(B, H, N * F).scatter_(2, base.unsqueeze(-1), neww.unsqueeze(-1))
        valid.view(B, H, N * F).scatter_(2, base.unsqueeze(-1), torch.ones(B, H, 1, device=dev, dtype=torch.bool))
        m = _pool_alloc(wts, valid, D, add_dim)

    keys_snap = torch.stack([x[0] for x in snaps], dim=1)
    vals_snap = torch.stack([x[1] for x in snaps], dim=1)
    m_snap = torch.stack([x[2] for x in snaps], dim=1)
    valid_snap = torch.stack([x[3] for x in snaps], dim=1)
    return ("pool", keys_snap, vals_snap, m_snap, valid_snap)


def _pool_read(mix, mem, x, qpre=None, tabm=None):
    """Reader for pool memory: per-fact masked cosine scores, softmax over all (slot,fact) entries."""
    if mem[0] == "poolfast":
        return _pool_read_fast(mix, mem, x, qpre, tabm)
    if getattr(mix, "sfill", 0):
        raise NotImplementedError("sh_signfill: only the grouped CUDA reader (poolcu2/reader_g.cu) has the sign fill")
    tag, keys, vals, m_snap, valid_snap = mem
    B, T, _ = x.shape
    Hs, NQ, dk, dv, G = mix.Hs, mix.NQ, mix.dk, mix.dv, mix.G
    NB = (T + G - 1) // G
    Tp = NB * G
    M = G * NQ
    q = mix.tk_q(x) if qpre is None else qpre
    if mix.pos:
        _pc = _pos_code(T, x.device, *mix.pos_args)
        if mix.pos_scale != 1.0:
            _pc = _pc * mix.pos_scale
        q = q + mix.pos_q(_pc.to(mix.pos_q.weight.dtype))[None]
    q = q.reshape(B, T, Hs, NQ, dk)
    if mix.rope_plain:
        dr = mix.rope_dr
        q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
        if tabm is not None:
            q = torch.cat([_rot_key_tab(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), tabm).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
        else:
            _wl = _RP.wavelengths(dr // 2, *mix.rope_w, device=x.device)
            q = torch.cat([_RP.rot_key(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), _wl).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
    else:
        q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
    if Tp != T:
        q = F.pad(q, (0, 0, 0, 0, 0, 0, 0, Tp - T))
    q = q.reshape(B, NB, G, Hs, NQ, dk).permute(0, 1, 3, 2, 4, 5).reshape(B, NB, Hs, M, dk)

    keys_t = keys.to(x.dtype); vals_t = vals.to(x.dtype)
    mask = _pool_mask(m_snap, dk)                          # (B,NB,Hs,N,F,dk)
    km = keys_t * mask.to(keys_t.dtype)
    kn = km.float().pow(2).sum(-1).sqrt().clamp_min(1e-6)
    sc = torch.einsum("bjhmd,bjhnfd->bjhmnf", q, km)       # (B,NB,Hs,M,N,F)
    NF = keys.shape[3] * keys.shape[4]
    sc = sc.reshape(B, NB, Hs, M, NF)
    ks = (1.0 / kn).reshape(B, NB, Hs, 1, NF) * torch.exp(mix.log_rsel.float())
    valid = valid_snap.reshape(B, NB, Hs, NF)
    ts = None
    if mix._rsq:
        _s = mix._rsq[0](x.detach()).float()
        _s = mix.rsharp * torch.tanh(_s / mix.rsharp)
        mix.rs_a = (_s.detach().mean(), _s.detach().std())
        _s = _s.reshape(B, T, Hs, NQ)
        if Tp != T:
            _s = F.pad(_s, (0, 0, 0, 0, 0, Tp - T))
        _s = _s.reshape(B, NB, G, Hs, NQ).permute(0, 1, 3, 2, 4).reshape(B, NB, Hs, G * NQ)
        ts = torch.exp(_s).unsqueeze(-1)
    att = _ReadSoftmax.apply(sc, ks, ts, valid.unsqueeze(-2))
    vm = vals_t * mask.to(vals_t.dtype)
    vm = vm.reshape(B, NB, Hs, NF, dv)
    rd = torch.einsum("bjhmn,bjhnv->bjhmv", att.to(vm.dtype), vm)
    rd = rd.reshape(B, NB, Hs, G, NQ, dv).permute(0, 1, 3, 2, 4, 5).reshape(B, Tp, Hs, NQ, dv)
    return rd[:, :T]


def _pool_scan_fast_impl(kk, vv, g, qq, fr, temp, N, F, G, add_dim, D, mindim=0.0):
    """Forward-only (discrete) pool write scan on GPU.  Returns L snapshots (B,NB,H,N,F) int32
    (token version id per slot/lane at each block start) and the chosen row per token (B,T,H)."""
    with torch.no_grad():
        B, T, H, _ = kk.shape
        BH = B * H
        NF = N * F
        dev = kk.device
        dt = kk.dtype
        gf = g.float().permute(0, 2, 1).reshape(BH, T)        # (BH,T)
        kf = kk.permute(0, 2, 1, 3).reshape(BH, T, D)
        qq_f = qq.permute(0, 2, 1, 3).reshape(BH, T, D) if qq is not None else kf
        kraw = torch.zeros(BH, NF, D, device=dev, dtype=dt)
        kunit = torch.zeros_like(kraw)
        wts = torch.zeros(BH, NF, device=dev, dtype=torch.float32)
        valid = torch.zeros(BH, NF, device=dev, dtype=torch.bool)
        lid = torch.full((BH, NF), -1, device=dev, dtype=torch.int32)
        m = torch.zeros(BH, NF, device=dev, dtype=torch.float32)
        snaps = []
        rrows = []
        bh_ar = torch.arange(BH, device=dev)
        f_ar = torch.arange(F, device=dev)
        d_ar = torch.arange(D, device=dev)
        fr3 = fr.dim() == 3
        if fr3:
            fr_f = fr.permute(0, 2, 1).reshape(BH, T)
        for t in range(T):
            if t % G == 0:
                snaps.append(lid.view(B, H, N, F).clone())
            q = qq_f[:, t].float()
            qn = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(dt)
            cos = torch.einsum("bd,bjd->bj", qn, kunit).view(BH, N, F)
            v2 = valid.view(BH, N, F)
            cos = torch.where(v2, cos, torch.full_like(cos, -1e30))
            anyv = v2.any(-1)
            rs = cos.max(-1).values
            rs = torch.where(anyv, rs, torch.zeros_like(rs))
            fr_t = fr_f[:, t].unsqueeze(-1) if fr3 else fr
            if fr3:
                # gqa54: fp32, as the CUDA scan (scan.cu / scan2.cu, per-token fr) has always computed it:
                # z = temp * bf16(cos) - fr.  Before, `temp * rs` ran in bf16 (a 0-dim fp32 tensor does not promote a bf16
                # one): the temperature and the product were rounded to bf16, steps of 0.06 around the threshold, so on
                # real inputs (temp 32.6, not a power of two) this function and the kernel the run trains with picked
                # different rows from a few hundred tokens on.  Found 19 Dec 2026; the kernel is the run's function.
                z = temp.float() * rs.float() - fr_t * anyv.to(torch.float32)
            else:
                z = temp * rs - fr_t * anyv.to(rs.dtype)
            empty = ~anyv
            first = empty & (empty.to(torch.int32).cumsum(-1) == 1)
            z = torch.where(anyv | first, z, torch.full_like(z, -1e30))
            r = z.argmax(-1)                                   # (BH,)
            idxr = r[:, None] * F + f_ar[None, :]              # (BH,F)
            raw_r = kraw.gather(1, idxr[..., None].expand(-1, -1, D))
            wts_r = wts.gather(1, idxr)
            valid_r = valid.gather(1, idxr)
            inv = ~valid_r
            has_inv = inv.any(-1)
            first_inv = inv & (inv.to(torch.int32).cumsum(-1) == 1)
            lane_inv = first_inv.to(torch.int32).argmax(-1)
            wmask = torch.where(valid_r, wts_r, torch.full_like(wts_r, float("inf")))
            lane_min = wmask.argmin(-1)
            lane = torch.where(has_inv, lane_inv, lane_min)    # (BH,)
            onehot = (f_ar[None, :] == lane[:, None])           # (BH,F)
            newk = kf[:, t]                                    # (BH,D)
            raw_r = torch.where(onehot[..., None], newk[:, None, :], raw_r)
            neww = gf[:, t].unsqueeze(-1)
            wts_r = torch.where(onehot, neww.expand_as(wts_r), wts_r)
            valid_r = valid_r | onehot
            w_safe = wts_r * valid_r
            sw = w_safe.sum(-1, keepdim=True).clamp_min(1e-6)
            n = valid_r.to(torch.float32).sum(-1, keepdim=True)
            P = float(D) + float(add_dim) * (n - 1.0).clamp_min(0.0)
            mrow = (P * w_safe / sw).clamp(0.0, float(D))
            mrow = torch.where(valid_r, mrow, torch.zeros_like(mrow))
            if mindim > 0:
                # gqa54 ERASE: a fact left fewer than mindim dimensions is removed from the row (its lane is free again);
                # the others are re-allotted by the same rule; repeated, as a removal can push another fact under the bar
                for _it in range(F - 1):
                    valid_r = valid_r & ~(mrow < float(mindim))
                    w_safe = wts_r * valid_r
                    sw = w_safe.sum(-1, keepdim=True).clamp_min(1e-6)
                    n = valid_r.to(torch.float32).sum(-1, keepdim=True)
                    P = float(D) + float(add_dim) * (n - 1.0).clamp_min(0.0)
                    mrow = (P * w_safe / sw).clamp(0.0, float(D))
                    mrow = torch.where(valid_r, mrow, torch.zeros_like(mrow))
                wts_r = wts_r * valid_r
            mask = (mrow.unsqueeze(-1) - d_ar.to(torch.float32)).clamp(0.0, 1.0)
            km = raw_r.float() * mask
            kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
            ku_r = (km / kn.unsqueeze(-1)).to(dt)
            # write state rows back
            kraw.scatter_(1, idxr[..., None].expand(-1, -1, D), raw_r)
            kunit.scatter_(1, idxr[..., None].expand(-1, -1, D), ku_r)
            wts.scatter_(1, idxr, wts_r)
            valid.scatter_(1, idxr, valid_r)
            m.scatter_(1, idxr, mrow)
            lid_r = lid.gather(1, idxr)
            lid_r = torch.where(onehot, torch.full_like(lid_r, t), lid_r)
            if mindim > 0:
                lid_r = torch.where(valid_r, lid_r, torch.full_like(lid_r, -1))
            lid.scatter_(1, idxr, lid_r)
            rrows.append(r)
        L = torch.stack(snaps, dim=1)
        R = torch.stack(rrows, dim=1).view(B, H, T).permute(0, 2, 1)
        return L, R


def _pool_scan_blk_impl(kk, vv, g, qq, fr, temp, N, F, G, add_dim, D, W):
    """gqa55 BLOCK WRITE, forward-only (discrete): what poolcu2/scanb.cu computes.  The tokens are taken W at a time; every
    token of a block is addressed against the memory as it stood when the block began (bf16 cosine of the unit write query
    and the unit keys, z = temp * cos - fr in fp32, equal z -> the smaller row, an empty row scores 0), then the block's
    writes are applied in token order: a token that takes an empty row gets the next one (rows fill in order), the lane is
    the first unused one of the row, else the one with the smallest weight, on the row as the earlier tokens of the block
    left it.  Allocations and unit keys are refreshed at the end of the block.  Returns L (B,NB,H,N,F) int32, the token held
    by every (row, lane) at the start of the W-block of each G-block, and R (B,T,H), the row each token took.
    W = 1 is _pool_scan_fast_impl."""
    with torch.no_grad():
        B, T, H, _ = kk.shape
        BH, NF, dev, dt = B * H, N * F, kk.device, kk.dtype
        gf = g.float().permute(0, 2, 1).reshape(BH, T)
        kf = kk.permute(0, 2, 1, 3).reshape(BH, T, D)
        qq_f = qq.permute(0, 2, 1, 3).reshape(BH, T, D) if qq is not None else kf
        kraw = torch.zeros(BH, NF, D, device=dev, dtype=dt)
        kunit = torch.zeros_like(kraw)
        wts = torch.zeros(BH, NF, device=dev, dtype=torch.float32)
        valid = torch.zeros(BH, NF, device=dev, dtype=torch.bool)
        lid = torch.full((BH, NF), -1, device=dev, dtype=torch.int32)
        bh_ar = torch.arange(BH, device=dev)
        f_ar = torch.arange(F, device=dev)
        d_ar = torch.arange(D, device=dev, dtype=torch.float32)
        fr3 = fr.dim() == 3
        fr_f = fr.float().permute(0, 2, 1).reshape(BH, T) if fr3 else None
        tf = temp.float()
        NB = (T + G - 1) // G
        L = torch.empty(B, NB, H, N, F, device=dev, dtype=torch.int32)
        R = torch.empty(BH, T, device=dev, dtype=torch.int64)
        for t0 in range(0, T, W):
            t1 = min(T, t0 + W)
            wn = t1 - t0
            snap = lid.view(B, H, N, F)
            for j in range((t0 + G - 1) // G, NB):
                if j * G >= t1:
                    break
                L[:, j] = snap
            q = qq_f[:, t0:t1].float()
            qn = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(dt)
            cos = torch.einsum("bwd,bjd->bwj", qn, kunit).view(BH, wn, N, F)
            cos = torch.where(valid.view(BH, 1, N, F), cos, torch.full_like(cos, -1e30))
            anyv = valid.view(BH, N, F).any(-1)                             # (BH,N), at the block start
            rs = cos.max(-1).values                                         # (BH,wn,N)
            frb = fr_f[:, t0:t1].unsqueeze(-1) if fr3 else fr.float()
            z = tf * rs.float() - frb
            z = torch.where(anyv[:, None, :], z, torch.full_like(z, -1e30))
            bz, bi = z.max(-1)                                              # best occupied row per token, first on ties
            has_occ = anyv.any(-1)
            ne = anyv.to(torch.int64).sum(-1)                               # rows fill in order: the next empty row
            for i in range(wn):
                t = t0 + i
                bzi, bii = bz[:, i], bi[:, i]
                take_emp = (ne < N) & (~has_occ | (bzi < 0) | ((bzi == 0) & (ne < bii)))
                r = torch.where(take_emp, ne, torch.where(has_occ, bii, torch.full_like(bii, i % N)))
                ne = ne + take_emp.to(torch.int64)
                idxr = r[:, None] * F + f_ar[None, :]
                wts_r = wts.gather(1, idxr)
                valid_r = valid.gather(1, idxr)
                inv = ~valid_r
                lane_inv = (inv & (inv.to(torch.int32).cumsum(-1) == 1)).to(torch.int32).argmax(-1)
                lane_min = torch.where(valid_r, wts_r, torch.full_like(wts_r, float("inf"))).argmin(-1)
                base = r * F + torch.where(inv.any(-1), lane_inv, lane_min)
                kraw[bh_ar, base] = kf[:, t]
                wts[bh_ar, base] = gf[:, t]
                valid[bh_ar, base] = True
                lid[bh_ar, base] = t
                R[:, t] = r
            v3 = valid.view(BH, N, F)
            w3 = wts.view(BH, N, F) * v3
            sw = w3.sum(-1, keepdim=True).clamp_min(1e-6)
            n = v3.to(torch.float32).sum(-1, keepdim=True)
            P = float(D) + float(add_dim) * (n - 1.0).clamp_min(0.0)
            m = (P * w3 / sw).clamp(0.0, float(D))
            m = torch.where(v3, m, torch.zeros_like(m))
            for c0 in range(0, BH, 8):                                      # (8, N, F, D) fp32 at a time
                km = kraw[c0:c0 + 8].view(-1, N, F, D).float() * (m[c0:c0 + 8].unsqueeze(-1) - d_ar).clamp(0.0, 1.0)
                kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
                kunit[c0:c0 + 8] = (km / kn.unsqueeze(-1)).to(dt).view(-1, NF, D)
        return L, R.view(B, H, T).permute(0, 2, 1).to(torch.int32).contiguous()


def _pool_scan_ref_blk(kk, vv, g, qq, fr, temp, N, F, G, add_dim, D, W):
    """gqa55: _pool_scan_ref (the differentiable fp32 reference, CPU / POOL_REF) with the BLOCK write of
    _pool_scan_blk_impl.  The straight-through scalar is the probability of the option the token took, in the softmax over
    the rows of the block-start memory (an empty row taken = the empty option)."""
    B, T, H, _ = kk.shape
    dev = kk.device
    kf = kk.float(); vf = vv.float(); gf = g.float()
    keys = torch.zeros(B, H, N, F, D, device=dev, dtype=torch.float32)
    vals = torch.zeros(B, H, N, F, D, device=dev, dtype=torch.float32)
    wts = torch.zeros(B, H, N, F, device=dev, dtype=torch.float32)
    valid = torch.zeros(B, H, N, F, device=dev, dtype=torch.bool)
    m = torch.zeros(B, H, N, F, device=dev, dtype=torch.float32)
    NB = (T + G - 1) // G
    snaps = [None] * NB
    for t0 in range(0, T, W):
        t1 = min(T, t0 + W)
        for j in range((t0 + G - 1) // G, NB):
            if j * G >= t1:
                break
            snaps[j] = (keys, vals, m, valid)
        valid0 = valid
        km = keys * _pool_mask(m, D)
        kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
        anyv = valid0.any(-1)                                   # (B,H,N)
        has_occ = anyv.any(-1)
        empty = ~anyv
        first = empty & (empty.to(torch.int32).cumsum(-1) == 1)
        fidx = first.to(torch.int64).argmax(-1)
        ne = anyv.to(torch.int64).sum(-1)
        occ = anyv.to(torch.float32)
        for t in range(t0, t1):
            q = qq[:, t].float() if qq is not None else kf[:, t]
            qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cos = torch.einsum("bhd,bhnfd->bhnf", qn, km) / kn
            cos = torch.where(valid0, cos, torch.full_like(cos, -1e30))
            rs = cos.max(-1).values
            rs = torch.where(anyv, rs, torch.zeros_like(rs))
            fr_t = fr[:, t].unsqueeze(-1) if fr.dim() == 3 else fr
            z = temp * rs - fr_t * occ
            z = torch.where(anyv | first, z, torch.full_like(z, -1e30))
            a_all = torch.softmax(z, -1)
            bz, bi = torch.where(anyv, z, torch.full_like(z, -1e30)).max(-1)
            take_emp = (ne < N) & (~has_occ | (bz < 0) | ((bz == 0) & (ne < bi)))
            r = torch.where(take_emp, ne, torch.where(has_occ, bi, torch.full_like(bi, (t - t0) % N)))
            ne = ne + take_emp.to(torch.int64)
            a_r = a_all.gather(-1, torch.where(take_emp, fidx, r).unsqueeze(-1))
            st = 1.0 + a_r - a_r.detach()
            idxr = r.view(B, H, 1, 1).expand(B, H, 1, F)
            valid_r = valid.gather(2, idxr).squeeze(2)
            wts_r = wts.gather(2, idxr).squeeze(2)
            inv = ~valid_r
            lane_inv = (inv & (inv.to(torch.int32).cumsum(-1) == 1)).to(torch.int32).argmax(-1)
            lane_min = torch.where(valid_r, wts_r, torch.full_like(wts_r, float("inf"))).argmin(-1)
            base = r * F + torch.where(inv.any(-1), lane_inv, lane_min)
            newv = vf[:, t] * st * gf[:, t].unsqueeze(-1)
            keys = keys.clone(); vals = vals.clone(); wts = wts.clone(); valid = valid.clone()
            keys.view(B, H, N * F, D).scatter_(2, base.view(B, H, 1, 1).expand(B, H, 1, D), kf[:, t].unsqueeze(2))
            vals.view(B, H, N * F, D).scatter_(2, base.view(B, H, 1, 1).expand(B, H, 1, D), newv.unsqueeze(2))
            wts.view(B, H, N * F).scatter_(2, base.unsqueeze(-1), gf[:, t].unsqueeze(-1))
            valid.view(B, H, N * F).scatter_(2, base.unsqueeze(-1), torch.ones(B, H, 1, device=dev, dtype=torch.bool))
        m = _pool_alloc(wts, valid, D, add_dim)
    return ("pool", torch.stack([x[0] for x in snaps], dim=1), torch.stack([x[1] for x in snaps], dim=1),
            torch.stack([x[2] for x in snaps], dim=1), torch.stack([x[3] for x in snaps], dim=1))


_POOL_SCAN_GRAPHS = {}


@torch.compiler.disable
def _pool_scan_fast(kk, vv, g, qq, fr, temp, N, F, G, add_dim, D, mindim=0.0):
    """CUDA-graph cached wrapper around _pool_scan_fast_impl (same discrete forward scan)."""
    if not kk.is_cuda or int(_os.environ.get("POOL_NOGRAPH", "0")):
        return _pool_scan_fast_impl(kk, vv, g, qq, fr, temp, N, F, G, add_dim, D, mindim)
    B, T, H, _ = kk.shape
    dev = kk.device
    key = (dev, B, T, H, D, N, F, G, int(add_dim), kk.dtype, fr.dim(), float(mindim))
    ent = _POOL_SCAN_GRAPHS.get(key)
    if ent is None:
        with torch.no_grad():
            kk_s = torch.zeros_like(kk)
            gg_s = torch.zeros_like(g)
            qq_s = torch.zeros_like(qq)
            fr_s = torch.zeros_like(fr)
            t_s = torch.zeros_like(temp)
            # warmup / capture
            torch.cuda.synchronize()
            _pool_scan_fast_impl(kk_s, kk_s, gg_s, qq_s, fr_s, t_s, N, F, G, add_dim, D, mindim)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                L_s, R_s = _pool_scan_fast_impl(kk_s, kk_s, gg_s, qq_s, fr_s, t_s, N, F, G, add_dim, D, mindim)
        ent = (kk_s, gg_s, qq_s, fr_s, t_s, L_s, R_s, cg)
        _POOL_SCAN_GRAPHS[key] = ent
    kk_s, gg_s, qq_s, fr_s, t_s, L_s, R_s, cg = ent
    with torch.no_grad():
        kk_s.copy_(kk.detach())
        gg_s.copy_(g.detach())
        qq_s.copy_(qq.detach())
        fr_s.copy_(fr.detach() if fr.dim() > 0 else fr.reshape(()))
        t_s.copy_(temp.detach())
        cg.replay()
    return L_s.clone(), R_s.clone()

@torch.compiler.disable
def _pool_snaps_alloc(L, g, add, D):
    """Differentiable snapshot allocations from the token ids L and the write gates g."""
    B, NB, H, N, F = L.shape
    T = g.shape[1]
    valid = L >= 0
    Lc = L.clamp_min(0)
    gbh = g.permute(0, 2, 1).reshape(B * H, T)
    idx = Lc.permute(0, 2, 1, 3, 4).reshape(B * H, NB * N * F)
    w = torch.gather(gbh, 1, idx).reshape(B, H, NB, N, F).permute(0, 2, 1, 3, 4)
    w = w * valid.to(w.dtype)
    sw = w.sum(-1, keepdim=True).clamp_min(1e-6)
    nv = valid.to(torch.float32).sum(-1, keepdim=True)
    P = float(D) + float(add) * (nv - 1.0).clamp_min(0.0)
    m = (P * w / sw).clamp(0.0, float(D))
    return torch.where(valid, m, torch.zeros_like(m))

# gqa57c (27 Dec 2026, fork C, user: "make it go faster"): the reader's glue -- query normalisation + rotation + block
# layout, the read-sharpness transform and the output layout -- ran EAGER (this reader is torch.compiler.disable'd for its
# CUDA kernels): ~15 small kernels per read layer and direction, ~6% of the GPU time at sh51's 18 read layers.  The same
# arithmetic as three compiled functions, used only on the path sh51 takes (rotation table given, T a multiple of G, no
# position code, grouped reader); every other configuration keeps the eager lines in _pool_read_fast.  RQ_COMPILE=0: off.
def _rq_prep_impl(q, c, sn, B, T, Hs, NQ, dk, dr, G):
    q = q.reshape(B, T, Hs, NQ, dk)
    q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
    q = torch.cat([_rot_key_tab(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), (c, sn)).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
    NB = T // G
    return q.reshape(B, NB, G, Hs, NQ, dk).permute(0, 1, 3, 2, 4, 5).reshape(B, NB, Hs, G * NQ, dk)


def _rq_ts_impl(s, rsharp, B, T, Hs, NQ, G):
    s = rsharp * torch.tanh(s / rsharp)
    m, sd = s.detach().mean(), s.detach().std()
    NB = T // G
    s = s.reshape(B, NB, G, Hs, NQ).permute(0, 1, 3, 2, 4).reshape(B, NB, Hs, G * NQ)
    return torch.exp(s), m, sd


def _rq_post_impl(out, B, T, Hs, NQ, dv, G):
    return out.reshape(B, T // G, Hs, G, NQ, dv).permute(0, 1, 3, 2, 4, 5).reshape(B, T, Hs, NQ, dv)


_RQ_COMPILED = _os.environ.get("RQ_COMPILE", "1") == "1"
_rq_prep = torch.compile(_rq_prep_impl, dynamic=False) if _RQ_COMPILED else _rq_prep_impl
_rq_ts = torch.compile(_rq_ts_impl, dynamic=False) if _RQ_COMPILED else _rq_ts_impl
_rq_post = torch.compile(_rq_post_impl, dynamic=False) if _RQ_COMPILED else _rq_post_impl


@torch.compiler.disable
def _pool_read_fast(mix, mem, x, qpre=None, tabm=None):
    _, Kver, Vver, L, msnap = mem[:5]
    _cmp = mem[5] if len(mem) > 5 else None
    _gl = mem[6] if len(mem) > 6 else None
    _fg = mem[7] if len(mem) > 7 else None           # gqa57 read gate (B,T,Hs) fp32, or None
    B, T, _ = x.shape
    Hs, NQ, dk, dv, G = mix.Hs, mix.NQ, mix.dk, mix.dv, mix.G
    NB = (T + G - 1) // G
    Tp = NB * G
    M = G * NQ
    q = mix.tk_q(x) if qpre is None else qpre
    _fastglue = (_RQ_COMPILED and mix.rope_plain and tabm is not None and Tp == T and not mix.pos and _gl is not None
                 and q.dtype == torch.bfloat16 and M == 32)
    if _fastglue:                                   # gqa57c: compiled glue (same arithmetic as the eager lines below)
        q = _rq_prep(q, tabm[0], tabm[1], B, T, Hs, NQ, dk, mix.rope_dr, G)
        e = torch.exp(mix.log_rsel.float())
        ts = None
        if mix._rsq:
            ts, _m, _sd = _rq_ts(mix._rsq[0](x.detach()).float(), mix.rsharp, B, T, Hs, NQ, G)
            mix.rs_a = (_m, _sd)
        out = _PoolReadCudaG.apply(q, Kver, Vver, msnap, e, ts, _gl, L.shape[3], L.shape[4], G, int(getattr(mix, "sfill", 0)), _fg)
        return _rq_post(out, B, T, Hs, NQ, dv, G)
    if mix.pos:
        _pc = _pos_code(T, x.device, *mix.pos_args)
        if mix.pos_scale != 1.0:
            _pc = _pc * mix.pos_scale
        q = q + mix.pos_q(_pc.to(mix.pos_q.weight.dtype))[None]
    q = q.reshape(B, T, Hs, NQ, dk)
    if mix.rope_plain:
        dr = mix.rope_dr
        q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
        if tabm is not None:
            q = torch.cat([_rot_key_tab(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), tabm).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
        else:
            _wl = _RP.wavelengths(dr // 2, *mix.rope_w, device=x.device)
            q = torch.cat([_RP.rot_key(q[..., :dr].float().reshape(B, T, Hs * NQ, dr), _wl).reshape(B, T, Hs, NQ, dr).to(q.dtype), q[..., dr:]], -1)
    else:
        q = q / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(q.dtype)
    if Tp != T:
        q = F.pad(q, (0, 0, 0, 0, 0, 0, 0, Tp - T))
    q = q.reshape(B, NB, G, Hs, NQ, dk).permute(0, 1, 3, 2, 4, 5).reshape(B, NB, Hs, M, dk)
    e = torch.exp(mix.log_rsel.float())
    ts = None
    if mix._rsq:
        _s = mix._rsq[0](x.detach()).float()
        _s = mix.rsharp * torch.tanh(_s / mix.rsharp)
        mix.rs_a = (_s.detach().mean(), _s.detach().std())
        _s = _s.reshape(B, T, Hs, NQ)
        if Tp != T:
            _s = F.pad(_s, (0, 0, 0, 0, 0, Tp - T))
        _s = _s.reshape(B, NB, G, Hs, NQ).permute(0, 1, 3, 2, 4).reshape(B, NB, Hs, M)
        ts = torch.exp(_s)
    _sf = int(getattr(mix, "sfill", 0))
    if _gl is not None and q.dtype == torch.bfloat16 and M == 32:
        out = _PoolReadCudaG.apply(q, Kver, Vver, msnap, e, ts, _gl, L.shape[3], L.shape[4], G, _sf, _fg)
    elif _fg is not None:
        raise NotImplementedError("sh_rgate: only the grouped CUDA reader (poolcu2/reader_g.cu) has the read gate "
                                  f"(grouped list {_gl is not None}, dtype {q.dtype}, M {M})")
    elif _sf:
        raise NotImplementedError("sh_signfill: only the grouped CUDA reader (poolcu2/reader_g.cu) has the sign fill "
                                  f"(grouped list {_gl is not None}, dtype {q.dtype}, M {M})")
    elif _cmp is not None and q.dtype == torch.bfloat16 and M == 32:
        out = _PoolReadCuda.apply(q, Kver, Vver, msnap, e, ts, _cmp, L.shape[3], L.shape[4], G)
    else:
        out = _PoolReadChunked.apply(q, Kver, Vver, L, msnap, e, ts, G)   # (B,NB,Hs,M,dv)
    out = out.reshape(B, NB, Hs, G, NQ, dv).permute(0, 1, 3, 2, 4, 5).reshape(B, Tp, Hs, NQ, dv)
    return out[:, :T]

class _PoolReadBlocks(torch.autograd.Function):
    """Batched (no Python block loop) flash-ish read over masked unit keys Ku and masked values Vm."""

    @staticmethod
    def forward(ctx, q, Ku, Vm, valid, e, ts):
        B, NB, H, M, D = q.shape
        N, F = valid.shape[3], valid.shape[4]
        sc = torch.einsum("bjhmd,bjhnfd->bjhmnf", q, Ku)
        lgt = sc.float() * e.float()
        if ts is not None:
            lgt = lgt * ts.unsqueeze(-1).unsqueeze(-1)
        vld = valid.unsqueeze(3).expand(B, NB, H, M, N, F)
        lgt = lgt.masked_fill(~vld, -1e30)
        hasv = valid.reshape(B, NB, H, N * F).any(-1)
        att_f = torch.softmax(lgt.reshape(B, NB, H, M, N * F), -1)
        att_f = att_f * hasv[:, :, :, None, None].to(att_f.dtype)
        att = att_f.reshape(B, NB, H, M, N, F)
        out = torch.einsum("bjhmnf,bjhnfd->bjhmd", att.to(Vm.dtype), Vm)
        ctx.save_for_backward(q, Ku, Vm, valid, e, torch.zeros(1) if ts is None else ts)
        ctx.has_ts = ts is not None
        return out

    @staticmethod
    def backward(ctx, gout):
        q, Ku, Vm, valid, e, ts_saved = ctx.saved_tensors
        has_ts = ctx.has_ts
        ts = None if not has_ts else ts_saved
        B, NB, H, M, D = q.shape
        N, F = valid.shape[3], valid.shape[4]
        sc = torch.einsum("bjhmd,bjhnfd->bjhmnf", q, Ku)
        lgt = sc.float() * e.float()
        if has_ts:
            lgt = lgt * ts.unsqueeze(-1).unsqueeze(-1)
        vld = valid.unsqueeze(3).expand(B, NB, H, M, N, F)
        lgt = lgt.masked_fill(~vld, -1e30)
        hasv = valid.reshape(B, NB, H, N * F).any(-1)
        att_f = torch.softmax(lgt.reshape(B, NB, H, M, N * F), -1)
        att_f = att_f * hasv[:, :, :, None, None].to(att_f.dtype)
        att = att_f.reshape(B, NB, H, M, N, F)
        gr = gout.float()
        dVm = torch.einsum("bjhmnf,bjhmd->bjhnfd", att, gr).to(Vm.dtype)
        datt = torch.einsum("bjhmd,bjhnfd->bjhmnf", gr, Vm.float())
        datt_f = datt.reshape(B, NB, H, M, N * F)
        dl_f = att_f * (datt_f - (datt_f * att_f).sum(-1, keepdim=True))
        dl = dl_f.reshape(B, NB, H, M, N, F)
        tsf = 1.0 if not has_ts else ts.unsqueeze(-1).unsqueeze(-1)
        de = (dl * sc.float() * tsf).sum()
        if has_ts:
            dts = (dl * sc.float() * e.float()).sum(-1).sum(-1)   # (B,NB,H,M)
        else:
            dts = None
        dsc = dl * e.float() * tsf
        dq = torch.einsum("bjhmnf,bjhnfd->bjhmd", dsc, Ku.float()).to(q.dtype)
        dKu = torch.einsum("bjhmnf,bjhmd->bjhnfd", dsc, q.float()).to(Ku.dtype)
        return dq, dKu, dVm, None, de.to(e.dtype), dts




_POOL_TC = {}


def _pool_tc(name, fn, *args):
    f = _POOL_TC.get(name)
    if f is None:
        f = torch.compile(fn, dynamic=True)
        _POOL_TC[name] = f
    return f(*args)


def _pool_chunk_fwd_fn(qc, Ku, Vm, valid, e, ts, B, C, H, M, N, F):
    sc = torch.einsum("bjhmd,bjhnfd->bjhmnf", qc, Ku)
    lgt = sc.float() * e.float()
    if ts is not None:
        lgt = lgt * ts.unsqueeze(-1).unsqueeze(-1)
    vld = valid.unsqueeze(3).expand(B, C, H, M, N, F)
    lgt = lgt.masked_fill(~vld, -1e30)
    hasv = valid.reshape(B, C, H, N * F).any(-1)
    att_f = torch.softmax(lgt.reshape(B, C, H, M, N * F), -1)
    att_f = att_f * hasv[:, :, :, None, None].to(att_f.dtype)
    att = att_f.reshape(B, C, H, M, N, F)
    return torch.einsum("bjhmnf,bjhnfd->bjhmd", att.to(Vm.dtype), Vm)


def _pool_chunk_bwd_fn(goutc, qc, Ku, Vm, valid, e, ts, B, C, H, M, N, F):
    sc = torch.einsum("bjhmd,bjhnfd->bjhmnf", qc, Ku)
    lgt = sc.float() * e.float()
    if ts is not None:
        lgt = lgt * ts.unsqueeze(-1).unsqueeze(-1)
    vld = valid.unsqueeze(3).expand(B, C, H, M, N, F)
    lgt = lgt.masked_fill(~vld, -1e30)
    hasv = valid.reshape(B, C, H, N * F).any(-1)
    att_f = torch.softmax(lgt.reshape(B, C, H, M, N * F), -1)
    att_f = att_f * hasv[:, :, :, None, None].to(att_f.dtype)
    att = att_f.reshape(B, C, H, M, N, F)
    gr = goutc.to(Vm.dtype)
    attb = att.to(Vm.dtype)
    dVm = torch.einsum("bjhmnf,bjhmd->bjhnfd", attb, gr).to(Vm.dtype)
    datt = torch.einsum("bjhmd,bjhnfd->bjhmnf", gr, Vm).float()
    datt_f = datt.reshape(B, C, H, M, N * F)
    dl_f = att_f * (datt_f - (datt_f * att_f).sum(-1, keepdim=True))
    dl = dl_f.reshape(B, C, H, M, N, F)
    if ts is not None:
        tsf = ts.unsqueeze(-1).unsqueeze(-1)
        de = (dl * sc.float() * tsf).sum()
        dts = (dl * sc.float() * e.float()).sum(-1).sum(-1)
    else:
        tsf = 1.0
        de = (dl * sc.float()).sum()
        dts = None
    dsc = (dl * e.float() * tsf).to(qc.dtype)
    dq = torch.einsum("bjhmnf,bjhnfd->bjhmd", dsc, Ku).to(qc.dtype)
    dKu = torch.einsum("bjhmnf,bjhmd->bjhnfd", dsc, qc).to(Ku.dtype)
    return dq, dKu, dVm, de, dts


def _pool_prep_bwd_vec(Kvf, Vvf, bh_off, Lc, msc, dKu, dVm, D, B, C, H, N, F):
    """Vectorized prep backward over a chunk of C blocks. Returns (srcK, srcV, off, dms_chunk, valid_flat)."""
    BH = B * H
    ar = torch.arange(D, device=dKu.device, dtype=torch.float32)
    valid_b = Lc >= 0
    Lp = Lc.clamp_min(0).permute(0, 2, 1, 3, 4).reshape(BH, C * N * F)
    idx = Lp
    K = torch.gather(Kvf, 1, idx[..., None].expand(-1, -1, D)).reshape(B, H, C, N, F, D).permute(0, 2, 1, 3, 4, 5)
    V = torch.gather(Vvf, 1, idx[..., None].expand(-1, -1, D)).reshape(B, H, C, N, F, D).permute(0, 2, 1, 3, 4, 5)
    vf = valid_b.unsqueeze(-1).float()
    K = K * vf; V = V * vf
    dd = msc.unsqueeze(-1) - ar
    mask = dd.clamp(0.0, 1.0)
    km = K * mask
    kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
    invkn = 1.0 / kn
    gu = dKu.float(); gv = dVm.float()
    dkm = gu * invkn.unsqueeze(-1)
    dinv = (gu * km).sum(-1)
    dkn = dinv * (-invkn * invkn)
    dkm = dkm + dkn.unsqueeze(-1) * (km / kn.unsqueeze(-1))
    dKraw = dkm * mask
    dmk = dkm * K
    dVraw = gv * mask
    dmv = gv * V
    ind = ((dd > 0.0) & (dd < 1.0)).float()
    dms = ((dmk + dmv) * ind).sum(-1)
    # scatter back to versions
    sK = dKraw.permute(0, 2, 1, 3, 4, 5).reshape(BH, C * N * F, D)
    sV = dVraw.permute(0, 2, 1, 3, 4, 5).reshape(BH, C * N * F, D)
    off = bh_off + idx                                     # (BH, C*N*F)
    vmask = valid_b.permute(0, 2, 1, 3, 4).reshape(BH, C * N * F)
    sK = sK * vmask[..., None].float(); sV = sV * vmask[..., None].float()
    return sK.reshape(-1, D), sV.reshape(-1, D), off.reshape(-1), dms, vmask, idx

class _PoolReadChunked(torch.autograd.Function):
    """Chunked/flash-style reader: built per block chunk from versions + snapshots, recomputed in backward."""

    @staticmethod
    def _prep(Kver, Vver, Lc, msc, D):
        B, C, H, N, F = Lc.shape
        T = Kver.shape[1]
        BH = B * H
        dev = Kver.device
        Kvf = Kver.float().permute(0, 2, 1, 3).reshape(BH, T, D)
        Vvf = Vver.float().permute(0, 2, 1, 3).reshape(BH, T, D)
        Ku = torch.zeros(B, C, H, N, F, D, device=dev, dtype=Kver.dtype)
        Vm = torch.zeros(B, C, H, N, F, D, device=dev, dtype=Vver.dtype)
        ar = torch.arange(D, device=dev, dtype=torch.float32)
        for jj in range(C):
            L_j = Lc[:, jj]
            valid_j = L_j >= 0
            Lcc = L_j.clamp_min(0).reshape(BH, N * F)
            K = torch.gather(Kvf, 1, Lcc[..., None].expand(-1, -1, D)).reshape(B, H, N, F, D)
            V = torch.gather(Vvf, 1, Lcc[..., None].expand(-1, -1, D)).reshape(B, H, N, F, D)
            vf = valid_j.unsqueeze(-1).float()
            K = K * vf; V = V * vf
            mj = msc[:, jj].float()
            mask = (mj.unsqueeze(-1) - ar).clamp(0.0, 1.0)
            km = K * mask
            kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
            Ku[:, jj] = (km / kn.unsqueeze(-1)).to(Kver.dtype)
            Vm[:, jj] = (V * mask).to(Vver.dtype)
        return Ku, Vm

    @staticmethod
    def forward(ctx, q, Kver, Vver, L, msnap, e, ts, G):
        B, NB, H, M, D = q.shape
        T = Kver.shape[1]
        N, F = L.shape[3], L.shape[4]
        dev = q.device
        valid_all = L >= 0
        elems = B * H * N * F * D
        CB = int(_os.environ.get("POOL_CB", "0")) or max(1, min(NB, max(1, int(60e6 // max(elems, 1)))))
        CB = max(1, min(CB, NB))
        outs = torch.zeros(B, NB, H, M, D, device=dev, dtype=Vver.dtype)
        NF = N * F
        for j0 in range(0, NB, CB):
            j1 = min(NB, j0 + CB)
            C = j1 - j0
            Lcc = L[:, j0:j1].contiguous(); mcc = msnap[:, j0:j1].contiguous()
            V = max(1, min(NF, max(1, (j1 - 1) * G)))
            if V < NF:
                valid_c = (Lcc >= 0).reshape(B, C, H, NF)
                order = torch.argsort((~valid_c).to(torch.int8), dim=-1, stable=True)[..., :V]
                Lc = torch.gather(Lcc.reshape(B, C, H, NF), -1, order).unsqueeze(-1)
                mc = torch.gather(mcc.reshape(B, C, H, NF), -1, order).unsqueeze(-1)
                Nc, Fc = V, 1
            else:
                Lc, mc, order = Lcc, mcc, None
                Nc, Fc = N, F
            if _PK is not None and Kver.is_cuda and int(_os.environ.get("POOL_TRITON", "1")):
                Ku, Vm = _PK.prep_fwd(Kver, Vver, Lc, mc, D)
            else:
                Ku, Vm = _pool_tc("prep", _PoolReadChunked._prep, Kver, Vver, Lc, mc, D)
            valid = (Lc >= 0)
            outs[:, j0:j1] = _pool_tc("cfwd", _pool_chunk_fwd_fn, q[:, j0:j1], Ku, Vm, valid, e,
                                      (None if ts is None else ts[:, j0:j1]), B, C, H, M, Nc, Fc)
        ctx.save_for_backward(q, Kver, Vver, L, msnap, e, torch.zeros(1) if ts is None else ts)
        ctx.has_ts = ts is not None
        ctx.CB = CB
        ctx.G = int(G)
        return outs

    @staticmethod
    def backward(ctx, gout):
        q, Kver, Vver, L, msnap, e, ts_saved = ctx.saved_tensors
        has_ts = ctx.has_ts
        ts = None if not has_ts else ts_saved
        CB = ctx.CB
        G = ctx.G
        B, NB, H, M, D = q.shape
        T = Kver.shape[1]
        N, F = L.shape[3], L.shape[4]
        BH = B * H
        dev = q.device
        valid_all = L >= 0
        _need_vec = not (_PK is not None and Kver.is_cuda and int(_os.environ.get("POOL_TRITON", "1")))
        if _need_vec:
            Kvf = Kver.float().permute(0, 2, 1, 3).reshape(BH, T, D)
            Vvf = Vver.float().permute(0, 2, 1, 3).reshape(BH, T, D)
            bh_off = (torch.arange(BH, device=dev) * T).unsqueeze(1)
        else:
            Kvf = Vvf = bh_off = None
        ar = torch.arange(D, device=dev, dtype=torch.float32)
        dq = torch.zeros_like(q)
        dKflat = torch.zeros(BH * T, D, device=dev, dtype=torch.float32)
        dVflat = torch.zeros(BH * T, D, device=dev, dtype=torch.float32)
        dms = torch.zeros_like(msnap)
        de = torch.zeros((), device=dev, dtype=torch.float32)
        dts = torch.zeros_like(ts) if has_ts else None
        NF = N * F
        for j0 in range(0, NB, CB):
            j1 = min(NB, j0 + CB)
            C = j1 - j0
            Lc_orig = L[:, j0:j1].contiguous()
            m_orig = msnap[:, j0:j1].contiguous()
            V = max(1, min(NF, max(1, (j1 - 1) * G)))
            if V < NF:
                valid_c = (Lc_orig >= 0).reshape(B, C, H, NF)
                order = torch.argsort((~valid_c).to(torch.int8), dim=-1, stable=True)[..., :V]
                Lc_all = torch.gather(Lc_orig.reshape(B, C, H, NF), -1, order).unsqueeze(-1)
                msc = torch.gather(m_orig.reshape(B, C, H, NF), -1, order).unsqueeze(-1)
                Nc, Fc = V, 1
            else:
                Lc_all, msc, order = Lc_orig, m_orig, None
                Nc, Fc = N, F
            if _PK is not None and Kver.is_cuda and int(_os.environ.get("POOL_TRITON", "1")):
                Ku, Vm = _PK.prep_fwd(Kver, Vver, Lc_all, msc, D)
            else:
                Ku, Vm = _pool_tc("prep", _PoolReadChunked._prep, Kver, Vver, Lc_all, msc, D)
            valid = (Lc_all >= 0)
            qc = q[:, j0:j1]
            dq_c, dKu, dVm, de_c, dts_c = _pool_tc("cbwd", _pool_chunk_bwd_fn, gout[:, j0:j1], qc, Ku, Vm, valid, e,
                                                  (None if not has_ts else ts[:, j0:j1]), B, C, H, M, Nc, Fc)
            dq[:, j0:j1] = dq_c
            de = de + de_c
            if has_ts:
                dts[:, j0:j1] = dts_c
            if _PK is not None and Kver.is_cuda and int(_os.environ.get("POOL_TRITON", "1")):
                dms_g = _PK.prep_bwd(Kver, Vver, Lc_all, msc, dKu, dVm, dKflat, dVflat, D).to(dms.dtype)
            else:
                sK, sV, off, dms_g, vmask, idx = _pool_prep_bwd_vec(Kvf, Vvf, bh_off, Lc_all, msc, dKu, dVm, D, B, C, H, Nc, Fc)
                dKflat.index_add_(0, off, sK)
                dVflat.index_add_(0, off, sV)
            if order is None:
                dms[:, j0:j1] = dms_g.reshape(B, C, H, N, F)
            else:
                dms_c = torch.zeros(B, C, H, NF, device=dev, dtype=dms.dtype)
                dms_c.scatter_(-1, order, dms_g.reshape(B, C, H, V).to(dms.dtype))
                dms[:, j0:j1] = dms_c.view(B, C, H, N, F)
        dKver = dKflat.view(B, H, T, D).permute(0, 2, 1, 3).to(Kver.dtype)
        dVver = dVflat.view(B, H, T, D).permute(0, 2, 1, 3).to(Vver.dtype)
        return dq, dKver, dVver, None, dms, de.to(e.dtype), (None if not has_ts else dts), None

class _PoolReadCuda(torch.autograd.Function):
    """The pool reader on the gqa51 CUDA kernels (poolcu2/reader.cu): same maths as _PoolReadChunked."""

    @staticmethod
    def forward(ctx, q, Kver, Vver, msnap, e, ts, cmp, N, F, G):
        Lc, mc, Li = cmp
        q = q.contiguous()
        out, lse = _PK2.read_fwd(q, Kver, Vver, Lc, mc, e, ts, G, N * F)
        ctx.save_for_backward(q, Kver, Vver, e, torch.zeros(1) if ts is None else ts, out, lse, Lc, mc, Li)
        ctx.has_ts = ts is not None
        ctx.NFG = (N, F, G)
        ctx.ms_dtype = msnap.dtype
        return out

    @staticmethod
    def backward(ctx, gout):
        q, Kver, Vver, e, ts_saved, out, lse, Lc, mc, Li = ctx.saved_tensors
        N, F, G = ctx.NFG
        ts = ts_saved if ctx.has_ts else None
        dq, dK, dV, dmd, dts, de = _PK2.read_bwd(gout, q, Kver, Vver, Lc, mc, e, ts, out, lse, G, N * F, Lidx=Li)
        dms = dmd.view(dmd.shape[0], dmd.shape[1], dmd.shape[2], N, F).to(ctx.ms_dtype)   # written dense by the kernel
        return (dq, dK.to(Kver.dtype), dV.to(Vver.dtype), dms, de.to(e.dtype),
                (dts.to(ts.dtype) if ctx.has_ts else None), None, None, None, None)


class _PoolReadCudaG(torch.autograd.Function):
    """The pool reader on the GROUPED kernels (poolcu2/reader_g.cu, 128-dim keys): 4 consecutive query blocks per CTA
    against one fact list (gl, from compact_g).  Same maths as _PoolReadChunked; dm comes back dense."""

    @staticmethod
    def forward(ctx, q, Kver, Vver, msnap, e, ts, gl, N, F, G, sf=0, fg=None):
        q = q.contiguous()
        out, lse = _PK2.read_fwd_g(q, Kver, Vver, gl, e, ts, sf, fg)
        ctx.save_for_backward(q, Kver, Vver, e, torch.zeros(1) if ts is None else ts, out, lse, *gl[:4],
                              *(() if fg is None else (fg,)))
        ctx.has_fg = fg is not None
        ctx.sf = int(sf)
        ctx.has_ts = ts is not None
        ctx.NF = (N, F)
        ctx.J = gl[4]
        ctx.ms_dtype = msnap.dtype
        return out

    @staticmethod
    def backward(ctx, gout):
        q, Kver, Vver, e, ts_saved, out, lse, Lt, Lm, Lsb, ecnt = ctx.saved_tensors[:11]
        fg = ctx.saved_tensors[11] if ctx.has_fg else None
        N, F = ctx.NF
        ts = ts_saved if ctx.has_ts else None
        r = _PK2.read_bwd_g(gout, q, Kver, Vver, (Lt, Lm, Lsb, ecnt, ctx.J), e, ts, out, lse, N * F, ctx.sf, fg)
        dq, dK, dV, dmd, dts, de = r[:6]
        dfg = r[6].to(fg.dtype) if ctx.has_fg else None
        dms = dmd.view(dmd.shape[0], dmd.shape[1], dmd.shape[2], N, F).to(ctx.ms_dtype)
        return (dq, dK.to(Kver.dtype), dV.to(Vver.dtype), dms, de.to(e.dtype),
                (dts.to(ts.dtype) if ctx.has_ts else None), None, None, None, None, None, dfg)


_SNAPSF = _os.environ.get("POOL_SNAPSF", "1") == "1"   # gqa57b speed: fused snapshot-allocation forward
_G16SCAN = _os.environ.get("POOL_G16SCAN", "1") == "1"  # gqa57b speed: with 2 queries, scan at the read stride (see the write path)


class _SnapsAllocCuda(torch.autograd.Function):
    """_pool_snaps_alloc with a CUDA backward (poolcu2/snaps_bwd.cu).  The forward is the PyTorch one, unchanged; autograd's
    backward of it is a scatter_add of every (row, lane) slot of every snapshot, the empty ones all colliding on index 0."""

    @staticmethod
    def forward(ctx, L, g, add, D):
        ctx.save_for_backward(L, g)
        ctx.ad = (int(add), int(D))
        if _SNAPSF and hasattr(_PK2, "snaps_fwd") and g.dtype == torch.float32:
            return _PK2.snaps_fwd(L, g, add, D)       # gqa57b: one kernel, same values as _pool_snaps_alloc (bitwise, kbench57.py)
        return _pool_snaps_alloc(L, g, add, D)

    @staticmethod
    def backward(ctx, dm):
        L, g = ctx.saved_tensors
        add, D = ctx.ad
        return None, _PK2.snaps_bwd(L, g, dm, add, D).to(g.dtype), None, None


class _AddrSTCuda(torch.autograd.Function):
    """_AddrSTBlocks on the gqa51 CUDA kernel (poolcu2/addr_bwd.cu): forward 1, backward the address gradient."""

    @staticmethod
    def forward(ctx, qq, Kver, R, fr, temp, cmp, N, F, G, eany=0):
        B, T, H, D = qq.shape
        Lc, mc, Li = cmp
        ctx.save_for_backward(qq, Kver, R, fr, temp, Lc, mc, Li)
        ctx.NFG = (N, F, G)
        ctx.eany = int(eany)                              # gqa55 block write: any empty row counts as the empty option
        return torch.ones(B, T, H, device=qq.device, dtype=torch.float32)

    @staticmethod
    def backward(ctx, gst):
        qq, Kver, R, fr, temp, Lc, mc, Li = ctx.saved_tensors
        N, F, G = ctx.NFG
        dq, dfr, dtemp = _PK2.addr_bwd(qq, Kver, Lc, mc, Li, R, fr, temp, gst, N, F, G, eany=ctx.eany)
        return (dq.to(qq.dtype), None, None, dfr.to(fr.dtype).reshape(fr.shape), dtemp.to(temp.dtype).reshape(temp.shape),
                None, None, None, None, None)


class _AddrSTBlocks(torch.autograd.Function):
    """Straight-through address scalar: forward returns 1 (forward unchanged); backward recomputes
    the address softmax from each block-start snapshot and returns gradients to the write query,
    fr and temp (address keys detached, as KV_DETACH)."""

    @staticmethod
    def forward(ctx, qq, Kver, L, msnap, R, fr, temp, G, eany=0):
        B, T, H, D = qq.shape
        st = torch.ones(B, T, H, device=qq.device, dtype=torch.float32)
        ctx.save_for_backward(qq, Kver, L, msnap, R, fr, temp)
        ctx.D = D; ctx.G = int(G); ctx.eany = int(eany)
        return st

    @staticmethod
    def backward(ctx, gst):
        qq, Kver, L, msnap, R, fr, temp = ctx.saved_tensors
        D = ctx.D; G = ctx.G
        B, T, H, _ = qq.shape
        N, F = L.shape[3], L.shape[4]
        NB = L.shape[1]
        NF = N * F
        dev = qq.device
        BH = B * H
        Kver_f = Kver.float().permute(0, 2, 1, 3).reshape(BH, T, D)
        dqq = torch.zeros(B, T, H, D, device=dev, dtype=torch.float32)
        fr_is_bt = fr.dim() == 3
        dfr = torch.zeros_like(fr.float()) if fr_is_bt else torch.zeros((), device=dev, dtype=torch.float32)
        dtemp = torch.zeros((), device=dev, dtype=torch.float32)
        ar = torch.arange(D, device=dev, dtype=torch.float32)
        fr0 = fr.float()
        temp0 = temp.float()
        for j in range(1, NB):
            t0 = j * G; t1 = min(T, t0 + G)
            if t1 <= t0:
                break
            L_j = L[:, j]
            valid_j = L_j >= 0
            if not bool(valid_j.any()):
                continue
            V = max(1, min(NF, j * G))
            if V < NF:
                valid_c = valid_j.reshape(B, H, NF)
                order = torch.argsort((~valid_c).to(torch.int8), dim=-1, stable=True)[..., :V]
                Lg = torch.gather(L_j.reshape(B, H, NF), -1, order)          # (B,H,V)
                mg = torch.gather(msnap[:, j].detach().float().reshape(B, H, NF), -1, order)
                valid_g = Lg >= 0
                n_idx = (order // F).clamp_min(0)                            # (B,H,V)
                pos_idx = torch.arange(V, device=dev).view(1, 1, V).expand(B, H, V)
            else:
                order = None
                Lg = L_j.reshape(B, H, NF)
                mg = msnap[:, j].detach().float().reshape(B, H, NF)
                valid_g = Lg >= 0
                n_idx = (torch.arange(NF, device=dev) // F).view(1, 1, NF).expand(B, H, NF)
                pos_idx = torch.arange(NF, device=dev).view(1, 1, NF).expand(B, H, NF)
            # gather compact raw keys and build masked unit keys
            tok = Lg.clamp_min(0).reshape(BH, V)
            K = torch.gather(Kver_f, 1, tok[..., None].expand(-1, -1, D)).reshape(B, H, V, D)
            K = K * valid_g.unsqueeze(-1).float()
            mask = (mg.unsqueeze(-1) - ar).clamp(0.0, 1.0)
            km = K * mask
            kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
            unit = km / kn.unsqueeze(-1)                                    # (B,H,V,D)
            q_b = qq[:, t0:t1].detach().float()                             # (B,kb,H,D)
            kb = q_b.shape[1]
            qnorm = q_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            qn = q_b / qnorm
            cos = torch.einsum("bkhd,bhvd->bkhv", qn, unit)                 # (B,kb,H,V)
            cos = torch.where(valid_g[:, None], cos, torch.full_like(cos, -1e30))
            n_idx_e = n_idx[:, None].expand(B, kb, H, V)
            rowmax = torch.full((B, kb, H, N), -1e30, device=dev, dtype=torch.float32)
            rowmax.scatter_reduce_(3, n_idx_e, cos, reduce="amax", include_self=True)
            anyv = valid_j.any(-1)                                          # (B,H,N)
            rs = torch.where(anyv[:, None], rowmax, torch.zeros_like(rowmax))
            # first argmax fact per row (matches torch.max first index)
            is_max = (cos == rowmax.gather(3, n_idx_e)) & valid_g[:, None]
            argpos = torch.full((B, kb, H, N), V, device=dev, dtype=torch.int64)
            argpos.scatter_reduce_(3, n_idx_e, torch.where(is_max, pos_idx[:, None].expand(B, kb, H, V), V),
                                   reduce="amin", include_self=True)
            occ = anyv.to(torch.float32)
            fb = fr0[:, t0:t1].unsqueeze(-1) if fr_is_bt else fr0
            z = temp0 * rs - fb * occ[:, None]
            empty = ~anyv
            first = empty & (empty.to(torch.int32).cumsum(-1) == 1)
            z = torch.where((anyv | first)[:, None], z, torch.full_like(z, -1e30))
            a = torch.softmax(z, -1)
            ridx = R[:, t0:t1].long()
            if ctx.eany:
                # gqa55 block write: a token whose row is empty in this copy chose the EMPTY option (z = 0), whichever
                # empty row it was then given; its probability sits on the first empty row
                _occr = torch.gather(anyv[:, None].expand(B, kb, H, N), -1, ridx.unsqueeze(-1)).squeeze(-1)
                _fi = first.to(torch.int64).argmax(-1)                      # (B,H)
                ridx = torch.where(_occr, ridx, _fi[:, None].expand(B, kb, H))
            a_r = torch.gather(a, -1, ridx.unsqueeze(-1))                   # (B,kb,H,1)
            gsel = gst[:, t0:t1].float().unsqueeze(-1)
            dz = gsel * a * (-a_r)
            dz.scatter_add_(3, ridx.unsqueeze(-1), gsel * a_r)
            # gradients to temp / fr
            dtemp = dtemp + (dz * rs).sum()
            dfr_t = -(dz * occ[:, None]).sum(-1)                            # (B,kb,H)
            if fr_is_bt:
                dfr[:, t0:t1] += dfr_t
            else:
                dfr = dfr + dfr_t.sum()
            # gradient to qn via argmax facts only
            w_v = torch.gather(dz, 3, n_idx_e) * temp0 * is_max.to(dz.dtype)  # (B,kb,H,V)
            dqn = torch.einsum("bkhv,bhvd->bkhd", w_v, unit)
            dq = (dqn - qn * (qn * dqn).sum(-1, keepdim=True)) / qnorm
            dqq[:, t0:t1] = dq
        dfr_out = dfr.to(fr.dtype) if fr_is_bt else dfr.to(fr.dtype).reshape(())
        return (dqq.to(qq.dtype), None, None, None, None, dfr_out, dtemp.to(temp.dtype), None, None)


class _PoolPrep(torch.autograd.Function):
    """Build the per-block masked unit keys Ku and masked values Vm once per memory (used by every reader)."""

    @staticmethod
    def forward(ctx, Kver, Vver, L, msnap, D):
        B, T, H, Dk = Kver.shape
        NB = L.shape[1]
        N, F = L.shape[3], L.shape[4]
        dev = Kver.device
        Ku = torch.zeros(B, NB, H, N, F, D, device=dev, dtype=Kver.dtype)
        Vm = torch.zeros(B, NB, H, N, F, D, device=dev, dtype=Vver.dtype)
        Kver_f = Kver.float().permute(0, 2, 1, 3).reshape(B * H, T, D)
        Vver_f = Vver.float().permute(0, 2, 1, 3).reshape(B * H, T, D)
        ar = torch.arange(D, device=dev, dtype=torch.float32)
        for j in range(NB):
            L_j = L[:, j]
            valid_j = L_j >= 0
            Lc = L_j.clamp_min(0).reshape(B * H, N * F)
            K = torch.gather(Kver_f, 1, Lc[..., None].expand(-1, -1, D)).reshape(B, H, N, F, D)
            V = torch.gather(Vver_f, 1, Lc[..., None].expand(-1, -1, D)).reshape(B, H, N, F, D)
            vf = valid_j.unsqueeze(-1).float()
            K = K * vf; V = V * vf
            mj = msnap[:, j].float()
            mask = (mj.unsqueeze(-1) - ar).clamp(0.0, 1.0)
            km = K * mask
            kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
            Ku[:, j] = (km / kn.unsqueeze(-1)).to(Kver.dtype)
            Vm[:, j] = (V * mask).to(Vver.dtype)
        ctx.save_for_backward(Kver, Vver, L, msnap)
        ctx.D = D
        return Ku, Vm

    @staticmethod
    def backward(ctx, gKu, gVm):
        Kver, Vver, L, msnap = ctx.saved_tensors
        D = ctx.D
        B, T, H, _ = Kver.shape
        NB = L.shape[1]
        N, F = L.shape[3], L.shape[4]
        dev = Kver.device
        Kver_f = Kver.float().permute(0, 2, 1, 3).reshape(B * H, T, D)
        Vver_f = Vver.float().permute(0, 2, 1, 3).reshape(B * H, T, D)
        dKflat = torch.zeros(B * H * T, D, device=dev, dtype=torch.float32)
        dVflat = torch.zeros(B * H * T, D, device=dev, dtype=torch.float32)
        dms = torch.zeros_like(msnap)
        ar = torch.arange(D, device=dev, dtype=torch.float32)
        bh_off = (torch.arange(B * H, device=dev) * T).unsqueeze(1)
        for j in range(NB):
            L_j = L[:, j]
            valid_j = L_j >= 0
            Lc = L_j.clamp_min(0).reshape(B * H, N * F)
            K = torch.gather(Kver_f, 1, Lc[..., None].expand(-1, -1, D)).reshape(B, H, N, F, D)
            V = torch.gather(Vver_f, 1, Lc[..., None].expand(-1, -1, D)).reshape(B, H, N, F, D)
            vf = valid_j.unsqueeze(-1).float()
            K = K * vf; V = V * vf
            mj = msnap[:, j].float()
            d = (mj.unsqueeze(-1) - ar)
            mask = d.clamp(0.0, 1.0)
            km = K * mask
            kn = km.pow(2).sum(-1).sqrt().clamp_min(1e-6)
            invkn = 1.0 / kn
            gu = gKu[:, j].float()
            gv = gVm[:, j].float()
            dkm = gu * invkn.unsqueeze(-1)
            dinv = (gu * km).sum(-1)
            dkn = dinv * (-invkn * invkn)
            dkm = dkm + dkn.unsqueeze(-1) * (km / kn.unsqueeze(-1))
            dKraw = dkm * mask
            dmk = dkm * K
            dVraw = gv * mask
            dmv = gv * V
            ind = ((d > 0.0) & (d < 1.0)).float()
            dmj = ((dmk + dmv) * ind).sum(-1)
            dms[:, j] = dmj.to(dms.dtype)
            sel = valid_j.reshape(B * H, N * F)
            off = (bh_off + Lc)[sel]
            if off.numel() > 0:
                dKflat.index_add_(0, off, dKraw.reshape(B * H, N * F, D)[sel])
                dVflat.index_add_(0, off, dVraw.reshape(B * H, N * F, D)[sel])
        dKver = dKflat.view(B, H, T, D).permute(0, 2, 1, 3).to(Kver.dtype)
        dVver = dVflat.view(B, H, T, D).permute(0, 2, 1, 3).to(Vver.dtype)
        return dKver, dVver, None, dms, None
