# -*- coding: utf-8 -*-
"""memlm_attn -- the sh47 trunk with ORDINARY causal self-attention as the only token mixer.

Asked 2 Dec 2026: "run a model the same size as sh47, but with normal attention".  This is the control for the slot-memory
models: every layer sees EVERY earlier token of the sequence exactly, through plain multi-head scaled-dot-product attention.
There is no rolling window, no slot memory, no scan, no write gate, no compression of any kind.

What is IDENTICAL to memlm_sh (sh47r), by construction -- the same classes or the same lines:
    * token embedding, tied to the output head; std-0.02 normal init of every Linear / Embedding (MemLM._init)
    * the `pre` plain FFN blocks ahead of the stack (memlm_m5.PreFFN)
    * each block: LayerNorm -> mixer -> residual add, LayerNorm -> ExactMoE (memlm_sh.ExactMoE itself) -> residual add
    * the final LayerNorm; no biases on any projection; no absolute position embedding
    * the forward signature and the attributes the trainer / the needle / the benchmarks read (util, maxvio, drop, krep, ...)

What DIFFERS -- the mixer only:
    sh47r, per layer : a 64-token window (6 K/V heads x 128, 4 queries each, rotary on half the dims) + from layer 5 up a read
                       of a 384-row slot memory (6 heads x 4 queries x 128)
    here, per layer  : q, k, v = one fused projection of the normalised stream into H heads x dh dims each; rotary position
                       (memlm_kv._rope, the function the window already uses) on ALL dims of q and k, base 10000 -- the usual
                       RoPE; y = softmax(q k^T / sqrt(dh)) v over ALL earlier positions and itself (is_causal); one output
                       projection back to d_model.

The attention shape is read from the trainer's EXISTING arguments, so the trainer needs no new argument and a checkpoint's saved
cfg rebuilds exactly this model in every scorer:  H = --kv_heads,  dh = --kv_dim.   (--kv_window is ignored: there is no window.)
With H x dh = 24 x 128 = 3,072 at d_model 2,496 the mixer has 4 x 2,496 x 3,072 = 30.7M parameters per layer, which is what
sh47r spends per layer on its window + memory projections on average, so the two models have the same parameter count to within
a fraction of a percent with an identical trunk.  (H x dh need not equal d_model: T5 does the same.)

Built as a separate module (MEMLM_MOD=memlm_attn) so memlm_sh, and every checkpoint and probe that depends on it, is untouched.
"""
import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import memlm_kv as _K
import memlm_m5 as _M5
import memlm_sh as _S


class Cfg(_K.Cfg):
    """memlm_kv.Cfg (the trainer's base config) read as a full-attention model: kv_heads x kv_dim is the attention shape.
    The slot / window fields of the base config are accepted and ignored."""

    def __init__(self, **kw):
        super().__init__(**kw)
        assert int(self.kv_heads) > 0, "memlm_attn: give the attention head count explicitly (--kv_heads)"
        assert int(self.kv_dim) > 0 and int(self.kv_dim) % 2 == 0, "memlm_attn: --kv_dim (the head dimension) must be even (rotary pairs)"
        self.attn_heads, self.attn_dim = int(self.kv_heads), int(self.kv_dim)

    @property
    def state_per_layer(self):          # the trainer's final RESULT line prints it; a full-attention model has no fixed state
        return 0

    @property
    def shared_state(self):
        return 0

    def __repr__(self):
        return (f"FULL-ATTENTION d_model{self.d_model} L{self.layers} pre{self.pre} | attention {self.attn_heads} heads x {self.attn_dim} "
                f"(inner {self.attn_heads * self.attn_dim}), causal over the whole sequence, rotary on all dims | "
                f"{'MoE %d experts top-%d x %d' % (self.n_exp, self.top_k, self.d_ff) if self.moe else 'FFN %d' % self.d_ff} | no memory, no window")


# The trainer and the scorers build a Cfg by filtering a dict against inspect.signature(Cfg.__init__); a bare **kw would hide
# every parameter from that filter, so publish the base class's full signature (as memlm_sh does).
Cfg.__init__.__signature__ = inspect.signature(_K.Cfg.__init__)


class AttnMixer(nn.Module):
    """Plain causal multi-head self-attention over the whole sequence."""

    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        D = c.d_model
        self.H, self.dh = int(c.attn_heads), int(c.attn_dim)
        self.inner = self.H * self.dh
        self.w_in = nn.Linear(D, 3 * self.inner, bias=False)     # one fused GEMM: [q | k | v]
        self.w_o = nn.Linear(self.inner, D, bias=False)
        # attributes the trainer collects from / sets on every mixer (all inert here)
        self.krep_loss = self.wbud_loss = self.osel_loss = self.xs_loss = None
        self.qbits = 0

    def forward(self, x):
        B, T, _ = x.shape
        H, dh = self.H, self.dh
        q, k, v = self.w_in(x).split(self.inner, -1)
        # rotary position on every dim of q and k (frac=1.0 is passed explicitly: the SLOT_ROPE_FRAC environment
        # variable of the window models must not change this model's function)
        q = _K._rope(q.reshape(B, T, H, dh), frac=1.0).transpose(1, 2)      # (B,H,T,dh)
        k = _K._rope(k.reshape(B, T, H, dh), frac=1.0).transpose(1, 2)
        v = v.reshape(B, T, H, dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)        # position t attends to positions <= t
        return self.w_o(y.transpose(1, 2).reshape(B, T, self.inner))


class AttnBlock(nn.Module):
    """memlm_sh.SharedBlock with AttnMixer as the mixer: same norms, same residual order, same FFN."""

    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.mix = AttnMixer(c, layer_idx)
        self.use_moe = bool(c.moe)
        if self.use_moe:
            self.ffn = _S.ExactMoE(c)
        else:
            self.w1 = nn.Linear(c.d_model, c.d_ff, bias=False)
            self.w3 = nn.Linear(c.d_model, c.d_ff, bias=False)
            self.w2 = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        h = self.n2(x)
        x = x + (self.ffn(h) if self.use_moe else self.w2(F.silu(self.w1(h)) * self.w3(h)))
        return x


class MemLM(nn.Module):
    """Same construction order, init and forward contract as memlm_sh.MemLM, minus everything that belongs to a memory."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d_model)
        self.pre_blocks = nn.ModuleList([_M5.PreFFN(c) for _ in range(c.pre)])
        self.blocks = nn.ModuleList([AttnBlock(c, i) for i in range(c.layers)])
        self.nf = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.head.weight = self.emb.weight                     # tied, as memlm_sh
        self.kdec = self.krep = self.wbud = None
        self.xsel = self.osel = None
        self.util = self.maxvio = self.drop = None
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def set_moe_loop(self, flag: bool):
        if self.c.moe:
            for b in self.blocks:
                b.ffn.use_loop = flag

    def forward(self, idx, states=None, return_states=False, skip_head=False, src=None):
        assert states is None and not return_states, "memlm_attn: no state carry across calls"
        x = self.emb(idx)
        for pb in self.pre_blocks:
            x = pb(x)
        for b in self.blocks:
            x = b(x)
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
