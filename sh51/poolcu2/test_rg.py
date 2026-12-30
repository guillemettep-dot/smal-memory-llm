"""test_rg.py (gqa57, 27 Dec 2026) -- the grouped reader's READ GATE (reader_g.cu RG) against an fp32 autograd reference.
  python test_rg.py [OLD_POOLCU2_DIR]
A. RG off (fg=None) against the gqa56 kernels (OLD_POOLCU2_DIR): every non-atomic output bit-identical, SF=0 and SF=1.
B. RG on (random f in (0, 1]) against the reference (test_sf's reference + every fact's score times f[its token]):
   out, dq, dK, dV, dms, dts, de and df; RG off against the same reference printed beside it (the tolerance to meet).
C. f = 1 everywhere: the same outputs as RG off (bitwise for the non-atomic ones), df = sum of dl s e ts.
D. df by finite differences: on the fp64 reference (exact) and on the kernels (bf16, loose).
E. timing at the run's size, RG off vs on (SF = 1)."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("MEMPROBE_ROOT", "/workspace/memprobe"); os.environ.setdefault("KV_CUDA", "0")
import torch
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("TFRAC", "0.25")), 0)
import memlm_sh as S
import poolk2 as K
OLD = sys.argv[1] if len(sys.argv) > 1 else None
NAMES = ["out", "lse", "dq", "dK", "dV", "dms", "dts", "de"]


def rel(a, b):
    a, b = a.float(), b.float()
    return f"{((a - b).norm() / b.norm().clamp_min(1e-30)).item():.2e}"


def inputs(B, T, H, D, N, F, G, add, NQ=4, seed=0):
    torch.manual_seed(seed)
    kk = torch.randn(B, T, H, D, device="cuda").to(torch.bfloat16)
    g = torch.rand(B, T, H, device="cuda")
    qq = torch.randn(B, T, H, D, device="cuda") * 0.3 + kk.float() * 0.7
    fr = torch.rand(B, T, H, device="cuda") * 4 + 20
    L, R = K.scan_fwd(kk, g, qq, fr, torch.tensor(16.0, device="cuda"), N, F, G, add, D)
    ms = S._pool_snaps_alloc(L, g, add, D)
    NB = L.shape[1]; M = G * NQ
    torch.manual_seed(seed + 5)
    vv = torch.randn(B, T, H, D, device="cuda").to(torch.bfloat16)
    q = torch.randn(B, NB, H, M, D, device="cuda"); q = (q / q.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    e = torch.tensor(9.0, device="cuda")
    ts = torch.exp(torch.randn(B, NB, H, M, device="cuda") * 0.3)
    gout = torch.randn(B, NB, H, M, D, device="cuda").to(torch.bfloat16)
    fg = (torch.rand(B, T, H, device="cuda") * 0.9 + 0.1)          # the gate, in (0.1, 1]
    fg[:, ::7] = 1.0                                                 # some facts at the cap
    return kk, vv, L, ms, q, e, ts, gout, fg


def kernels(kk, vv, L, ms, q, e, ts, gout, G, sf, fg=None, mod=K):
    gl = mod.compact_g(L, ms, G)
    NF = L.shape[3] * L.shape[4]
    if mod is K:
        out, lse = K.read_fwd_g(q, kk, vv, gl, e, ts, sf, fg)
        r = K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, sf, fg)
    else:
        out, lse = mod.read_fwd_g(q, kk, vv, gl, e, ts, sf)
        r = mod.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, sf)
    return (out, lse) + tuple(r)


def reference(kk, vv, L, ms, q, e, ts, gout, sf, fg=None, dt=torch.float32):
    B, NB, H, N, F = L.shape; D = kk.shape[-1]; NF = N * F
    kr = kk.to(dt).clone().requires_grad_(True); vr = vv.to(dt).clone().requires_grad_(True)
    qr = q.to(dt).clone().requires_grad_(True); mr = ms.detach().to(dt).clone().requires_grad_(True)
    er = e.to(dt).clone().requires_grad_(True); tr = ts.to(dt).clone().requires_grad_(True)
    fr_ = fg.to(dt).clone().requires_grad_(True) if fg is not None else None
    ar = torch.arange(D, device="cuda", dtype=dt)
    outs = []
    for j in range(NB):
        Lj = L[:, j].reshape(B, H, NF); valid = Lj >= 0; idx = Lj.clamp_min(0)
        Kf = torch.gather(kr.permute(0, 2, 1, 3), 2, idx[..., None].expand(-1, -1, -1, D)) * valid[..., None]
        Vf = torch.gather(vr.permute(0, 2, 1, 3), 2, idx[..., None].expand(-1, -1, -1, D)) * valid[..., None]
        z = mr[:, j].reshape(B, H, NF)[..., None] - ar
        inner = ((z.detach() > 0) & (z.detach() < 1)).to(dt)
        fc = z.detach().clamp(0.0, 1.0) + (z - z.detach()) * inner
        if sf:
            w = (1.0 - fc).detach(); sw = w.sum(-1, keepdim=True)
            sk = torch.where(sw > 0, (Kf.detach().abs() * w).sum(-1, keepdim=True) / sw.clamp_min(1e-30), torch.zeros_like(sw))
            sv = torch.where(sw > 0, (Vf.detach().abs() * w).sum(-1, keepdim=True) / sw.clamp_min(1e-30), torch.zeros_like(sw))
            gk = torch.where(Kf.detach() >= 0, sk, -sk); gv = torch.where(Vf.detach() >= 0, sv, -sv)
            km = fc * Kf + (1.0 - fc) * (Kf + (gk - Kf).detach())
            vm = fc * Vf + (1.0 - fc) * (Vf + (gv - Vf).detach())
        else:
            km = fc * Kf; vm = fc * Vf
        ku = km / km.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sc = torch.einsum("bhmd,bhfd->bhmf", qr[:, j], ku)
        if fr_ is not None:
            ff = torch.gather(fr_.permute(0, 2, 1), 2, idx) * valid                 # (B,H,NF): each fact's gate
            sc = sc * ff[:, :, None, :]
        sc = sc * er * tr[:, j][..., None]
        sc = sc.masked_fill(~valid[:, :, None, :], float("-inf"))
        att = torch.nan_to_num(torch.softmax(sc, -1), nan=0.0)
        outs.append(torch.einsum("bhmf,bhfd->bhmd", att, vm))
    out = torch.stack(outs, 1)
    loss = (out * gout.to(dt)).sum()
    loss.backward()
    r = (out, qr.grad, kr.grad, vr.grad, mr.grad, tr.grad, er.grad)
    return r + ((fr_.grad,) if fr_ is not None else ()) + (loss.detach(),)


def main():
    G, D = 8, 128
    # A: RG off vs the gqa56 kernels
    if OLD:
        import importlib.util
        spec = importlib.util.spec_from_file_location("poolk2_old", os.path.join(OLD, "poolk2.py"))
        Kold = importlib.util.module_from_spec(spec); spec.loader.exec_module(Kold)
        for (B, T, H, N, F, add) in ((1, 1024, 4, 64, 8, 43), (2, 1024, 6, 384, 8, 43)):
            X = inputs(B, T, H, D, N, F, G, add)[:8]
            for sf in (0, 1):
                a = kernels(*X, G, sf); b = kernels(*X, G, sf, mod=Kold); b2 = kernels(*X, G, sf, mod=Kold)
                same = [n for n, x, y in zip(NAMES, a, b) if torch.equal(x, y)]
                oo = [n for n, x, y in zip(NAMES, b, b2) if not torch.equal(x, y)]
                print(f"A  B{B} T{T} H{H} N{N} F{F} SF={sf}: RG off vs gqa56 bit-identical {len(same)}/{len(NAMES)}; gqa56 twice differs in {oo}", flush=True)
                for n, x, y, y2 in zip(NAMES, a, b, b2):
                    if n not in same:
                        print(f"     {n}: new vs gqa56 {rel(x, y)}, gqa56 vs gqa56 {rel(y2, y)}", flush=True)
                        assert n in ("dK", "dV", "de") and float(rel(x, y)) < 1e-6, f"{n} differs beyond fp32-atomic ordering noise"
                assert all(n in same for n in ("out", "lse", "dq", "dms", "dts")), "a non-atomic output differs"
    # B: RG on vs the reference; RG off vs the reference beside it
    for (B, T, H, N, F, add) in ((1, 1024, 4, 64, 8, 43), (1, 512, 3, 32, 8, 43)):
        X = inputs(B, T, H, D, N, F, G, add, seed=1)
        Y, fg = X[:8], X[8]
        for sf in (0, 1):
            k0 = kernels(*Y, G, sf); r0 = reference(*Y, sf)
            k1 = kernels(*Y, G, sf, fg); r1 = reference(*Y, sf, fg)
            for tag, k, r in (("RG off", k0, r0), ("RG on ", k1, r1)):
                out, lse, dq, dK, dV, dms, dts, de = k[:8]
                ro, rq, rK, rV, rm, rt, re_ = r[:7]
                s = (f"B  B{B} T{T} H{H} N{N} SF={sf} {tag}: out {rel(out, ro)}  dq {rel(dq, rq)}  dK {rel(dK, rK)}  dV {rel(dV, rV)}  "
                     f"dms {rel(dms.view_as(rm), rm)}  dts {rel(dts, rt)}  de {de.item():.5g} vs {re_.item():.5g}")
                if tag.startswith("RG on"):
                    s += f"  df {rel(k[8], r[7])}"
                print(s, flush=True)
            print(f"   RG on out differs from RG off by {rel(k1[0], k0[0])} (the gate is active)", flush=True)
    # C: f = 1 everywhere equals RG off
    X = inputs(2, 1024, 6, D, 384, 8, G, 43, seed=3)
    Y = X[:8]
    for sf in (0, 1):
        a = kernels(*Y, G, sf); b = kernels(*Y, G, sf, torch.ones_like(X[8]))
        same = [n for n, x, y in zip(NAMES, a, b[:8]) if torch.equal(x, y)]
        print(f"C  SF={sf}: f=1 vs RG off bit-identical {same}; others " +
              ", ".join(f"{n} {rel(y, x)}" for n, x, y in zip(NAMES, a, b[:8]) if n not in same), flush=True)
        assert all(n in same for n in ("out", "lse", "dq", "dms", "dts")), "f=1 changed a non-atomic output"
    # D: df by finite differences
    X = inputs(1, 256, 2, D, 16, 8, G, 43, seed=4)
    Y, fg = X[:8], X[8]
    r = reference(*Y, 1, fg, dt=torch.float64)
    dfr = r[7]
    gl = K.compact_g(Y[2], Y[3], G); NF = 16 * 8
    k = kernels(*Y, G, 1, fg)
    dfk = k[8]
    top = dfr.abs().flatten().topk(6).indices
    eps = 1e-4
    rows = []
    for i in top.tolist():
        fp = fg.clone().flatten(); fm = fg.clone().flatten(); fp[i] += eps; fm[i] -= eps
        lp = reference(*Y, 1, fp.view_as(fg), dt=torch.float64)[-1]; lm = reference(*Y, 1, fm.view_as(fg), dt=torch.float64)[-1]
        fd = (lp - lm).item() / (2 * eps)
        ek = 2e-2
        fpk = fg.clone().flatten(); fmk = fg.clone().flatten(); fpk[i] += ek; fmk[i] -= ek
        op = K.read_fwd_g(Y[4], Y[0], Y[1], gl, Y[5], Y[6], 1, fpk.view_as(fg))[0]
        om = K.read_fwd_g(Y[4], Y[0], Y[1], gl, Y[5], Y[6], 1, fmk.view_as(fg))[0]
        fdk = ((op.float() - om.float()) * Y[7].float()).sum().item() / (2 * ek)
        rows.append(f"[ref {dfr.flatten()[i].item():+.5f} fd64 {fd:+.5f} | kern {dfk.flatten()[i].item():+.4f} fdkern {fdk:+.4f}]")
    print("D  df at the 6 largest tokens: " + " ".join(rows), flush=True)
    # E: timing at the run's size (SF = 1, as sh50)
    B, T, H, N, F, add = int(os.environ.get("TB", "8")), 1024, 6, 384, 8, 43
    X = inputs(B, T, H, D, N, F, G, add, seed=2)
    kk, vv, L, ms, q, e, ts, gout, fg = X
    gl = K.compact_g(L, ms, G); NF = N * F
    res = {0: [], 1: []}
    for rep in range(3):
        for rg in (0, 1):
            f_ = fg if rg else None
            out, lse = K.read_fwd_g(q, kk, vv, gl, e, ts, 1, f_); K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, 1, f_)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10): out, lse = K.read_fwd_g(q, kk, vv, gl, e, ts, 1, f_)
            torch.cuda.synchronize(); tf = (time.time() - t0) / 10; t0 = time.time()
            for _ in range(10): K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, 1, f_)
            torch.cuda.synchronize(); tb = (time.time() - t0) / 10
            res[rg].append((tf, tb))
    for rg in (0, 1):
        tf = min(x[0] for x in res[rg]); tb = min(x[1] for x in res[rg])
        print(f"E  B{B} T{T} H{H} N{N} F{F} SF=1 RG={rg}: fwd {tf * 1e3:.2f} ms  bwd {tb * 1e3:.2f} ms  (best of 3 x 10)", flush=True)
    for nm, i in (("fwd", 0), ("bwd", 1)):
        a = min(x[i] for x in res[0]); b = min(x[i] for x in res[1])
        print(f"E  {nm}: RG on / off = {b / a:.4f}", flush=True)
    print("TEST_RG_END")


main()
