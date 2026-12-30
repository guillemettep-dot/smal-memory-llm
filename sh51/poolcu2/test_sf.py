"""test_sf.py (gqa56, 22 Dec 2026) -- the grouped reader's sign fill (reader_g.cu SF) against an fp32 autograd reference.
  python test_sf.py [OLD_POOLCU2_DIR]
A. SF=0 against the gqa55 kernels (OLD_POOLCU2_DIR/reader_g.cu): every output bit-identical.
B. SF=1 and SF=0 against the reference (per snapshot: fact keys / values gathered, fc = clamp(m - d, 0, 1),
   s = sum (1-fc)|x| / sum (1-fc) held fixed, sign +1 / -1, straight-through: x + (s sgn x - x).detach()),
   unit keys, softmax over the snapshot's facts, out = att . Vm; out, dq, dK, dV, dms, dts, de.
C. timing at the run's size, SF=0 vs SF=1."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("MEMPROBE_ROOT", "/workspace/memprobe"); os.environ.setdefault("KV_CUDA", "0")
import torch
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("TFRAC", "0.12")), 0)
import memlm_sh as S
import poolk2 as K
OLD = sys.argv[1] if len(sys.argv) > 1 else None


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
    return kk, vv, L, ms, q, e, ts, gout


def kernels(kk, vv, L, ms, q, e, ts, gout, G, sf, mod=K):
    gl = mod.compact_g(L, ms, G)
    NF = L.shape[3] * L.shape[4]
    if mod is K:
        out, lse = K.read_fwd_g(q, kk, vv, gl, e, ts, sf)
        r = K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, sf)
    else:
        out, lse = mod.read_fwd_g(q, kk, vv, gl, e, ts)
        r = mod.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF)
    return (out, lse) + tuple(r)


def reference(kk, vv, L, ms, q, e, ts, gout, sf):
    B, NB, H, N, F = L.shape; D = kk.shape[-1]; NF = N * F
    kr = kk.float().clone().requires_grad_(True); vr = vv.float().clone().requires_grad_(True)
    qr = q.float().clone().requires_grad_(True); mr = ms.detach().float().clone().requires_grad_(True)
    er = e.clone().requires_grad_(True); tr = ts.clone().requires_grad_(True)
    ar = torch.arange(D, device="cuda", dtype=torch.float32)
    outs = []
    for j in range(NB):
        Lj = L[:, j].reshape(B, H, NF); valid = Lj >= 0; idx = Lj.clamp_min(0)
        Kf = torch.gather(kr.permute(0, 2, 1, 3), 2, idx[..., None].expand(-1, -1, -1, D)) * valid[..., None]
        Vf = torch.gather(vr.permute(0, 2, 1, 3), 2, idx[..., None].expand(-1, -1, -1, D)) * valid[..., None]
        z = mr[:, j].reshape(B, H, NF)[..., None] - ar
        inner = ((z.detach() > 0) & (z.detach() < 1)).float()      # the kernels' convention: dm only at a FRACTIONAL edge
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
        sc = torch.einsum("bhmd,bhfd->bhmf", qr[:, j], ku) * er * tr[:, j][..., None]
        sc = sc.masked_fill(~valid[:, :, None, :], float("-inf"))
        att = torch.softmax(sc, -1)
        att = torch.nan_to_num(att, nan=0.0)
        outs.append(torch.einsum("bhmf,bhfd->bhmd", att, vm))
    out = torch.stack(outs, 1)
    (out * gout.float()).sum().backward()
    return out, qr.grad, kr.grad, vr.grad, mr.grad, tr.grad, er.grad


def main():
    G, D = 8, 128
    # A: bit-identity with the gqa55 kernels when SF = 0
    if OLD:
        import importlib.util
        spec = importlib.util.spec_from_file_location("poolk2_old", os.path.join(OLD, "poolk2.py"))
        Kold = importlib.util.module_from_spec(spec); spec.loader.exec_module(Kold)
        for (B, T, H, N, F, add) in ((1, 1024, 4, 64, 8, 43), (2, 1024, 6, 384, 8, 43)):
            X = inputs(B, T, H, D, N, F, G, add)
            a = kernels(*X, G, 0); b = kernels(*X, G, 0, mod=Kold); b2 = kernels(*X, G, 0, mod=Kold)
            names = ["out", "lse", "dq", "dK", "dV", "dms", "dts", "de"]
            same = [n for n, x, y in zip(names, a, b) if torch.equal(x, y)]
            oo = [n for n, x, y in zip(names, b, b2) if not torch.equal(x, y)]
            print(f"A  B{B} T{T} H{H} N{N} F{F}: SF=0 vs gqa55 bit-identical: {len(same)}/{len(names)}; "
                  f"gqa55 run twice differs in {oo} (fp32 atomics: summation order varies)", flush=True)
            for n, x, y, y2 in zip(names, a, b, b2):
                if n not in same:
                    print(f"     {n}: new vs gqa55 {rel(x, y)}, gqa55 vs gqa55 {rel(y2, y)}", flush=True)
                    assert n in ("dK", "dV", "de") and float(rel(x, y)) < 1e-6, f"{n} differs beyond fp32-atomic ordering noise"
            assert all(n in same for n in ("out", "lse", "dq", "dms", "dts")), "a non-atomic output differs"
    # B: against the reference, both modes
    for (B, T, H, N, F, add) in ((1, 1024, 4, 64, 8, 43), (1, 512, 3, 32, 8, 43)):
        X = inputs(B, T, H, D, N, F, G, add, seed=1)
        L, ms = X[2], X[3]
        valid = L >= 0
        sq = (valid & (ms < D - 0.5)).sum().item() / max(valid.sum().item(), 1)
        for sf in (0, 1):
            out, lse, dq, dK, dV, dms, dts, de = kernels(*X, G, sf)
            ro, rq, rK, rV, rm, rt, re_ = reference(*X, sf)
            dms = dms.view_as(rm)
            print(f"B  B{B} T{T} H{H} N{N} F{F} SF={sf} (squeezed facts {100 * sq:.0f}%): out {rel(out, ro)}  dq {rel(dq, rq)}  dK {rel(dK, rK)}  "
                  f"dV {rel(dV, rV)}  dms {rel(dms, rm)}  dts {rel(dts, rt)}  de {de.item():.5g} vs {re_.item():.5g}", flush=True)
            if sf:
                o0 = kernels(*X, G, 0)[0]
                print(f"   SF=1 out differs from SF=0 by {rel(out, o0)} (the fill is active)", flush=True)
    # C: timing at the run's size
    B, T, H, N, F, add = int(os.environ.get("TB", "8")), 1024, 6, 384, 8, 43
    X = inputs(B, T, H, D, N, F, G, add, seed=2)
    kk, vv, L, ms, q, e, ts, gout = X
    gl = K.compact_g(L, ms, G); NF = N * F
    for sf in (0, 1, 0, 1):
        out, lse = K.read_fwd_g(q, kk, vv, gl, e, ts, sf); K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, sf)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(5): out, lse = K.read_fwd_g(q, kk, vv, gl, e, ts, sf)
        torch.cuda.synchronize(); tf = (time.time() - t0) / 5; t0 = time.time()
        for _ in range(5): K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF, sf)
        torch.cuda.synchronize(); tb = (time.time() - t0) / 5
        print(f"C  B{B} T{T} H{H} N{N} F{F} SF={sf}: fwd {tf * 1e3:.2f} ms  bwd {tb * 1e3:.2f} ms", flush=True)
    print("TEST_SF_END")


main()
