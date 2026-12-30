"""test_k2.py -- the gqa51 pool kernels (poolk2) against the PyTorch pool path of memlm_sh.py.
  python test_k2.py addr [B T H D N F G add frtok]
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("MEMPROBE_ROOT", "/workspace/memprobe")
os.environ.setdefault("KV_CUDA", "0")
import torch
import memlm_sh as S
import poolk2 as K


def make(B, T, H, D, N, F, G, add, frtok, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    kk = torch.randn(B, T, H, D, device=dev).to(torch.bfloat16)
    g = torch.rand(B, T, H, device=dev)
    qq = torch.randn(B, T, H, D, device=dev) * 0.3 + kk.float() * 0.7
    fr = (torch.rand(B, T, H, device=dev) * 4 + 20) if frtok else torch.tensor(22.0, device=dev)
    temp = torch.tensor(16.0, device=dev)
    return kk, g, qq, fr, temp


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item(), (a - b).abs().max().item()


def t_addr(B=1, T=1024, H=6, D=768, N=384, F=8, G=8, add=256, frtok=1):
    kk, g, qq, fr, temp = make(B, T, H, D, N, F, G, add, frtok)
    L, R = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D)
    ms = S._pool_snaps_alloc(L, g, add, D)
    gst = torch.randn(B, T, H, device="cuda")
    # reference
    qr = qq.clone().requires_grad_(True)
    frr = fr.clone().requires_grad_(True)
    tr = temp.clone().requires_grad_(True)
    torch.cuda.synchronize(); t0 = time.time()
    st = S._AddrSTBlocks.apply(qr, kk, L, ms, R, frr, tr, G)
    (st * gst).sum().backward()
    torch.cuda.synchronize(); tref = time.time() - t0
    # kernel
    Lc, mc, Li = K.compact(L, ms, G)
    dq, dfr, dtemp = K.addr_bwd(qq, kk, Lc, mc, Li, R, fr, temp, gst, N, F, G)
    torch.cuda.synchronize()
    n = 5; t0 = time.time()
    for _ in range(n):
        Lc, mc, Li = K.compact(L, ms, G)
        dq, dfr, dtemp = K.addr_bwd(qq, kk, Lc, mc, Li, R, fr, temp, gst, N, F, G)
    torch.cuda.synchronize(); tk = (time.time() - t0) / n
    print(f"addr B{B} T{T} H{H} D{D} N{N} F{F} G{G} frtok{frtok}: dq rel {rel(dq, qr.grad)}  dfr rel {rel(dfr, frr.grad)}  "
          f"dtemp {dtemp.item():.6g} vs {tr.grad.item():.6g}   ref {tref * 1e3:.1f} ms  kernel {tk * 1e3:.2f} ms", flush=True)


def t_read(B=1, T=1024, H=6, D=768, N=384, F=8, G=8, add=256, frtok=1, NQ=4, has_ts=1):
    kk, g, qq, fr, temp = make(B, T, H, D, N, F, G, add, frtok)
    L, R = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D)
    ms0 = S._pool_snaps_alloc(L, g, add, D)
    NB = L.shape[1]; M = G * NQ
    torch.manual_seed(5)
    vv = torch.randn(B, T, H, D, device="cuda").to(torch.bfloat16)
    q = torch.randn(B, NB, H, M, D, device="cuda")
    q = (q / q.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    e = torch.tensor(9.0, device="cuda")
    ts = torch.exp(torch.randn(B, NB, H, M, device="cuda") * 0.3) if has_ts else None
    gout = torch.randn(B, NB, H, M, D, device="cuda").to(torch.bfloat16)
    # reference
    qr = q.clone().requires_grad_(True); kr = kk.clone().requires_grad_(True); vr = vv.clone().requires_grad_(True)
    mr = ms0.detach().clone().requires_grad_(True); er = e.clone().requires_grad_(True)
    tr = ts.clone().requires_grad_(True) if has_ts else None
    torch.cuda.synchronize(); t0 = time.time()
    o_ref = S._PoolReadChunked.apply(qr, kr, vr, L, mr, er, tr, G)
    (o_ref.float() * gout.float()).sum().backward()
    torch.cuda.synchronize(); tref = time.time() - t0
    # kernels
    NF = N * F
    Lc, mc, Li = K.compact(L, ms0, G)
    out, lse = K.read_fwd(q, kk, vv, Lc, mc, e, ts, G, NF)
    fw = lambda: K.read_fwd(q, kk, vv, Lc, mc, e, ts, G, NF)
    SPLIT = int(os.environ.get("RKV", "0"))
    GRP = int(os.environ.get("RG", "1")) and K.grouped_ok(D, M)
    if GRP:
        gl = K.compact_g(L, ms0, G)
        assert int(gl[3].max()) <= gl[0].shape[-1], (int(gl[3].max()), gl[0].shape)
        out_blk = out
        fw = lambda: K.read_fwd_g(q, kk, vv, gl, e, ts)
        out, lse = fw()
        bw = lambda: K.read_bwd_g(gout, q, kk, vv, gl, e, ts, out, lse, NF)
        dq, dK, dV, dms, dts, de = bw()
        dms = dms.view(B, NB, H, N, F)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(5): K.compact_g(L, ms0, G)
        torch.cuda.synchronize()
        print(f"   grouped: entries max {int(gl[3].max())} of cap {gl[0].shape[-1]}, compact_g {(time.time() - t0) / 5 * 1e3:.2f} ms, out vs per-block kernel {rel(out, out_blk)}")
    elif SPLIT:
        bw = lambda: K.read_bwd_split(gout, q, kk, vv, Lc, mc, L, ms0, R, e, ts, out, lse, G, NF)
        dq, dK, dV, dms, dts, de = bw()
    else:
        if int(os.environ.get("RDENSE", "1")):
            bw = lambda: K.read_bwd(gout, q, kk, vv, Lc, mc, e, ts, out, lse, G, NF, Lidx=Li)
            dq, dK, dV, dms, dts, de = bw()
            dms = dms.view(B, NB, H, N, F)
        else:
            bw = lambda: K.read_bwd(gout, q, kk, vv, Lc, mc, e, ts, out, lse, G, NF)
            dq, dK, dV, dmc, dts, de = bw()
            dms = K.scatter_dense(dmc, Li, N, F, Lc)
    torch.cuda.synchronize()
    n = 5; t0 = time.time()
    for _ in range(n): out, lse = fw()
    torch.cuda.synchronize(); tf = (time.time() - t0) / n
    t0 = time.time()
    for _ in range(n): r_ = bw()
    torch.cuda.synchronize(); tb = (time.time() - t0) / n
    print(f"read B{B} T{T} H{H} D{D} N{N} F{F} G{G} ts{has_ts}:")
    print(f"   out {rel(out, o_ref)}  dq {rel(dq, qr.grad)}  dK {rel(dK, kr.grad)}  dV {rel(dV, vr.grad)}")
    print(f"   dms {rel(dms, mr.grad)}  de {de.item():.6g} vs {er.grad.item():.6g}" + (f"  dts {rel(dts, tr.grad)}" if has_ts else ""))
    print(f"   ref fwd+bwd {tref * 1e3:.1f} ms   kernel fwd {tf * 1e3:.2f} ms  bwd {tb * 1e3:.2f} ms  attrs fwd/bwd "
          f"{K.kernel_attrs(K._cache[('reader.cu', (('D', D), ('M', M)))]) if False else ''}", flush=True)



def t_scan(B=4, T=1024, H=6, D=768, N=384, F=8, G=8, add=256, frtok=1, reps=3):
    """the scan against _pool_scan_fast_impl, on DIRTY memory (the caching allocator hands back used blocks)."""
    kk, g, qq, fr, temp = make(B, T, H, D, N, F, G, add, frtok)
    vv = torch.zeros_like(kk)
    with torch.no_grad():
        L0, R0 = S._pool_scan_fast_impl(kk, vv, g, qq, fr, temp, N, F, G, add, D)
    bad = 0
    for r in range(reps):
        junk = torch.full((1 << 28,), -12345, device="cuda", dtype=torch.int32); del junk   # dirty the allocator
        L, R = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D)
        torch.cuda.synchronize()
        bad += int((L != L0).sum().item()) + int((R != R0).sum().item())
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(3): K.scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D)
    torch.cuda.synchronize(); tk = (time.time() - t0) / 3
    print(f"scan B{B} T{T} H{H} D{D} N{N} F{F} G{G} frtok{frtok}: L/R mismatches over {reps} dirty runs: {bad}   kernel {tk * 1e3:.1f} ms", flush=True)


def t_snaps(B=8, T=1024, H=6, D=128, N=384, F=8, G=8, add=43, frtok=1):
    """the snapshot-allocation backward against autograd through S._pool_snaps_alloc."""
    kk, g, qq, fr, temp = make(B, T, H, D, N, F, G, add, frtok)
    L, R = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D)
    torch.manual_seed(3)
    dm = torch.randn(L.shape, device="cuda")
    gr = g.clone().requires_grad_(True)
    torch.cuda.synchronize(); t0 = time.time()
    ms = S._pool_snaps_alloc(L, gr, add, D)
    torch.cuda.synchronize(); tf = time.time() - t0; t0 = time.time()
    (ms * dm).sum().backward()
    torch.cuda.synchronize(); tref = time.time() - t0
    dg = K.snaps_bwd(L, g, dm, add, D); torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5): dg = K.snaps_bwd(L, g, dm, add, D)
    torch.cuda.synchronize(); tk = (time.time() - t0) / 5
    print(f"snaps B{B} T{T} H{H} D{D} N{N} F{F} add{add}: dg rel {rel(dg, gr.grad)}   torch fwd {tf * 1e3:.1f} ms bwd {tref * 1e3:.1f} ms  kernel {tk * 1e3:.2f} ms", flush=True)

if __name__ == "__main__":
    what = sys.argv[1]
    args = [int(x) for x in sys.argv[2:]]
    if what == "read":
        if args:
            t_read(*args)
        else:
            t_read(1, 128, 2, 256, 24, 4, 8, 32, 1)
            t_read(2, 256, 3, 256, 24, 4, 8, 32, 0, 4, 0)
            t_read()
    if what == "addr":
        if args:
            t_addr(*args)
        else:
            t_addr(1, 128, 2, 256, 24, 4, 8, 32, 1)
            t_addr(2, 256, 3, 256, 24, 4, 8, 32, 0)
            t_addr()
    if what == "scan":
        if args:
            t_scan(*args)
        else:
            t_scan(1); t_scan(2); t_scan(4); t_scan(4, 1024, 6, 768, 384, 8, 8, 256, 0)
    if what == "snaps":
        if args:
            t_snaps(*args)
        else:
            t_snaps(); t_snaps(1, 1024, 6, 768, 384, 8, 8, 256, 1); t_snaps(2, 256, 3, 256, 24, 4, 8, 32, 0)
