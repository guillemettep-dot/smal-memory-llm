"""test_erase.py -- gqa54: the serial write scan with the erase rule (scan.cu, MIND) against the PyTorch scan
(memlm_sh._pool_scan_fast_impl, mindim), and with the rule off against the pipelined scan (scan2.cu).
  python test_erase.py"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("MEMPROBE_ROOT", "/workspace/memprobe")
os.environ.setdefault("KV_CUDA", "0")
import torch
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "0.12")), 0)
import memlm_sh as S
import poolk2 as K

D, F, G, ADD, H = 128, 8, 8, 43, 6


def make(B, T, N, seed, gates, frtok, cluster, tval=16.0):
    torch.manual_seed(seed)
    dev = "cuda"
    if cluster:                                    # similar keys: tokens choose occupied rows of their own accord
        proto = torch.randn(40, D, device=dev)
        kk = (proto[torch.randint(0, 40, (B, T, H), device=dev)] + 0.5 * torch.randn(B, T, H, D, device=dev)).to(torch.bfloat16)
    else:
        kk = torch.randn(B, T, H, D, device=dev).to(torch.bfloat16)
    g = torch.rand(B, T, H, device=dev) if gates == "uniform" else torch.sigmoid(torch.randn(B, T, H, device=dev) * 2.5 - 1.5)
    qq = torch.randn(B, T, H, D, device=dev) * 0.3 + kk.float() * 0.7
    qq[..., : D // 2] = 0.0                        # as the model: the write query is zero on the rotated half
    lo = 2.0 if cluster else 20.0
    fr = (torch.rand(B, T, H, device=dev) * 4 + lo) * (float(tval) / 16.0) if frtok else torch.tensor(lo + 2.0, device=dev)
    temp = torch.tensor(float(tval), device=dev)
    return kk, g, qq, fr, temp


tot_bad = 0
TVAL = float(os.environ.get("TVAL", "16"))
print("write temperature", TVAL, flush=True)
for mind in (24.0, 0.0, 40.0):
    for (B, T, N, gates, frtok, cluster) in ((1, 1024, 384, "tiny", 1, 0), (2, 1024, 384, "uniform", 1, 0), (2, 1080, 384, "tiny", 1, 1),
                                             (4, 1024, 96, "tiny", 1, 0), (8, 256, 64, "uniform", 1, 1), (1, 200, 32, "tiny", 0, 0),
                                             (3, 520, 48, "uniform", 0, 1)):
        if TVAL != 16.0 and not frtok:
            continue                                # a scalar fr keeps the old bf16 arithmetic on both sides: only tested at 16
        kk, g, qq, fr, temp = make(B, T, N, 1 + B + T + N, gates, frtok, cluster, TVAL)
        with torch.no_grad():
            L0, R0 = S._pool_scan_fast_impl(kk, torch.zeros_like(kk), g, qq, fr, temp, N, F, G, ADD, D, mind)
        m0 = S._pool_snaps_alloc(L0, g, ADD, D)
        live = L0 >= 0
        mmin = float(m0[live].min()) if bool(live.any()) else float("nan")
        written = (L0.shape[1] - 1) * G
        alive = float(live[:, -1].sum()) / (B * H)
        res = []
        for spl in ("1", "3", "8"):
            os.environ["POOL_SPL"] = spl
            for rep_ in range(2):
                junk = torch.full((1 << 26,), -12345, device="cuda", dtype=torch.int32); del junk     # dirty the allocator
                L, R = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, ADD, D, mind)
                torch.cuda.synchronize()
                res.append(int((L != L0).sum().item()) + int((R != R0.to(R.dtype)).sum().item()))
        extra = ""
        if mind == 0.0:                             # rule off: the serial scan of this folder against the pipelined one
            os.environ["POOL_SPL"] = "8"; os.environ["POOL_SCAN"] = "scan.cu"
            La, Ra = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, ADD, D, 0.0)
            os.environ["POOL_SCAN"] = "scan2.cu"
            Lb, Rb = K.scan_fwd(kk, g, qq, fr, temp, N, F, G, ADD, D, 0.0)
            del os.environ["POOL_SCAN"]
            extra = f" | serial vs pipelined: {int((La != Lb).sum().item()) + int((Ra != Rb).sum().item())}; pipelined vs PyTorch: {int((Lb != L0).sum().item()) + int((Rb != R0.to(Rb.dtype)).sum().item())}"
        tot_bad += sum(res)
        print(f"mindim {mind:4.0f} B{B} T{T} N{N} gates {gates:7s} frtok {frtok} cluster {cluster}: stored at the end {alive:6.1f} of {written} written per head, "
              f"smallest fact {mmin:6.2f} dims | L/R mismatches kernel vs PyTorch (SPL 1,1,3,3,8,8): {res}{extra}", flush=True)
print("TOTAL MISMATCHES", tot_bad, flush=True)
