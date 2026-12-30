"""poolk2.py (gqa51) -- custom CUDA C++ kernels for the gqa50 multi-fact pool memory ("sh49").

CUDA C++ sources live in ./poolcu/*.cu(h) and are compiled at first use with NVRTC through
torch.cuda._compile_kernel (like slotkern_cuda.py; no nvcc needed).  Same contract as the Triton /
Inductor pool path of memlm_sh.py:

  scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D) -> L (B,NB,H,N,F) int32, R (B,T,H) int32
        the discrete write scan (poolcu/scan.cu): SPL blocks per (b, h), two flag handshakes per token,
        a compact list of the live facts so a token scores only what exists.
  compact(L, msnap, G) -> Lc, mc, Lidx  (B,NB,H,V)
        the live facts of every block snapshot in (n, f) order (poolcu/compact.cu).
  read_fwd(q, Kver, Vver, Lc, mc, e, ts, G) -> (B,NB,H,M,D) bf16
        flash-style tensor-core reader (poolcu/read_fwd.cu).
  read_bwd(gout, q, Kver, Vver, Lc, mc, e, ts, G) -> dq, dK, dV, dms, de, dts
        its adjoint, prep adjoint included (poolcu/read_bwd.cu); dK / dV are fp32 (B,T,H,D).

Arithmetic follows _pool_scan_fast_impl / _pool_chunk_fwd_fn / _pool_chunk_bwd_fn / _pool_prep_bwd_vec
element for element; sums are taken in another order and the scores come from fp32 accumulators, so the
results agree to bf16 / fp32 rounding, not bitwise.  Two deliberate differences: the value gradient dVm
is not rounded to bf16 before the value adjoint (more exact), and km/kn of the key adjoint is the bf16
unit key the products used (relative error 2^-9).  test_pool_cuda.py checks each kernel against the
PyTorch pool path and the whole model against the reference pool implementation.
"""
import ctypes
import os
import torch

if "CUDA_HOME" not in os.environ:
    import nvidia
    _cu = os.path.join(list(nvidia.__path__)[0], "cu13")
    if os.path.isdir(os.path.join(_cu, "include")):
        os.environ["CUDA_HOME"] = _cu

_HERE = os.path.dirname(os.path.abspath(__file__))
_NSM = None
_cache = {}
_last_xdat = None
_last_scratch = None


def _nsm():
    global _NSM
    if _NSM is None:
        _NSM = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NSM


def _set_smem(kern, nbytes):
    """allow more than 48 KB of dynamic shared memory (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)"""
    if nbytes > 48 * 1024:
        if hasattr(kern, "set_shared_memory_config"):
            kern.set_shared_memory_config(nbytes)
            return
        lib = torch.cuda._utils._get_gpu_runtime_library()
        rc = lib.cuFuncSetAttribute(kern.func, ctypes.c_int(8), ctypes.c_int(nbytes))
        assert rc == 0, ("cuFuncSetAttribute", rc, nbytes)


def kernel_attrs(kern):
    """(registers, local-memory bytes per thread = spills) of a compiled kernel."""
    lib = torch.cuda._utils._get_gpu_runtime_library()
    out = []
    for attr in (4, 3):     # CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        v = ctypes.c_int()
        lib.cuFuncGetAttribute(ctypes.byref(v), attr, kern.func)
        out.append(v.value)
    return tuple(out)


def _src(name, **subs):
    with open(os.path.join(_HERE, "common.h")) as f:
        s = f.read()
    with open(os.path.join(_HERE, name)) as f:
        s += f.read()
    for k, v in subs.items():
        s = s.replace("@%s@" % k, str(v))
    assert "@" not in s.replace("@@", ""), [l for l in s.splitlines() if "@" in l][:5]
    return s


def _get(kind, kernel, **subs):
    key = (kind, kernel, tuple(sorted(subs.items())))   # the kernel name too: one source holds several kernels
    if key not in _cache:
        _cache[key] = torch.cuda._compile_kernel(_src(kind, **subs), kernel)
    return _cache[key]


# -----------------------------------------------------------------------------------------------------
def scan_fwd(kk, g, qq, fr, temp, N, F, G, add, D, mind=0.0):
    """kk (B,T,H,D) bf16, g (B,T,H) fp32, qq (B,T,H,D) fp32, fr (B,T,H) fp32 or scalar, temp scalar.
    gqa54: mind > 0 erases every fact left fewer than mind dimensions (serial scan.cu only)."""
    B, T, H, _ = kk.shape
    assert kk.dtype == torch.bfloat16 and D % 64 == 0, (kk.dtype, D)
    kk = kk.contiguous()
    g = g.detach().float().contiguous()
    qq = qq.detach().float().contiguous()
    frt = fr.dim() == 3
    fr = fr.detach().float().contiguous() if frt else fr.detach().float().reshape(1).contiguous()
    temp = temp.detach().float().reshape(1).contiguous()
    NB = (T + G - 1) // G
    NF = N * F
    want = int(os.environ.get("POOL_SPL", "8"))
    spl = max(1, min(want, _nsm() // (B * H)))
    # scan2.cu: the pipelined scan (scoring of token t overlaps the write of t-1); POOL_SCAN=scan.cu for the serial one
    mind = float(mind)
    assert 0.0 <= mind <= float(min(add, D)), (mind, add, D)        # the biggest fact of a row keeps more than add dims: a row never empties
    _name = "scan.cu" if mind > 0.0 else os.environ.get("POOL_SCAN", "scan2.cu" if D <= 256 else "scan.cu")
    kern = _get(_name, "scan_fwd", NF=NF, N=N, F=F, D=D, SPL=spl, FRT=int(frt), MIND="%.6ff" % mind)
    dev = kk.device
    e = lambda *s, dt=torch.float32: torch.empty(*s, device=dev, dtype=dt)
    z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
    kraw, kunit = z(B * H, NF, D, dt=torch.bfloat16), z(B * H, NF, D, dt=torch.bfloat16)
    wts, ms = z(B * H, NF), z(B * H, NF)
    valid, lid, flist, occ, nval = (z(B * H, NF, dt=torch.int32), torch.full((B * H, NF), -1, device=dev, dtype=torch.int32),
                                    z(B * H, NF, dt=torch.int32), z(B * H, N, dt=torch.int32), z(B * H, 1, dt=torch.int32))
    L, R = e(B, NB, H, N, F, dt=torch.int32), e(B, T, H, dt=torch.int32)
    xdat = e(B * H * max(8 * spl, 8 * T + 16))           # 4 words per (stride, parity); the profile slots sit at 4096
    xflg = torch.zeros(B * H * spl, device=dev, dtype=torch.int32)
    uflg = torch.zeros(B * H, device=dev, dtype=torch.int32)
    global _last_xdat, _last_scratch
    _last_xdat = xdat
    _last_scratch = dict(kraw=kraw, kunit=kunit, wts=wts, ms=ms, valid=valid, lid=lid, occ=occ, flist=flist, nval=nval)
    kern(grid=(B * H * spl, 1, 1), block=(384, 1, 1),
         args=[qq, kk, g, fr, temp, kraw, kunit, wts, ms, valid, lid, occ, flist, nval, L, R, T, H, G, NB, add,
               int(os.environ.get("POOL_DBG", "1000000")), xdat, xflg, uflg])
    return L, R


_BPROF = None


def scan_blk(kk, g, qq, fr, temp, N, F, G, add, D, W):
    """gqa55 BLOCK-PARALLEL write scan (poolcu2/scanb.cu): the tokens of every block of W are addressed against the memory
    as it stood at the block start (one tensor-core product), then written in token order; the snapshots L show the memory
    at the start of the token's W-block.  Same inputs and outputs as scan_fwd.  W = 1 is scan_fwd's function."""
    B, T, H, _ = kk.shape
    W = int(W)
    assert kk.dtype == torch.bfloat16 and D in (64, 128, 256) and 1 <= W <= 32 and F <= 8 and N * F <= 65535, (kk.dtype, D, W, F, N)
    kk = kk.contiguous()
    g = g.detach().float().contiguous()
    qq = qq.detach().float().contiguous()
    frt = fr.dim() == 3
    fr = fr.detach().float().contiguous() if frt else fr.detach().float().reshape(1).contiguous()
    temp = temp.detach().float().reshape(1).contiguous()
    NB = (T + G - 1) // G
    NF = N * F
    kern = _get("scanb.cu", "scan_blk", NF=NF, N=N, F=F, D=D, W=W, FRT=int(frt))
    dev = kk.device
    kunit = torch.empty(B * H, NF, D, device=dev, dtype=torch.bfloat16)      # only the live facts are ever read
    L = torch.empty(B, NB, H, N, F, device=dev, dtype=torch.int32)
    R = torch.empty(B, T, H, device=dev, dtype=torch.int32)
    global _BPROF
    if _BPROF is None or _BPROF.device != dev:
        _BPROF = torch.zeros(8, device=dev)
    kern(grid=(B * H, 1, 1), block=(512, 1, 1),
         args=[qq, kk, g, fr, temp, kunit, L, R, T, H, int(G), NB, int(add), _BPROF, int(os.environ.get("BPROF", "0"))])
    return L, R


def compact(L, msnap, G):
    """L (B,NB,H,N,F), msnap same shape -> Lc / Lidx (B,NB,H,V) int32, mc (B,NB,H,V) fp32."""
    B, NB, H, N, F = L.shape
    NF, Vcap = N * F, min(N * F, max(0, (NB - 1)) * G)
    L = L.to(torch.int32).contiguous()
    msnap = msnap.detach().float().contiguous()
    dev = L.device
    if Vcap == 0:
        z = torch.full((B, NB, H, 1), -1, device=dev, dtype=torch.int32)
        return z, torch.zeros(B, NB, H, 1, device=dev), z.clone()
    kern = _get("compact.cu", "compact", NF=NF)
    Lc = torch.empty(B, NB, H, Vcap, device=dev, dtype=torch.int32)
    mc = torch.empty(B, NB, H, Vcap, device=dev, dtype=torch.float32)
    Li = torch.empty(B, NB, H, Vcap, device=dev, dtype=torch.int32)
    kern(grid=(B * NB * H, 1, 1), block=(128, 1, 1), args=[L, msnap, Lc, mc, Li, NB, H, int(G), Vcap])
    return Lc, mc, Li


# -----------------------------------------------------------------------------------------------------
_APROF = None

def _addr_prof(dev):
    """scratch for the kernel's phase timers (written only when APROF=1; the kernel always gets a valid pointer)."""
    global _APROF
    if _APROF is None or _APROF.device != dev:
        _APROF = torch.zeros(8, device=dev)
    return _APROF


def addr_bwd(qq, Kver, Lc, mc, Lidx, R, fr, temp, gst, N, F, G, eany=0):
    """Backward of _AddrSTBlocks: qq (B,T,H,D) write query (fp32), Kver (B,T,H,D) bf16, Lc/mc/Lidx compact
    snapshots (B,NB,H,Vcap), R (B,T,H) chosen rows, fr (B,T,H) or scalar, temp scalar, gst (B,T,H) grad of st.
    Returns dqq (B,T,H,D) fp32, dfr (like fr, fp32), dtemp () fp32."""
    B, T, H, D = qq.shape
    NB = Lc.shape[1]
    Vcap = Lc.shape[-1]
    assert G <= 8 and D % 64 == 0 and Kver.dtype == torch.bfloat16, (G, D, Kver.dtype)
    frt = fr.dim() == 3
    cosr = max(Vcap, N + D)
    src = os.environ.get("ADDR_SRC", "addr_bwd.cu" if D <= 256 else "addr_bwd_v1.cu")   # v2 is written for D <= 256
    if src != "addr_bwd.cu":                        # v1 (addr_bwd_v1.cu): its own shared-memory layout
        smem = 4 * (G * D + G * cosr + Vcap + G * N + N) + Vcap
    else:
        smem = 4 * (G * D + G * cosr + Vcap + G * N + N + 2 * Vcap) + 2 * Vcap + Vcap
    # gqa55 eany=1 (block write): a token whose row was empty in its snapshot chose the empty option, whichever empty row it got
    kern = _get(src, "addr_bwd", D=D, N=N, F=F, G=G, VCAP=Vcap, COSR=cosr, FRT=int(frt), EANY=int(bool(eany)))
    smem = (smem + 15) // 16 * 16
    _set_smem(kern, smem)
    dev = qq.device
    dq = torch.empty(B, T, H, D, device=dev, dtype=torch.float32)
    dfr = torch.zeros(B, T, H, device=dev, dtype=torch.float32) if frt else torch.zeros(1, device=dev, dtype=torch.float32)
    dtemp = torch.zeros(1, device=dev, dtype=torch.float32)
    frc = fr.detach().float().contiguous() if frt else fr.detach().float().reshape(1).contiguous()
    kern(grid=(B * NB * H, 1, 1), block=(256, 1, 1),
         args=[qq.detach().float().contiguous(), Kver.detach().contiguous(), Lc.contiguous(), mc.detach().float().contiguous(),
               Lidx.contiguous(), R.to(torch.int32).contiguous(), frc, temp.detach().float().reshape(1).contiguous(),
               gst.detach().float().contiguous(), dq, dfr, dtemp, T, H, NB]
              + ([_addr_prof(dev), int(os.environ.get("APROF", "0"))] if src == "addr_bwd.cu" else []),
         shared_mem=smem)
    return dq, (dfr if frt else dfr.reshape(())), dtemp.reshape(())


# -----------------------------------------------------------------------------------------------------
def _reader_smem(kind, D, M):
    LD = D + 8
    if kind == "fwd":
        return 2 * (M * LD + 2 * 32 * LD) + 4 * M * 33 + 2 * M * 32
    return 2 * (2 * M * LD + 2 * 16 * LD) + 2 * 4 * M * 17 + 2 * 2 * M * 16


def read_fwd(q, Kver, Vver, Lc, mc, e, ts, G, NF):
    """q (B,NB,H,M,D) bf16 unit queries; Kver/Vver (B,T,H,D) bf16; Lc/mc compact (B,NB,H,Vcap); e scalar; ts (B,NB,H,M) or None.
    Returns out (B,NB,H,M,D) bf16 and lse (B,NB,H,M) fp32."""
    B, NB, H, M, D = q.shape
    T = Kver.shape[1]
    Vcap = Lc.shape[-1]
    assert M == 32 and D % 64 == 0, (M, D)
    kern = _get("reader.cu", "read_fwd", D=D, M=M, SKIP=int(os.environ.get("FSKIP", "0")))
    smem = _reader_smem("fwd", D, M)
    _set_smem(kern, smem)
    out = torch.empty_like(q)
    lse = torch.empty(B, NB, H, M, device=q.device, dtype=torch.float32)
    has_ts = ts is not None
    tsc = ts.detach().float().contiguous() if has_ts else lse
    kern(grid=(B * NB * H, 1, 1), block=(256, 1, 1),
         args=[q.contiguous(), Kver.contiguous(), Vver.contiguous(), Lc.contiguous(), mc.float().contiguous(), tsc,
               e.detach().float().reshape(1).contiguous(), int(has_ts), out, lse, NB, H, T, int(G), int(NF), Vcap],
         shared_mem=smem)
    return out, lse


def read_bwd(gout, q, Kver, Vver, Lc, mc, e, ts, out, lse, G, NF, skip=None, want_delta=False, Lidx=None):
    """Returns dq (bf16, like q), dK / dV (B,T,H,D) fp32, dmc (B,NB,H,Vcap) fp32, dts (B,NB,H,M) or None, de () fp32.
    With Lidx (the compact -> dense index of compact()), dmc is instead written dense: (B,NB,H,NF)."""
    B, NB, H, M, D = q.shape
    T = Kver.shape[1]
    Vcap = Lc.shape[-1]
    kern = _get("reader.cu", "read_bwd", D=D, M=M, SKIP=int(os.environ.get("RSKIP", "0")) if skip is None else int(skip))
    smem = _reader_smem("bwd", D, M)
    _set_smem(kern, smem)
    dev = q.device
    dq = torch.empty_like(q)
    dK = torch.zeros(B, T, H, D, device=dev, dtype=torch.float32)
    dV = torch.zeros(B, T, H, D, device=dev, dtype=torch.float32)
    dmc = torch.zeros(B, NB, H, Vcap if Lidx is None else NF, device=dev, dtype=torch.float32)
    has_ts = ts is not None
    dts = torch.zeros(B, NB, H, M, device=dev, dtype=torch.float32) if has_ts else None
    de = torch.zeros(1, device=dev, dtype=torch.float32)
    tsc = ts.detach().float().contiguous() if has_ts else lse
    delta = torch.empty(B, NB, H, M, device=dev, dtype=torch.float32)
    kern(grid=(B * NB * H, 1, 1), block=(256, 1, 1),
         args=[q.contiguous(), Kver.contiguous(), Vver.contiguous(), Lc.contiguous(), mc.float().contiguous(), tsc,
               e.detach().float().reshape(1).contiguous(), int(has_ts), out.contiguous(), lse.contiguous(),
               gout.to(q.dtype).contiguous(), dq, dK, dV, dmc, dts if has_ts else dmc, de, NB, H, T, int(G), int(NF), Vcap,
               delta, Lc.contiguous() if Lidx is None else Lidx.contiguous(), int(Lidx is not None)],
         shared_mem=smem)
    if want_delta:
        return dq, dK, dV, dmc, dts, de.reshape(()), delta
    return dq, dK, dV, dmc, dts, de.reshape(())


_KVPROF = None

def read_bwd_kv(gout, q, Kver, Vver, L, ms, R, e, ts, lse, delta, G):
    """The key / value side of the reader backward, organised by token (reader_kv.cu): no global atomics.
    L / ms dense snapshots (B,NB,H,N,F); R (B,T,H) rows.  Returns dK, dV (B,T,H,D) fp32 and dms (B,NB,H,N,F) fp32."""
    B, NB, H, M, D = q.shape
    T = Kver.shape[1]
    N, F = L.shape[3], L.shape[4]
    NTILE = (T + 15) // 16
    kern = _get("reader_kv.cu", "read_bwd_kv", D=D, M=M)
    global _KVPROF
    if _KVPROF is None:
        _KVPROF = torch.zeros(8, device=q.device)
    LD = D + 8
    smem = 2 * (2 * M * LD + 2 * 16 * LD) + 2 * 4 * M * 17 + 2 * 2 * M * 16
    _set_smem(kern, smem)
    dev = q.device
    dK = torch.empty(B, T, H, D, device=dev, dtype=torch.float32)
    dV = torch.empty(B, T, H, D, device=dev, dtype=torch.float32)
    dms = torch.zeros(B, NB, H, N, F, device=dev, dtype=torch.float32)
    has_ts = ts is not None
    tsc = ts.detach().float().contiguous() if has_ts else lse
    kern(grid=(B * H * NTILE, 1, 1), block=(256, 1, 1),
         args=[q.contiguous(), Kver.contiguous(), Vver.contiguous(), L.to(torch.int32).contiguous(), ms.detach().float().contiguous(),
               R.to(torch.int32).contiguous(), tsc, e.detach().float().reshape(1).contiguous(), int(has_ts), lse.contiguous(),
               delta.contiguous(), gout.to(q.dtype).contiguous(), dK, dV, dms, NB, H, T, int(G), N, F, NTILE,
               _KVPROF if int(os.environ.get("KVPROF", "0")) else None],
         shared_mem=smem)
    return dK, dV, dms


def read_bwd_split(gout, q, Kver, Vver, Lc, mc, L, ms, R, e, ts, out, lse, G, NF):
    """read_bwd without its dK / dV / dm part (SKIP 3) + read_bwd_kv.  Returns dq, dK, dV, dms (dense), dts, de."""
    dq, _, _, _, dts, de, delta = read_bwd(gout, q, Kver, Vver, Lc, mc, e, ts, out, lse, G, NF, skip=3, want_delta=True)
    dK, dV, dms = read_bwd_kv(gout, q, Kver, Vver, L, ms, R, e, ts, lse, delta, G)
    return dq, dK, dV, dms, dts, de


def scatter_dense(dmc, Lidx, N, F, Lc):
    """compact (B,NB,H,Vcap) -> dense (B,NB,H,N,F) via Lidx; empty entries (Lc < 0, Lidx not written there) dropped."""
    B, NB, H, Vcap = dmc.shape
    dense = torch.zeros(B, NB, H, N * F, device=dmc.device, dtype=dmc.dtype)
    ok = Lc >= 0
    Lidx = torch.where(ok, Lidx, torch.zeros_like(Lidx))
    dense.scatter_add_(-1, Lidx.clamp_min(0).long(), torch.where(ok, dmc, torch.zeros_like(dmc)))
    return dense.view(B, NB, H, N, F)


def snaps_bwd(L, g, dm, add, D):
    """Backward of memlm_sh._pool_snaps_alloc: L (B,NB,H,N,F) token ids, g (B,T,H) write gates, dm the gradient of the
    allocations (B,NB,H,N,F).  Returns dg (B,T,H) fp32."""
    B, NB, H, N, F = L.shape
    T = g.shape[1]
    kern = _get("snaps_bwd.cu", "snaps_bwd", F=F, D=D, SUMORD=1)
    dg = torch.zeros(B, T, H, device=g.device, dtype=torch.float32)
    nrows = B * NB * H * N
    kern(grid=((nrows + 255) // 256, 1, 1), block=(256, 1, 1),
         args=[L.to(torch.int32).contiguous(), g.detach().float().contiguous(), dm.detach().float().contiguous(), dg,
               T, H, NB, N, torch.tensor(nrows, dtype=torch.int64).item(), int(add)])
    return dg


def snaps_fwd(L, g, add, D, sumord=None):
    """gqa57b: the FORWARD of memlm_sh._pool_snaps_alloc as one kernel (snaps_bwd.cu snaps_fwd); same values (checked
    bitwise against the PyTorch function by kbench57.py).  L (B,NB,H,N,F), g (B,T,H) fp32 -> m (B,NB,H,N,F) fp32."""
    B, NB, H, N, F = L.shape
    T = g.shape[1]
    so = int(os.environ.get("SNAPS_SUMORD", "2")) if sumord is None else int(sumord)
    kern = _get("snaps_bwd.cu", "snaps_fwd", F=F, D=D, SUMORD=so)
    m = torch.empty(B, NB, H, N, F, device=g.device, dtype=torch.float32)
    nrows = B * NB * H * N
    kern(grid=((nrows + 255) // 256, 1, 1), block=(256, 1, 1),
         args=[L.to(torch.int32).contiguous(), g.detach().float().contiguous(), m, T, H, NB, N, int(nrows), int(add)])
    return m


# ----------------------------------------------------------------------------------------------------- grouped reader
GJ = 4          # query blocks per CTA in the grouped reader (reader_g.cu)


def grouped_ok(D, M):
    """the grouped reader kernels are written for 128-dim keys and 32 queries per block."""
    return D == 128 and M == 32 and not int(os.environ.get("POOL_NOGROUP", "0"))


def compact_g(L, msnap, G, J=GJ):
    """L / msnap (B,NB,H,N,F) -> the group lists: Lt (token), Lm (m), Lsb ((slot << 8) | block bits) (B,NG,H,Ecap),
    ecnt (B,NG,H), and J."""
    B, NB, H, N, F = L.shape
    NF = N * F
    NG = (NB + J - 1) // J
    Vcap = min(NF, max(0, NB - 1) * G)
    Ecap = max(32, min(NF * J, Vcap + (J - 1) * G * F))
    kern = _get("compact_g.cu", "compact_g", NF=NF, J=J)
    dev = L.device
    Lt = torch.empty(B, NG, H, Ecap, device=dev, dtype=torch.int32)
    Lm = torch.empty(B, NG, H, Ecap, device=dev, dtype=torch.float32)
    Lsb = torch.empty(B, NG, H, Ecap, device=dev, dtype=torch.int32)
    ecnt = torch.empty(B, NG, H, device=dev, dtype=torch.int32)
    kern(grid=(B * NG * H, 1, 1), block=(256, 1, 1),
         args=[L.to(torch.int32).contiguous(), msnap.detach().float().contiguous(), Lt, Lm, Lsb, ecnt, NB, H, NG, Ecap])
    return Lt, Lm, Lsb, ecnt, J


_RGPROF = {}

def _rg_prof(dev, which):
    """scratch for the grouped kernels' phase timers (written only when RGPROF=1)."""
    k = (str(dev), which)
    if k not in _RGPROF:
        _RGPROF[k] = torch.zeros(8, device=dev)
    return _RGPROF[k]


def _rg_smem(kind, D, J):
    LD, MQ, FT = D + 8, J * 32, 32
    if kind == "fwd":
        return 2 * (MQ * LD + 2 * FT * LD) + 4 * MQ * (FT + 1) + 2 * MQ * 40
    return 2 * (2 * MQ * LD + 2 * FT * LD) + 2 * 4 * MQ * (FT + 1) + 2 * 2 * MQ * 40      # P / dsc rows are 40 elements apart


def lse_dummy(dev, _c={}):
    """a 1-element fp32 tensor passed where a kernel pointer is unused."""
    k = str(dev)
    if k not in _c:
        _c[k] = torch.zeros(1, device=dev, dtype=torch.float32)
    return _c[k]


def read_fwd_g(q, Kver, Vver, gl, e, ts, sf=0, fg=None):
    """Grouped forward.  q (B,NB,H,32,D) bf16 unit queries, gl from compact_g.  Returns out (like q), lse (B,NB,H,32).
    gqa56 sf=1: the dims a fact was cut off are read as one bit (their sign) times the fact's scale (reader_g.cu SF).
    gqa57 fg (B,T,H) fp32 or None: the read gate, every fact's score times fg[its token] (reader_g.cu RG)."""
    B, NB, H, M, D = q.shape
    T = Kver.shape[1]
    Lt, Lm, Lsb, ecnt, J = gl
    NG, Ecap = Lt.shape[1], Lt.shape[-1]
    assert grouped_ok(D, M), (D, M)
    rg = fg is not None
    kern = _get("reader_g.cu", "read_fwd_g", D=D, J=J, GSKIP=int(os.environ.get("GSKIP", "0")), SF=int(bool(sf)), RG=int(rg))
    fgc = fg.detach().float().contiguous() if rg else lse_dummy(q.device)
    smem = _rg_smem("fwd", D, J)
    _set_smem(kern, smem)
    out = torch.empty_like(q)
    lse = torch.empty(B, NB, H, M, device=q.device, dtype=torch.float32)
    has_ts = ts is not None
    tsc = ts.detach().float().contiguous() if has_ts else lse
    kern(grid=(B * NG * H, 1, 1), block=(256, 1, 1),
         args=[q.contiguous(), Kver.contiguous(), Vver.contiguous(), Lt, Lm, Lsb, ecnt, tsc,
               e.detach().float().reshape(1).contiguous(), int(has_ts), out, lse, NB, H, T, NG, Ecap, fgc,
               _rg_prof(q.device, 0), int(os.environ.get("RGPROF", "0"))],
         shared_mem=smem)
    return out, lse


def read_bwd_g(gout, q, Kver, Vver, gl, e, ts, out, lse, NF, sf=0, fg=None):
    """Grouped backward.  Returns dq (bf16, like q), dK / dV (B,T,H,D) fp32, dms DENSE (B,NB,H,NF) fp32,
    dts (B,NB,H,32) or None, de () fp32; with fg (gqa57 read gate) also dfg (B,T,H) fp32 as a 7th value."""
    B, NB, H, M, D = q.shape
    T = Kver.shape[1]
    Lt, Lm, Lsb, ecnt, J = gl
    NG, Ecap = Lt.shape[1], Lt.shape[-1]
    rg = fg is not None
    kern = _get("reader_g.cu", "read_bwd_g", D=D, J=J, GSKIP=int(os.environ.get("GSKIP", "0")), SF=int(bool(sf)), RG=int(rg))
    smem = _rg_smem("bwd", D, J)
    _set_smem(kern, smem)
    dev = q.device
    dq = torch.empty_like(q)
    dK = torch.zeros(B, T, H, D, device=dev, dtype=torch.float32)
    dV = torch.zeros(B, T, H, D, device=dev, dtype=torch.float32)
    dms = torch.zeros(B, NB, H, NF, device=dev, dtype=torch.float32)
    has_ts = ts is not None
    dts = torch.zeros(B, NB, H, M, device=dev, dtype=torch.float32) if has_ts else None
    de = torch.zeros(1, device=dev, dtype=torch.float32)
    tsc = ts.detach().float().contiguous() if has_ts else lse
    fgc = fg.detach().float().contiguous() if rg else de
    dfg = torch.zeros(B, T, H, device=dev, dtype=torch.float32) if rg else de
    kern(grid=(B * NG * H, 1, 1), block=(256, 1, 1),
         args=[q.contiguous(), Kver.contiguous(), Vver.contiguous(), Lt, Lm, Lsb, ecnt, tsc,
               e.detach().float().reshape(1).contiguous(), int(has_ts), out.contiguous(), lse.contiguous(),
               gout.to(q.dtype).contiguous(), dq, dK, dV, dms, dts if has_ts else dms, de, NB, H, T, NG, Ecap, NF,
               fgc, dfg, _rg_prof(dev, 1), int(os.environ.get("RGPROF", "0"))],
         shared_mem=smem)
    if rg:
        return dq, dK, dV, dms, dts, de.reshape(()), dfg
    return dq, dK, dV, dms, dts, de.reshape(())
