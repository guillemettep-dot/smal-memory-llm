"""ptx_dump.py -- the PTX of a kernel, to count what the compiler really emitted:  python ptx_dump.py file.cu kernel out.ptx K=V .."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, poolk2 as K
from torch.cuda import _utils as U
f, kn, outp = sys.argv[1:4]
subs = dict(a.split("=") for a in sys.argv[4:])
src = K._src(f, **subs)
ptx, name = U._nvrtc_compile(src, kn)
ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
open(outp, "w").write(ptx)
import collections
ops = collections.Counter(l.strip().split()[0] for l in ptx.splitlines() if l.startswith("\t") and not l.strip().startswith((".", "//", "{", "}")))
print(len(ptx.splitlines()), "lines;", sum(ops.values()), "instructions")
print("  ".join("%s %d" % kv for kv in ops.most_common(40)))
print("calls:", [l.strip()[:120] for l in ptx.splitlines() if "call" in l][:12])
print("f64:", sum(1 for l in ptx.splitlines() if ".f64" in l), " local-mem (depot) refs:", sum(1 for l in ptx.splitlines() if "__local_depot" in l or "%SPL" in l))
