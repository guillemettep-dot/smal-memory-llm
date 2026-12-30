"""rg_prof.py -- phase times of one mid-sequence CTA of the grouped reader kernels:  python rg_prof.py B"""
import os, sys
os.environ["RGPROF"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import test_k2 as TK
import poolk2 as K
B = int(sys.argv[1]) if len(sys.argv) > 1 else 8
TK.t_read(B, 1024, 6, 128, 384, 8, 8, 43, 1, 4, 1)
for which, names in ((0, ["setup", "load", "S", "softmax", "PV"]), (1, ["setup", "load", "S/dP", "elementwise", "dts+edge+dq", "dV/dK"])):
    x = [v for k, v in K._RGPROF.items() if k[1] == which][0].cpu().tolist()
    nt = max(x[7], 1)
    print(("fwd" if which == 0 else "bwd") + " tiles %d: setup %.1f us; per tile: " % (x[7], x[0]) + "  ".join("%s %.2f" % (n, v / nt) for n, v in zip(names[1:], x[1:len(names)])) + "  = %.2f us/tile" % (sum(x[1:len(names)]) / nt))
