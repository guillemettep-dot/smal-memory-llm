"""kv_prof.py -- phase times (us, summed over the j loop) of CTA 0 of read_bwd_kv:  python kv_prof.py B"""
import os, sys
os.environ["KVPROF"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import test_k2 as TK
import poolk2 as K
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
TK.t_read(B, 1024, 6, 768, 384, 8, 8, 256, 1, 4, 1)
x = K._KVPROF.cpu().tolist()
names = ["meta+sync", "checks", "Q/dO load", "norm+sync", "S/dP mma", "elementwise", "dV+dK"]
print("iterations %d: " % x[7] + "  ".join("%s %.1f us/it" % (n, v / max(x[7], 1)) for n, v in zip(names, x[:7])))
