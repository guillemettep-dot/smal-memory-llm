"""scan_prof.py -- per-phase time (us over the whole scan) of block 0 and block 1 of (b0,h0):  python scan_prof.py [SPL]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import poolk2 as K
from test_k2 import make
os.environ["POOL_SPL"] = sys.argv[1] if len(sys.argv) > 1 else "8"
D = int(os.environ.get("SCAN_D", "128")); ADD = 43 if D == 128 else 256
kk, g, qq, fr, temp = make(1, 1024, 6, D, 384, 8, 8, ADD, 1)
os.environ["POOL_DBG"] = "1000002"
for _ in range(3):
    K.scan_fwd(kk, g, qq, fr, temp, 384, 8, 8, ADD, D); torch.cuda.synchronize()
x = K._last_xdat[4096:4096 + 16].cpu()
names = ["wait(scorer)/snapshot", "q-load", "score(+row,+2nd)", "gather+decide", "write+publish"] if os.environ.get("POOL_SCAN", "scan2.cu") == "scan2.cu" else ["wait-uflg", "q-load", "score", "exchange", "write"]
for part in range(2):
    print("part %d: " % part + "  ".join("%s %.0f us" % (n, x[part * 8 + i].item()) for i, n in enumerate(names)))
