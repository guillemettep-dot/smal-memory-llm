"""scan_time.py -- time the scan kernel under POOL_DBG probes:  python scan_time.py B"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import poolk2 as K
from test_k2 import make
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
kk, g, qq, fr, temp = make(B, 1024, 6, 768, 384, 8, 8, 256, 1)
for dbg in ("1000000", "1000001"):
    os.environ["POOL_DBG"] = dbg
    for spl in ("8", "4", "16"):
        os.environ["POOL_SPL"] = spl
        K.scan_fwd(kk, g, qq, fr, temp, 384, 8, 8, 256, 768); torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3): K.scan_fwd(kk, g, qq, fr, temp, 384, 8, 8, 256, 768)
        torch.cuda.synchronize()
        print("dbg %s spl %s: %.2f ms" % (dbg, spl, (time.time() - t0) / 3 * 1e3), flush=True)
