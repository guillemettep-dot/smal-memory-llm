"""addr_prof.py -- phase times (us) of one mid-sequence CTA of addr_bwd, and its registers:  python addr_prof.py B [D add]"""
import os, sys
os.environ["APROF"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import test_k2 as TK
import poolk2 as K
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
D = int(sys.argv[2]) if len(sys.argv) > 2 else 128
add = int(sys.argv[3]) if len(sys.argv) > 3 else 43
TK.t_addr(B, 1024, 6, D, 384, 8, 8, add, 1)
x = K._APROF.cpu().tolist()
names = ["setup(list,qn,init)", "phase1 cos", "phase2 bits", "phase3 softmax", "phase4 dq"]
print("  ".join("%s %.1f us" % (n, v) for n, v in zip(names, x[:5])))
for k, kern in K._cache.items():
    if k[1] == "addr_bwd":
        print("regs/local", K.kernel_attrs(kern))
