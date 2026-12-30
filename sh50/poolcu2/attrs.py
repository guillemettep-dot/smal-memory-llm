import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, poolk2 as K
for skip in (0, 1, 2, 3):
    k = K._get("reader.cu", "read_bwd", D=int(sys.argv[1]), M=32, SKIP=skip)
    print("bwd SKIP", skip, "regs/local", K.kernel_attrs(k))
k = K._get("reader.cu", "read_fwd", D=int(sys.argv[1]), M=32, SKIP=0)
print("fwd regs/local", K.kernel_attrs(k))
