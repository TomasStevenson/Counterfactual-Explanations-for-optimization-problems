"""Re-solve both UC problems of a reported CE with MIPGap 0 (Comment on oracle tolerance)."""
import os, sys, json, time
import numpy as np
grid, src = sys.argv[1], sys.argv[2]
from node_obbt_hpc import build_grid
import gurobipy as gp
g = build_grid(grid)
rec = json.load(open(src))
print("E_factual run=%.6f now=%.6f" % (rec["E_factual"], g["E_factual"]), flush=True)
gp.setParam("MIPGap", 0.0)          # factual solve above used the run settings; oracle solves below use gap 0
b = np.array(rec["b_hat"], float)
o = g["oracle"]
t = time.time()
vp = o.solve_plain(b)[0]
vd = o.solve_foil(b)[0]
out = dict(grid=grid, v_plain=vp, v_foil=vd, diff=(None if vp is None or vd is None else vd - vp), secs=time.time() - t)
print("RESULT " + json.dumps(out), flush=True)
