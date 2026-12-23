"""Check the complete-recourse assumption on the patterns of a DECOMP run.

For every commitment pattern stored in the run's final master (audit.patterns_u),
solve the dispatch LP at the lower corner of the rating box. Raising a rating only
enlarges the dispatch feasible set, so feasibility at the lower corner implies
feasibility on the whole box.

Usage:  CE_NET=pglib CE_ALPHA=0.05 python check_recourse.py 14 ../p_ccg14/out/ccg_14.json
"""
import sys, json
import numpy as np
from node_obbt_hpc import build_grid, _make_decomp
from run_pipeline import _seed_interp

grid, path = sys.argv[1], sys.argv[2]
res = json.load(open(path))
pats = res["audit"]["patterns_u"]
g = build_grid(grid)
dec = _make_decomp(g, g["bL"], g["bU"], 600, _seed_interp(grid), max_iter=1)
rk = g["run_kwargs"]
ok = 0
for j, u in enumerate(pats):
    out = dec._solve_dispatch_lp(np.asarray(g["bL"], float), np.asarray(u, float),
                                 rk["window_size"], rk["per_bus_neutrality"], rk["p_init"])
    feas = out is not None
    ok += feas
    print(f"[recourse] IEEE{grid} pattern {j}: sum(u)={int(np.sum(u))} feasible_at_bL={feas}")
print(f"[recourse] IEEE{grid}: {ok}/{len(pats)} patterns feasible at the lower corner")
