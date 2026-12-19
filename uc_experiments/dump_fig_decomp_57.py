"""Write fig_decomp_57.json (dispatch for Figure 3). Run on Leftraru inside runs/a2_ccg57."""
import os, json, numpy as np
os.environ.setdefault("CE_ALPHA", "0.02"); os.environ.setdefault("CE_NET", "pglib")
from node_obbt_hpc import build_grid
rec = json.load(open("out/ccg_57.json"))
g = build_grid("57"); DATA, b0, oracle = g["DATA"], np.asarray(g["b0"], float), g["oracle"]
bh = np.asarray(rec["b_hat"], float)
T, nG = int(DATA.T), len(DATA.gens)
def mat(sol, key, n):
    x = sol.get(key)
    if x is None: return None
    if isinstance(x, dict): return [[float(x[i, t]) for t in range(T)] for i in range(n)]
    a = np.asarray(x, float); a = a.T if a.shape == (T, n) else a; return a.tolist()
out = {"b0": b0.tolist(), "b_hat": bh.tolist(), "free_idx": rec["free_idx"], "F": rec["F_opt"],
       "E_factual": rec["E_factual"], "demand": np.asarray(DATA.demand).sum(axis=0).tolist(),
       "gens": [{k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in vars(gg).items()
                 if isinstance(v, (int, float, str))} for gg in DATA.gens],
       "avail": [np.asarray(r.avail, float).tolist() for r in DATA.rens]}
for name, fn, b in [("factual", oracle.solve_plain, b0), ("plain_bhat", oracle.solve_plain, bh), ("foil_bhat", oracle.solve_foil, bh)]:
    obj, z, sol = fn(b)
    out[name] = {"obj": obj, "p": mat(sol, "p", nG), "curt": mat(sol, "curt", len(DATA.rens)),
                 "keys": [k for k in sol.keys()]}
    for k in ("E", "emissions", "E_tot"):
        if k in sol: out[name][k] = float(sol[k])
json.dump(out, open("fig_decomp_57.json", "w"))
print("ok", {n: out[n]["obj"] for n in ("factual", "plain_bhat", "foil_bhat")}, out["factual"]["keys"])
