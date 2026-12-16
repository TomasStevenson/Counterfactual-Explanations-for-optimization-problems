"""Direct single-level baseline for Query II (Reviewer 2, Comment 1).

The exact single-level model of the counterfactual needs one dual block per commitment
pattern, which is what DECOMP generates. The most direct alternative that Gurobi can
solve in one shot relaxes the commitment binaries of the lower-level UC to [0, 1] and
writes that LP with strong duality:

    min   sum_l w_l |b_l - b0_l|
    s.t.  x in X_LP(b) intersected with D            (relaxed UC restricted to the desired set)
          c^T x  <=  dual objective of X_LP(b)       (bilinear in b and the duals y)
          dual feasibility of the relaxed UC
          b in the mutable box

This is the counterfactual of the LP relaxation, solved to global optimality by Gurobi
(NonConvex=2). Its ratings are then checked with the exact MILP oracle, which says
whether they are a valid counterfactual of the real (binary) problem and at what distance.

Usage:  CE_ALPHA=0.05 python run_lp_single_level.py 39 --time-limit 7200
"""
import os, json, time, argparse
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from node_obbt_hpc import build_grid, _revision_env
from uc_pipeline import build_network_uc_model_4b, set_objective_from_cvec

INF = 1e20


def _relaxed_model(g, with_foil):
    D = g["DATA"]; rk = g["run_kwargs"]
    m, var = build_network_uc_model_4b(
        data=D, window_size=rk["window_size"], per_bus_neutrality=rk["per_bus_neutrality"],
        u_init=rk["u_init"], p_init=rk["p_init"], on_time_init=rk["on_time_init"],
        off_time_init=rk["off_time_init"], output_flag=0, fmax_override=list(g["b0"]))
    if with_foil:
        g["foil_fn"](m, var)
    set_objective_from_cvec(m, var, g["idx"], g["cvec"])
    m.update()
    for v in m.getVars():
        if v.VType != GRB.CONTINUOUS:
            v.VType = GRB.CONTINUOUS
    m.update()
    return m


def _extract(m, free):
    """Sparse data of min c^T x, rows a_i x (sense) r_i, lb <= x <= ub.
    param[i] = l if row i is fmax[l,t] or fmin[l,t] of a free line, else -1."""
    cons = m.getConstrs(); vs = m.getVars()
    rows = []
    for c in cons:
        r = m.getRow(c)
        rows.append(([r.getCoeff(k) for k in range(r.size())],
                     [r.getVar(k).index for k in range(r.size())]))
    crow = {c.index: i for i, c in enumerate(cons)}
    cols = []
    for v in vs:
        col = m.getCol(v)
        cols.append(([col.getCoeff(k) for k in range(col.size())],
                     [crow[col.getConstr(k).index] for k in range(col.size())]))
    A = dict(rows=rows, cols=cols, shape=(len(cons), len(vs)))
    sense = np.array([c.Sense for c in cons]); rhs = np.array([c.RHS for c in cons], float)
    param = np.full(len(cons), -1, int)
    for i, c in enumerate(cons):
        n = c.ConstrName
        if n.startswith("fmax[") or n.startswith("fmin["):
            ell = int(n[5:].split(",")[0])
            if ell in free:
                param[i] = ell
    c = np.array([v.Obj for v in vs], float)
    lb = np.array([v.LB for v in vs], float); ub = np.array([v.UB for v in vs], float)
    return dict(A=A, sense=sense, rhs=rhs, param=param, c=c, lb=lb, ub=ub,
                objcon=float(m.ObjCon), names=[cn.ConstrName for cn in cons])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", choices=["14", "39", "57", "118"])
    ap.add_argument("--time-limit", type=float, default=7200.0)
    ap.add_argument("--mip-gap", type=float, default=1e-4)
    ap.add_argument("--ybar", type=float, default=None,
                    help="bound on the duals of the free-line rows (default: same rule as DECOMP)")
    ap.add_argument("--outdir", default="lp_single_level")
    args = ap.parse_args()

    t_start = time.time()
    g = build_grid(args.grid)
    D = g["DATA"]; free = [int(e) for e in g["free_idx"]]
    b0, bL, bU, w = (np.asarray(g[k], float) for k in ("b0", "bL", "bU", "w"))
    voll = float(D.voll)
    cmax = max((float(np.max(r.curt_cost)) for r in D.rens), default=0.0)
    ybar = args.ybar or max(1e4, 2 * voll + 2 * cmax)

    P = _extract(_relaxed_model(g, with_foil=False), set(free))     # lower level, for the dual
    Q = _extract(_relaxed_model(g, with_foil=True), set(free))      # desired-set primal
    print(f"[lp-sl] IEEE{args.grid}: primal {Q['A']['shape']}, dual {P['A']['shape']}, "
          f"free lines {len(free)}, ybar {ybar:g}", flush=True)

    S = gp.Model("lp_single_level")
    S.Params.NonConvex = 2
    S.Params.MIPGap = args.mip_gap
    S.Params.TimeLimit = max(60.0, args.time_limit - (time.time() - t_start))
    S.Params.Threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

    b = {l: S.addVar(lb=bL[l], ub=bU[l], name=f"b[{l}]") for l in free}
    d = {l: S.addVar(lb=0.0, name=f"d[{l}]") for l in free}
    for l in free:
        S.addConstr(d[l] >= b[l] - b0[l]); S.addConstr(d[l] >= b0[l] - b[l])

    # Desired-set primal x in X_LP(b) cap D.
    nx = Q["A"]["shape"][1]
    x = S.addMVar(nx, lb=np.where(Q["lb"] <= -INF, -GRB.INFINITY, Q["lb"]),
                  ub=np.where(Q["ub"] >= INF, GRB.INFINITY, Q["ub"]), name="x")
    A = Q["A"]
    xl = x.tolist()
    for i in range(A["shape"][0]):
        co, ix = A["rows"][i]; expr = gp.LinExpr(co, [xl[j] for j in ix])
        s, r, l = Q["sense"][i], Q["rhs"][i], Q["param"][i]
        if l >= 0:   # fmax: f <= b   /   fmin: f >= -b
            S.addConstr(expr <= b[l]) if s == "<" else S.addConstr(expr >= -b[l])
        elif s == "<": S.addConstr(expr <= r)
        elif s == ">": S.addConstr(expr >= r)
        else:          S.addConstr(expr == r)
    primal_cost = gp.LinExpr(Q["c"][Q["c"] != 0].tolist(),
                             [xl[j] for j in np.nonzero(Q["c"])[0]]) + Q["objcon"]

    # Dual of min c^T z, rows in ">=" form (flip "<"), equalities free, bounds via alpha/beta.
    A = P["A"]; mrows, nz = A["shape"]
    sgn = np.where(P["sense"] == "<", -1.0, 1.0)           # row i as  sgn*a_i z >= sgn*r_i
    ylb = np.where(P["sense"] == "=", -GRB.INFINITY, 0.0)
    yub = np.where(P["param"] >= 0, ybar, GRB.INFINITY)
    y = S.addMVar(mrows, lb=ylb, ub=yub, name="y")
    has_lb = P["lb"] > -INF; has_ub = P["ub"] < INF
    al = S.addMVar(nz, lb=0.0, ub=np.where(has_lb, GRB.INFINITY, 0.0), name="al")
    be = S.addMVar(nz, lb=0.0, ub=np.where(has_ub, GRB.INFINITY, 0.0), name="be")
    yl, all_, bel = y.tolist(), al.tolist(), be.tolist()
    for j in range(nz):                                    # sum_i sgn_i a_ij y_i + al_j - be_j = c_j
        co, ix = A["cols"][j]
        S.addConstr(gp.LinExpr([sgn[i] * a for a, i in zip(co, ix)], [yl[i] for i in ix])
                    + all_[j] - bel[j] == P["c"][j])
    # Dual objective: sum_i sgn_i r_i y_i (free rows: r = -b_l after flipping) + lb al - ub be.
    fixed = np.nonzero(P["param"] < 0)[0]
    dual_obj = gp.LinExpr((sgn[fixed] * P["rhs"][fixed]).tolist(), [yl[i] for i in fixed])
    dual_obj += gp.LinExpr(P["lb"][has_lb].tolist(), [all_[j] for j in np.nonzero(has_lb)[0]])
    dual_obj -= gp.LinExpr(P["ub"][has_ub].tolist(), [bel[j] for j in np.nonzero(has_ub)[0]])
    bil = gp.QuadExpr()
    for i in np.nonzero(P["param"] >= 0)[0]:
        # fmax row  f <= b  becomes  -f >= -b ; fmin row  f >= -b  stays. Both have r = -b.
        bil.add(-1.0 * yl[i] * b[int(P["param"][i])])
    S.addQConstr(primal_cost <= dual_obj + P["objcon"] + bil, name="strong_duality")
    S.setObjective(gp.quicksum(w[l] * d[l] for l in free), GRB.MINIMIZE)

    t0 = time.time(); S.optimize(); t_solve = time.time() - t0
    rec = dict(grid=args.grid, method="lp_relaxed_single_level", status=S.Status,
               sol_count=S.SolCount, time_build_s=t0 - t_start, time_solve_s=t_solve,
               mip_gap=(S.MIPGap if S.SolCount else None),
               obj_bound=(S.ObjBound if S.SolCount else None), ybar=ybar,
               revision_env=_revision_env(), n_free_lines=len(free))
    if S.SolCount:
        bb = b0.copy()
        for l in free:
            bb[l] = b[l].X
        F = float(np.sum(w[free] * np.abs(bb[free] - b0[free])))
        vp = g["oracle"].solve_plain(bb)[0]; vf = g["oracle"].solve_foil(bb)[0]
        valid = (vf is not None and vp is not None and vf <= vp + 1.0)
        rec.update(F_lp=S.ObjVal, F=F, b=bb.tolist(), v_plain=vp, v_desired=vf,
                   valid_ce=bool(valid), oracle_gap=(None if vf is None else vf - vp))
        print(f"[lp-sl] F={F:.4f}  valid CE under the exact MILP oracle: {valid}  "
              f"(v_D - v = {rec['oracle_gap']})", flush=True)
    rec["time_total_s"] = time.time() - t_start
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(rec, open(os.path.join(args.outdir, f"lp_sl_{args.grid}.json"), "w"),
              indent=2, default=float)
    print(json.dumps({k: v for k, v in rec.items() if k != "b"}, default=float), flush=True)


if __name__ == "__main__":
    main()
