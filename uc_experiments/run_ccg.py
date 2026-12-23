"""DECOMP *without* the lower-bounding phase — the true cost of the algorithm.

Runs the column-and-constraint generation loop alone (`node_obbt=False`, one
master solve per iteration over the WHOLE b-box) and stops when the oracle test
passes. Under Propositions 1 and 2 that exit is itself the proof of global
optimality, so no partition, no node-OBBT, no LB and no gap are computed. What
this measures is therefore the wall time of the algorithm as the revised paper
presents it, with none of the certification overhead the old campaigns carried.

The one hypothesis that must hold is that the master at the EXIT iteration was
solved to proven global optimality. Each master is given the full remaining
global budget for exactly that reason, and the run records whether it held:

    ccg_proof_of_optimality = True   ->  F_opt is the global optimum, proven
    ccg_proof_of_optimality = False  ->  the run ran out of budget; F_opt is a
                                         valid counterfactual but not proven
                                         optimal, and the appendix bounding
                                         phase is the fallback.

Usage (per grid; alpha 5% is the campaign setting):
  CE_ALPHA=0.05 python run_ccg.py 39 --time-limit 7200
  CE_ALPHA=0.05 python run_ccg.py 57 --time-limit 7200
  CE_ALPHA=0.05 python run_ccg.py 14 --time-limit 86400

B&S warm start. Default is to run it live for --bs-nodes nodes, exactly as
run_pipeline.py does, so the reported total is directly comparable with the
pipeline row of the paper's Table 2. Pass --skip-bs to reuse the committed
bs_<grid>_checkpoint.json instead; note that on IEEE 14 the committed
checkpoint is the GOOD F=2.382 CE (~1144 B&S nodes), not the weaker hint a
fifteen-minute warm start produces, so --skip-bs there measures a different
experiment. Use --bs-time to attribute a warm-start cost to a skipped phase.

Live B&S writes bs_<grid>_checkpoint.json, so two jobs on the SAME grid must
not run concurrently. Different grids are safe (the path carries the grid).
"""
import os, json, csv, time, argparse
import numpy as np

from node_obbt_hpc import build_grid, _make_decomp, _revision_env
from run_pipeline import _seed_interp, run_bs_phase

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="DECOMP generation loop alone, no bounding phase")
    ap.add_argument("grid", choices=["14", "39", "57", "118"])
    ap.add_argument("--time-limit", type=float, default=7200.0,
                    help="global wall budget (s). Each master gets the full remaining budget, "
                         "so this is the only cap on solving a master to optimality.")
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--mip-gap", type=float, default=1e-4,
                    help="master relative MIP gap. Proposition 2 assumes 0; 1e-4 is what is "
                         "practical and is reported as such.")
    ap.add_argument("--bs-nodes", type=int, default=250,
                    help="B&S warm-start node budget, run live and timed (as run_pipeline.py)")
    ap.add_argument("--skip-bs", action="store_true",
                    help="reuse the committed bs_<grid>_checkpoint.json instead of running B&S")
    ap.add_argument("--bs-time", type=float, default=None,
                    help="with --skip-bs: wall seconds to attribute to the warm start that "
                         "produced the checkpoint, so the reported total stays comparable")
    ap.add_argument("--bs-time-budget", type=float, default=None,
                    help="cap the live B&S warm start by wall seconds instead of node "
                         "count (pair with a high --bs-nodes so time is what binds). "
                         "Equalises warm-start EFFORT across systems: 250 nodes is "
                         "2820s on IEEE 39 but only 1013s on IEEE 14.")
    ap.add_argument("--outdir", default="ccg_results")
    ap.add_argument("--total-limit", type=float, default=None,
                    help="wall budget (s) for the WHOLE run, warm start included. The warm "
                         "start is capped by it and DECOMP gets what remains.")
    ap.add_argument("--eps-obj", type=float, default=1e-3,
                    help="DECOMP stops when best distance - master lower bound <= eps_obj")
    args = ap.parse_args()
    t_start = time.time()
    if args.total_limit is not None:
        args.bs_time_budget = min(args.bs_time_budget or float("inf"), args.total_limit)

    print(f"{'#'*70}\n# CCG-ONLY  IEEE{args.grid}  (no node-OBBT, no partition, no LB)\n"
          f"#   global budget {args.time_limit:.0f}s   master MIPGap {args.mip_gap:g}\n"
          f"{'#'*70}", flush=True)

    # ---- Phase 1: B&S warm start (timed, unless skipped) ----
    t_bs = args.bs_time
    bs_nodes_used = None
    if args.skip_bs:
        print(f"[run_ccg] B&S SKIPPED — reusing committed bs_{args.grid}_checkpoint.json"
              + (f" (attributing {t_bs:.0f}s)" if t_bs is not None else " (no time attributed)"),
              flush=True)
    else:
        _t = time.time()
        bs = run_bs_phase(args.grid, args.bs_nodes, fresh=True,
                          time_limit=args.bs_time_budget)
        t_bs = time.time() - _t
        bs_nodes_used = bs.get("nodes")
        print(f"[run_ccg] B&S done: {t_bs:.1f}s  F={bs.get('F_opt')}  "
              f"nodes={bs.get('nodes')}", flush=True)
        if not bs.get("success"):
            print("[run_ccg] *** WARNING: no B&S CE found — the hint will fall back to bU. ***",
                  flush=True)

    # ---- Phase 2: the generation loop alone (timed) ----
    g = build_grid(args.grid)
    print(f"[run_ccg] hint_source={g['hint_source']}  bs_F={g['bs_best_F']}", flush=True)
    if g["hint_source"] != "bs_checkpoint":
        print("[run_ccg] *** WARNING: no B&S checkpoint — the hint fell back to bU. "
              "The measured time is NOT the pipeline's. ***", flush=True)

    if args.total_limit is not None:
        args.time_limit = max(args.total_limit - (time.time() - t_start), 1.0)
        print(f"[run_ccg] total budget {args.total_limit:.0f}s -> DECOMP gets "
              f"{args.time_limit:.0f}s", flush=True)

    # budget == time_limit  =>  master_time_limit is the whole remaining global
    # budget, i.e. no per-master truncation.  node=False, max_nodes=1 disables the
    # spatial driver entirely: one master solve per CCG iteration, root box only.
    dec = _make_decomp(g, g["bL"], g["bU"], args.time_limit, _seed_interp(args.grid),
                       max_iter=args.max_iter, node=False, max_nodes=1,
                       time_limit=args.time_limit)
    dec.master_mip_gap = float(args.mip_gap)
    dec.eps_obj = float(args.eps_obj)

    t0 = time.time()
    res = dec.run(**g["run_kwargs"])
    t_ccg = time.time() - t0

    b_hat = res.get("b_hat"); b0 = g["b0"]
    ch = [(int(e), float(b_hat[e] - b0[e])) for e in g["free_idx"]
          if b_hat is not None and abs(b_hat[e] - b0[e]) > 1e-6]
    ch_s = "; ".join(f"L{e}:{d:+.3f}" for e, d in ch)

    rec = dict(
        grid=args.grid, alpha=float(os.environ.get("CE_ALPHA", "0.10")),
        mip_gap=args.mip_gap, time_budget_s=args.time_limit,
        total_limit_s=args.total_limit, eps_obj=args.eps_obj,
        F_opt=res.get("F_opt"),
        proven_optimal=bool(res.get("ccg_proof_of_optimality")),
        master_exact_at_exit=bool(res.get("master_exact_at_exit")),
        termination_reason=res.get("termination_reason"),
        # "Iter" for Table 1 is the number of GENERATION-LOOP iterations actually
        # run, i.e. len(iter_times_s).  It is NOT res["iterations"], which is the
        # counter `j`: that increments both when seeding patterns before the loop
        # (uc_decomp_4b.py:2974) and inside the loop (:3311), while the
        # certified_optimal break (:3261) fires BEFORE the in-loop increment.  So
        # res["iterations"] comes out equal to seen_patterns in every run and
        # duplicates the "Patterns" column — IEEE 39 reported 5/5 when all five
        # patterns were seeded and the loop ran exactly once (36.3 s).
        iterations=len(res.get("iter_times_s") or []),
        patterns=res.get("seen_patterns"),
        # Kept only so the old (seeded+loop) counts stay auditable, same
        # convention as master_LB_unused below.  Not reported.
        iterations_incl_seeded=res.get("iterations"),
        ccg_time_s=t_ccg, bs_time_s=t_bs, bs_nodes=(None if args.skip_bs else args.bs_nodes),
        bs_time_budget_s=args.bs_time_budget, bs_nodes_used=bs_nodes_used,
        total_time_s=(t_ccg + t_bs) if t_bs is not None else None,
        iter_times_s=res.get("iter_times_s"),
        hit_time_limit=bool(res.get("hit_time_limit")),
        n_lines_changed=len(ch), ce_changes=ch_s,
        bs_hint_F=g["bs_best_F"], hint_source=g["hint_source"],
        b_hat=(list(map(float, b_hat)) if b_hat is not None else None),
        # Recorded but NOT used for termination — kept only so the old
        # bound-based numbers stay auditable against the new ones.
        master_LB_unused=res.get("master_LB"),
        # Revision 1: run settings and audit data (patterns, dual bound check).
        revision_env=_revision_env(), E_factual=g["E_factual"],
        n_free_lines=len(g["free_idx"]), free_idx=g["free_idx"],
        audit=res.get("audit"),
        trace_t_UB_LB=res.get("trace"),
    )
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(rec, open(os.path.join(args.outdir, f"ccg_{args.grid}.json"), "w"), indent=2, default=float)
    cols = ["grid", "alpha", "F_opt", "proven_optimal", "master_exact_at_exit",
            "termination_reason", "iterations", "patterns", "ccg_time_s",
            "bs_time_s", "bs_nodes", "total_time_s", "n_lines_changed", "ce_changes"]
    cpath = os.path.join(args.outdir, "ccg_results.csv")
    new = not os.path.exists(cpath)
    with open(cpath, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new: w.writeheader()
        w.writerow({k: rec.get(k) for k in cols})

    print(f"{'='*70}")
    print(f"[CCG] IEEE{args.grid}: F*={res.get('F_opt')}  "
          f"PROVEN OPTIMAL={rec['proven_optimal']}  ({res.get('termination_reason')})")
    print(f"   {res.get('iterations')} iterations, {res.get('seen_patterns')} patterns, "
          f"{t_ccg:.1f}s CCG" + (f" + {t_bs:.1f}s B&S = {t_ccg + t_bs:.1f}s total"
                                 if t_bs is not None else ""))
    print(f"   CE: {ch_s}")
    print(f"   saved -> {args.outdir}/ccg_{args.grid}.json")
    print(f"{'='*70}", flush=True)


if __name__ == "__main__":
    main()
