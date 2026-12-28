"""Write the Query III input data of one system to uc_experiments/Data/ieee<N>_planning.json.

The script runs the forward planning script of the system (run_i<N>_fw.py) and saves the
parameters exactly as the model uses them: the nodal demand after the annual growth and any
rescaling, the inertia and FFR requirements, the generator and IBR data, the solar
availability, and the network. It also stores the factual emissions of the forward solution
and the desired set and mutable ranges of the reported CEs.

Usage (in the folder with the CSV files):  python ieee_planning_json.py 118 [out_dir]
"""
import contextlib
import io
import json
import os
import sys

SYSTEM = sys.argv[1]
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join("..", "uc_experiments", "Data")

# Emission limit of the target year in the reported CEs (Section 6.3, Table 3).
EPS_CO2 = {"14": 80041.259530 * 0.90, "39": 2366.0, "57": 766.0, "118": 2659.035730 * (1 - 0.035)}
CUT_PCT = {"14": 10.00, "39": 7.22, "57": 2.30, "118": 3.50}

g = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(f"run_i{SYSTEM}_fw.py", encoding="utf-8").read(), f"run_i{SYSTEM}_fw.py", "exec"), g)

m = g["fw_base"]
assert m.Status == 2, f"forward model status {m.Status}"
Y, T, B, G, GS, M = g["Y"], g["T"], g["B"], g["G"], g["GS"], g["M"]
d = g.get("d_fw", g["d"])
Hreq = g.get("Hreq_fw", g["Hreq"])
p = g["p"]
f = lambda v: round(float(v), 9)
# Weight of each period in the operating cost and the emissions, as in the CE scripts of the
# reported runs: 365 days for IEEE 14, 1 for the other systems.
W = {t: (365.0 if SYSTEM == "14" else 1.0) for t in T}
# Lines are keyed by an id (IEEE 118) or by the bus pair (IEEE 14, 39, 57).
if "L_id" in g:
    LINES = [(l, g["from_bus_line"][l], g["to_bus_line"][l]) for l in g["L_id"]]
else:
    LINES = [(l, l[0], l[1]) for l in g["L"]]

data = {
    "system": f"IEEE {SYSTEM}",
    "query": "III (decarbonization planning)",
    "years": list(Y),
    "periods": list(T),
    "period_weight": {str(t): f(W[t]) for t in T},
    "year_growth": {str(y): f(g["year_growth"][y]) for y in Y},
    "buses": [int(i) for i in B],
    "slack_bus": int(g.get("bus_slack", B[0])),
    "VOLL": f(g["VOLL"]),
    "generators": [{
        "id": k,
        "bus": int(g["g_bus"][k]),
        "synchronous": k in GS,
        "Pmax_MW": f(g["Pmax"][k]),
        "Pmin_MW": f(g["Pmin"][k]),
        "cost_var": f(g["cg"][k]),
        "emission_tCO2_per_MWh": f(g["eg"][k]),
        "inertia_H": f(g["Hg"].get(k, 0.0)),
        "cost_inv": f(g["cinv"][k]),
        "gamma": f(g["gamma_base"].get(k, 0.0)),
        "kappa": f(g["kappa_base"].get(k, 0.0)),
        "xbar_MW": f(g["xbar"][k]) if k in M else None,
        "available_MW": {str(t): f(g["P_disp"][(k, t)]) for t in T},
    } for k in G],
    "lines": [{
        "id": n + 1, "from": int(fr), "to": int(to),
        "x": f(1.0 / g["Bline"][l]), "fmax_MW": f(g["F0"][l]),
    } for n, (l, fr, to) in enumerate(LINES)],
    "demand_MW": {str(i): {str(t): [f(d[(i, t, y)]) for y in Y] for t in T} for i in B},
    "inertia_requirement": {str(y): f(Hreq[y]) for y in Y},
    "ffr_requirement": {str(y): f(g["Rreq"][y]) for y in Y},
    "factual_emissions_tCO2": {str(y): f(sum(W[t] * g["eg"][k] * p[k, t, y].X for k in G for t in T)) for y in Y},
    "counterfactual_query": {
        "target_year": int(g.get("y_star", max(Y))),
        "emission_cut_pct": CUT_PCT[SYSTEM],
        "emission_limit_tCO2": f(EPS_CO2[SYSTEM]),
        "rho": 0.15,
        "family_A": "Pmax of the synchronous units in [(1 - rho) Pmax, Pmax]",
        "family_b": "inertia requirement and IBR investment limits xbar in [(1 - rho), (1 + rho)] times their values",
        "distance_weights": {"inertia_requirement": 2.0, "other": 1.0},
    },
}
os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, f"ieee{SYSTEM}_planning.json")
json.dump(data, open(out, "w", encoding="utf-8"), indent=1)
peak = max(sum(d[(i, t, y)] for i in B) for t in T for y in Y)
print(out, "| Hreq", data["inertia_requirement"], "| E_FW", data["factual_emissions_tCO2"], "| peak demand", round(peak, 6))
