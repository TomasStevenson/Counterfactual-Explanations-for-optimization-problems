"""Build the IEEE 118-bus data set for Query III with the same steps as IEEE 57.

Source: the PGLib IEEE 118-bus case, read from uc_experiments/Data/ieee118_pglib.json
(bus loads Pd = peak of each hourly profile, branch reactance x = 1/b).

Steps, as in the notebook cells for IEEE 57:
  demand   PGLib bus loads (4242 MW) split over the periods 1, 7, 13 and 19 with
           shares 0.20, 0.21, 0.30 and 0.29.
  fleet    base_reduced_generadores_procesados.csv, placed at the 14 PGLib generator
           buses with the largest capacity (thermal units at the five largest). Unit
           capacities are scaled by FLEET_SCALE = 4242 / 1250.8, so that the fleet has
           the same capacity margin over the load as in the IEEE 57 case. The inertia
           constants of the synchronous units are scaled by the same factor, because
           the synthetic inertia and FFR of the IBR units scale with their capacity.
           Without this, the FFR requirement alone covers the inertia requirement and
           the inertia constraint never binds, unlike in the IEEE 57 case.
  lines    186 branches, x from PGLib, rating RATING (PGLib rateA, or 100 MW as for
           IEEE 57).
  solar    base_reduced_perfil_solar_final.csv, with the RTPV and CSP profiles scaled
           from a reference PV unit as for IEEE 57, then by FLEET_SCALE.

Usage:  python build_ieee118_data.py
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PGLIB = os.path.join(HERE, "..", "uc_experiments", "Data", "ieee118_pglib.json")
PERIODS = {1: 0.20, 7: 0.21, 13: 0.30, 19: 0.29}
LOAD_57 = 1250.8
RATING = os.environ.get("Q3_RATING", "pglib")   # "pglib" or a number in MW

BUS_MAP = {                     # unit -> IEEE 118 bus (PGLib capacity rank)
    "223_STEAM_3": 69, "223_STEAM_1": 66, "223_STEAM_2": 89,
    "223_CT_4": 100, "223_CT_5": 80,
    "314_PV_1": 10, "314_PV_2": 26, "313_PV_1": 65, "314_PV_3": 59,
    "314_PV_4": 49, "313_PV_2": 25, "212_CSP_1": 61,
    "313_RTPV_1": 103, "313_RTPV_2": 12,
}
PROFILE_MAP = {"313_RTPV_1": "313_PV_1", "313_RTPV_2": "313_PV_2", "212_CSP_1": "314_PV_3"}


def main():
    case = json.load(open(PGLIB, encoding="utf-8"))
    p = lambda name: os.path.join(HERE, name)

    pd_bus = [max(r) for r in case["demand"]]
    fleet_scale = sum(pd_bus) / LOAD_57
    dem = pd.DataFrame({"bus": range(1, len(pd_bus) + 1), "demanda": pd_bus})
    dem.to_csv(p("demanda_nodal_ieee118.csv"), index=False)
    rows = [{"bus": int(r.bus), "periodo": t, "demanda_mw": r.demanda * a}
            for r in dem.itertuples() for t, a in PERIODS.items()]
    pd.DataFrame(rows).to_csv(p("demanda_nodal_ieee118_final.csv"), index=False)

    lines = pd.DataFrame({
        "linea": range(1, len(case["lines"]) + 1),
        "desde": [l["fr"] + 1 for l in case["lines"]],
        "hacia": [l["to"] + 1 for l in case["lines"]],
        "x": [round(1.0 / l["b"], 6) for l in case["lines"]],
        "fmax": [float(l["fmax"]) if RATING == "pglib" else float(RATING) for l in case["lines"]],
    })
    lines.to_csv(p("lineas_procesadas_ieee118.csv"), index=False)

    gen = pd.read_csv(p("base_reduced_generadores_procesados.csv"))
    gen["bus_id"] = gen["id_gen"].map(BUS_MAP)
    assert gen["bus_id"].notna().all()
    gen["bus_id"] = gen["bus_id"].astype(int)
    for c in ("Pmax", "Pmin", "Inercia_H"):
        gen[c] = gen[c] * fleet_scale
    gen.to_csv(p("generadores_procesados_ieee118_final.csv"), index=False)

    sol = pd.read_csv(p("base_reduced_perfil_solar_final.csv"))[["Gen_ID", "Period", "P_Available_MW"]]
    pmax = dict(zip(gen["id_gen"], gen["Pmax"]))
    new = []
    for g, ref in PROFILE_MAP.items():
        prof = sol[sol["Gen_ID"] == ref].copy()
        prof["Gen_ID"] = g
        prof["P_Available_MW"] *= pmax[g] / pmax[ref]
        new.append(prof)
    sol = pd.concat([sol[~sol["Gen_ID"].isin(PROFILE_MAP)]] + new, ignore_index=True)
    sol["P_Available_MW"] *= fleet_scale
    sol.sort_values(["Gen_ID", "Period"]).to_csv(p("perfil_solar_ieee118_final.csv"), index=False)

    print(f"IEEE 118: load {sum(pd_bus):.1f} MW, fleet scaled by {fleet_scale:.4f}, rating {RATING}, "
          f"{len(lines)} lines, {len(gen)} units, {sol['Gen_ID'].nunique()} solar profiles")


if __name__ == "__main__":
    main()
