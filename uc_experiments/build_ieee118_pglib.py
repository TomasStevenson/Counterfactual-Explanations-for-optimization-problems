"""Build Data/ieee118_pglib.json, the IEEE 118-bus UC instance used in the revision.

Why: Data/ieee118_uc.json is a synthetic stand-in (120 lines instead of 186, made-up
reactances, a radial pocket at buses 75-76 that sheds load all day). This script rebuilds
the instance from the public PGLib case so the network is the standard one.

Sources
  network   pglib_opf_case118_ieee.m (PGLib-OPF): buses, loads Pd, 186 branches,
            susceptance b = 1/x, rating fmax = rateA, 54 generator buses and Pmax.
  time      hourly shape of total demand taken from Data/ieee118_uc.json (normalized),
            applied to every bus load Pd.
  UC data   the generator table of Data/ieee118_uc.json, matched to the PGLib units by
            capacity rank. UT, DT, fuel cost and emission rate are copied, and capacity-
            proportional quantities (ramp rates, start-up, shut-down and no-load cost) are
            scaled by the Pmax ratio.
  renewables the four sites of Data/ieee118_uc.json, unchanged.

Usage:  python build_ieee118_pglib.py <path to pglib_opf_case118_ieee.m>
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "Data", "ieee118_uc.json")
OUT = os.path.join(HERE, "Data", "ieee118_pglib.json")


def _block(text, name):
    body = text.split(f"mpc.{name} = [")[1].split("];")[0]
    rows = []
    for line in body.strip().splitlines():
        line = line.split("%")[0].split(";")[0].strip()
        if line:
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def main(mfile):
    text = open(mfile, encoding="utf-8").read()
    bus, gen, br = _block(text, "bus"), _block(text, "gen"), _block(text, "branch")
    old = json.load(open(OLD, encoding="utf-8"))

    nb = bus.shape[0]
    id2i = {int(b): i for i, b in enumerate(bus[:, 0])}
    slack = int(np.nonzero(bus[:, 1] == 3)[0][0])

    shape = np.asarray(old["demand"], float).sum(axis=0)
    shape = shape / shape.max()
    demand = (bus[:, 2][:, None] * shape[None, :]).clip(min=0.0)

    lines = []
    for r in br:
        if r[10] < 0.5:          # out of service
            continue
        lines.append(dict(fr=id2i[int(r[0])], to=id2i[int(r[1])],
                          b=round(1.0 / r[3], 6), fmax=float(r[5])))

    og = sorted(old["gens"], key=lambda g: g["Pmax"])
    order = np.argsort(gen[:, 8], kind="stable")
    gens = [None] * gen.shape[0]
    for rank, k in enumerate(order):
        src = og[rank]
        pmax = float(gen[k, 8])
        s = pmax / float(src["Pmax"])
        gens[k] = dict(
            bus=id2i[int(gen[k, 0])], Pmin=float(max(gen[k, 9], 0.0)), Pmax=pmax,
            RU=round(src["RU"] * s, 3), RD=round(src["RD"] * s, 3),
            UT=src["UT"], DT=src["DT"],
            SU_cost=round(src["SU_cost"] * s, 2), SD_cost=round(src["SD_cost"] * s, 2),
            no_load_cost=round(src["no_load_cost"] * s, 2),
            fuel_cost=src["fuel_cost"], emission_rate=src["emission_rate"],
        )

    out = dict(nB=nb, T=int(old["T"]), slack_bus=slack, carbon_price=0.0,
               lines=lines, gens=gens, rens=old["rens"], demand=demand.tolist())
    # Bus balance slacks off, exactly as in the IEEE 14, 39 and 57 files.
    T = int(old["T"])
    out["Splus_max"] = [[0.0] * T for _ in range(nb)]
    out["Sminus_max"] = [[0.0] * T for _ in range(nb)]
    out["pi_plus"] = [[10.0] * T for _ in range(nb)]
    out["pi_minus"] = [[10.0] * T for _ in range(nb)]
    json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print(f"wrote {OUT}: {nb} buses, {len(lines)} lines, {len(gens)} gens, "
          f"{len(out['rens'])} renewables, peak demand {demand.sum(axis=0).max():.0f} MW, "
          f"Pmax total {sum(g['Pmax'] for g in gens):.0f} MW, slack {slack}")


if __name__ == "__main__":
    main(sys.argv[1])
