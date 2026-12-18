"""Build the corrected IEEE 14, 39 and 57 instances (revision 1) from the PGLib cases.

Why: the first-submission files did not match the IEEE cases. IEEE 14 had one line on
buses 11-12 instead of 12-13. IEEE 39 had 24 reactances that differ from the case. IEEE 57
was a different network (44 of 76 lines in the case, units on non-generator buses).

What changes, per system (everything else is copied from the old file):
  14  ieee14_enhanced.json   -> ieee14_pglib.json   line 11-12 moved to 12-13 with the case
                                                     reactance. Ratings, units, demand kept.
  39  ieee39_newengland.json -> ieee39_pglib.json   every reactance taken from the case.
                                                     Topology, ratings, units, demand kept.
  57  ieee57_uc_matpower.json-> ieee57_pglib.json   network rebuilt from the case exactly as
                                                     build_ieee118_pglib.py does: buses, loads,
                                                     80 branches (b = 1/x, fmax = rateA), the 7
                                                     generator buses and their Pmax. Unit data
                                                     (UT, DT, costs, emission rate) from the old
                                                     units matched by capacity rank, capacity-
                                                     proportional terms scaled by the Pmax ratio.
                                                     Hourly shape of the old total demand applied
                                                     to every bus load. Renewables unchanged.

Usage:  python build_pglib_networks.py <folder with pglib_opf_case14_ieee.m,
                                         pglib_opf_case39_epri.m, pglib_opf_case57_ieee.m>
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "Data")


def _block(text, name):
    body = text.split(f"mpc.{name} = [")[1].split("];")[0]
    rows = []
    for line in body.strip().splitlines():
        line = line.split("%")[0].split(";")[0].strip()
        if line:
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def _case(folder, name):
    text = open(os.path.join(folder, f"pglib_opf_case{name}.m"), encoding="utf-8").read()
    bus, gen, br = _block(text, "bus"), _block(text, "gen"), _block(text, "branch")
    id2i = {int(b): i for i, b in enumerate(bus[:, 0])}
    return bus, gen, br, id2i


def _pairs(br, id2i):
    out = {}
    for r in br:
        if r[10] < 0.5:
            continue
        k = tuple(sorted((id2i[int(r[0])], id2i[int(r[1])])))
        out.setdefault(k, []).append(r)
    return out


def _dump(d, name):
    path = os.path.join(D, name)
    json.dump(d, open(path, "w", encoding="utf-8", newline="\n"), indent=1)
    g = d["gens"]
    print(f"wrote {path}: {d['nB']} buses, {len(d['lines'])} lines, {len(g)} units, "
          f"Pmax {sum(x['Pmax'] for x in g):.0f} MW, peak demand "
          f"{np.asarray(d['demand']).sum(axis=0).max():.0f} MW")


def build14(folder):
    old = json.load(open(os.path.join(D, "ieee14_enhanced.json"), encoding="utf-8"))
    _, _, br, id2i = _case(folder, "14_ieee")
    pg = _pairs(br, id2i)
    ours = {tuple(sorted((l["fr"], l["to"]))) for l in old["lines"]}
    wrong = sorted(ours - set(pg))
    missing = sorted(set(pg) - ours)
    assert len(wrong) == 1 and len(missing) == 1, (wrong, missing)
    new = dict(old)
    new["lines"] = []
    for l in old["lines"]:
        if tuple(sorted((l["fr"], l["to"]))) == wrong[0]:
            r = pg[missing[0]][0]
            l = dict(l, fr=id2i[int(r[0])], to=id2i[int(r[1])], b=round(1.0 / r[3], 6))
            print(f"IEEE 14: line {wrong[0][0]+1}-{wrong[0][1]+1} -> "
                  f"{l['fr']+1}-{l['to']+1}, b={l['b']}")
        new["lines"].append(l)
    _dump(new, "ieee14_pglib.json")


def build39(folder):
    old = json.load(open(os.path.join(D, "ieee39_newengland.json"), encoding="utf-8"))
    _, _, br, id2i = _case(folder, "39_epri")
    pg = _pairs(br, id2i)
    new = dict(old)
    new["lines"] = []
    seen = {}
    changed = 0
    for l in old["lines"]:
        k = tuple(sorted((l["fr"], l["to"])))
        j = seen.get(k, 0); seen[k] = j + 1
        b = round(1.0 / pg[k][j][3], 6)
        changed += abs(b - l["b"]) > 1e-3 * b
        new["lines"].append(dict(l, b=b))
    print(f"IEEE 39: {changed} of {len(old['lines'])} reactances replaced")
    _dump(new, "ieee39_pglib.json")


def build57(folder):
    old = json.load(open(os.path.join(D, "ieee57_uc_matpower.json"), encoding="utf-8"))
    bus, gen, br, id2i = _case(folder, "57_ieee")
    nb = bus.shape[0]
    slack = int(np.nonzero(bus[:, 1] == 3)[0][0])
    shape = np.asarray(old["demand"], float).sum(axis=0)
    shape = shape / shape.max()
    demand = (bus[:, 2][:, None] * shape[None, :]).clip(min=0.0)
    lines = [dict(fr=id2i[int(r[0])], to=id2i[int(r[1])], b=round(1.0 / r[3], 6),
                  fmax=float(r[5])) for r in br if r[10] >= 0.5]
    # Old units ranked by capacity. PGLib has 7 units and the old file 8: the smallest
    # old unit is dropped so that the largest units keep their own data.
    og = sorted(old["gens"], key=lambda g: g["Pmax"])[-gen.shape[0]:]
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
            fuel_cost=src["fuel_cost"], emission_rate=src["emission_rate"])
    T = int(old["T"])
    new = dict(nB=nb, T=T, slack_bus=slack, carbon_price=0.0, lines=lines, gens=gens,
               rens=old["rens"], demand=demand.tolist(),
               Splus_max=[[0.0] * T for _ in range(nb)],
               Sminus_max=[[0.0] * T for _ in range(nb)],
               pi_plus=[[10.0] * T for _ in range(nb)],
               pi_minus=[[10.0] * T for _ in range(nb)])
    _dump(new, "ieee57_pglib.json")


if __name__ == "__main__":
    f = sys.argv[1]
    build14(f); build39(f); build57(f)
