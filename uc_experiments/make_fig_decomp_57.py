"""Figure 3 of the revised paper (fig_decomp_57.pdf): IEEE 57-bus emissions CE, 2 % target.

Reads fig_decomp_57.json, written on Leftraru by dump_fig_decomp_57.py from the
DECOMP run that gives Table 2 (runs/a2_ccg57). The top-right panel shows the
change in dispatch, since the factual and counterfactual stacks look the same.
Usage: python make_fig_decomp_57.py [json] [out.pdf]
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11})
LEG = 9
GEN_COLORS = plt.get_cmap("tab10").colors
REN_GREEN = "#2ca02c"

here = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "fig_decomp_57.json")
pdf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "fig_decomp_57.pdf")
d = json.load(open(src))

er = np.array([g["emission_rate"] for g in d["gens"]])
avail = np.array(d["avail"]).sum(axis=0)
demand = np.array(d["demand"])
pF, pC = np.array(d["factual"]["p"]), np.array(d["plain_bhat"]["p"])
cF = np.array(d["factual"]["curt"]).sum(axis=0)
cC = np.array(d["plain_bhat"]["curt"]).sum(axis=0)
renF, renC = avail - cF, avail - cC
nG, T = pF.shape
hrs = np.arange(T)
EF, EC = (er[:, None] * pF).sum(), (er[:, None] * pC).sum()

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 8.4),
                                             gridspec_kw=dict(hspace=0.42, wspace=0.24))

# (a) factual dispatch
bottom = np.zeros(T)
for g in range(nG):
    ax1.fill_between(hrs, bottom, bottom + pF[g], step="mid", alpha=0.85,
                     color=GEN_COLORS[g % 10], label=f"G{g}")
    bottom += pF[g]
ax1.fill_between(hrs, bottom, bottom + renF, step="mid", alpha=0.45, color=REN_GREEN, label="Renewable")
ax1.plot(hrs, bottom + renF, color="black", lw=2.0, label="Total")
ax1.plot(hrs, demand, color="#d62728", ls="--", lw=1.8, label="Demand")
ax1.set_ylim(0, 1.30 * max((bottom + renF).max(), demand.max()))
ax1.set_title("(a) Factual dispatch", fontsize=14, fontweight="bold")
ax1.set_xlabel("Hour"); ax1.set_ylabel("Power (MW)"); ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=LEG, ncol=5, loc="upper center", framealpha=0.9,
           handlelength=1.2, columnspacing=1.0, handletextpad=0.4, borderpad=0.3)

# (b) change in dispatch, counterfactual minus factual
dP = pC - pF
moved = [g for g in range(nG) if np.abs(dP[g]).max() > 1e-3]
w = 0.8 / (len(moved) + 1)
for k, g in enumerate(moved):
    ax2.bar(hrs + (k - len(moved) / 2) * w, dP[g], w, color=GEN_COLORS[g % 10],
            label=f"G{g} ({dP[g].sum():+.0f} MWh, {er[g]:.2f} tCO$_2$/MWh)")
dR = renC - renF
ax2.bar(hrs + (len(moved) / 2) * w, dR, w, color=REN_GREEN, alpha=0.8,
        label=f"Renewable ({dR.sum():+.0f} MWh)")
ax2.axhline(0, color="black", lw=1.0)
lim = 1.6 * max(np.abs(dP).max(), np.abs(dR).max())
ax2.set_ylim(-lim, lim)
ax2.set_title("(b) Change in dispatch (counterfactual $-$ factual)", fontsize=14, fontweight="bold")
ax2.set_xlabel("Hour"); ax2.set_ylabel(r"$\Delta$ power (MW)"); ax2.grid(True, alpha=0.3, axis="y")
ax2.legend(fontsize=LEG, loc="upper left", framealpha=0.9)
ax2.text(0.98, 0.04, f"Emissions {EF:,.0f} $\\to$ {EC:,.0f} tCO$_2$ ({100 * (EC / EF - 1):+.1f}%)",
         transform=ax2.transAxes, ha="right", va="bottom", fontsize=10,
         bbox=dict(boxstyle="round", fc="white", ec="0.7"))

# (c) curtailment per hour
ax3.bar(hrs - 0.2, cF, 0.4, color="#1f77b4", label=f"Factual ({cF.sum():,.0f} MWh)")
ax3.bar(hrs + 0.2, cC, 0.4, color="#1d9e75", label=f"Counterfactual ({cC.sum():,.0f} MWh)")
ax3.set_title("(c) Renewable curtailment per hour", fontsize=14, fontweight="bold")
ax3.set_xlabel("Hour"); ax3.set_ylabel("Curtailment (MWh)"); ax3.grid(True, alpha=0.3, axis="y")
ax3.set_ylim(0, 1.25 * max(cF.max(), cC.max()))
ax3.legend(fontsize=LEG, loc="upper left", framealpha=0.9)

# (d) ratings of the mutable lines
free = d["free_idx"]
b0, bh = np.array(d["b0"]), np.array(d["b_hat"])
pu = bh[free] / b0[free]
x = np.arange(len(free))
ax4.bar(x - 0.2, np.ones(len(free)), 0.4, color="#cccccc", label="Factual")
ax4.bar(x + 0.2, pu, 0.4, color="#d2691e", label="Counterfactual")
ax4.axhline(1.2, color="black", ls="--", lw=1.2, label="Upper bound (1.2 p.u.)")
for i, v in enumerate(pu):
    if v > 1 + 1e-4:
        ax4.text(i + 0.2, v + 0.01, f"+{bh[free[i]] - b0[free[i]]:.2f} MW", ha="center", va="bottom", fontsize=10)
ax4.set_xticks(x, [f"L{l}" for l in free])
ax4.set_ylim(0.9, 1.3); ax4.set_xlim(-0.6, len(free) - 0.1)
ax4.set_title("(d) Ratings of the mutable lines", fontsize=14, fontweight="bold")
ax4.set_xlabel(r"Line $\ell$"); ax4.set_ylabel(r"$b_\ell / \hat b_\ell$ (p.u.)")
ax4.grid(True, alpha=0.3, axis="y")
ax4.legend(fontsize=LEG, loc="upper left", ncol=3, framealpha=0.9)

fig.savefig(pdf, bbox_inches="tight")
fig.savefig(pdf[:-4] + ".png", dpi=130, bbox_inches="tight")
print(f"saved {pdf}  F={d['F']:.4f}  E {EF:.1f}->{EC:.1f}")
