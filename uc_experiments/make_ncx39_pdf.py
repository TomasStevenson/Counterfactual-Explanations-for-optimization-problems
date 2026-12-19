"""Regenerate the Case Study I NCXplain-39 figures as VECTOR PDF (reviewer F2)
with legends moved off the data (F8). Solver-free: reads ncx_results/ncx_39.json.
Run with ce-env python. (Labels use literal Unicode to avoid LaTeX-escape issues.)"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DELTA = "Δ"   # Greek capital delta
ARROW = "→"   # rightwards arrow

HERE  = os.path.dirname(os.path.abspath(__file__))
# NCX_RESULTS_DIR defaults to the current beta=0.25 campaign (the beta=0.9 run
# lives in ncx_results/ and is superseded). NCX_FIGDIR defaults to the paper's
# real figures directory, which moved under paper/ in the July reorg.
RESDIR = os.environ.get("NCX_RESULTS_DIR", "ncx_results_beta025")
REC   = json.load(open(os.path.join(HERE, RESDIR, "ncx_39.json")))
PAPER = os.environ.get(
    "NCX_FIGDIR",
    r"C:\Users\tomas\Documents\CE-paper\Counterfactual_Explanations_for_Power_Systems\paper\figures")


def commitment_pdf(uF, uCF, label, path):
    nG, T = uF.shape
    fig, axes = plt.subplots(1, 2, figsize=(13, max(3.2, nG * 0.5 + 1.4)), sharey=True)
    fig.suptitle("Unit commitment: factual vs. counterfactual   [" + label + "]",
                 fontsize=12, fontweight="bold")
    color_on = plt.cm.Blues(0.55); color_off = (0.94, 0.94, 0.97, 1.0); changed_ec = "#E86E00"
    for ax, u_mat, title, tcol in ((axes[0], uF, "Factual", "royalblue"),
                                   (axes[1], uCF, "Counterfactual", "crimson")):
        ax.set_facecolor("white")
        for g in range(nG):
            for t in range(T):
                fc = color_on if u_mat[g, t] else color_off
                ax.add_patch(mpatches.Rectangle((t - 0.48, nG - g - 1 - 0.48), 0.96, 0.96,
                             lw=0.3, edgecolor="#cccccc", facecolor=fc))
                if uCF[g, t] != uF[g, t]:
                    ax.add_patch(mpatches.Rectangle((t - 0.48, nG - g - 1 - 0.48), 0.96, 0.96,
                                 lw=2.2, edgecolor=changed_ec, facecolor="none"))
        for g in range(nG):
            ax.text(T + 0.15, nG - g - 1, str(int(u_mat[g].sum())) + "h", va="center",
                    ha="left", fontsize=8, color="#444")
        ax.set_xlim(-0.5, T + 2); ax.set_ylim(-0.5, nG - 0.5)
        ax.set_yticks(range(nG)); ax.set_yticklabels(["Gen " + str(nG - 1 - g) for g in range(nG)], fontsize=8)
        ax.set_xlabel("Hour"); ax.set_xticks(range(0, T, 2))
        ax.set_title(title, fontsize=11, fontweight="bold", color=tcol)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(False)
    handles = [mpatches.Patch(facecolor=color_on, label="ON"),
               mpatches.Patch(facecolor=color_off, edgecolor="#aaaaaa", lw=0.5, label="OFF"),
               mpatches.Patch(facecolor="none", edgecolor=changed_ec, lw=2, label="Changed by CE")]
    # legend BELOW the panels (F8: was loc='upper right', over the counterfactual cells)
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               framealpha=0.95, bbox_to_anchor=(0.5, 0.055))
    n_changed = int(np.sum(uCF != uF)); n_on2off = int(np.sum((uF == 1) & (uCF == 0)))
    n_off2on = int(np.sum((uF == 0) & (uCF == 1)))
    fig.text(0.5, 0.005, str(n_changed) + " commitment cell(s) changed (" +
             str(n_off2on) + " OFF" + ARROW + "ON, " + str(n_on2off) + " ON" + ARROW + "OFF)",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.11, 1, 0.95])
    fig.savefig(path); plt.close(fig)


def costchange_pdf(changes, fuel0, nload0, su0, sd0, label, path):
    nG = len(fuel0)
    def pct(new, old): return 100.0 * (new - old) / old if abs(old) > 1e-8 else 0.0
    df = np.zeros(nG); dn = np.zeros(nG); ds = np.zeros(nG); dd = np.zeros(nG)
    for ch in changes:
        g = ch["gen"]
        if "fuel" in ch:    df[g] = pct(ch["fuel"]["new"], fuel0[g])
        if "no_load" in ch: dn[g] = pct(ch["no_load"]["new"], nload0[g])
        if "SU" in ch:      ds[g] = pct(ch["SU"]["new"], su0[g])
        if "SD" in ch:      dd[g] = pct(ch["SD"]["new"], sd0[g])
    x = np.arange(nG); w = 0.20
    fig, ax = plt.subplots(figsize=(max(7.0, nG * 0.95), 4.4))
    ax.bar(x - 1.5 * w, df, w, color="#D85A30", alpha=0.85, label="Fuel " + DELTA + "%")
    ax.bar(x - 0.5 * w, dn, w, color="#378ADD", alpha=0.85, label="No-load " + DELTA + "%")
    ax.bar(x + 0.5 * w, ds, w, color="#1D9E75", alpha=0.85, label="Start-up " + DELTA + "%")
    ax.bar(x + 1.5 * w, dd, w, color="#BA7517", alpha=0.85, label="Shut-down " + DELTA + "%")
    ax.axhline(0, color="k", lw=0.8)
    if np.max(np.abs([df, dn, ds, dd])) > 200:
        ax.set_yscale("symlog", linthresh=10)
    ax.set_title("Minimal cost perturbation per generator\n" + label, fontsize=10, fontweight="bold")
    ax.set_xlabel("Generator"); ax.set_ylabel(DELTA + " cost vs. factual (%)")
    ax.set_xticks(x); ax.set_xticklabels(["G" + str(g) for g in range(nG)], fontsize=8)
    # legend in the empty upper-left (F8: default placement overlapped the G8 bar)
    ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.95)
    ax.grid(True, alpha=0.3, axis="y"); fig.tight_layout()
    fig.savefig(path); plt.close(fig)


grid = REC["grid"]
label = "IEEE " + str(grid) + "-bus: " + REC["override"]
commitment_pdf(np.array(REC["u_factual"], int), np.array(REC["u_foil"], int), label,
               os.path.join(PAPER, "fig_ncx_" + str(grid) + "_commitment.pdf"))
costchange_pdf(REC["changes"], REC["fuel0"], REC["nload0"], REC["su0"], REC["sd0"], label,
               os.path.join(PAPER, "fig_ncx_" + str(grid) + "_costchange.pdf"))
print("wrote fig_ncx_" + str(grid) + "_commitment.pdf + fig_ncx_" + str(grid) + "_costchange.pdf")
