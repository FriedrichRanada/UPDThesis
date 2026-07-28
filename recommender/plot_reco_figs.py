"""
plot_reco_figs.py — thesis figures for the recommender chapter.
================================================================
PLOT-ONLY. Reads the existing recommender result CSVs and renders three figures.
It performs NO re-evaluation, NO model runs, NO pipeline execution: every number
comes straight from a CSV already on disk (or, for the food-to-food NN distance,
the single locked value from THESIS_WRITEUP_BRIEF.md, annotated as such).

Inputs (existing):
  reco_ranker_eval.csv   — per-context ranker eval (n_compliant, already_breached,
                           rec_sev, med_sev, pick_sev, ...)
  grid_summary.csv       — lam, mu, dsev over the policy grid
  reco_policy_eval.csv    — per-context policy eval (snap_dist, policy/ranker sev)

Outputs (savefig basenames referenced by the thesis):
  reco_compliant_split.png
  reco_lambda_mu_grid.png
  reco_offmanifold.png
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent            # save next to the other thesis PNGs (project root)

FOOD_NN_DIST = 1.38          # LOCKED value (food-to-food nearest neighbour, log1p space)


def _rows(name):
    with open(HERE / name, newline="") as f:
        return list(csv.DictReader(f))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def fig_compliant_split():
    r = _rows("reco_ranker_eval.csv")
    n = len(r)
    comp = [x for x in r if x["n_compliant"] and int(x["n_compliant"]) > 0]
    n_comp = len(comp)
    n_fall = n - n_comp
    # fallback = already-breached; would-breach among fallback should be 0
    d_med = np.mean([_f(x["rec_sev"]) - _f(x["med_sev"]) for x in comp])
    d_pick = np.mean([_f(x["rec_sev"]) - _f(x["pick_sev"]) for x in comp])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9, 3.8))

    axL.bar(["compliant", "fallback\n(already-breached)"],
            [n_comp / n * 100, n_fall / n * 100],
            color=["#1b6ca8", "#b8541b"], alpha=0.9)
    axL.set_ylabel("share of contexts (%)")
    axL.set_title(f"Compliant vs fallback  (n={n})")
    for i, v in enumerate([n_comp / n * 100, n_fall / n * 100]):
        axL.text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    axL.set_ylim(0, 70)

    axR.bar(["vs median pick", "vs sampled pick"], [d_med, d_pick],
            color="#1b6ca8", alpha=0.9)
    axR.axhline(0, color="#444", lw=1)
    axR.set_ylabel(r"$\Delta$ severity (ranker $-$ baseline)")
    axR.set_title("Severity reduction on compliant days")
    for i, v in enumerate([d_med, d_pick]):
        axR.text(i, v - 0.06, f"{v:+.3f}", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "reco_compliant_split.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[reco] reco_compliant_split.png  compliant={n_comp/n:.3f} "
          f"dmed={d_med:.3f} dpick={d_pick:.3f}")


def fig_lambda_mu_grid():
    r = _rows("grid_summary.csv")
    lams = sorted({_f(x["lam"]) for x in r})
    mus = sorted({_f(x["mu"]) for x in r})
    Z = np.full((len(mus), len(lams)), np.nan)
    for x in r:
        i = mus.index(_f(x["mu"]))
        j = lams.index(_f(x["lam"]))
        Z[i, j] = _f(x["dsev"])

    fig, ax = plt.subplots(figsize=(6, 4))
    vmax = np.nanmax(np.abs(Z))
    im = ax.imshow(Z, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto",
                   origin="lower")
    ax.set_xticks(range(len(lams)), [f"{v:g}" for v in lams])
    ax.set_yticks(range(len(mus)), [f"{v:g}" for v in mus])
    ax.set_xlabel(r"$\lambda$ (gap weight)")
    ax.set_ylabel(r"$\mu$ (limit penalty)")
    ax.set_title(r"Policy $-$ ranker severity ($\Delta$SEV) over the grid")
    for i in range(len(mus)):
        for j in range(len(lams)):
            ax.text(j, i, f"{Z[i, j]:+.3f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\Delta$SEV  (negative = policy better)")
    fig.tight_layout()
    fig.savefig(OUT / "reco_lambda_mu_grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[reco] reco_lambda_mu_grid.png  dsev range "
          f"[{np.nanmin(Z):+.3f}, {np.nanmax(Z):+.3f}]")


def fig_offmanifold():
    r = _rows("reco_policy_eval.csv")
    sd = np.array([_f(x["snap_dist"]) for x in r])
    sd = sd[~np.isnan(sd)]
    mean_sd = sd.mean()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(sd, bins=30, color="#1b6ca8", alpha=0.8,
            label="proposal$\\to$snap distance")
    ax.axvline(mean_sd, color="#b8541b", lw=2,
               label=f"mean = {mean_sd:.2f}")
    ax.axvline(FOOD_NN_DIST, color="#2a8a3e", lw=2, ls="--",
               label=f"food$\\to$food NN = {FOOD_NN_DIST:.2f} (locked)")
    ax.annotate(f"$\\approx${mean_sd/FOOD_NN_DIST:.1f}$\\times$ off-manifold",
                xy=(mean_sd, 0), xytext=(mean_sd + 1.2, ax.get_ylim()[1] * 0.7),
                fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#444"))
    ax.set_xlabel(r"distance in $\log(1+x)$ nutrient space")
    ax.set_ylabel("contexts")
    ax.set_title("Policy proposals fall off the realizable food manifold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "reco_offmanifold.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[reco] reco_offmanifold.png  mean_snap={mean_sd:.3f} "
          f"ratio={mean_sd/FOOD_NN_DIST:.2f}x")


if __name__ == "__main__":
    fig_compliant_split()
    fig_lambda_mu_grid()
    fig_offmanifold()
    print("[reco] done — 3 figures written to project root.")
