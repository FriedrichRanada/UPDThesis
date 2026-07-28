#!/usr/bin/env python3
"""
mc_convergence.py — how trustworthy are the Monte-Carlo soft labels?

WHAT THIS ANSWERS
-----------------
The soft label is an MC estimate of E[class = c] under ±perturb_frac jitter on
the PDRI thresholds — Monte-Carlo marginalization over threshold uncertainty
(Rubinstein & Kroese; sensitivity analysis, Saltelli et al.), used as a
distillation target (Hinton et al. 2015). Any MC estimate must report its
standard error. Each class probability is a binomial proportion over n_perturb
draws, so its analytic SE is sqrt(p(1-p)/n_perturb). This script sweeps
n_perturb and reports:

  (1) mean binomial SE of the soft targets  → the convergence curve (∝ 1/sqrt n)
  (2) quantization grain (values snap to k/n; at n=5 only 0,.2,.4,.6,.8,1)
  (3) boundary-sample fraction & mean confidence → how many samples sit near a
      decision boundary (those are the ones the SE actually matters for)

It settles both your splits at once: TRAIN labels (n_perturb=10) and EVAL
labels (eval_perturb=5). No model, no GPU — pure teacher over OFF.

Run:
    python mc_convergence.py --off "off_surviving\\off_surviving.tsv" \\
        --levels 5 10 20 50 100 --n_samples 20000 --out mc_convergence
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# real project machinery (present in your repo at runtime)
from train_nutricontext import generate_dataset
from eval_ablation import load_off
from warning_teacher import N_CLASSES


def binomial_se(soft: np.ndarray, n: int) -> np.ndarray:
    """Per-sample mean over classes of sqrt(p(1-p)/n).  soft: (N, K)."""
    p = np.clip(soft, 0.0, 1.0)
    se = np.sqrt(p * (1.0 - p) / max(n, 1))      # (N, K)
    return se.mean(axis=1)                        # (N,)


def boundary_mask(soft: np.ndarray, thresh: float = 0.8) -> np.ndarray:
    """A sample is 'near a boundary' if no class dominates (max prob < thresh)."""
    return soft.max(axis=1) < thresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--off', required=True)
    ap.add_argument('--levels', type=int, nargs='+', default=[5, 10, 20, 50, 100])
    ap.add_argument('--n_samples', type=int, default=20_000)
    ap.add_argument('--perturb_frac', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=2024)
    ap.add_argument('--se_target', type=float, default=0.05,
                    help='Report the smallest n whose mean boundary-SE <= this.')
    ap.add_argument('--out', default='mc_convergence')
    args = ap.parse_args()
    for s in (__import__('sys').stdout, __import__('sys').stderr):
        try: s.reconfigure(encoding='utf-8', errors='replace')
        except Exception: pass

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"[mc] loading OFF: {args.off}")
    off_df = load_off(args.off)

    levels = sorted(set(args.levels))
    rows, prev_mean = [], None
    print(f"[mc] sweeping n_perturb {levels} on {args.n_samples:,} samples "
          f"(frac=±{args.perturb_frac:.0%}) …")
    for n in levels:
        # fixed seed per level → same triple *distribution*; n only changes the MC.
        _, _, _, soft, _, _ = generate_dataset(
            off_df, n_samples=args.n_samples, n_perturb=n,
            seed=args.seed, perturb_frac=args.perturb_frac)
        soft = np.asarray(soft, dtype=np.float64)
        bmask = boundary_mask(soft)
        se_all = binomial_se(soft, n)
        se_bnd = se_all[bmask].mean() if bmask.any() else 0.0
        mean_soft = soft.mean(axis=0)                       # (K,) aggregate
        drift = (np.abs(mean_soft - prev_mean).sum()
                 if prev_mean is not None else np.nan)      # L1 vs previous n
        prev_mean = mean_soft
        row = dict(
            n_perturb=n,
            mean_se=float(se_all.mean()),
            boundary_se=float(se_bnd),
            boundary_frac=float(bmask.mean()),
            mean_confidence=float(soft.max(axis=1).mean()),
            grain=round(1.0 / n, 4),                         # quantization step
            agg_drift_L1=float(drift),
        )
        rows.append(row)
        print(f"  n={n:3d} | meanSE={row['mean_se']:.4f}  boundarySE={row['boundary_se']:.4f}"
              f"  boundary%={row['boundary_frac']*100:4.1f}  grain={row['grain']:.3f}"
              f"  drift_L1={row['agg_drift_L1'] if not np.isnan(drift) else float('nan'):.4f}")

    # CSV
    with open(out / 'mc_convergence.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # recommendation
    ok = [r['n_perturb'] for r in rows if r['boundary_se'] <= args.se_target]
    rec = min(ok) if ok else None

    # ── figure: SE convergence (∝ 1/√n) + boundary fraction ──
    ns = [r['n_perturb'] for r in rows]
    se = [r['boundary_se'] for r in rows]
    bf = [r['boundary_frac'] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    c1 = '#2c3e50'
    ax1.plot(ns, se, 'o-', color=c1, lw=2, label='boundary-sample SE')
    ref = se[0] * np.sqrt(ns[0]) / np.sqrt(ns)            # 1/√n guide through 1st point
    ax1.plot(ns, ref, '--', color='#888', lw=1.3, label='1/√n reference')
    ax1.set_xscale('log'); ax1.set_xlabel('n_perturb (log)')
    ax1.set_ylabel('mean binomial SE (boundary samples)', color=c1)
    ax1.tick_params(axis='y', labelcolor=c1)
    ax1.set_xticks(ns); ax1.set_xticklabels(ns)
    ax1.axhline(args.se_target, color='#27ae60', ls=':', lw=1.2)
    ax1.annotate(f'SE target {args.se_target}', (ns[-1], args.se_target),
                 textcoords='offset points', xytext=(-8, 5), fontsize=8,
                 color='#27ae60', ha='right')
    for x in (5, 10):
        if x in ns:
            ax1.axvline(x, color='#c0392b', ls='-', lw=0.8, alpha=0.35)
    ax2 = ax1.twinx(); c2 = '#c0392b'
    ax2.plot(ns, bf, 's--', color=c2, lw=1.6, label='boundary fraction')
    ax2.set_ylabel('fraction of boundary samples', color=c2)
    ax2.tick_params(axis='y', labelcolor=c2)
    l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc='upper right', fontsize=9, frameon=False)
    ttl = 'MC soft-label convergence'
    ttl += f'  (SE≤{args.se_target} at n≥{rec})' if rec else '  (SE target not reached)'
    ax1.set_title(ttl, fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'mc_convergence.png', dpi=150, bbox_inches='tight')

    print(f"\n[mc] wrote {out/'mc_convergence.csv'} and {out/'mc_convergence.png'}")
    if rec:
        print(f"[mc] boundary SE hits {args.se_target} at n_perturb = {rec}.")
    print(f"[mc] TRAIN uses n=10 (SE≈{next(r['boundary_se'] for r in rows if r['n_perturb']==10):.3f} "
          f"if present); EVAL uses n=5 "
          f"(SE≈{next((r['boundary_se'] for r in rows if r['n_perturb']==5), float('nan')):.3f}). "
          f"Report these as the label-noise floor for each split.")


if __name__ == '__main__':
    main()
