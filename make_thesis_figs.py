"""
make_thesis_figs.py — PLOT-ONLY producers for thesis figures whose original
scripts need inputs not present here (retrained CSVs) or torch. Reads existing
CSVs / diagnostic text artifacts only; no model, no teacher, no retraining.

Produces (exact savefig names the thesis references):
  fig_qwk_vs_wflag_clean.png   from study_figs/study_flagweight.csv
  study_samplesize.png         from study_figs/study_samplesize.csv
  mc_convergence.png           from mc_convergence/mc_convergence.csv
  fig_caution_confusion.png    from accept_diag_s0 / caution_diag_v2_s0 *.txt
"""
from __future__ import annotations
import csv, re, statistics as st
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def _grp_means(path, col='qwk'):
    d = {}
    for r in csv.DictReader(open(path)):
        d.setdefault(r['group'], []).append(float(r[col]))
    return d


# ── fig_qwk_vs_wflag_clean.png ────────────────────────────────────────────
def qwk_vs_wflag():
    d = _grp_means(ROOT / 'study_figs' / 'study_flagweight.csv')
    order = [('wflag0', 0.0), ('wflag0.25', 0.25), ('wflag0.5', 0.5), ('wflag1', 1.0)]
    xs = [w for _, w in order]
    means = [st.mean(d[g]) for g, _ in order]
    sds = [st.pstdev(d[g]) for g, _ in order]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.axhline(means[0], ls='--', color='#888', lw=1, label=r'$\lambda_f=0$ baseline')
    for g, w in order:
        ax.scatter([w] * len(d[g]), d[g], color='#9ec5e8', s=45, zorder=2)
    ax.errorbar(xs, means, yerr=sds, marker='o', color='#1b6ca8', lw=2, capsize=4,
                zorder=3, label='mean $\\pm$ s.d.')
    ax.set_xlabel('Flag-head loss weight  $\\lambda_f$', fontweight='bold')
    ax.set_ylabel('Ordinal QWK (test)', fontweight='bold')
    ax.set_title('Ordinal QWK vs flag-loss weight (flat: not load-bearing)',
                 fontweight='bold')
    ax.set_ylim(0.96, 0.972)
    ax.grid(alpha=0.25); ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / 'fig_qwk_vs_wflag_clean.png', dpi=300,
                                    bbox_inches='tight'); plt.close(fig)
    print(f"[fig] fig_qwk_vs_wflag_clean.png  QWK={[round(m,4) for m in means]}")


# ── study_samplesize.png ──────────────────────────────────────────────────
def samplesize():
    d = _grp_means(ROOT / 'study_figs' / 'study_samplesize.csv')
    order = [('n50000', '50k'), ('n100000', '100k'), ('n250000', '250k'), ('n500000', '500k')]
    means = [st.mean(d[g]) for g, _ in order]
    sds = [st.pstdev(d[g]) for g, _ in order]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.bar(range(len(order)), means, yerr=sds, capsize=4, color='#3b7dd8', alpha=0.85)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _, l in order])
    ax.set_xlabel('Training-set size', fontweight='bold')
    ax.set_ylabel('Ordinal QWK (test)', fontweight='bold')
    ax.set_title('Learning curve: QWK vs training-set size', fontweight='bold')
    ax.set_ylim(0.93, 0.975)
    for i, m in enumerate(means):
        ax.text(i, m + 0.001, f'{m:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / 'study_samplesize.png', dpi=160,
                                    bbox_inches='tight'); plt.close(fig)
    print(f"[fig] study_samplesize.png  QWK={[round(m,4) for m in means]}")


# ── mc_convergence.png ────────────────────────────────────────────────────
def mc_convergence():
    rows = list(csv.DictReader(open(ROOT / 'mc_convergence' / 'mc_convergence.csv')))
    ns = np.array([float(r['n_perturb']) for r in rows])
    se = np.array([float(r['boundary_se']) for r in rows])
    bf = np.array([float(r['boundary_frac']) for r in rows])
    ref = se[0] * np.sqrt(ns[0] / ns)          # 1/sqrt(n) reference through first point
    fig, ax1 = plt.subplots(figsize=(6.6, 4.2))
    c1 = '#1b6ca8'
    ax1.plot(ns, se, 'o-', color=c1, lw=2, label='boundary-sample SE')
    ax1.plot(ns, ref, '--', color='#888', lw=1.3, label=r'$1/\sqrt{n}$ reference')
    ax1.set_xscale('log'); ax1.set_xlabel('$n_{\\mathrm{perturb}}$ (log scale)')
    ax1.set_ylabel('mean binomial SE (boundary samples)', color=c1)
    ax1.tick_params(axis='y', labelcolor=c1)
    ax2 = ax1.twinx(); c2 = '#b8541b'
    ax2.plot(ns, bf, 's--', color=c2, lw=1.6, label='boundary fraction')
    ax2.set_ylabel('fraction of boundary samples', color=c2)
    ax2.tick_params(axis='y', labelcolor=c2)
    ax1.set_title('Monte Carlo convergence of the soft ordinal label')
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc='upper right', fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / 'mc_convergence.png', dpi=150,
                                    bbox_inches='tight'); plt.close(fig)
    print(f"[fig] mc_convergence.png  SE {se[0]:.3f}->{se[-1]:.3f}")


# ── fig_caution_confusion.png ─────────────────────────────────────────────
def _routing(txt_path):
    """Parse the 'true-X rows are predicted: {...}' dict from a diagnostic txt."""
    t = Path(txt_path).read_text(encoding='utf-8', errors='ignore')
    m = re.search(r"predicted:\s*\{([^}]*)\}", t)
    d = {}
    for k, v in re.findall(r"'([^']+)':\s*([0-9.]+)", m.group(1)):
        d[k] = float(v)
    return d


def caution_confusion():
    labels = ['Slots In', 'Acceptable', 'Caution', 'Budget Breaker']
    acc = _routing(ROOT / 'accept_diag_s0' / 'thin_class_diagnostic.txt')
    cau = _routing(ROOT / 'caution_diag_v2_s0' / 'thin_class_diagnostic.txt')
    M = np.array([[acc.get(l, 0.0) for l in labels],
                  [cau.get(l, 0.0) for l in labels]])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['true Acceptable', 'true Caution'], fontsize=9)
    ax.set_xlabel('predicted'); ax.set_title(
        'Natural-prevalence minority-class confusion (row-normalized)')
    for i in range(2):
        for j in range(4):
            ax.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center',
                    color='white' if M[i, j] > 0.5 else '#222', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(ROOT / 'fig_caution_confusion.png', dpi=160,
                                    bbox_inches='tight'); plt.close(fig)
    print(f"[fig] fig_caution_confusion.png  recall Acc={acc['Acceptable']:.3f} "
          f"Cau={cau['Caution']:.3f}")


if __name__ == '__main__':
    qwk_vs_wflag(); samplesize(); mc_convergence(); caution_confusion()
    print("[fig] done.")
