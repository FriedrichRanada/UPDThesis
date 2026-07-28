"""
recommender/summarize_grid.py — one table from the lam/mu policy-eval grid.
=========================================================================
Reads recommender/pol_eval_l{lam}_m{mu}.csv (written by eval_policy --out) and
prints a single table: sev/class reduction vs the ranker top-1, mean snap dist,
%beats, %same-food. The defense slide for the null: if sev-delta ~0 across the
whole grid, "filtering suffices" holds over all hyperparameters, not one cell.
"""
from __future__ import annotations
import argparse
import csv
import glob
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAT = re.compile(r'pol_eval_l([0-9.]+)_m([0-9.]+)\.csv$')


def _load(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in rows], dtype=np.float64)
    return dict(
        n=len(rows),
        dsev=float((col('ranker_sev') - col('policy_sev')).mean()),
        dclass=float((col('ranker_class') - col('policy_class')).mean()),
        snap=float(col('snap_dist').mean()),
        beats=float((col('ranker_sev') > col('policy_sev')).mean()),
        same=float(col('same_as_ranker').mean()),
    )


def summarize(pattern=None, out_csv=None):
    pattern = pattern or str(HERE / 'pol_eval_l*_m*.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"no files matched {pattern}"); return
    recs = []
    for p in files:
        m = PAT.search(Path(p).name)
        if not m:
            continue
        lam, mu = float(m.group(1)), float(m.group(2))
        r = _load(p); r['lam'], r['mu'] = lam, mu
        recs.append(r)
    recs.sort(key=lambda r: (r['lam'], r['mu']))

    hdr = f"{'lam':>4} {'mu':>5} {'n':>4} {'dSEV_rank':>10} {'dCLS_rank':>10} " \
          f"{'snap':>7} {'%beats':>7} {'%same':>7}"
    print("\n=== POLICY λ/μ GRID vs RANKER top-1 (teacher-scored, compliant) ===")
    print(hdr); print("-" * len(hdr))
    for r in recs:
        print(f"{r['lam']:>4} {r['mu']:>5} {r['n']:>4} {r['dsev']:>+10.3f} "
              f"{r['dclass']:>+10.3f} {r['snap']:>7.2f} {r['beats']:>6.1%} {r['same']:>6.1%}")
    dsev = np.array([r['dsev'] for r in recs])
    print("-" * len(hdr))
    print(f"sev-delta vs ranker: min {dsev.min():+.3f}  max {dsev.max():+.3f}  "
          f"mean {dsev.mean():+.3f}")
    verdict = ("NULL HOLDS ACROSS GRID — filtering suffices at this pool density"
               if dsev.max() <= 0.05 else
               "SOME CELL BEATS RANKER — inspect max-dSEV cell")
    print(f"VERDICT: {verdict}")

    if out_csv:
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['lam', 'mu', 'n', 'dsev', 'dclass',
                                              'snap', 'beats', 'same'])
            w.writeheader()
            for r in recs:
                w.writerow({k: r[k] for k in w.fieldnames})
        print(f"summary CSV -> {out_csv}")
    return recs


def main():
    ap = argparse.ArgumentParser(description="Summarize the policy λ/μ grid.")
    ap.add_argument('--glob', dest='pattern', default=None)
    ap.add_argument('--out', dest='out_csv', default=str(HERE / 'grid_summary.csv'))
    a = ap.parse_args()
    summarize(a.pattern, a.out_csv)


if __name__ == '__main__':
    main()
