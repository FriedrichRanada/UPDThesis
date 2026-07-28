#!/usr/bin/env python3
"""
check_label_distribution.py - Phase 2: tune the v2 severity band cuts on REAL
data BEFORE retraining. The teacher is pure numpy, so this is cheap (no GPU).

v2 puts every nutrient on one severity scale and cuts it into four classes with
three thresholds: CUT_ACCEPTABLE < CUT_CAUTION < CUT_BUDGET. This sweeps those
cuts and prints the argmax class prevalence for each, so you can pick a setting
where ALL FOUR classes are populated. Then freeze those cuts and retrain.

Run:
    python check_label_distribution.py --off_path "off_surviving/off_surviving.tsv" --n 50000
"""
import argparse
import numpy as np

import warning_teacher as wt
from train_nutricontext import generate_dataset
from eval_ablation import load_off


def prevalence(off_df, n, seed):
    _, _, _, softs, _, _ = generate_dataset(off_df, n_samples=n, n_perturb=10, seed=seed)
    cls = softs.argmax(axis=1)
    return np.array([(cls == c).mean() for c in range(wt.N_CLASSES)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--off_path', required=True)
    ap.add_argument('--n', type=int, default=50_000)
    ap.add_argument('--seed', type=int, default=99)
    args = ap.parse_args()

    assert getattr(wt, 'TEACHER_VERSION', 1) == 2, \
        "Put the v2 warning_teacher.py in this folder (TEACHER_VERSION=2) first."

    off_df = load_off(args.off_path)

    # (CUT_ACCEPTABLE, CUT_CAUTION, CUT_BUDGET) triples to sweep. Extend freely.
    grid = [
        (0.5, 1.0, 3.0),
        (0.5, 1.0, 4.0),
        (0.5, 1.5, 4.0),
        (1.0, 2.0, 4.0),
        (1.0, 2.0, 5.0),
    ]

    print(f"\n{'ACC':>5} {'CAU':>5} {'BUD':>5} | " +
          " ".join(f"{l:>14}" for l in wt.CLASS_LABELS))
    print("-" * 80)
    for acc, cau, bud in grid:
        wt.CUT_ACCEPTABLE, wt.CUT_CAUTION, wt.CUT_BUDGET = acc, cau, bud
        p = prevalence(off_df, args.n, args.seed)
        print(f"{acc:5.1f} {cau:5.1f} {bud:5.1f} | " +
              " ".join(f"{100*x:13.2f}%" for x in p))

    print("\nPick the row where all four classes are populated and Caution sits "
          "in a usable range (rough target 8-25%). Freeze that "
          "(CUT_ACCEPTABLE, CUT_CAUTION, CUT_BUDGET) in warning_teacher.py, then "
          "retrain. If no row balances well, also try widening the band edges "
          "(MILD_UL_FRAC / WARN_UL_FRAC / MILD_FIT / WARN_FIT).")


if __name__ == '__main__':
    main()
