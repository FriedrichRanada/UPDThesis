#!/usr/bin/env python3
"""
plot_caution_reliability.py — PLOT-ONLY, reads calibration_dump output.
=======================================================================
Renders a SINGLE natural-prevalence reliability panel for the Caution class
(and, optionally, the overall top-label reliability) from calib_reliability.npz.
No torch, no inference — it only reads the dumped curve.

This replaces the earlier caution_calibration.py pre/post-oversampling overlay,
which described a v1 intervention that no longer exists.

Run (after calibration_dump.py):
    python plot_caution_reliability.py --dump calib_dump/calib_reliability.npz
Saves: fig_caution_calibration.png  (project root; the exact name the thesis uses)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

CAUTION_IDX = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', default='calib_dump/calib_reliability.npz')
    ap.add_argument('--out', default='fig_caution_calibration.png')
    a = ap.parse_args()

    d = np.load(a.dump, allow_pickle=True)
    curve = d[f'curve_{CAUTION_IDX}']          # (bins, 3): pred, emp, count
    pred, emp, cnt = curve[:, 0], curve[:, 1], curve[:, 2]
    # support-weighted ACE recomputed from the curve for the caption
    ace = float(np.sum(cnt / cnt.sum() * np.abs(emp - pred)))

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], ls='--', color='#888', lw=1, label='perfect calibration')
    ax.plot(pred, emp, '-o', color='#1b6ca8', lw=1.8, label='model')
    for x, y, n in zip(pred, emp, cnt):
        ax.annotate(f'{int(n)}', (x, y), fontsize=6, ha='center', va='bottom',
                    color='#555')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(r'predicted $P(\mathrm{Caution})$')
    ax.set_ylabel(r'empirical frequency of true Caution')
    ax.set_title(f'Caution-class reliability (natural prevalence)\nACE = {ace:.3f}')
    ax.grid(alpha=0.25)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=160, bbox_inches='tight')
    print(f'[plot] wrote {a.out}  (Caution ACE = {ace:.3f})')


if __name__ == '__main__':
    main()
