#!/usr/bin/env python3
"""
tornado_chart.py — contribution ladder from the ablation study CSVs.

Reads the study_<name>.csv files (the same ones the `study` runs wrote) and
produces the tornado: one horizontal bar per component, |ΔQWK| from that
study's baseline, sorted most→least impactful, with paired-seed error bars.
Bars whose paired t-test does not clear significance are hatched and tagged
n.s. (honesty rule §1.6). A separate annotation marks bars that are
significant but negligible in magnitude.

Plug-and-play: pure pandas/matplotlib, no torch, no project imports. Point it
at the folder holding the CSVs (default: current dir).

Run:
    python tornado_chart.py --csv_dir . --out tornado.png
"""
from __future__ import annotations
import argparse, csv, statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# t critical (two-sided, p=.05) by dof — covers 3 and 5 seed designs
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
NEGLIGIBLE = 0.003   # |ΔQWK| below this is flagged "sig. but negligible"


def load_qwk(*paths) -> dict:
    d = defaultdict(dict)
    for p in paths:
        if not Path(p).exists():
            continue
        for r in csv.DictReader(open(p)):
            d[r['group']][int(r['seed'])] = float(r['qwk'])
    return d


def paired(d, arm, base):
    seeds = sorted(set(d.get(arm, {})) & set(d.get(base, {})))
    diffs = [d[arm][s] - d[base][s] for s in seeds]
    if not diffs:
        return None
    m = st.mean(diffs)
    sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / len(diffs) ** 0.5 if sd > 0 else 0.0
    t = abs(m / se) if se > 0 else float('inf')
    sig = t > T_CRIT.get(len(diffs) - 1, 2.0)
    return m, sd, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_dir', default='.')
    ap.add_argument('--out', default='tornado.png')
    ap.add_argument('--gbt_csv', default='gbt_baseline.csv',
                    help='Optional GBT floor; adds a set-net-vs-GBT bar.')
    args = ap.parse_args()
    D = Path(args.csv_dir)

    # aggregation may be split across a 3-seed + 2-seed file; load both if present
    agg = load_qwk(D / 'study_aggregation.csv', D / 'study_aggregation_s012.csv',
                   D / 'study_aggregation_s34.csv')
    per = load_qwk(D / 'study_persona.csv')
    fw  = load_qwk(D / 'study_flagweight.csv')
    sl  = load_qwk(D / 'study_softlabel.csv')
    bw  = load_qwk(D / 'study_bandwidth.csv')

    CANON = 'deepsets_sum' if 'deepsets_sum' in agg else 'deepsets'

    bars = []  # (label, delta, sd, sig)
    def add(label, res):
        if res: bars.append((label, res[0], res[1], res[2]))

    add('Persona conditioning (off)',      paired(per, 'persona_off', 'persona_on'))
    add('Set pooling (naive vs learned)',  paired(agg, 'naive', CANON))
    add('Pooling aggregate (mean+max vs sum+max)', paired(agg, 'deepsets', CANON))
    add('Flag head (off)',                 paired(fw, 'wflag0', 'wflag1'))
    add('Ordinal labels (hard vs soft)',   paired(sl, 'hard', 'soft'))
    add('Soft-label bandwidth (20% vs 5%)',paired(bw, 'bw200', 'bw50'))

    # GBT floor: not seed-paired (separate model), show mean gap as its own bar
    gp = D / args.gbt_csv
    if gp.exists() and CANON in agg:
        gq = st.mean([float(r['qwk']) for r in csv.DictReader(open(gp))])
        cq = st.mean(list(agg[CANON].values()))
        bars.append(('Architecture floor (set-net vs GBT)', gq - cq, 0.0, True))

    bars.sort(key=lambda b: -abs(b[1]))

    labels = [b[0] for b in bars]
    deltas = np.array([b[1] for b in bars])
    sds    = np.array([b[2] for b in bars])
    sigs   = [b[3] for b in bars]
    y = np.arange(len(bars))[::-1]   # largest at top

    fig, ax = plt.subplots(figsize=(9, 0.62 * len(bars) + 1.4))
    for yi, dv, sd, sig, lab in zip(y, deltas, sds, sigs, labels):
        color = '#c0392b' if dv < 0 else '#27ae60'
        ax.barh(yi, dv, height=0.62,
                color=color if sig else 'white',
                edgecolor=color, linewidth=1.6,
                hatch=None if sig else '////',
                xerr=sd if sd > 0 else None,
                error_kw=dict(ecolor='#444', capsize=3, lw=1))
        # annotation: value + significance/magnitude tag
        tag = ''
        if not sig:
            tag = '  n.s.'
        elif abs(dv) < NEGLIGIBLE:
            tag = '  (sig., negligible)'
        xoff = 0.0016 if dv >= 0 else -0.0016
        ax.text(dv + xoff, yi, f'{dv:+.4f}{tag}',
                va='center', ha='left' if dv >= 0 else 'right', fontsize=9)

    ax.axvline(0, color='#222', lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('ΔQWK vs baseline  (paired across seeds)', fontsize=11)
    ax.set_title('Contribution ladder — component impact on ordinal QWK',
                 fontsize=12, pad=12)
    xpad = max(abs(deltas).max() * 0.28, 0.01)
    ax.set_xlim(deltas.min() - xpad - 0.01, deltas.max() + xpad + 0.01)
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(0.99, -0.14, 'hatched = not significant (paired t, p>.05)',
            transform=ax.transAxes, ha='right', fontsize=8, color='#666')
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f"[tornado] wrote {args.out}  ({len(bars)} components)")
    for lab, dv, sd, sig in bars:
        print(f"  {lab:42s} {dv:+.4f} +/-{sd:.4f}  {'SIG' if sig else 'n.s.'}")


if __name__ == '__main__':
    main()
