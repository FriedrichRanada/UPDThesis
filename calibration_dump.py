#!/usr/bin/env python3
"""
calibration_dump.py — INFERENCE-ONLY calibration dump for the deployment model.
================================================================================
Answers Objective 3 ("calibration error for its probability estimates") with a
COMPLETE calibration picture, in a single forward pass over a natural-prevalence
pool. It does NO training and NO re-fitting: it loads the frozen canonical
checkpoint (deepsets_sum + persona-on), runs one pass, and writes numbers to disk.
Everything downstream (figures) is then plot-from-file.

Run (on a machine with torch):
    python calibration_dump.py \
        --ckpt nutricontext_headline_v2.pt \
        --off  off_surviving/off_surviving.tsv \
        --n 30000 --n_perturb 10 --seed 20240701 \
        --out_dir calib_dump

Writes (into --out_dir):
    calib_summary.csv     overall ECE + per-class ACE (binned) + per-class
                          mass-level ACE + predicted-vs-true prevalence, 4 classes
    calib_reliability.npz top-label reliability curve (conf, acc, counts) and
                          per-class reliability curves (pred, emp, counts) — for
                          plot_caution_reliability.py and any calibration figure
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

# Reuse the EXACT reliability definitions already used elsewhere in the repo,
# so the dumped ECE/ACE match calibration_plot.py and the thin-class diagnostic.
from calibration_plot import reliability_top          # top-label conf vs acc + ECE
from train_nutricontext import generate_dataset, load_model
from eval_ablation import load_off, EvalSet, collect_predictions
from nutricontext_model import NutriContextDataset

CLASS_LABELS = ['Slots In', 'Acceptable', 'Caution', 'Budget Breaker']


def per_class_reliability(probs, trues, c, n_bins=10):
    """Reliability of P(class=c): bin by predicted P(c); return per-bin
    (mean predicted, empirical frequency of true==c, count) and the binned ACE
    (support-weighted |emp - pred|)."""
    pc = probs[:, c]
    tgt = (trues == c).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(pc, edges) - 1, 0, n_bins - 1)
    rows, ace, N = [], 0.0, len(pc)
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        pred, emp, n = pc[m].mean(), tgt[m].mean(), int(m.sum())
        rows.append((pred, emp, n))
        ace += (n / N) * abs(emp - pred)
    mass_ace = float(np.mean(np.abs(pc - tgt)))
    return np.array(rows, dtype=float), float(ace), mass_ace


@__import__('torch').no_grad()
def predict(model, pool, device, batch=512):
    ds = EvalSet(
        dataset=NutriContextDataset(pool['logs'], pool['news'], pool['flags'],
                                    pool['softs'], pool['pcat'], pool['pcont']),
        persona_cat=pool['pcat'])
    _, op, _, st = collect_predictions(model, ds.loader(batch), device)
    return op, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='nutricontext_headline_v2.pt')
    ap.add_argument('--off', default='off_surviving/off_surviving.tsv')
    ap.add_argument('--n', type=int, default=30000)
    ap.add_argument('--n_perturb', type=int, default=10)
    ap.add_argument('--seed', type=int, default=20240701)
    ap.add_argument('--n_bins', type=int, default=10)
    ap.add_argument('--device', default='auto',
                    help="'auto' (default), 'cpu', or 'cuda'")
    ap.add_argument('--out_dir', default='calib_dump')
    a = ap.parse_args()

    import torch
    if a.device == 'auto':
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[calib] device = {a.device}")

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    off = load_off(a.off)

    print(f"[calib] building natural-prevalence pool: n={a.n:,}, n_perturb={a.n_perturb}")
    logs, news, flags, softs, pcat, pcont = generate_dataset(
        off, n_samples=a.n, n_perturb=a.n_perturb, seed=a.seed)
    pool = dict(logs=logs, news=news, flags=flags, softs=softs, pcat=pcat, pcont=pcont)

    model = load_model(a.ckpt, device_str=a.device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    op, st = predict(model, pool, a.device)     # op = log-softmax, st = soft true
    probs = np.exp(op)
    trues = st.argmax(1)

    # overall top-label reliability + ECE
    centers, mconf, macc, counts, ece = reliability_top(probs, trues, a.n_bins)

    # per-class reliability + ACE
    rows = [('__overall__', ece, ece, np.nan, np.nan)]
    per_class_curves = {}
    for c, name in enumerate(CLASS_LABELS):
        curve, ace_bin, ace_mass = per_class_reliability(probs, trues, c, a.n_bins)
        pred_prev = float((probs.argmax(1) == c).mean())
        true_prev = float((trues == c).mean())
        rows.append((name, ace_bin, ace_mass, pred_prev, true_prev))
        per_class_curves[f'curve_{c}'] = curve
        print(f"[calib] {name:15s} ACE(bin)={ace_bin:.4f} ACE(mass)={ace_mass:.4f} "
              f"pred_prev={pred_prev*100:.2f}% true_prev={true_prev*100:.2f}%")
    print(f"[calib] OVERALL ECE = {ece:.4f}")

    import csv
    with open(out / 'calib_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'ace_binned', 'ace_mass', 'pred_prev', 'true_prev'])
        for r in rows:
            w.writerow(r)

    np.savez(out / 'calib_reliability.npz',
             top_conf=mconf, top_acc=macc, top_counts=counts, ece=ece,
             class_labels=np.array(CLASS_LABELS), **per_class_curves)
    print(f"[calib] wrote {out/'calib_summary.csv'} and {out/'calib_reliability.npz'}")


if __name__ == '__main__':
    main()
