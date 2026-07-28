#!/usr/bin/env python3
"""
calibration_plot.py — reliability diagram + ECE for the NutriContext ordinal head.

QWK tells you the predictions are *rank-correct*; calibration tells you whether
the predicted soft probabilities can be *trusted as probabilities* — i.e. when
the model says "70% Budget Breaker", does that class actually occur ~70% of the
time? That's the question this figure answers, and it's the one not already
covered by the study pipeline.

It re-evaluates EXISTING checkpoints on the cached eval set (no retraining):
  * Top-label reliability: confidence (max prob) vs accuracy, binned, with the
    Expected Calibration Error (ECE) in the title.
  * Per-class reliability: one-vs-rest predicted P(class) vs empirical rate.

Predictions are pooled across the seeds of the chosen group for smoother bins.

Usage
-----
  python calibration_plot.py                       # group=persona_on, manifest.json
  python calibration_plot.py --group soft
  python calibration_plot.py --manifest manifest.json --group wflag1 --out_dir study_figs
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Reuse the exact eval machinery so predictions match the study numbers.
from eval_ablation import collect_predictions, build_eval_set, _resolve_device
from train_nutricontext import load_model
from warning_teacher import CLASS_LABELS, N_CLASSES


def _seed_group(label: str) -> str:
    """'persona_on_s2' -> 'persona_on' (strip trailing _s<digit>)."""
    return re.sub(r'_s\d+$', '', label)


def gather_predictions(paths, eval_set, device, batch):
    """Pool exp(ordinal_logp) and true argmax across the given checkpoints."""
    probs, trues = [], []
    loader = eval_set.loader(batch)
    for lbl, p in paths:
        model = load_model(str(p), device_str=str(device))
        _, op, _, st = collect_predictions(model, loader, device)
        probs.append(np.exp(op))               # log-probs -> probs
        trues.append(st.argmax(axis=1))        # teacher soft -> hard class
        print(f"[calib] collected {lbl}  ({len(st):,} rows)")
    return np.concatenate(probs), np.concatenate(trues)


def reliability_top(probs, trues, n_bins=10):
    """Top-label confidence vs accuracy. Returns bin centers, conf, acc, counts, ECE."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == trues).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    centers, mconf, macc, counts = [], [], [], []
    ece, N = 0.0, len(conf)
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        c, a, n = conf[m].mean(), correct[m].mean(), int(m.sum())
        centers.append((edges[b] + edges[b + 1]) / 2)
        mconf.append(c); macc.append(a); counts.append(n)
        ece += (n / N) * abs(a - c)
    return (np.array(centers), np.array(mconf), np.array(macc),
            np.array(counts), ece)


def reliability_per_class(probs, trues, n_bins=10):
    """One-vs-rest: for each class, predicted P(c) vs empirical rate."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = {}
    for c in range(N_CLASSES):
        pc = probs[:, c]
        yc = (trues == c).astype(float)
        idx = np.clip(np.digitize(pc, edges) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() < 10:                   # skip near-empty bins
                continue
            xs.append(pc[m].mean()); ys.append(yc[m].mean())
        out[c] = (np.array(xs), np.array(ys))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='manifest.json')
    ap.add_argument('--group', default='all',
                    help="Group to calibrate (e.g. persona_on). Use 'all' for the full batch.")
    # Safe defaults permanently locked in
    ap.add_argument('--eval_cache', default='flaghead_evalset.npz') 
    ap.add_argument('--out_dir', default='study_ckpts/figures')     
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--n_bins', type=int, default=10)
    args = ap.parse_args()

    device = _resolve_device(args.device)
    man = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    
    # Load the 30k eval cache EXACTLY ONCE
    if not Path(args.eval_cache).exists():
        raise SystemExit(f"Eval cache not found: {args.eval_cache} (Run eval pipeline first).")
    eval_set = build_eval_set(None, cache_path=args.eval_cache)  # type: ignore[arg-type]
    
    # Determine target groups
    all_groups = sorted({_seed_group(m['label']) for m in man})
    targets = all_groups if args.group == 'all' else [args.group]
    
    if args.group != 'all' and args.group not in all_groups:
        raise SystemExit(f"No checkpoints for group '{args.group}'. Available: {all_groups}")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Rip through all targets in one execution
    for current_group in targets:
        pairs = [(m['label'], m['path']) for m in man if _seed_group(m['label']) == current_group]
        if not pairs: continue
        
        probs, trues = gather_predictions(pairs, eval_set, device, args.batch)
        centers, mconf, macc, counts, ece = reliability_top(probs, trues, args.n_bins)
        per_class = reliability_per_class(probs, trues, args.n_bins)

        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.6))

        # ── Left: top-label reliability ──────────────────────────────────────────
        axL.plot([0, 1], [0, 1], ls='--', color='#888', lw=1, label='perfect')
        axL.plot(mconf, macc, '-o', color='#1b6ca8', lw=2, label='model')
        for x, a, n in zip(mconf, macc, counts):
            axL.annotate(f'{n}', (x, a), fontsize=6, ha='center', va='bottom', color='#555')
        axL.set_xlim(0, 1); axL.set_ylim(0, 1)
        axL.set_xlabel('Predicted confidence (max prob)')
        axL.set_ylabel('Empirical accuracy')
        
        # Enforce formatting requirement
        axL.set_title(f"Top-label reliability — '{current_group}'\nECE = {ece:.4f} (Weighted F1 Pipeline)")
        axL.grid(alpha=0.25)
        axL.legend(loc='lower right', fontsize=8)

        # ── Right: per-class reliability ─────────────────────────────────────────
        axR.plot([0, 1], [0, 1], ls='--', color='#888', lw=1)
        cmap = plt.get_cmap('viridis')
        for c in range(N_CLASSES):
            xs, ys = per_class[c]
            if len(xs) == 0: continue
            axR.plot(xs, ys, '-o', ms=4, color=cmap(c / max(1, N_CLASSES - 1)), label=CLASS_LABELS[c])
        axR.set_xlim(0, 1); axR.set_ylim(0, 1)
        axR.set_xlabel('Predicted P(class)')
        axR.set_ylabel('Empirical frequency')
        
        # Enforce formatting requirement
        axR.set_title('Per-class reliability - Weighted F1 Score')
        axR.grid(alpha=0.25)
        axR.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, borderaxespad=0.)

        # Prevent legend clipping
        fig.tight_layout(rect=[0, 0, 0.85, 1])
        out = out_dir / f'fig_calibration_{current_group}.png'
        fig.savefig(out, dpi=160, bbox_inches='tight')
        plt.close(fig)
        
        print(f"[calib] {current_group}: ECE = {ece:.4f}  ({len(trues):,} pooled samples) → {out}")


if __name__ == '__main__':
    main()
