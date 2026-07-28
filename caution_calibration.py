#!/usr/bin/env python3
"""
caution_calibration.py — reliability diagram for P(Caution), pre vs post.

The confusion plot proves the balanced model picks Caution more often. This one
proves the model also places *calibrated probability mass* on Caution — i.e. it
isn't just argmaxing harder, it's reasoning about the class correctly.

Uses the cached caution_present_eval.npz slices from each diagnostic run, where
each row carries some Caution mass (soft[:, 2] >= tau). For each model we bin
predicted P(Caution) into 10 bins and plot bin-mean predicted vs bin-mean true
mass. Perfect calibration is the y=x diagonal.

Matches the binning used by caution_diagnostic.py exactly, so the numbers in the
plot reconcile with the abs_calib_err values in caution_diagnostic.txt.

Output: fig_caution_calibration.png (3 panels: pre, post, overlay).

Run:
  python caution_calibration.py
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nutricontext_model import NutriContextDataset
from train_nutricontext import load_model
from eval_ablation import EvalSet, collect_predictions

CAUTION_IDX = 2
N_BINS = 10


def _load_slice(npz_path: Path) -> dict:
    blob = np.load(npz_path, allow_pickle=True)
    return {
        'logs': list(blob['logs']),
        'news': blob['news'], 'flags': blob['flags'], 'softs': blob['softs'],
        'pcat': blob['pcat'], 'pcont': blob['pcont'],
    }


def _predict(model, slc: dict, device, batch=512) -> tuple[np.ndarray, np.ndarray]:
    ds = EvalSet(
        dataset=NutriContextDataset(
            slc['logs'], slc['news'], slc['flags'], slc['softs'],
            slc['pcat'], slc['pcont'],
        ),
        persona_cat=slc['pcat'],
    )
    _, op, _, st = collect_predictions(model, ds.loader(batch), device)
    return op, st


def _binned(p_pred: np.ndarray, p_true: np.ndarray, n_bins: int = N_BINS):
    """Match caution_diagnostic.calibration() binning exactly."""
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(p_pred, edges) - 1, 0, n_bins - 1)
    bx, by, bn = [], [], []
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            bx.append(float(p_pred[sel].mean()))
            by.append(float(p_true[sel].mean()))
            bn.append(int(sel.sum()))
    return np.array(bx), np.array(by), np.array(bn)


def _gather(ckpts: list[Path], npzs: list[Path], device) -> dict:
    """Pool predictions across seeds (same slice content per cached run, but each
    seed's checkpoint produces its own P(Caution)). Returns pooled arrays plus
    binned aggregates."""
    p_pred_all, p_true_all = [], []
    per_seed_ace = []
    for ck, nz in zip(ckpts, npzs):
        if not ck.exists():
            print(f"[caution_cal] WARNING: missing checkpoint {ck} — skipping")
            continue
        if not nz.exists():
            print(f"[caution_cal] WARNING: missing npz {nz} — skipping")
            continue
        print(f"[caution_cal]   {ck.name}  ⟵  {nz.parent.name}/{nz.name}")
        model = load_model(str(ck), device_str=str(device)); model.eval()
        slc = _load_slice(nz)
        op, st = _predict(model, slc, device)
        p_pred = np.exp(op[:, CAUTION_IDX])   # log-softmax → prob
        p_true = st[:, CAUTION_IDX]
        p_pred_all.append(p_pred); p_true_all.append(p_true)
        per_seed_ace.append(float(np.mean(np.abs(p_pred - p_true))))
    if not p_pred_all:
        raise SystemExit("No valid checkpoint/npz pairs found.")
    p_pred = np.concatenate(p_pred_all)
    p_true = np.concatenate(p_true_all)
    bx, by, bn = _binned(p_pred, p_true)
    return {
        'p_pred': p_pred, 'p_true': p_true,
        'bx': bx, 'by': by, 'bn': bn,
        'mean_pred': float(p_pred.mean()),
        'mean_true': float(p_true.mean()),
        'ace_pooled': float(np.mean(np.abs(p_pred - p_true))),
        'ace_per_seed': per_seed_ace,
    }


def _draw_reliability(ax, d: dict, title: str, color: str):
    # Perfect-calibration diagonal
    ax.plot([0, 1], [0, 1], ls='--', color='#888', lw=1, label='perfect calibration')
    # Bin sizes drive marker area
    sizes = np.clip(d['bn'] * 2.0, 30, 400)
    ax.scatter(d['bx'], d['by'], s=sizes, color=color, alpha=0.7,
               edgecolor='black', linewidth=0.6, zorder=3, label='binned (size ∝ n)')
    ax.plot(d['bx'], d['by'], color=color, lw=1.4, alpha=0.6, zorder=2)
    # Mean reference lines
    ax.axhline(d['mean_true'], ls=':', color='#444', lw=0.8)
    ax.axvline(d['mean_pred'], ls=':', color='#444', lw=0.8)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('predicted  P(Caution)', fontsize=10)
    ax.set_ylabel('true (teacher)  P(Caution)', fontsize=10)
    ax.set_title(
        f"{title}\nACE = {d['ace_pooled']:.3f}   "
        f"mean pred = {d['mean_pred']:.3f}   mean true = {d['mean_true']:.3f}",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc='upper left')
    ax.set_aspect('equal', adjustable='box')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_dir', default='study_ckpts/persona')
    ap.add_argument('--pre_npz_dir_pattern',
                    default='caution_diag_baseline_s{seed}')
    ap.add_argument('--post_npz_dir_pattern',
                    default='caution_diag_balanced_s{seed}')
    ap.add_argument('--pre_ckpt_pattern',
                    default='persona__persona_on_s{seed}.pt')
    ap.add_argument('--post_ckpt_pattern',
                    default='persona__balanced_s{seed}.pt')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--npz_name', default='caution_present_eval.npz')
    ap.add_argument('--out_dir', default='flaghead_figs')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    pre_ckpts  = [ckpt_dir / args.pre_ckpt_pattern.format(seed=s)  for s in args.seeds]
    post_ckpts = [ckpt_dir / args.post_ckpt_pattern.format(seed=s) for s in args.seeds]
    pre_npzs   = [Path(args.pre_npz_dir_pattern.format(seed=s))  / args.npz_name
                  for s in args.seeds]
    post_npzs  = [Path(args.post_npz_dir_pattern.format(seed=s)) / args.npz_name
                  for s in args.seeds]

    print("[caution_cal] PRE  (persona_on):")
    pre  = _gather(pre_ckpts,  pre_npzs,  device)
    print("[caution_cal] POST (balanced):")
    post = _gather(post_ckpts, post_npzs, device)

    # ── three-panel figure: pre, post, overlay ───────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))
    _draw_reliability(axes[0], pre,  'Pre-intervention (persona_on)', '#b8541b')
    _draw_reliability(axes[1], post, 'Post-intervention (balanced)',  '#1b6ca8')

    # Overlay panel
    ax = axes[2]
    ax.plot([0, 1], [0, 1], ls='--', color='#888', lw=1, label='perfect')
    ax.plot(pre['bx'],  pre['by'],  marker='o', color='#b8541b', lw=1.6,
            label=f"pre  (ACE={pre['ace_pooled']:.3f})")
    ax.plot(post['bx'], post['by'], marker='s', color='#1b6ca8', lw=1.6,
            label=f"post (ACE={post['ace_pooled']:.3f})")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('predicted  P(Caution)', fontsize=10)
    ax.set_ylabel('true (teacher)  P(Caution)', fontsize=10)
    ax.set_title('Overlay  (lower ACE = better calibration)', fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_aspect('equal', adjustable='box')

    fig.suptitle(
        'Caution-class calibration on Caution-present slice  '
        '(rows with teacher P(Caution) ≥ 0.20, seed-pooled)',
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / 'fig_caution_calibration.png'
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"[caution_cal] figure → {out_path}")

    # ── numerical summary (matches caution_diagnostic.txt format) ─────────
    print("\n--- Calibration summary (seed-pooled) ---")
    print(f"  PRE   ACE = {pre['ace_pooled']:.3f}  | per-seed = "
          f"{['{:.3f}'.format(v) for v in pre['ace_per_seed']]}")
    print(f"  POST  ACE = {post['ace_pooled']:.3f}  | per-seed = "
          f"{['{:.3f}'.format(v) for v in post['ace_per_seed']]}")
    print(f"  Δ ACE     = {post['ace_pooled'] - pre['ace_pooled']:+.3f}  "
          f"(negative = improvement)")
    print(f"  PRE  mean predicted P(Caution) = {pre['mean_pred']:.3f}   "
          f"true = {pre['mean_true']:.3f}")
    print(f"  POST mean predicted P(Caution) = {post['mean_pred']:.3f}   "
          f"true = {post['mean_true']:.3f}")


if __name__ == '__main__':
    main()
