#!/usr/bin/env python3
"""
caution_confusion.py — visualize the Caution-class fix where it's actually visible.

The standard 30k eval set has only ~68 Caution rows (0.227% prevalence), which
makes the balancing fix invisible on a row-normalized confusion matrix dominated
by the other 29,932 rows. This script uses the cached rejection-sampled Caution
slices (n=500 each) from caution_diagnostic.py to build a Caution-only confusion
matrix where the fix can actually be seen.

Inputs (defaults):
  Pre-intervention:  caution_diag_baseline_s{0,1,2}/caution_argmax_eval.npz
                     evaluated against study_ckpts/persona/persona__persona_on_s{N}.pt
  Post-intervention: caution_diag_balanced_s{0,1,2}/caution_argmax_eval.npz
                     evaluated against study_ckpts/persona/persona__balanced_s{N}.pt

Output: fig_caution_confusion.png (side-by-side seed-averaged matrices, plus a
delta panel that highlights what changed).

Note: each .npz cache is checkpoint-specific (sampling is deterministic given OFF
+ seed but identical here), so we re-predict on each pair to be safe.

Run:
  python caution_confusion.py
  python caution_confusion.py --out_dir flaghead_figs
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nutricontext_model import NutriContextDataset, N_CLASSES
from train_nutricontext import load_model
from eval_ablation import EvalSet, collect_predictions
from warning_teacher import CLASS_LABELS

CAUTION_IDX = 2


def _load_slice(npz_path: Path) -> dict:
    """Load a cached Caution slice into the dict shape EvalSet expects."""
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


def _confusion(op: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Row-normalized 5×5 confusion (true=row, pred=col)."""
    y_true = st.argmax(1)
    y_pred = op.argmax(1)
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=float)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    rs = cm.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
    return cm / rs


def _build_matrix(label: str, ckpt_paths: list[Path], npz_paths: list[Path],
                  device) -> np.ndarray:
    """Average row-normalized confusion across seeds."""
    mats = []
    for ckpt_p, npz_p in zip(ckpt_paths, npz_paths):
        if not ckpt_p.exists():
            print(f"[caution_conf] WARNING: missing checkpoint {ckpt_p} — skipping")
            continue
        if not npz_p.exists():
            print(f"[caution_conf] WARNING: missing npz {npz_p} — skipping")
            continue
        print(f"[caution_conf] {label}: {ckpt_p.name} ⟵ {npz_p.parent.name}/{npz_p.name}")
        model = load_model(str(ckpt_p), device_str=str(device)); model.eval()
        slc = _load_slice(npz_p)
        op, st = _predict(model, slc, device)
        mats.append(_confusion(op, st))
    if not mats:
        raise SystemExit(f"[caution_conf] FATAL: no valid {label} pairs found.")
    return np.mean(mats, axis=0)


def _draw(ax, cm: np.ndarray, title: str, labels, *, cmap='Blues',
          vmin=0.0, vmax=1.0, fmt='{:.2f}'):
    im = ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(labels, fontsize=9, rotation=45, ha='right')
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('predicted', fontsize=9)
    ax.set_ylabel('true', fontsize=9)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            v = cm[i, j]
            # contrast: dark text on light cells, white on dark
            if cmap == 'Blues':
                color = 'white' if v > 0.5 else '#333'
            else:  # diverging delta
                color = 'white' if abs(v) > 0.4 else '#222'
            ax.text(j, i, fmt.format(v), ha='center', va='center',
                    fontsize=8, color=color)
    # outline the Caution row (the row we actually care about)
    rect = plt.Rectangle((-0.5, CAUTION_IDX - 0.5), N_CLASSES, 1,
                         fill=False, edgecolor='crimson', lw=2)
    ax.add_patch(rect)
    return im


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
    ap.add_argument('--npz_name', default='caution_argmax_eval.npz')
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

    print("[caution_conf] Building PRE-intervention (persona_on) matrix …")
    cm_pre  = _build_matrix('PRE',  pre_ckpts,  pre_npzs,  device)
    print("[caution_conf] Building POST-intervention (balanced) matrix …")
    cm_post = _build_matrix('POST', post_ckpts, post_npzs, device)
    cm_delta = cm_post - cm_pre

    labels = [l[:4] for l in CLASS_LABELS]   # 4-char abbrevs (Slot/Acce/Caut/Budg)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
    _draw(axes[0], cm_pre,  'Pre-intervention\n(persona_on, n=3 seeds)', labels)
    _draw(axes[1], cm_post, 'Post-intervention\n(balanced, n=3 seeds)',  labels)
    im = _draw(axes[2], cm_delta, 'Δ  (post − pre)\nred row = Caution',  labels,
               cmap='RdBu_r', vmin=-1.0, vmax=1.0, fmt='{:+.2f}')

    fig.suptitle(
        'Caution-class confusion on the rejection-sampled Caution slice  '
        '(n=500 true-Caution rows per seed)',
        fontsize=12,
    )

    # one shared colorbar for the delta panel
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label('Δ row-normalized probability', fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / 'fig_caution_confusion.png'
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"[caution_conf] figure → {out_path}")

    # print the key numbers so they go in the log too
    print("\n--- Caution-row summary (seed-averaged) ---")
    print(f"  Pre  → predicted as: " + ', '.join(
        f"{labels[c]}={cm_pre[CAUTION_IDX, c]:.3f}"  for c in range(N_CLASSES)))
    print(f"  Post → predicted as: " + ', '.join(
        f"{labels[c]}={cm_post[CAUTION_IDX, c]:.3f}" for c in range(N_CLASSES)))
    print(f"  Caution recall: pre={cm_pre[CAUTION_IDX, CAUTION_IDX]:.3f}  "
          f"post={cm_post[CAUTION_IDX, CAUTION_IDX]:.3f}  "
          f"Δ={cm_post[CAUTION_IDX, CAUTION_IDX] - cm_pre[CAUTION_IDX, CAUTION_IDX]:+.3f}")


if __name__ == '__main__':
    main()
