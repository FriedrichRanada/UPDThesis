#!/usr/bin/env python3
"""
thin_recall_crosscheck.py - independent cross-check of the thin-class recalls.

WHY THIS EXISTS
---------------
deployment_confusion.py measures the 4x4 on the FIXED STRATIFIED cache
(study_evalset.npz, 25%/class); its diagonal is per-class recall.

This script measures the SAME thin-class recalls a methodologically INDEPENDENT
way: it re-scores the deployment model on the cached NATURAL-PREVALENCE rejection
slices produced by thin_class_diagnostic.py (true-Acceptable and true-Caution
triples, kept because the TEACHER's argmax == the target class). Those triples are
model-independent, so re-scoring the deployment checkpoint on them yields the
deployment model's recall at natural prevalence WITHOUT re-running the slow,
CPU-bound teacher rejection sampling.

If the 4x4 diagonal (stratified) and this recall (natural-prevalence rejection)
AGREE, that agreement is free cross-validation that neither number is an artifact
of its sampling regime. If they DISAGREE materially, something is off - find it
before a panelist does.

NOTE: this re-scores CACHED slices. If you want a fully re-drawn independent
sample instead, run the original script directly:
    python thin_class_diagnostic.py --off_path off_surviving/off_surviving.tsv \
        --ckpt nutricontext_headline_v2.pt --class_idx 1 --out accept_diag_deploy
    python thin_class_diagnostic.py --off_path off_surviving/off_surviving.tsv \
        --ckpt nutricontext_headline_v2.pt --class_idx 2 --out caution_diag_deploy

Run:
    python thin_recall_crosscheck.py \
        --ckpt nutricontext_headline_v2.pt \
        --accept_npz accept_diag_s0/target_argmax_eval.npz \
        --caution_npz caution_diag_v2_s0/target_argmax_eval.npz \
        --rownorm_csv finalfigures/deploy_confusion_rownorm.csv \
        --device cuda
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_nutricontext import load_model
from nutricontext_model import NutriContextDataset, N_CLASSES
from warning_teacher import CLASS_LABELS
from eval_ablation import collect_predictions


def score_slice(model, npz_path: str, target_idx: int, device: str, batch: int = 512):
    """Return (recall, bleed_dict, n) for a rejection slice of true-<target> rows."""
    blob = np.load(npz_path, allow_pickle=True)
    ds = NutriContextDataset(
        list(blob['logs']), blob['news'], blob['flags'], blob['softs'],
        blob['pcat'], blob['pcont'],
    )
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    _, ord_logp, _, soft_true = collect_predictions(model, loader, device)

    y_pred = ord_logp.argmax(axis=1)
    y_true = soft_true.argmax(axis=1)
    # keep only rows whose TEACHER argmax is the target (defensive; the slice
    # is already argmax==target, but soft labels are re-derived here)
    keep = y_true == target_idx
    yp = y_pred[keep]
    n = int(keep.sum())
    recall = float((yp == target_idx).mean()) if n else float('nan')
    bleed = {CLASS_LABELS[j]: round(float((yp == j).mean()), 4) for j in range(N_CLASSES)} \
        if n else {}
    return recall, bleed, n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default='nutricontext_headline_v2.pt')
    ap.add_argument('--accept_npz', default='accept_diag_s0/target_argmax_eval.npz')
    ap.add_argument('--caution_npz', default='caution_diag_v2_s0/target_argmax_eval.npz')
    ap.add_argument('--rownorm_csv', default='finalfigures/deploy_confusion_rownorm.csv',
                    help='Optional: 4x4 row-normalized csv from deployment_confusion.py '
                         'to compare diagonal vs this cross-check.')
    ap.add_argument('--tol', type=float, default=0.03,
                    help='Abs recall gap above which agreement is flagged.')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    model = load_model(args.ckpt, device_str=args.device)
    model.eval()

    print("=" * 70)
    print("THIN-CLASS RECALL CROSS-CHECK (deployment model, natural-prevalence slices)")
    print("=" * 70)
    print(f"checkpoint: {args.ckpt}   device: {args.device}\n")

    targets = [(1, args.accept_npz), (2, args.caution_npz)]
    cross = {}
    for idx, npz in targets:
        if not Path(npz).exists():
            print(f"  [WARN] missing slice {npz} for {CLASS_LABELS[idx]} - skipping")
            continue
        recall, bleed, n = score_slice(model, npz, idx, args.device)
        cross[idx] = recall
        print(f"true {CLASS_LABELS[idx]:<12} (n={n:,}, natural-prevalence rejection slice)")
        print(f"    recall = {recall:.4f}")
        print(f"    bleed  = {bleed}\n")

    # optional agreement check against the 4x4 diagonal
    csv_path = Path(args.rownorm_csv)
    if csv_path.exists() and cross:
        cm = np.loadtxt(csv_path, delimiter=',', skiprows=1)
        print("-" * 70)
        print("AGREEMENT vs 4x4 diagonal (stratified cache):")
        ok = True
        for idx, rc in cross.items():
            diag = float(cm[idx, idx])
            gap = abs(diag - rc)
            flag = "OK" if gap <= args.tol else "**MISMATCH**"
            if gap > args.tol:
                ok = False
            print(f"  {CLASS_LABELS[idx]:<12}: 4x4 diag={diag:.4f}  crosscheck={rc:.4f}  "
                  f"|gap|={gap:.4f}  [{flag}]")
        print("-" * 70)
        print("VERDICT:", "recalls agree across both sampling regimes."
              if ok else "recalls DISAGREE - investigate before defending.")
    else:
        print("[note] run deployment_confusion.py first to enable the diagonal agreement check.")
    print("=" * 70)


if __name__ == '__main__':
    main()
