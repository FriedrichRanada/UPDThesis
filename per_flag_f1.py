#!/usr/bin/env python3
"""
per_flag_f1.py - per-flag F1 of the learned flag head, DEPLOYMENT model.

Fills the provenance gap for the per-flag numbers on Defense slide 24: the
existing eval_ablation.flag_metrics() computes f1_score(average=None) but only
persists the weighted/macro means. This script dumps the full 27-flag vector.

Same conventions as deployment_confusion.py: scores nutricontext_headline_v2.pt
on the FROZEN study_evalset.npz (30k, stratified 25%/class). No regeneration.

Run:
    python per_flag_f1.py --ckpt nutricontext_headline_v2.pt --evalset study_evalset.npz

Outputs:
    finalfigures/per_flag_f1.csv   (flag, type, prevalence_true, f1)
    + a printed table with macro/weighted sanity checks
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

# --- reuse the project's real machinery (no reimplementation, no divergence) ---
from train_nutricontext import load_model
from nutricontext_model import NutriContextDataset
from warning_teacher import ALL_FLAG_NAMES, N_FLAGS
from eval_ablation import collect_predictions


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default='nutricontext_headline_v2.pt')
    ap.add_argument('--evalset', default='study_evalset.npz')
    ap.add_argument('--out_dir', default='finalfigures')
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--threshold', type=float, default=0.5,
                    help='Same default as eval_ablation.flag_metrics.')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    print(f"[per_flag] checkpoint : {args.ckpt}")
    print(f"[per_flag] sha256     : {_sha256(args.ckpt)}")
    print(f"[per_flag] eval cache : {args.evalset}  (frozen; not regenerated)")
    print(f"[per_flag] device     : {args.device}")

    model = load_model(args.ckpt, device_str=args.device)
    model.eval()

    blob = np.load(args.evalset, allow_pickle=True)
    ds = NutriContextDataset(
        list(blob['logs']), blob['news'], blob['flags'], blob['softs'],
        blob['pcat'], blob['pcont'],
    )
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0)

    flag_logits, _, flag_true, _ = collect_predictions(model, loader, args.device)

    # identical thresholding to eval_ablation.flag_metrics (sigmoid(x)>=t <=> x>=logit(t))
    logit_thresh = np.log(args.threshold / (1.0 - args.threshold))
    y_pred = (flag_logits >= logit_thresh).astype(int)
    y_true = flag_true.astype(int)

    per      = f1_score(y_true, y_pred, average=None, zero_division=0)
    macro    = float(np.mean(per))
    weighted = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    prev     = y_true.mean(axis=0)

    assert len(per) == N_FLAGS == len(ALL_FLAG_NAMES)

    print("\nPER-FLAG F1 (deployment checkpoint, frozen 30k stratified eval)")
    print(f"{'#':>3} {'flag':<32} {'type':<9} {'prev_true':>10} {'F1':>7}")
    for i, (name, f1v, pv) in enumerate(zip(ALL_FLAG_NAMES, per, prev), 1):
        ftype = 'Pattern' if i > 19 else 'Nutrient'
        print(f"{i:>3} {name:<32} {ftype:<9} {pv:>9.4f} {f1v:>7.3f}")

    print("\nSANITY CHECKS (must match study CSV conventions)")
    print(f"  macro F1  (mean of 27)  = {macro:.4f}   "
          f"(expect ~0.92 for the deployment sum-pool arm)")
    print(f"  weighted F1             = {weighted:.4f}   (expect ~0.99)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / 'per_flag_f1.csv'
    with open(out_csv, 'w', encoding='utf-8') as f:
        f.write('flag,type,prevalence_true,f1\n')
        for i, (name, f1v, pv) in enumerate(zip(ALL_FLAG_NAMES, per, prev), 1):
            ftype = 'Pattern' if i > 19 else 'Nutrient'
            f.write(f'{name},{ftype},{pv:.6f},{f1v:.6f}\n')
    print(f"\n[per_flag] wrote {out_csv}")
    print("[per_flag] DONE.")


if __name__ == '__main__':
    main()
