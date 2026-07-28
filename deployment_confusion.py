#!/usr/bin/env python3
"""
deployment_confusion.py - full 4x4 ordinal confusion matrix for the DEPLOYMENT model.

Closes panelist points (1) recall on a model we didn't ship, (3) calibration != discrimination,
and (4) no confusion matrix for the deployment model - in ONE artifact.

Deployment model (single source of truth):
    nutricontext_headline_v2.pt
    == study_ckpts/persona_sumpool/persona_sumpool__persona_on_s3.pt   (byte-identical)
    architecture: deepsets_sum (sum+max pooling), persona-on
    headline QWK: 0.9723 +/- 0.0018 (5-seed mean).  The seed-3 CHECKPOINT QWK 0.9716
    is the artifact used here; it is NOT the headline number.

What this does
--------------
Scores the deployment checkpoint on the FROZEN eval cache study_evalset.npz
(the 30,000-row set STRATIFIED to 25% per ordinal class - see build_eval_set in
eval_ablation.py). It does NOT regenerate the cache and does NOT rejection-sample.

It emits the full 4x4 ROW-NORMALIZED confusion matrix (rows = true argmax class,
columns = predicted argmax class), matching the convention already used by
eval_ablation.confusion_counts() and the existing v2_figs/fig_confusion_grid.png
(rows sum to 1.0; the diagonal is per-class RECALL).

Provenance note for the writeup
-------------------------------
This 4x4 is measured on the STRATIFIED cache, so its diagonal is per-class RECALL
and its off-diagonal is the bleed structure (discrimination). It is NOT a
natural-prevalence measurement - predicted-prevalence / calibration claims must be
sourced from the thin-class diagnostic's natural-prevalence pool, not from here.
The two artifacts are methodologically independent; see thin_recall_crosscheck.py.

Run:
    python deployment_confusion.py \
        --ckpt nutricontext_headline_v2.pt \
        --evalset study_evalset.npz \
        --out_dir finalfigures \
        --replace_stale v2_figs/fig_confusion_grid.png \
        --device cuda

Outputs (under --out_dir unless noted):
    fig_confusion_deploy.png        - the deployment 4x4 figure (this is the new figure)
    deploy_confusion.txt            - human-readable report (raw counts + row-normalized + recalls + bleed)
    deploy_confusion_rownorm.csv    - the 4x4 row-normalized matrix
    deploy_confusion_counts.csv     - the 4x4 raw integer counts
  (+ overwrites --replace_stale with the new figure, if given)
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# --- reuse the project's real machinery (no reimplementation, no divergence) ---
from train_nutricontext import load_model
from nutricontext_model import NutriContextDataset, N_CLASSES
from warning_teacher import CLASS_LABELS
from eval_ablation import collect_predictions, confusion_counts


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_evalset_loader(npz_path: str, batch_size: int = 512) -> DataLoader:
    """Rebuild the frozen eval set from its cache exactly as build_eval_set does
    on the cache-hit path - no regeneration, no re-sampling."""
    blob = np.load(npz_path, allow_pickle=True)
    ds = NutriContextDataset(
        list(blob['logs']), blob['news'], blob['flags'], blob['softs'],
        blob['pcat'], blob['pcont'],
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def raw_counts(ord_logp: np.ndarray, soft_true: np.ndarray) -> np.ndarray:
    """4x4 integer confusion counts (rows = true argmax, cols = pred argmax).
    Pure-numpy so it does not depend on sklearn being importable."""
    y_pred = ord_logp.argmax(axis=1)
    y_true = soft_true.argmax(axis=1)
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def draw_confusion(cm_rownorm: np.ndarray, out_png: Path, title: str):
    """Single-panel 4x4, styled identically to eval_ablation.fig_confusion_grid
    (_draw_panel): Blues, vmin=0 vmax=1, y=true / x=pred, .2f annotations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [l[:3] for l in CLASS_LABELS]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(cm_rownorm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(labels, fontsize=9, rotation=45, ha='right')
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('pred', fontsize=9); ax.set_ylabel('true', fontsize=9)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            v = cm_rownorm[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=9, color='white' if v > 0.5 else '#333')
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default='nutricontext_headline_v2.pt',
                    help='Deployment checkpoint (deepsets_sum, persona-on).')
    ap.add_argument('--evalset', default='study_evalset.npz',
                    help='Frozen stratified eval cache (do NOT regenerate).')
    ap.add_argument('--out_dir', default='finalfigures')
    ap.add_argument('--replace_stale', default=None,
                    help='Optional path of a stale confusion figure to OVERWRITE '
                         'with the new deployment figure (e.g. v2_figs/fig_confusion_grid.png).')
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sha = _sha256(args.ckpt)
    print(f"[deploy_conf] checkpoint : {args.ckpt}")
    print(f"[deploy_conf] sha256     : {sha}")
    print(f"[deploy_conf] eval cache : {args.evalset}  (frozen; not regenerated)")
    print(f"[deploy_conf] device     : {args.device}")

    model = load_model(args.ckpt, device_str=args.device)
    model.eval()

    loader = load_evalset_loader(args.evalset, batch_size=args.batch)
    _, ord_logp, _, soft_true = collect_predictions(model, loader, args.device)

    counts = raw_counts(ord_logp, soft_true)
    cm_rn = confusion_counts(ord_logp, soft_true)   # row-normalized (project convention)
    recalls = np.diag(cm_rn)
    support = counts.sum(axis=1)

    # ---- report ----
    lines = []
    lines.append("=" * 70)
    lines.append("DEPLOYMENT-MODEL 4x4 ORDINAL CONFUSION (row-normalized = recall)")
    lines.append("=" * 70)
    lines.append(f"checkpoint : {args.ckpt}")
    lines.append(f"sha256     : {sha}")
    lines.append(f"eval cache : {args.evalset}  (30k, stratified 25%/class; frozen)")
    lines.append(f"model      : deepsets_sum, persona-on  (deployment / shipped)")
    lines.append("note       : headline QWK = 0.9723 +/- 0.0018 (5-seed mean); this")
    lines.append("             checkpoint is seed-3 (checkpoint QWK 0.9716, an artifact).")
    lines.append("             Rows=true argmax, Cols=pred argmax. Diagonal = per-class RECALL.")
    lines.append("")
    hdr = "true \\ pred      " + "".join(f"{l[:12]:>14}" for l in CLASS_LABELS)
    lines.append("RAW COUNTS")
    lines.append(hdr)
    for i, l in enumerate(CLASS_LABELS):
        row = "".join(f"{counts[i, j]:>14d}" for j in range(N_CLASSES))
        lines.append(f"{l:<15}{row}")
    lines.append("")
    lines.append("ROW-NORMALIZED (recall on diagonal)")
    lines.append(hdr)
    for i, l in enumerate(CLASS_LABELS):
        row = "".join(f"{cm_rn[i, j]:>14.4f}" for j in range(N_CLASSES))
        lines.append(f"{l:<15}{row}")
    lines.append("")
    lines.append("PER-CLASS RECALL (diagonal) + support")
    for i, l in enumerate(CLASS_LABELS):
        lines.append(f"  recall({l:<15}) = {recalls[i]:.4f}   (n_true = {support[i]:,})")
    lines.append("")
    lines.append("THIN-CLASS BLEED ROWS (where true Acceptable/Caution go)")
    for i in (1, 2):
        bleed = {CLASS_LABELS[j]: round(float(cm_rn[i, j]), 4) for j in range(N_CLASSES)}
        lines.append(f"  true {CLASS_LABELS[i]:<12}: recall={recalls[i]:.4f}  ->  {bleed}")
    lines.append("=" * 70)
    report = "\n".join(lines)
    print("\n" + report)

    (out_dir / 'deploy_confusion.txt').write_text(report + "\n", encoding='utf-8')
    np.savetxt(out_dir / 'deploy_confusion_rownorm.csv', cm_rn,
               delimiter=',', fmt='%.6f',
               header=','.join(CLASS_LABELS), comments='')
    np.savetxt(out_dir / 'deploy_confusion_counts.csv', counts,
               delimiter=',', fmt='%d',
               header=','.join(CLASS_LABELS), comments='')

    title = ('Deployment model (deepsets_sum, persona-on)\n'
             'row-normalized ordinal confusion - stratified eval, n=30k')
    new_fig = out_dir / 'fig_confusion_deploy.png'
    draw_confusion(cm_rn, new_fig, title)
    print(f"[deploy_conf] wrote {new_fig}")

    if args.replace_stale:
        stale = Path(args.replace_stale)
        draw_confusion(cm_rn, stale, title)
        print(f"[deploy_conf] overwrote stale figure {stale} with deployment 4x4")

    print("\n[deploy_conf] DONE. Recalls to paste into the .tex are printed above.")


if __name__ == '__main__':
    main()
