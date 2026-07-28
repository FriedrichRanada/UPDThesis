#!/usr/bin/env python3
"""
gbt_baseline.py — gradient-boosted-tree floor for the ordinal head.

WHY THIS EXISTS
---------------
The teacher (`_score_food_class`) is a deterministic threshold cascade — i.e.
tree-shaped. The fair question an examiner will ask is: does the permutation-
invariant Deep Sets student actually beat a plain gradient-boosted tree trained
on POOLED features? This script answers it, scoring the GBT through the *exact*
same `ordinal_metrics` and the *exact* same cached eval set the neural studies
use, so its QWK drops straight into the contribution ladder as the
architecture floor.

WHAT IT IS / ISN'T
------------------
- Ordinal head ONLY. The 27 warning flags are served from the deterministic
  teacher at inference in BOTH worlds (NN and GBT), so they are not part of this
  comparison — exactly as your flagweight ablation established.
- The GBT loses the set structure: variable-length logs are mean+max+count
  pooled into a fixed vector. That information loss is the whole point — it is
  what the Deep Sets trunk avoids, and what this baseline measures the cost of.

FEATURES (per sample, 67-dim fixed vector)
  log mean-pool (19) + log max-pool (19) + log count (1)
  + candidate new food (19) + persona_cont (5) + persona_cat codes (4)

PROTOCOL MATCH (so the number is comparable)
- Eval set: the SAME cached study_evalset.npz the neural studies score on
  (reused, never regenerated — pass --eval_cache to point elsewhere).
- Metrics: the SAME eval_ablation.ordinal_metrics (QWK/EMD/MAE/KL/Brier).
- Seeds: >=3; per-seed data_seed varied so the std is real, eval set fixed.
- Output: gbt_baseline.csv with the SAME columns as study_<name>.csv (flag_*
  and w_flag left blank — GBT has no flag head), ready for the tornado tooling.

Run:
    python gbt_baseline.py --off "off_surviving\\off_surviving.tsv" --seeds 0 1 2

Requires xgboost (pip install xgboost). Falls back to sklearn's
HistGradientBoostingClassifier automatically if xgboost is absent.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

# ── reuse the project's real machinery (no reimplementation, no divergence) ──
from train_nutricontext import generate_dataset
from eval_ablation import load_off, build_eval_set, ordinal_metrics
from warning_teacher import N_CLASSES
from nutricontext_model import N_NUTRIENTS, N_CONT_ANTHROS   # 19, 5


# ───────────────────────────────────────────────────────────────────────────
# FEATURIZE — pool a (logs, new, persona) triple into one fixed vector
# ───────────────────────────────────────────────────────────────────────────
def featurize(logs, news, pcat, pcont) -> np.ndarray:
    """logs: list of (K,19) arrays (K may be 0).  Returns (N, 67) float32."""
    n = len(news)
    feat = np.zeros((n, 2 * N_NUTRIENTS + 1 + N_NUTRIENTS
                     + N_CONT_ANTHROS + pcat.shape[1]), dtype=np.float32)
    for i in range(n):
        log_raw = np.asarray(logs[i], dtype=np.float32)
        if log_raw.size == 0:
            mean_p = np.zeros(N_NUTRIENTS, dtype=np.float32)
            max_p  = np.zeros(N_NUTRIENTS, dtype=np.float32)
            k = 0.0
        else:
            log_raw = log_raw.reshape(-1, N_NUTRIENTS)
            mean_p = log_raw.mean(axis=0)
            max_p  = log_raw.max(axis=0)
            k = float(log_raw.shape[0])
        feat[i] = np.concatenate([
            mean_p, max_p, [k],
            news[i].astype(np.float32),
            pcont[i].astype(np.float32),
            pcat[i].astype(np.float32),
        ])
    return feat


# ───────────────────────────────────────────────────────────────────────────
# MODEL — xgboost if available, else sklearn HistGBT (both expose predict_proba)
# ───────────────────────────────────────────────────────────────────────────
def make_model(seed: int):
    try:
        import xgboost as xgb
        return ('xgboost', xgb.XGBClassifier(
            objective='multi:softprob', num_class=N_CLASSES,
            n_estimators=600, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            tree_method='hist', eval_metric='mlogloss',
            random_state=seed, n_jobs=-1))
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return ('hist_gbt', HistGradientBoostingClassifier(
            max_iter=600, max_depth=8, learning_rate=0.05,
            l2_regularization=1.0, random_state=seed))


def fit_predict(model_kind, model, Xtr, ytr, Xte):
    """Fit and return predicted class-probabilities (N, 4)."""
    if model_kind == 'xgboost':
        # carve a small val split for early stopping
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(Xtr))
        cut = int(0.9 * len(idx))
        tr, va = idx[:cut], idx[cut:]
        try:
            model.set_params(early_stopping_rounds=30)
            model.fit(Xtr[tr], ytr[tr], eval_set=[(Xtr[va], ytr[va])], verbose=False)
        except TypeError:
            # older/newer xgboost API without early_stopping_rounds in set_params
            model.fit(Xtr, ytr)
    else:
        model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)
    # guard: ensure full 4-col probability matrix even if a class is unseen
    if proba.shape[1] != N_CLASSES:
        full = np.full((proba.shape[0], N_CLASSES), 1e-8, dtype=np.float64)
        for j, c in enumerate(model.classes_):
            full[:, int(c)] = proba[:, j]
        proba = full
    return proba


# ───────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--off', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--n_samples', type=int, default=500_000,
                    help='Training rows per seed (matches the headline NN baseline).')
    ap.add_argument('--n_perturb', type=int, default=10,
                    help='Soft-label MC count for training labels (study default=10). '
                         'Labels are hard-argmaxed for the GBT regardless.')
    ap.add_argument('--data_seed', type=int, default=42)
    ap.add_argument('--eval_cache', default='study_evalset.npz',
                    help='Reuse the certified eval set. Do NOT delete it.')
    ap.add_argument('--n_test', type=int, default=30_000)
    ap.add_argument('--eval_perturb', type=int, default=5)
    ap.add_argument('--out_csv', default='gbt_baseline.csv')
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding='utf-8', errors='replace')
        except Exception: pass

    print(f"[gbt] loading OFF: {args.off}")
    off_df = load_off(args.off)

    # Eval set: reuse the certified cache (same ground truth as the NN studies).
    eval_set = build_eval_set(off_df, n_test=args.n_test,
                              n_perturb=args.eval_perturb, cache_path=args.eval_cache)
    ds = eval_set.dataset
    Xte = featurize(ds.logs, ds.news, ds.persona_cat, ds.persona_con)
    softs_te = ds.soft
    print(f"[gbt] eval features: {Xte.shape}  (reused {args.eval_cache})")

    rows = []
    for seed in args.seeds:
        t0 = time.time()
        print(f"\n[gbt] === seed {seed} ===  generating {args.n_samples:,} train rows …")
        logs, news, flags, softs, pcat, pcont = generate_dataset(
            off_df, n_samples=args.n_samples, n_perturb=args.n_perturb,
            seed=args.data_seed + seed)
        Xtr = featurize(logs, news, pcat, pcont)
        ytr = softs.argmax(axis=1).astype(int)          # HARD ordinal label
        kind, model = make_model(seed)
        print(f"[gbt] training {kind} on {Xtr.shape} …")
        proba = fit_predict(kind, model, Xtr, ytr, Xte)

        ord_logp = np.log(np.clip(proba, 1e-8, 1.0)).astype(np.float64)
        m = ordinal_metrics(ord_logp, softs_te)
        row = {
            'label': f'gbt_{kind}_s{seed}', 'group': 'gbt', 'w_flag': np.nan,
            'seed': seed,
            'qwk': m['qwk'], 'weighted_f1': m['weighted_f1'],
            'macro_f1': m['macro_f1'], 'macro_mae': m['macro_mae'],
            'mean_kl': m['mean_kl'], 'emd': m['emd'], 'exp_mae': m['exp_mae'],
            'brier': m['brier'], 'n': m['n'],
            'flag_weighted_f1': np.nan, 'flag_macro_f1': np.nan,
        }
        rows.append(row)
        print(f"[gbt] seed {seed}: QWK={m['qwk']:.4f}  EMD={m['emd']:.4f}  "
              f"macroMAE={m['macro_mae']:.4f}  ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    q = df['qwk']
    print(f"\n[gbt] wrote {args.out_csv}")
    print(f"[gbt] GBT QWK = {q.mean():.4f} +/- {q.std(ddof=1) if len(q) > 1 else 0.0:.4f}  "
          f"(n={len(q)} seeds)")
    print("[gbt] Compare against the deepsets baseline QWK from study_aggregation.csv.")


if __name__ == '__main__':
    main()
