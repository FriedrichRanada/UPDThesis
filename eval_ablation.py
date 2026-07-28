"""
eval_flaghead_ablation.py — Auxiliary Flag-Head Ablation Study
==============================================================

Research question
─────────────────
The 27 warning flags are a *deterministic* function of (log, new_food, persona)
— see warning_teacher.compute_warning_flags. At inference we hold all three
inputs, so the flags can be served exactly by an if-else lookup. A learned flag
head can only *approximate* that function, and for clinical stakeholders
(hypertensive / diabetic) an approximation that silently drops a sodium or sugar
warning is strictly worse than the rule.

Therefore the flag head's OUTPUTS are never the justification. The only thing it
can earn its keep on is the AUXILIARY LOSS: its BCE gradient flows back through
the shared trunk (z) and the shared FoodEncoder, potentially shaping a better
representation for the *ordinal* head.

This script proves (or refutes) exactly that claim by sweeping the flag-loss
weight w_flag while holding everything else fixed, and measuring the ORDINAL
head only:

    w_flag = 0.0   →  flag-head gradient detached: ordinal-only trunk
    w_flag > 0.0   →  flag head active as an auxiliary regulariser

Decision rule
─────────────
    • If ordinal QWK at w_flag=0 is statistically indistinguishable from
      w_flag=1.0 (overlapping seed error bars), the head earns nothing as an
      auxiliary task → drop it, serve flags from the teacher.
    • If dropping it measurably hurts ordinal QWK / KL, the head is a
      load-bearing auxiliary regulariser → keep it, and STILL serve clinical
      flags from the teacher at inference.

This is orthogonal to eval_ablation.py (which ablates the *persona* pathway).
Run both for a complete methods chapter.

Two usage modes
───────────────
1. TRAIN a fresh sweep (needs the OFF TSV/ZIP):
     python eval_flaghead_ablation.py train \
         --off            data/off.tsv \
         --weights        0.0 0.25 0.5 1.0 \
         --seeds          0 1 2 \
         --data_seed      42 \
         --n_samples      500000 \
         --n_perturb      10 \
         --epochs         50 \
         --batch          1024 \
         --ckpt_dir       flaghead_ckpts \
         --out_csv        flaghead_ablation.csv \
         --out_dir        flaghead_figs

   IMPORTANT — paired design: the training dataset is generated ONCE under
   --data_seed and shared across every (w_flag, seed) run. Only w_flag and
   the optimisation/init seed vary. This isolates the effect of w_flag from
   data-sampling noise. The evaluation step uses a SEPARATE fixed eval set
   (seed 12345) so split-luck cannot confound the comparison either.

2. EVALUATE checkpoints from previous training sessions (no OFF needed if a
   cached eval set exists; otherwise pass --off to build a fresh test set).
   Mix-and-match uploaded checkpoints — a previously-trained full model and a
   previously-trained ablated model live side by side:
     python eval_flaghead_ablation.py eval \
         --ckpt           full=path/to/nutricontext_full.pt \
         --ckpt           wflag0=path/to/wflag0_seed0.pt \
         --ckpt           wflag0_s1=path/to/wflag0_seed1.pt \
         --off            data/off.tsv \
         --n_test         30000 \
         --out_csv        flaghead_eval.csv \
         --out_dir        flaghead_figs

   Each --ckpt is LABEL=PATH. Labels of the form "<name>_s<k>" or "<name>_seed<k>"
   (or sharing a common prefix before the last underscore) are grouped so seed
   variance is aggregated automatically. A label's w_flag is read from the
   checkpoint if present, else inferred from the label, else NaN (still plotted).

Requirements:
    pip install torch pandas numpy scipy scikit-learn matplotlib tqdm
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use('Agg')   # headless / server-safe
import matplotlib.pyplot as plt

from sklearn.metrics import cohen_kappa_score, f1_score

# ── Local modules ────────────────────────────────────────────────────────────
from nutricontext_model import (
    NutriContextNet, NutriContextDataset,
    N_FLAGS, N_CLASSES,
)
from warning_teacher import CLASS_LABELS   # single source for ordinal class names
from train_nutricontext import (
    generate_dataset, train_model_pytorch, load_model,
    BP_LEVELS, DM_LEVELS,
)

# Reuse the exact OFF loader/cleaner the training entry point uses so the data
# pipeline is identical to what produced the original checkpoints.
from train_nutricontext import NUTRIENTS  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
# 0.  OFF LOADING  (mirrors train_nutricontext __main__ exactly)
# ═══════════════════════════════════════════════════════════════════════════

_OFF_COL_MAP = {
    'energy-kcal_100g': 'energy_kcal', 'energy_kcal_100g': 'energy_kcal',
    'proteins_100g': 'protein_g', 'carbohydrates_100g': 'carbs_g',
    'fat_100g': 'fat_g', 'sugars_100g': 'sugars_g',
    'saturated-fat_100g': 'saturated_fat_g', 'trans-fat_100g': 'trans_fat_g',
    'fiber_100g': 'dietary_fiber_g', 'sodium_100g': 'sodium_mg',
    'iron_100g': 'iron_mg', 'calcium_100g': 'calcium_mg',
    'potassium_100g': 'potassium_mg', 'magnesium_100g': 'magnesium_mg',
    'phosphorus_100g': 'phosphorus_mg', 'zinc_100g': 'zinc_mg',
    'cholesterol_100g': 'cholesterol_mg', 'vitamin-c_100g': 'vitamin_c_mg',
    'vitamin-a_100g': 'vitamin_a_ug', 'vitamin-d_100g': 'vitamin_d_ug',
}


def load_off(off_path: str) -> pd.DataFrame:
    """Load + unit-scale an OFF TSV/ZIP into canonical NUTRIENTS columns via the
    single canonical loader (off_loader), then apply the mandatory-macro filter.
    off_loader handles energy kJ->kcal and median-aware mineral/vitamin scaling,
    so this is consistent with app.py and with preprocess_off's output."""
    from off_loader import load_off as _load_canonical
    print(f"[flaghead] Loading OFF data from {off_path} …")
    df = _load_canonical(off_path)
    df = df.dropna(subset=['energy_kcal', 'protein_g', 'fat_g', 'carbs_g'])
    df = df.loc[df['energy_kcal'].between(1, 900)].reset_index(drop=True)
    print(f"[flaghead] OFF pool: {len(df):,} valid rows.")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 1.  SHARED EVAL DATASET
# ═══════════════════════════════════════════════════════════════════════════
#
# CRITICAL for a fair comparison: every checkpoint must be scored on the SAME
# test rows. We build one dataset with a fixed seed and reuse it for all models.
# Models trained with different seeds saw different train/val/test *splits*, so
# we deliberately score on an independent, fixed evaluation set rather than each
# model's own held-out split. This removes split luck as a confound.

@dataclass
class EvalSet:
    dataset: NutriContextDataset
    persona_cat: np.ndarray   # (N, 4) — for stratification (bp, dm columns)

    def loader(self, batch_size: int = 512) -> DataLoader:
        return DataLoader(self.dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def build_eval_set(
    off_df: pd.DataFrame,
    n_test: int = 30_000,
    n_perturb: int = 5,
    seed: int = 12345,           # distinct from training seeds
    cache_path: str | None = None,
) -> EvalSet:
    """Generate (and optionally cache) a fixed evaluation dataset."""
    if cache_path and Path(cache_path).exists():
        print(f"[flaghead] Loading cached eval set from {cache_path}")
        blob = np.load(cache_path, allow_pickle=True)
        logs = list(blob['logs'])
        ds = NutriContextDataset(
            logs, blob['news'], blob['flags'], blob['softs'],
            blob['pcat'], blob['pcont'],
        )
        return EvalSet(dataset=ds, persona_cat=blob['pcat'])

    print(f"[flaghead] Generating fixed eval set: {n_test:,} rows (seed={seed}) …")
    # Oversample, then stratify across the 4 ordinal classes so each has real
    # support. The natural label distribution is dominated by class 3, leaving
    # 'Caution' near-empty; per-class and per-stratum metrics are
    # meaningless on that. We generate a larger pool and subsample to a roughly
    # equal per-class quota, backfilling from the pool if a class is scarce.
    pool_n = n_test * 6
    logs, news, flags, softs, pcat, pcont = generate_dataset(
        off_df, n_samples=pool_n, n_perturb=n_perturb, seed=seed,
    )
    cls = softs.argmax(axis=1)
    rng = np.random.default_rng(seed)
    present = [c for c in range(softs.shape[1]) if (cls == c).any()]
    quota = max(1, n_test // len(present))
    chosen: list[int] = []
    for c in present:
        idx_c = np.where(cls == c)[0]
        take = min(quota, len(idx_c))
        chosen.extend(rng.choice(idx_c, size=take, replace=False).tolist())
    # Backfill to n_test from whatever's left (keeps size stable; never replaces)
    if len(chosen) < n_test:
        remaining = np.setdiff1d(np.arange(pool_n), np.array(chosen, dtype=int))
        extra = min(n_test - len(chosen), len(remaining))
        chosen.extend(rng.choice(remaining, size=extra, replace=False).tolist())
    rng.shuffle(chosen)

    logs  = [logs[i] for i in chosen]
    news, flags  = news[chosen],  flags[chosen]
    softs, pcat, pcont = softs[chosen], pcat[chosen], pcont[chosen]
    bal = {int(c): int((softs.argmax(1) == c).sum()) for c in range(softs.shape[1])}
    print(f"[flaghead] Stratified eval set: {len(chosen):,} rows | per-class {bal}")
    ds = NutriContextDataset(logs, news, flags, softs, pcat, pcont)

    if cache_path:
        np.savez_compressed(
            cache_path,
            logs=np.array(logs, dtype=object),
            news=news, flags=flags, softs=softs, pcat=pcat, pcont=pcont,
        )
        print(f"[flaghead] Cached eval set → {cache_path}")
    return EvalSet(dataset=ds, persona_cat=pcat)


# ═══════════════════════════════════════════════════════════════════════════
# 2.  METRICS  (ordinal is the star; flag metrics included for completeness)
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_predictions(model, loader, device):
    """Single pass → stacked (flag_logits, ordinal_logp, flag_true, soft_true)."""
    model.eval()
    fl, op, ft, st = [], [], [], []
    for b in loader:
        flag_logits, ord_logp = model(
            b['log'].to(device), b['mask'].to(device), b['new'].to(device),
            b['persona_cat'].to(device), b['persona_con'].to(device),
        )
        fl.append(flag_logits.cpu().numpy())
        op.append(ord_logp.cpu().numpy())
        ft.append(b['flags'].numpy())
        st.append(b['soft'].numpy())
    return (np.concatenate(fl), np.concatenate(op),
            np.concatenate(ft), np.concatenate(st))


def ordinal_metrics(ord_logp: np.ndarray, soft_true: np.ndarray) -> dict:
    """
    Ordinal-head metrics. Each answers a question QWK alone cannot:

      qwk        — ordinal agreement, the top-line baseline.
      weighted_f1 — argmax agreement, per-class F1 weighted by class support.
                   Headline classification metric: reflects deployment-time
                   distribution where common classes carry proportionate weight.
      macro_f1   — argmax agreement averaged per class (uniform weight).
                   Reported as a sensitivity check alongside weighted_f1: macro
                   is hypersensitive to the rare 'Caution' class (n~68 in eval),
                   so robust agreement between the two strengthens the claim.
      macro_mae  — mean |pred_class − true_class| AVERAGED PER TRUE CLASS.
                   QWK can hide systematic under-prediction of rare tail
                   classes (e.g. 'Budget Breaker'); this surfaces it.
      mean_kl    — KL(teacher ‖ student); the training objective, but
                   permutation-invariant over classes (ordering-blind).
      emd        — Earth Mover's / Wasserstein-1 distance between the soft
                   teacher and student distributions. UNLIKE KL it respects
                   the ordinal geometry: misplacing mass to an adjacent class
                   costs less than to a distant one. Audits the *shape* KL
                   trains but cannot see.
      exp_mae    — |E[class]_student − E[class]_teacher| on the soft vectors.
      brier      — multiclass Brier score vs the argmax teacher label. A
                   proper scoring rule for the probability vector.
                   CAVEAT: the 'truth' here is a synthetic soft target from
                   MC-perturbed PDRI thresholds, NOT a real-world outcome, so
                   read this as fidelity-to-teacher, not calibration-to-reality.

    All distances are computed on equally-spaced class ranks {0..3}.
    """
    from scipy.stats import wasserstein_distance

    pred_prob = np.exp(ord_logp)                 # (N, 4)
    y_pred = ord_logp.argmax(axis=1)
    y_true = soft_true.argmax(axis=1)
    classes = np.arange(N_CLASSES)

    # KL(teacher ‖ student)
    soft_safe = np.clip(soft_true, 1e-8, 1.0)
    kl = float(np.mean(np.sum(soft_safe * (np.log(soft_safe) - ord_logp), axis=1)))

    # Expected-rank MAE on the soft vectors
    exp_pred = (pred_prob * classes).sum(axis=1)
    exp_true = (soft_true * classes).sum(axis=1)
    emae = float(np.mean(np.abs(exp_pred - exp_true)))

    # Macro-MAE: per-true-class mean ordinal error, then averaged over classes
    abs_err = np.abs(y_pred - y_true)
    per_class = []
    for c in classes:
        m = (y_true == c)
        if m.any():
            per_class.append(float(abs_err[m].mean()))
    macro_mae = float(np.mean(per_class)) if per_class else float('nan')

    # Earth Mover's Distance between soft distributions (ordinal-aware)
    emd = float(np.mean([
        wasserstein_distance(classes, classes, pred_prob[i], soft_true[i])
        for i in range(len(soft_true))
    ]))

    # Multiclass Brier score vs the (argmax) teacher label
    onehot = np.zeros_like(pred_prob)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    brier = float(np.mean(np.sum((pred_prob - onehot) ** 2, axis=1)))

    return {
        'qwk':         float(cohen_kappa_score(y_true, y_pred, weights='quadratic')),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'macro_f1':    float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_mae':   macro_mae,
        'mean_kl':     kl,
        'emd':         emd,
        'exp_mae':     emae,
        'brier':       brier,
        'n':           int(len(y_true)),
    }


def confusion_counts(ord_logp: np.ndarray, soft_true: np.ndarray) -> np.ndarray:
    """4×4 row-normalized confusion matrix (rows = true argmax class)."""
    from sklearn.metrics import confusion_matrix
    y_pred = ord_logp.argmax(axis=1)
    y_true = soft_true.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES))).astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return cm / row_sums


def flag_metrics(flag_logits: np.ndarray, flag_true: np.ndarray,
                 threshold: float = 0.5) -> dict:
    """Flag F1 — reported only to show the head's outputs are redundant
    with the teacher (which scores 1.0 by construction). Both weighted and
    macro variants are emitted for sensitivity reporting."""
    # sigmoid(x) >= t  ⇔  x >= logit(t); avoids exp overflow on large logits.
    logit_thresh = np.log(threshold / (1.0 - threshold))
    y_pred = (flag_logits >= logit_thresh).astype(int)
    y_true = flag_true.astype(int)
    per = f1_score(y_true, y_pred, average=None, zero_division=0)
    weighted = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    return {
        'flag_weighted_f1': weighted,
        'flag_macro_f1':    float(np.mean(per)),
    }


# Clinical stratification: collapse borderline→hypertensive, prediabetic→diabetic
_BP_ELEV = {1, 2}
_DM_ELEV = {1, 2}

_PROFILES = {
    'Overall':                  None,
    'Normal BP & DM':           (lambda bp, dm: bp == 0 and dm == 0),
    'Hypertensive only':        (lambda bp, dm: bp in _BP_ELEV and dm == 0),
    'Diabetes only':            (lambda bp, dm: bp == 0 and dm in _DM_ELEV),
    'Hypertensive + Diabetes':  (lambda bp, dm: bp in _BP_ELEV and dm in _DM_ELEV),
}


def stratified_ordinal(ord_logp, soft_true, persona_cat) -> dict[str, dict]:
    """Ordinal metrics overall + per clinical profile (the stakeholders that
    most need correct warnings)."""
    bp = persona_cat[:, 1]
    dm = persona_cat[:, 2]
    out = {}
    for name, pred in _PROFILES.items():
        if pred is None:
            mask = np.ones(len(bp), dtype=bool)
        else:
            mask = np.array([pred(int(b), int(d)) for b, d in zip(bp, dm)])
        if mask.sum() < 50:                # too few rows to be meaningful
            continue
        out[name] = ordinal_metrics(ord_logp[mask], soft_true[mask])
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 3.  CHECKPOINT EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RunResult:
    label: str
    group: str                 # aggregation group (strips _s<k> suffix)
    w_flag: float              # NaN if unknown
    seed: int | None
    ordinal: dict              # overall ordinal metrics
    flag: dict                 # flag metrics (redundancy demonstration)
    strata: dict               # per-clinical-profile ordinal metrics
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((N_CLASSES, N_CLASSES)))


_SEED_RE = re.compile(r'^(?P<base>.+?)_(?:s|seed)(?P<seed>\d+)$')


def parse_label(label: str) -> tuple[str, int | None]:
    """'wflag0_s1' → ('wflag0', 1);  'full' → ('full', None)."""
    m = _SEED_RE.match(label)
    if m:
        return m.group('base'), int(m.group('seed'))
    return label, None


def infer_w_flag(label: str, ckpt: dict) -> float:
    """Read w_flag from checkpoint hparams/history if present; else parse label."""
    hp = ckpt.get('hparams', {})
    if 'w_flag' in hp and hp['w_flag'] is not None:
        return float(hp['w_flag'])
    hist = ckpt.get('history', {})
    if isinstance(hist, dict) and hist.get('w_flag') is not None:
        return float(hist['w_flag'])
    
    # NEW: Map balanced models to a fixed X-axis value (-0.5) 
    # so they are plotted to the left of w_flag=0.0
    if 'balanced' in label:
        return -0.5
        
    # Parse patterns like wflag0, wflag0.25, w_flag_1.0
    m = re.search(r'w[_-]?flag[_-]?([0-9]*\.?[0-9]+)', label, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return float('nan')


def evaluate_checkpoint(
    label: str,
    path: str,
    eval_set: EvalSet,
    device: torch.device,
    batch_size: int = 512,
) -> RunResult:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(p, map_location=device)

    model = load_model(str(p), device_str=str(device))
    # IMPORTANT: refit nothing — load_model restored the persona normalization
    # buffers from the checkpoint, so inference matches training exactly.

    loader = eval_set.loader(batch_size)
    fl, op, ft, st = collect_predictions(model, loader, device)

    base, seed = parse_label(label)
    res = RunResult(
        label=label,
        group=base,
        w_flag=infer_w_flag(label, ckpt),
        seed=seed,
        ordinal=ordinal_metrics(op, st),
        flag=flag_metrics(fl, ft),
        strata=stratified_ordinal(op, st, eval_set.persona_cat),
        confusion=confusion_counts(op, st),
    )
    print(f"[flaghead] {label:>16s} | w_flag={res.w_flag:<5} "
          f"QWK={res.ordinal['qwk']:.4f}  wF1={res.ordinal['weighted_f1']:.4f}  "
          f"KL={res.ordinal['mean_kl']:.4f}  "
          f"flagWF1={res.flag['flag_weighted_f1']:.4f}")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# 4.  AGGREGATION + REPORTING
# ═══════════════════════════════════════════════════════════════════════════

def results_to_dataframe(results: list[RunResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            'label': r.label, 'group': r.group, 'w_flag': r.w_flag, 'seed': r.seed,
            'qwk': r.ordinal['qwk'],
            'weighted_f1': r.ordinal['weighted_f1'],
            'macro_f1': r.ordinal['macro_f1'],
            'macro_mae': r.ordinal['macro_mae'], 'mean_kl': r.ordinal['mean_kl'],
            'emd': r.ordinal['emd'], 'exp_mae': r.ordinal['exp_mae'],
            'brier': r.ordinal['brier'],
            'n': r.ordinal['n'],
            'flag_weighted_f1': r.flag['flag_weighted_f1'],
            'flag_macro_f1': r.flag['flag_macro_f1'],
        }
        for prof, m in r.strata.items():
            row[f'qwk[{prof}]'] = m['qwk']
            row[f'kl[{prof}]'] = m['mean_kl']
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std across seeds within each group, sorted by w_flag."""
    agg_cols = ['qwk', 'weighted_f1', 'macro_f1', 'macro_mae', 'mean_kl', 'emd',
                'exp_mae', 'brier', 'flag_weighted_f1', 'flag_macro_f1']
    g = df.groupby('group')
    summary = g[agg_cols].agg(['mean', 'std']).reset_index()
    # flatten columns
    summary.columns = ['group'] + [f'{c}_{s}' for c, s in summary.columns[1:]]
    summary['w_flag'] = g['w_flag'].first().values
    summary['n_seeds'] = g.size().values
    return summary.sort_values('w_flag', na_position='last').reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  FIGURES
# ═══════════════════════════════════════════════════════════════════════════

def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"[flaghead] figure → {path}")


def fig_qwk_vs_wflag(summary: pd.DataFrame, df: pd.DataFrame, out_dir: Path):
    """THE money plot: ordinal QWK as a function of the flag-loss weight, with
    seed error bars. Flat line ⇒ flag head earns nothing as an auxiliary task."""
    s = summary.dropna(subset=['w_flag']).sort_values('w_flag')
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(s['w_flag'], s['qwk_mean'],
                yerr=s['qwk_std'].fillna(0.0),
                marker='o', capsize=4, lw=2, color='#1b6ca8')
    # scatter individual seeds for transparency
    sd = df.dropna(subset=['w_flag'])
    ax.scatter(sd['w_flag'], sd['qwk'], color='#1b6ca8', alpha=0.35, s=22, zorder=3)

    # annotate the w_flag=0 baseline
    base = s.loc[s['w_flag'] == 0.0]
    if not base.empty:
        y0 = float(base['qwk_mean'].iloc[0])
        ax.axhline(y0, ls='--', color='#999', lw=1)
        ax.text(s['w_flag'].max(), y0, '  w_flag=0 (no aux head)',
                va='bottom', ha='right', fontsize=8, color='#666')

    ax.set_xlabel('Flag-head loss weight  w_flag')
    ax.set_ylabel('Ordinal QWK (test)')
    ax.set_title('Does the auxiliary flag head help the ordinal head?\n'
                 'Ordinal QWK vs flag-loss weight (mean ± SD over seeds)')
    ax.grid(alpha=0.25)
    _save(fig, out_dir, 'fig_qwk_vs_wflag.png')


def _metric_trend(summary, df, out_dir, metric, ylabel, title, color, marker, fname):
    """Generic 'metric vs w_flag' line plot with seed scatter + error bars."""
    mean_col, std_col = f'{metric}_mean', f'{metric}_std'
    if mean_col not in summary.columns:
        return
    s = summary.dropna(subset=['w_flag']).sort_values('w_flag')
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(s['w_flag'], s[mean_col], yerr=s[std_col].fillna(0.0),
                marker=marker, capsize=4, lw=2, color=color)
    if metric in df.columns:
        sd = df.dropna(subset=['w_flag'])
        ax.scatter(sd['w_flag'], sd[metric], color=color, alpha=0.35, s=22, zorder=3)
    ax.set_xlabel('Flag-head loss weight  w_flag')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    _save(fig, out_dir, fname)


def fig_kl_vs_wflag(summary, df, out_dir):
    _metric_trend(summary, df, out_dir, 'mean_kl',
                  'Mean KL(teacher ‖ student) — lower better',
                  'Ordinal distillation fidelity vs flag-loss weight',
                  '#b8541b', 's', 'fig_kl_vs_wflag.png')


def fig_emd_vs_wflag(summary, df, out_dir):
    _metric_trend(summary, df, out_dir, 'emd',
                  "Earth Mover's Distance — lower better",
                  'Ordinal-aware distance (EMD) vs flag-loss weight\n'
                  '(respects class ordering, unlike KL)',
                  '#6a3d9a', 'D', 'fig_emd_vs_wflag.png')


def fig_macromae_vs_wflag(summary, df, out_dir):
    _metric_trend(summary, df, out_dir, 'macro_mae',
                  'Macro-MAE (per-class) — lower better',
                  'Tail-class ordinal error (Macro-MAE) vs flag-loss weight',
                  '#1f7a4d', '^', 'fig_macromae_vs_wflag.png')


def fig_brier_vs_wflag(summary, df, out_dir):
    _metric_trend(summary, df, out_dir, 'brier',
                  'Brier score (vs teacher argmax) — lower better',
                  'Probabilistic fidelity (Brier) vs flag-loss weight',
                  '#a83279', 'v', 'fig_brier_vs_wflag.png')


def fig_confusion_grid(results: list[RunResult], out_dir: Path):
    """Row-normalized 5×5 confusion matrix per group (seed-averaged).

    Splits the monolithic grid into thematic sub-figures by ablation study,
    so each chapter gets a clean, readable plot instead of one crowded wall.
    Also emits the full grid for reference."""
    from collections import defaultdict
    by_group: dict[str, list[np.ndarray]] = defaultdict(list)
    wflag: dict[str, float] = {}
    for r in results:
        by_group[r.group].append(r.confusion)
        wflag[r.group] = r.w_flag
    groups = sorted(by_group.keys(),
                    key=lambda g: np.nan_to_num(wflag[g], nan=1e9))
    if not groups:
        return
    labels = [l[:3] for l in CLASS_LABELS]

    def _draw_panel(ax, g):
        cm = np.mean(by_group[g], axis=0)
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        wf = wflag[g]
        ax.set_title(f'{g}\n(w_flag={wf:g})' if not np.isnan(wf) else g, fontsize=10)
        ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
        ax.set_xticklabels(labels, fontsize=9, rotation=45, ha='right')
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel('pred', fontsize=9); ax.set_ylabel('true', fontsize=9)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center',
                        fontsize=8, color='white' if cm[i, j] > 0.5 else '#333')

    # ── Thematic sub-figures (one per ablation study) ─────────────────────
    themes = {
        'persona':      [g for g in groups if g in ('persona_on', 'persona_off')],
        'aggregation':  [g for g in groups if g in ('deepsets', 'deepsets_sum', 'deepsets_all', 'naive')],
        'softlabel':    [g for g in groups if g in ('soft', 'hard')],
        'flagweight':   [g for g in groups if g.startswith('wflag')],
        'samplesize':   [g for g in groups if g.startswith('n') and g[1:].isdigit()],
        'balancing':    [g for g in groups if g in ('persona_on', 'balanced')],
    }
    for theme, grps in themes.items():
        if not grps:
            continue
        ncol = len(grps)
        fig, axes = plt.subplots(1, ncol, figsize=(3.8 * ncol, 3.8), squeeze=False)
        for idx, g in enumerate(grps):
            _draw_panel(axes[0][idx], g)
        fig.suptitle(f'Confusion matrices — {theme} ablation (seed-averaged)',
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        _save(fig, out_dir, f'fig_conf_{theme}.png')

    # ── Full grid (kept for completeness / appendix) ──────────────────────
    ncol = min(len(groups), 4)
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow),
                             squeeze=False)
    for idx, g in enumerate(groups):
        _draw_panel(axes[idx // ncol][idx % ncol], g)
    for idx in range(len(groups), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis('off')
    fig.suptitle('Row-normalized ordinal confusion matrices (seed-averaged)',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, out_dir, 'fig_confusion_grid.png')


def fig_clinical_strata(df: pd.DataFrame, out_dir: Path):
    """Grouped bars: ordinal QWK per clinical profile, one bar cluster per
    w_flag group. Shows whether hypertensive/diabetic rows specifically benefit
    from the auxiliary head."""
    prof_cols = [c for c in df.columns if c.startswith('qwk[')]
    if not prof_cols:
        return
    profiles = [c[len('qwk['):-1] for c in prof_cols]
    grp = df.groupby('group')
    groups = sorted(grp.groups.keys(),
                    key=lambda g: (np.nan_to_num(grp.get_group(g)['w_flag'].iloc[0],
                                                 nan=1e9)))
    means = {g: grp.get_group(g)[prof_cols].mean() for g in groups}

    x = np.arange(len(profiles))
    width = 0.8 / max(len(groups), 1)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    cmap = plt.get_cmap('viridis')
    for i, g in enumerate(groups):
        wf = grp.get_group(g)['w_flag'].iloc[0]
        lbl = f'{g} (w_flag={wf})' if not np.isnan(wf) else g
        ax.bar(x + i * width, means[g].values, width, label=lbl,
               color=cmap(i / max(len(groups) - 1, 1)))
    ax.set_xticks(x + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(profiles, rotation=35, ha='right', fontsize=9)
    ax.set_ylabel('Ordinal QWK')
    ax.set_title('Ordinal QWK by clinical profile across ablation groups')
    ax.legend(fontsize=8, ncol=1, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(alpha=0.2, axis='y')
    fig.subplots_adjust(bottom=0.22, right=0.78)
    _save(fig, out_dir, 'fig_clinical_strata.png')


def fig_flag_redundancy(summary: pd.DataFrame, out_dir: Path):
    """Bar of learned flag-head macro-F1 per group, with a reference line at
    1.0 (the deterministic teacher). Visual argument that the head's OUTPUTS
    are an approximation you don't need — the teacher is exact."""
    s = summary.copy()
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{g}\n(w_flag={wf})" if not np.isnan(wf) else g
              for g, wf in zip(s['group'], s['w_flag'])]
    ax.bar(labels, s['flag_weighted_f1_mean'].values,
           yerr=s['flag_weighted_f1_std'].fillna(0.0).values,
           capsize=4, color='#5a7d5a')
    ax.axhline(1.0, ls='--', color='crimson', lw=1.5,
               label='Deterministic teacher (exact = 1.0)')
    ax.set_ylabel('Learned flag-head weighted F1')
    ax.set_ylim(0, 1.05)
    ax.set_title('Flag-head outputs are an approximation;\nthe if-else teacher is exact')
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.setp(ax.get_xticklabels(), fontsize=8, rotation=25, ha='right')
    ax.grid(alpha=0.2, axis='y')
    fig.subplots_adjust(right=0.78, bottom=0.22)
    _save(fig, out_dir, 'fig_flag_redundancy.png')


def write_verdict(summary: pd.DataFrame, out_dir: Path):
    """Emit a plain-text decision following the pre-registered rule."""
    s = summary.dropna(subset=['w_flag']).sort_values('w_flag')
    lines = ['NutriContext — Auxiliary Flag-Head Ablation: Verdict',
             '=' * 56, '']
    if len(s) < 2 or 0.0 not in set(s['w_flag']):
        lines.append('Insufficient sweep to render a verdict '
                     '(need w_flag=0 plus at least one positive weight).')
    else:
        base = s.loc[s['w_flag'] == 0.0].iloc[0]
        best = s.loc[s['qwk_mean'].idxmax()]
        q0 = float(base['qwk_mean'])
        qb = float(best['qwk_mean'])
        sd0 = base['qwk_std']
        sdb = best['qwk_std']
        sd0 = 0.0 if (sd0 is None or np.isnan(sd0)) else float(sd0)
        sdb = 0.0 if (sdb is None or np.isnan(sdb)) else float(sdb)
        delta = qb - q0
        n0 = int(base.get('n_seeds', 1) or 1)
        nb = int(best.get('n_seeds', 1) or 1)
        single_seed = (n0 < 2) or (nb < 2)

        lines += [
            f'w_flag=0 (no aux head)  : QWK = {q0:.4f} ± {sd0:.4f}  (n_seeds={n0})',
            f'best w_flag={best["w_flag"]:<6}    : QWK = {qb:.4f} ± {sdb:.4f}  (n_seeds={nb})',
            f'Δ QWK (best − baseline) : {delta:+.4f}',
            '',
        ]

        if single_seed:
            # No variance estimate → cannot separate signal from seed noise.
            lines += [
                'VERDICT: INCONCLUSIVE — only one seed per weight, so QWK '
                'variance is unknown and the difference cannot be distinguished '
                'from seed noise.',
                '  → Re-run the sweep with ≥3 seeds per weight (train subcommand '
                'with --seeds 0 1 2) before drawing a conclusion.',
                f'  → Provisional read: Δ QWK = {delta:+.4f} '
                f'({"favours keeping" if delta > 0 else "favours dropping"} the '
                'head), but treat as a hint, not evidence.',
            ]
        else:
            # 1-SD overlap test (swap in a paired t-test if seeds are aligned).
            overlap = (qb - sdb) <= (q0 + sd0)
            if overlap or delta <= 0:
                lines += [
                    'VERDICT: The auxiliary flag head does NOT improve the ordinal '
                    'head beyond seed noise.',
                    '  → Drop the flag head from the trained model.',
                    '  → Serve all 27 clinical warnings from warning_teacher '
                    '(exact if-else lookup).',
                ]
            else:
                lines += [
                    'VERDICT: The auxiliary flag head IS a load-bearing regulariser '
                    'for the ordinal head.',
                    f'  → Keep the head (best at w_flag={best["w_flag"]}); it lifts '
                    f'ordinal QWK by {delta:+.4f}.',
                    '  → STILL serve clinical warnings from warning_teacher at '
                    'inference; never expose the head\'s approximate flags to '
                    'hypertensive/diabetic users.',
                ]
    txt = '\n'.join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'VERDICT.txt').write_text(txt + '\n', encoding='utf-8')
    print('\n' + txt + '\n')


# ═══════════════════════════════════════════════════════════════════════════
# 6.  SUBCOMMAND: train
# ═══════════════════════════════════════════════════════════════════════════

def run_training_sweep(
    off_df,
    weights: list[float],
    seeds: list[int],
    ckpt_dir: str | Path,
    *,
    data_seed: int = 42,
    n_samples: int = 500_000,
    n_perturb: int = 10,
    batch_size: int = 1024,
    lr: float = 1e-3,
    epochs: int = 50,
    progress_cb=None,
) -> list[dict]:
    """
    Run the full w_flag × seed sweep with a shared, paired training dataset.

    Returns the manifest (list of per-run dicts). Used by both the CLI
    (cmd_train) and the Streamlit Tab 7 UI.

    progress_cb is an optional callable invoked with (stage, info) where stage
    is one of:
      'dataset_start'   info: dict(n_samples, n_perturb, data_seed)
      'dataset_done'    info: dict(n_total_runs)
      'run_start'       info: dict(run_idx, total_runs, label, w_flag, seed)
      'run_done'        info: dict(run_idx, total_runs, label, entry)
      'sweep_done'      info: dict(manifest_path, manifest)

    A no-op default lets the function run quietly under unit tests.
    """
    cb = progress_cb or (lambda stage, info: None)
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Generate the shared training dataset ONCE (paired design) ────────
    cb('dataset_start', dict(n_samples=n_samples, n_perturb=n_perturb,
                             data_seed=data_seed))
    print(f"\n=== Generating shared training dataset "
          f"(n_samples={n_samples:,}, n_perturb={n_perturb}, "
          f"data_seed={data_seed}) ===")
    logs, news, flags, softs, pcat, pcont = generate_dataset(
        off_df, n_samples=n_samples, n_perturb=n_perturb, seed=data_seed,
    )
    total_runs = len(weights) * len(seeds)
    cb('dataset_done', dict(n_total_runs=total_runs))
    print(f"[flaghead] Dataset ready. Beginning sweep over "
          f"{len(weights)} weight(s) × {len(seeds)} seed(s) "
          f"= {total_runs} training runs.\n")

    # ── Sweep ────────────────────────────────────────────────────────────
    manifest: list[dict] = []
    run_idx = 0
    for w in weights:
        for seed in seeds:
            run_idx += 1
            tag = f'wflag{float(w):g}_s{int(seed)}'
            save_path = ckpt_dir / f'{tag}.pt'
            cb('run_start', dict(run_idx=run_idx, total_runs=total_runs,
                                 label=tag, w_flag=float(w), seed=int(seed)))
            print(f"\n=== Training {tag}  (w_flag={w}, init_seed={seed}) "
                  f"[{run_idx}/{total_runs}] ===")

            model, history = train_model_pytorch(
                logs, news, flags, softs, pcat, pcont,
                use_persona=True,
                w_flag=float(w), w_ord=1.0,
                n_epochs=epochs, batch_size=batch_size, lr=lr,
                seed=int(seed),
                save_path=str(save_path),
            )
            # Stamp metadata into the checkpoint so eval can recover it.
            ckpt = torch.load(save_path, map_location='cpu')
            ckpt['hparams']['w_flag'] = float(w)
            ckpt['hparams']['w_ord'] = 1.0
            ckpt.setdefault('history', {})
            ckpt['history']['w_flag'] = float(w)
            ckpt['history']['seed'] = int(seed)
            ckpt['history']['data_seed'] = int(data_seed)
            torch.save(ckpt, save_path)

            entry = {
                'label': tag, 'path': str(save_path), 'w_flag': float(w),
                'seed': int(seed), 'data_seed': int(data_seed),
                'test_ord_qwk': history.get('test_ord_qwk'),
                'test_ord_kl': history.get('test_ord_kl'),
                'test_flag_macro_f1': history.get('test_flag_macro_f1'),
            }
            manifest.append(entry)
            cb('run_done', dict(run_idx=run_idx, total_runs=total_runs,
                                label=tag, entry=entry))

    manifest_path = ckpt_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    cb('sweep_done', dict(manifest_path=str(manifest_path), manifest=manifest))
    print(f"\n[flaghead] Wrote training manifest → {manifest_path}")
    return manifest


def cmd_train(args):
    off_df = load_off(args.off)
    manifest = run_training_sweep(
        off_df,
        weights=list(args.weights),
        seeds=list(args.seeds),
        ckpt_dir=args.ckpt_dir,
        data_seed=args.data_seed,
        n_samples=args.n_samples,
        n_perturb=args.n_perturb,
        batch_size=args.batch,
        lr=args.lr,
        epochs=args.epochs,
    )
    print("[flaghead] Now run the 'eval' subcommand pointing --ckpt at these files,")
    print("           or pass --manifest", Path(args.ckpt_dir) / 'manifest.json')

    # Chain straight into evaluation if an OFF set is available (it is).
    if args.then_eval:
        ckpt_args = [f"{m['label']}={m['path']}" for m in manifest]
        eval_ns = argparse.Namespace(
            ckpt=ckpt_args, manifest=None, off=args.off, n_test=args.n_test,
            n_perturb=args.n_perturb, eval_cache=args.eval_cache,
            out_csv=args.out_csv, out_dir=args.out_dir, batch=args.batch,
            device=args.device,
        )
        cmd_eval(eval_ns)


# ═══════════════════════════════════════════════════════════════════════════
# 7.  SUBCOMMAND: eval
# ═══════════════════════════════════════════════════════════════════════════

def _resolve_device(flag: str) -> torch.device:
    if flag == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(flag)


def cmd_eval(args):
    device = _resolve_device(args.device)

    # Collect (label, path) pairs from --ckpt and/or --manifest
    pairs: list[tuple[str, str]] = []
    if args.manifest:
        man = json.loads(Path(args.manifest).read_text())
        pairs += [(m['label'], m['path']) for m in man]
    for spec in (args.ckpt or []):
        if '=' not in spec:
            raise ValueError(f"--ckpt must be LABEL=PATH, got: {spec}")
        label, path = spec.split('=', 1)
        pairs.append((label, path))
    if not pairs:
        raise SystemExit("No checkpoints provided. Use --ckpt LABEL=PATH or --manifest.")

    # Build the single shared eval set
    if args.off:
        off_df = load_off(args.off)
        eval_set = build_eval_set(
            off_df, n_test=args.n_test, n_perturb=args.n_perturb,
            cache_path=args.eval_cache,
        )
    elif args.eval_cache and Path(args.eval_cache).exists():
        eval_set = build_eval_set(None, cache_path=args.eval_cache)  # type: ignore[arg-type]
    else:
        raise SystemExit("Provide --off to build an eval set, or --eval_cache "
                         "pointing at a previously cached one.")

    results = [evaluate_checkpoint(lbl, pth, eval_set, device, args.batch)
               for lbl, pth in pairs]

    df = results_to_dataframe(results)
    summary = aggregate_by_group(df)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    summary.to_csv(Path(args.out_csv).with_suffix('.summary.csv'), index=False)
    print(f"\n[flaghead] Per-run table   → {args.out_csv}")
    print(f"[flaghead] Aggregated table → {Path(args.out_csv).with_suffix('.summary.csv')}")

    # Flag-weight sweep figures: restrict to the four w_flag ablation arms only.
    # Every arm that lacks an explicit w_flag in its checkpoint is assigned 1.0
    # by infer_w_flag(), so persona_off, hard, naive, balanced, soft, etc. all
    # pile up at x=1.0 and corrupt the line plots and verdict comparison.
    # Filter once here and pass clean slices to each affected figure.
    # The full df/summary are still written to the CSVs above.
    _WFLAG_GROUPS = {'wflag0', 'wflag0.25', 'wflag0.5', 'wflag1'}
    df_sweep      = df     [df     ['group'].isin(_WFLAG_GROUPS)].copy()
    summary_sweep = summary[summary['group'].isin(_WFLAG_GROUPS)].copy()

    fig_qwk_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_kl_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_emd_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_macromae_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_brier_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_clinical_strata(df_sweep, out_dir)   # sweep arms only for thesis fig
    fig_confusion_grid(results, out_dir)     # uses themed filtering internally
    fig_flag_redundancy(summary_sweep, out_dir)
    write_verdict(summary_sweep, out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# 8.  CLI
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# 8.  SUBCOMMAND: study  — one-shot ablation studies (the contribution ladder)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Study:
    name: str
    axis: str                 # human-readable lever (report + figure title)
    baseline: str             # group used as the Delta reference
    headline: str             # primary metric: 'qwk' | 'flag_macro_f1'
    shared_data: bool         # True: ONE dataset for all variants (paired);
                              # False: the data IS the lever, regenerate per variant
    variants: list[dict]      # each: {'group': str, 'train': {...}, 'data': {...}}


STUDIES: dict[str, Study] = {
    # 1 — headline: is the persona pathway load-bearing?
    'persona': Study(
        'persona', 'Persona conditioning', baseline='persona_on', headline='qwk',
        shared_data=True,
        variants=[{'group': 'persona_on',  'train': {'use_persona': True}},
                  {'group': 'persona_off', 'train': {'use_persona': False}}]),
    # 3 — does Deep Sets pooling beat naive aggregation?
    'aggregation': Study(
        'aggregation', 'Set aggregation', baseline='deepsets', headline='qwk',
        shared_data=True,
        variants=[{'group': 'deepsets',     'train': {'pool': 'deepsets'}},
                  {'group': 'deepsets_sum', 'train': {'pool': 'deepsets_sum'}},
                  {'group': 'deepsets_all', 'train': {'pool': 'deepsets_all'}},
                  {'group': 'naive',        'train': {'pool': 'naive'}}]),
    # 4 — flag-head weight sweep (auxiliary-task benefit to the ordinal head)
    'flagweight': Study(
        'flagweight', 'Flag-head weight lambda_f', baseline='wflag1',
        headline='flag_macro_f1', shared_data=True,
        variants=[{'group': f'wflag{w:g}', 'train': {'w_flag': w}}
                  for w in (0.0, 0.25, 0.5, 1.0)]),
    # 5 — learning curve: QWK vs training-set size
    'samplesize': Study(
        'samplesize', 'Training-set size', baseline='n500000', headline='qwk',
        shared_data=False,
        variants=[{'group': f'n{n}', 'data': {'n_samples': n}}
                  for n in (50_000, 100_000, 250_000, 500_000)]),
    # 6 — soft (perturbed) vs hard (deterministic) ordinal labels
    'softlabel': Study(
        'softlabel', 'Soft vs hard labels', baseline='soft', headline='qwk',
        shared_data=False,
        variants=[{'group': 'hard', 'data': {'n_perturb': 0}},
                  {'group': 'soft', 'data': {'n_perturb': 10}}]),
    # 7 — soft-label bandwidth robustness (B4): vary perturbation magnitude at
    #     fixed n_perturb. bw50 (±5%) is the canonical baseline.
    'bandwidth': Study(
        'bandwidth', 'Soft-label bandwidth', baseline='bw50', headline='qwk',
        shared_data=False,
        variants=[{'group': f'bw{int(f*1000):d}',
                   'data': {'n_perturb': 10, 'perturb_frac': f}}
                  for f in (0.025, 0.05, 0.10, 0.20)]),
    'persona_sumpool': Study(
    'persona_sumpool', 'Persona (sum+max)', baseline='persona_on', headline='qwk',
    shared_data=True,
    variants=[{'group': 'persona_on',  'train': {'pool': 'deepsets_sum', 'use_persona': True}},
              {'group': 'persona_off', 'train': {'pool': 'deepsets_sum', 'use_persona': False}}]),
}


def run_study(
    study_name: str,
    off_df: pd.DataFrame,
    eval_set: EvalSet,
    device: torch.device,
    *,
    seeds: list[int],
    ckpt_dir: str | Path,
    data_seed: int = 42,
    n_samples: int = 500_000,
    n_perturb: int = 10,
    epochs: int = 50,
    batch_size: int = 1024,
    lr: float = 1e-3,
    progress_cb=None,
) -> list[RunResult]:
    """Train every variant x seed of one study and evaluate each on the SHARED
    fixed eval_set. Model/loss-lever studies (persona, aggregation, flagweight)
    share ONE training dataset -> a clean paired comparison; data-lever studies
    (samplesize, softlabel) regenerate the dataset per variant."""
    if study_name not in STUDIES:
        raise KeyError(f"unknown study {study_name!r}; choose from {list(STUDIES)}")
    study = STUDIES[study_name]
    cb = progress_cb or (lambda stage, info: None)
    ckpt_dir = Path(ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_data = dict(n_samples=n_samples, n_perturb=n_perturb)
    shared = None
    if study.shared_data:
        print(f"[study:{study_name}] generating ONE shared dataset "
              f"(n_samples={n_samples:,}, n_perturb={n_perturb}, seed={data_seed}) ...")
        shared = generate_dataset(off_df, seed=data_seed, **base_data)

    results: list[RunResult] = []
    total = len(study.variants) * len(seeds); idx = 0
    cb('study_start', dict(study=study_name, total=total))
    for v in study.variants:
        for seed in seeds:
            idx += 1
            tag  = f"{v['group']}_s{seed}"
            save = ckpt_dir / f"{study_name}__{tag}.pt"

            if study.shared_data:
                data = shared
            else:
                dk = {**base_data, **v.get('data', {})}
                print(f"[study:{study_name}] {tag}: dataset {dk} "
                      f"(data_seed={data_seed + seed}) ...")
                data = generate_dataset(off_df, seed=data_seed + seed, **dk)

            tk = dict(use_persona=True, pool='deepsets', w_flag=1.0, w_ord=1.0,
                      n_epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
            tk.update(v.get('train', {}))
            cfg = {k: tk[k] for k in ('use_persona', 'pool', 'w_flag')}
            cb('run_start', dict(idx=idx, total=total, tag=tag))
            print(f"\n=== [{study_name}] {tag}  [{idx}/{total}]  {cfg} ===")

            model, _ = train_model_pytorch(*data, save_path=str(save), **tk)

            # Stamp metadata so evaluate_checkpoint / later reloads recover it.
            ck = torch.load(save, map_location='cpu')
            ck.setdefault('hparams', {}).update(
                {k: tk[k] for k in ('use_persona', 'pool', 'w_flag') if k in tk})
            ck.setdefault('history', {}).update(
                dict(seed=seed, study=study_name, group=v['group']))
            torch.save(ck, save)

            rr = evaluate_checkpoint(tag, str(save), eval_set, device, batch_size=batch_size)
            rr.group = v['group']                       # clean grouping regardless of label parsing
            results.append(rr)
            cb('run_done', dict(idx=idx, total=total, tag=tag))
    cb('study_done', dict(study=study_name, n=len(results)))
    return results


def report_study(study_name: str, results: list[RunResult], out_dir: Path) -> pd.DataFrame:
    """Per-group mean +/- std table, Delta vs baseline on the headline metric,
    a bar figure with error bars, and a CSV (incl. per-stratum QWK = study 2)."""
    study = STUDIES[study_name]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = results_to_dataframe(results)
    df.to_csv(out_dir / f'study_{study_name}.csv', index=False)

    g = df.groupby('group')
    summ = g.agg(qwk_mean=('qwk', 'mean'), qwk_std=('qwk', 'std'),
                 flagf1_mean=('flag_macro_f1', 'mean'), flagf1_std=('flag_macro_f1', 'std'),
                 kl_mean=('mean_kl', 'mean'), n=('seed', 'count')).reset_index()

    mcol, scol = (('qwk_mean', 'qwk_std') if study.headline == 'qwk'
                  else ('flagf1_mean', 'flagf1_std'))
    base_row = summ.loc[summ.group == study.baseline]
    base_val = float(base_row[mcol].iloc[0]) if len(base_row) else float('nan')

    print(f"\n{'=' * 70}")
    print(f"STUDY: {study.name}  -  {study.axis}")
    print(f"  primary metric: {study.headline}   baseline: {study.baseline}")
    print(f"  {'group':<14}{'QWK':>15}{'flagF1':>15}{'d_' + study.headline:>12}   n")
    order = [v['group'] for v in study.variants]
    for grp in order:
        r = summ.loc[summ.group == grp]
        if not len(r):
            continue
        r = r.iloc[0]
        delta = float(r[mcol]) - base_val
        dstr  = '(base)' if grp == study.baseline else f"{delta:+.4f}"
        print(f"  {grp:<14}{r.qwk_mean:>7.4f}+/-{r.qwk_std:<5.4f}"
              f"{r.flagf1_mean:>7.4f}+/-{r.flagf1_std:<5.4f}{dstr:>12}   {int(r.n)}")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    sub = summ.set_index('group').reindex(order)
    ax.bar(range(len(order)), sub[mcol].values, yerr=sub[scol].values,
           capsize=4, color='#3b7dd8', alpha=0.85)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=20, ha='right')
    ax.set_ylabel(study.headline.upper()); ax.set_title(f'{study.name}: {study.axis}')
    ax.grid(axis='y', alpha=0.3)
    _save(fig, out_dir, f'study_{study_name}')
    return summ


def cmd_study(args):
    off_df   = load_off(args.off)
    device   = _resolve_device(args.device)
    eval_set = build_eval_set(off_df, n_test=args.n_test, n_perturb=args.eval_perturb,
                              seed=args.eval_seed, cache_path=args.eval_cache)
    names    = list(STUDIES) if args.name == 'all' else [args.name]
    out_dir  = Path(args.out_dir)
    for name in names:
        print(f"\n{'#' * 70}\n# RUNNING STUDY: {name}\n{'#' * 70}")
        results = run_study(
            name, off_df, eval_set, device,
            seeds=list(args.seeds), ckpt_dir=Path(args.ckpt_dir) / name,
            data_seed=args.data_seed, n_samples=args.n_samples, n_perturb=args.n_perturb,
            epochs=args.epochs, batch_size=args.batch, lr=args.lr,
        )
        report_study(name, results, out_dir)
    print(f"\n[study] done. Tables + figures in {out_dir}/")



def cmd_plot(args):
    """Regenerate the flag-weight-sweep figures from an existing per-run CSV.

    Reads flaghead_eval.csv (produced by 'eval' or 'train'), reconstructs the
    aggregated summary, applies the _WFLAG_GROUPS filter that cmd_eval now uses,
    and writes all five ordinal-metric line plots, the clinical-strata bar chart,
    the flag-redundancy bar, and the verdict text.

    fig_confusion_grid is NOT regenerated here because it requires the raw
    confusion matrices stored in RunResult objects, which are not serialised to
    the CSV. Those panels should already be on disk from the original eval run.
    """
    import pandas as pd

    raw_csv = Path(args.csv)
    if not raw_csv.exists():
        raise SystemExit(f"[plot] CSV not found: {raw_csv}\n"
                         f"       Run 'eval' or 'train' first to produce it.")

    df = pd.read_csv(raw_csv)
    print(f"[plot] Loaded {len(df)} rows from {raw_csv}.")

    summary = aggregate_by_group(df)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Restrict to the four true flag-weight sweep arms.
    # All other arms (persona_off, hard, naive, balanced, etc.) default to
    # w_flag=1.0 in infer_w_flag() and would pile up at x=1.0, corrupting the
    # line plots and the verdict comparison.
    _WFLAG_GROUPS = {'wflag0', 'wflag0.25', 'wflag0.5', 'wflag1'}
    df_sweep      = df     [df     ['group'].isin(_WFLAG_GROUPS)].copy()
    summary_sweep = summary[summary['group'].isin(_WFLAG_GROUPS)].copy()

    if df_sweep.empty:
        raise SystemExit(
            f"[plot] No rows found for groups {_WFLAG_GROUPS} in {raw_csv}.\n"
            f"       Groups present: {sorted(df['group'].unique())}"
        )

    print(f"[plot] Flag-weight sweep: {len(df_sweep)} rows "
          f"across {df_sweep['group'].nunique()} groups "
          f"({sorted(df_sweep['group'].unique())})")

    fig_qwk_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_kl_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_emd_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_macromae_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_brier_vs_wflag(summary_sweep, df_sweep, out_dir)
    fig_clinical_strata(df_sweep, out_dir)
    fig_flag_redundancy(summary_sweep, out_dir)
    write_verdict(summary_sweep, out_dir)

    print(f"[plot] Done. Figures written to {out_dir}/")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Auxiliary flag-head ablation: does the flag-loss help the '
                    'ordinal head? (Warnings themselves are served by the '
                    'deterministic teacher.)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest='command', required=True)

    # ── train
    pt = sub.add_parser('train', help='Train a w_flag sweep across seeds.')
    pt.add_argument('--off', required=True, help='OFF TSV/ZIP path.')
    pt.add_argument('--weights', type=float, nargs='+', default=[0.0, 0.25, 0.5, 1.0],
                    help='Flag-loss weights to sweep.')
    pt.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                    help='Optimisation/init seeds per weight (for error bars). '
                         'Controls train/val/test split and model init only; '
                         'training data is shared across all runs.')
    pt.add_argument('--data_seed', type=int, default=42,
                    help='Seed for the SHARED training dataset. Held fixed across '
                         'all (w_flag, seed) runs so the ablation is a paired '
                         'comparison on identical data.')
    pt.add_argument('--n_samples', type=int, default=200_000)
    pt.add_argument('--n_perturb', type=int, default=5)
    pt.add_argument('--epochs', type=int, default=50)
    pt.add_argument('--batch', type=int, default=512)
    pt.add_argument('--lr', type=float, default=1e-3)
    pt.add_argument('--ckpt_dir', default='flaghead_ckpts')
    pt.add_argument('--n_test', type=int, default=30_000, help='Eval-set size if --then_eval.')
    pt.add_argument('--eval_cache', default='flaghead_evalset.npz')
    pt.add_argument('--out_csv', default='flaghead_ablation.csv')
    pt.add_argument('--out_dir', default='flaghead_figs')
    pt.add_argument('--device', default='auto')
    pt.add_argument('--then_eval', action='store_true', default=True,
                    help='Run evaluation immediately after training.')
    pt.add_argument('--no_then_eval', dest='then_eval', action='store_false')
    pt.set_defaults(func=cmd_train)

    # ── eval
    pe = sub.add_parser('eval', help='Evaluate uploaded/previous checkpoints.')
    pe.add_argument('--ckpt', action='append', metavar='LABEL=PATH',
                    help='Checkpoint as LABEL=PATH. Repeatable. Labels like '
                         'name_s0/name_s1 are grouped for seed variance.')
    pe.add_argument('--manifest', default=None,
                    help='manifest.json from a previous train run (alternative '
                         'to repeated --ckpt).')
    pe.add_argument('--off', default=None, help='OFF TSV/ZIP to build eval set.')
    pe.add_argument('--n_test', type=int, default=30_000)
    pe.add_argument('--n_perturb', type=int, default=5)
    pe.add_argument('--eval_cache', default='flaghead_evalset.npz',
                    help='Cache path for the shared eval set (reused across runs).')
    pe.add_argument('--out_csv', default='flaghead_eval.csv')
    pe.add_argument('--out_dir', default='flaghead_figs')
    pe.add_argument('--batch', type=int, default=512)
    pe.add_argument('--device', default='auto')
    pe.set_defaults(func=cmd_eval)

    # ── study  (one-shot ablation studies — the contribution ladder)
    ps = sub.add_parser('study',
                        help='One-shot ablation study: persona / aggregation / '
                             'flagweight / samplesize / softlabel / all.')
    ps.add_argument('--name', required=True, choices=list(STUDIES) + ['all'])
    ps.add_argument('--off', required=True, help='OFF TSV/ZIP path.')
    ps.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                    help='Seeds per variant (>=3 recommended for error bars).')
    ps.add_argument('--data_seed', type=int, default=42)
    ps.add_argument('--n_samples', type=int, default=500_000,
                    help='Training-set size (samplesize study overrides per variant).')
    ps.add_argument('--n_perturb', type=int, default=10,
                    help='Soft-label perturbations (softlabel study overrides per variant).')
    ps.add_argument('--epochs', type=int, default=50)
    ps.add_argument('--batch', type=int, default=1024)
    ps.add_argument('--lr', type=float, default=1e-3)
    ps.add_argument('--ckpt_dir', default='study_ckpts')
    ps.add_argument('--out_dir', default='study_figs')
    ps.add_argument('--n_test', type=int, default=30_000, help='Fixed eval-set size.')
    ps.add_argument('--eval_perturb', type=int, default=5)
    ps.add_argument('--eval_seed', type=int, default=12345,
                    help='Eval-set seed (distinct from training seeds).')
    ps.add_argument('--eval_cache', default='study_evalset.npz')
    ps.add_argument('--device', default='auto')
    ps.set_defaults(func=cmd_study)

    # ── plot  (regenerate figures from an existing CSV — no checkpoints needed)
    pp = sub.add_parser(
        'plot',
        help='Regenerate thesis figures from an existing per-run CSV. '
             'No checkpoints or OFF database required.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    pp.add_argument('--csv', default='flaghead_eval.csv',
                    help='Per-run CSV produced by the eval or train subcommand '
                         '(e.g. flaghead_eval.csv).')
    pp.add_argument('--out_dir', default='flaghead_figs',
                    help='Directory to write figures into.')
    pp.set_defaults(func=cmd_plot)

    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == '__main__':
    main()