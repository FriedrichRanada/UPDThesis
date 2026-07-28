"""
train_nutricontext.py — Data Generation & Training Pipeline
============================================================
Run standalone:
    python train_nutricontext.py

Or import into Streamlit:
    from train_nutricontext import generate_dataset, train_model_pytorch

Requirements:
    pip install torch pandas numpy scikit-learn tqdm
"""

from __future__ import annotations

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Local modules
from warning_teacher import (
    NUTRIENTS,
    label_sample,
    N_FLAGS,
)
from pdri_reference import (
    PDRI_PERSONAS, PAL_REF, REF_WEIGHT_KG, REF_AGE_YR, BANDS,
    personalize_persona, PAL_LEVELS, ref_height_cm, anthro_z_features,
)
from nutricontext_model import (
    NutriContextNet, NutriContextDataset, NutriContextLoss,
    evaluate_flags, evaluate_ordinal,
    MAX_LOG_LEN, N_NUTRIENTS, N_CLASSES,
)

# ---------------------------------------------------------------------------
# 1.  PERSONA AXES - categorical + continuous anthropometrics
# ---------------------------------------------------------------------------
# PDRI_PERSONAS (27 bands) is imported from pdri_reference - the single rulebook
# source. 4 categorical axes: life_stage (27), bp (3), dm (3), bmi_goal (3).
# 4 continuous axes: weight_kg, height_cm, age_yr, pal. Anthropometric sampling
# ranges come from LIFE_STAGE_ANTHRO below (PDRI reference weights + WHO/PDRI
# reference heights via growth_reference).

BP_LEVELS:        list[str] = ['normal', 'borderline', 'hypertensive']
DM_LEVELS:        list[str] = ['normal', 'prediabetic', 'diabetic']
BMI_GOAL_LEVELS:  list[str] = ['maintain', 'lose', 'gain']

PAL_RANGE_DEFAULT      = (1.40, 2.20)   # FAO/WHO/UNU 2004
PAL_RANGE_OLDER_ADULT  = (1.40, 1.85)   # reduced upper end for 60+


def _life_stage(
    sex: str, age_lo: int, age_hi: int,
    w_ref: float, h_ref: float,
    w_frac: float, h_frac: float,
    *,
    preg_lact: bool = False,
    pal_range: tuple = PAL_RANGE_DEFAULT,
) -> dict:
    """Build a LIFE_STAGE_ANTHRO entry."""
    return dict(
        sex=sex, age_lo=age_lo, age_hi=age_hi,
        w_ref=w_ref, h_ref=h_ref,
        w_lo=w_ref * (1 - w_frac), w_hi=w_ref * (1 + w_frac),
        h_lo=h_ref * (1 - h_frac), h_hi=h_ref * (1 + h_frac),
        preg_lact=preg_lact,
        pal_lo=pal_range[0], pal_hi=pal_range[1],
    )


# Re-keyed to the 27 PDRI bands. Reference weights from pdri_reference (PDRI
# Table 1); reference heights from growth_reference (WHO median height-for-age
# for children, PDRI 165/154 for adults). Child weight spreads are widened so
# the full BMI-for-age range (thinness..obesity) is reachable in sampling -
# obese children MUST appear in the data for the growth-protective path to train.
_BAND_AGE_SPAN = {
    '1-2': (1, 3), '3-5': (3, 6), '6-9': (6, 10), '10-12': (10, 13),
    '13-15': (13, 16), '16-18': (16, 19), '19-29': (19, 30), '30-49': (30, 50),
    '50-59': (50, 60), '60-69': (60, 70), '70+': (70, 90),
}
def _wfrac(band):
    if band in ('1-2', '3-5', '6-9'):       return 0.30   # young children
    if band in ('10-12', '13-15', '16-18'): return 0.35   # adolescents
    return 0.35                                            # adults: CED..obese II

LIFE_STAGE_ANTHRO: dict[str, dict] = {}
for _band in BANDS:
    _lo, _hi = _BAND_AGE_SPAN[_band]
    _palr = PAL_RANGE_OLDER_ADULT if _band in ('60-69', '70+') else PAL_RANGE_DEFAULT
    for _si, _sex in ((0, 'm'), (1, 'f')):
        LIFE_STAGE_ANTHRO[f"{_band}_{_sex}"] = _life_stage(
            _sex, _lo, _hi, REF_WEIGHT_KG[_band][_si],
            ref_height_cm(REF_AGE_YR[_band], _sex), _wfrac(_band), 0.06, pal_range=_palr)
# Pregnancy / lactation: adult-female anthros + preg_lact lock.
_PL_WREF = {'pregnant_1st': 53.0, 'pregnant_2nd': 56.0, 'pregnant_3rd': 60.0,
            'lactating_0-6': 55.0, 'lactating_7-12': 54.0}
for _k, _wref in _PL_WREF.items():
    LIFE_STAGE_ANTHRO[_k] = _life_stage('f', 19, 40, _wref, ref_height_cm(24, 'f'),
                                        0.20, 0.10, preg_lact=True)


# Sanity check: every PDRI persona has an anthro entry.
_missing = set(PDRI_PERSONAS) - set(LIFE_STAGE_ANTHRO)
if _missing:
    raise RuntimeError(f"LIFE_STAGE_ANTHRO missing keys: {_missing}")


def sample_persona_axes(
    persona_key: str,
    rng: np.random.Generator,
) -> tuple[dict, dict]:
    """
    Draw a 4-axis categorical persona + 4-axis continuous anthropometrics.

    For child / teen / pregnant / lactating personas, BMI_goal is locked to
    'maintain' (weight management is contraindicated during normal growth or
    pregnancy). BP and DM still sample freely for full coverage.

    Returns
    -------
    cat   : {'life_stage': str, 'bp': str, 'dm': str, 'bmi_goal': str}
    cont  : {'weight_kg': float, 'height_cm': float, 'age_yr': float, 'pal': float}
    """
    a = LIFE_STAGE_ANTHRO[persona_key]

    # Pregnancy/lactation lock BMI_goal to 'maintain'. Children sample goals
    # freely - personalize_persona's growth-protective rule turns 'lose' into
    # maintenance for non-overweight children and only eases overweight/obese
    # children toward a healthy peer, so obese children with a loss goal DO
    # appear in the training data.
    if a['preg_lact']:
        bmi_goal = 'maintain'
    else:
        bmi_goal = BMI_GOAL_LEVELS[rng.integers(0, len(BMI_GOAL_LEVELS))]

    cat = {
        'life_stage': persona_key,
        'bp':         BP_LEVELS[rng.integers(0, len(BP_LEVELS))],
        'dm':         DM_LEVELS[rng.integers(0, len(DM_LEVELS))],
        'bmi_goal':   bmi_goal,
    }
    cont = {
        'weight_kg': float(rng.uniform(a['w_lo'],   a['w_hi'])),
        'height_cm': float(rng.uniform(a['h_lo'],   a['h_hi'])),
        'age_yr':    float(rng.uniform(a['age_lo'], a['age_hi'])),
        'pal':       float(rng.uniform(a['pal_lo'], a['pal_hi'])),
    }
    return cat, cont


# Cached lookups — recomputed once per process for fast indexing.
LIFE_STAGE_KEYS:  list[str] = list(PDRI_PERSONAS.keys())
LIFE_STAGE_INDEX: dict[str, int] = {k: i for i, k in enumerate(LIFE_STAGE_KEYS)}
BP_INDEX:         dict[str, int] = {k: i for i, k in enumerate(BP_LEVELS)}
DM_INDEX:         dict[str, int] = {k: i for i, k in enumerate(DM_LEVELS)}
BMI_GOAL_INDEX:   dict[str, int] = {k: i for i, k in enumerate(BMI_GOAL_LEVELS)}

N_LIFE_STAGES   = len(LIFE_STAGE_KEYS)   # 27 (from imported PDRI_PERSONAS)
N_BP_LEVELS     = len(BP_LEVELS)         # 3
N_DM_LEVELS     = len(DM_LEVELS)         # 3
N_BMI_GOALS     = len(BMI_GOAL_LEVELS)   # 3
N_CONT_ANTHROS  = 5                      # weight_z, height_z, bmi, age, pal


def encode_persona(cat: dict, cont: dict) -> tuple[np.ndarray, np.ndarray]:
    """Encode a (cat, cont) pair as (4,) int32 indices and (5,) float32 anthros.
    Continuous features are age-normalized z-scores so they mean the same thing
    across all ages: [weight_z, height_z, bmi, age_yr, pal] — weight_z is
    BMI-for-age (BAZ) for children / a reference-anchored pseudo-z for adults,
    height_z is height-for-age (HAZ) for children / 0 for adults."""
    cat_idx = np.array([
        LIFE_STAGE_INDEX[cat['life_stage']],
        BP_INDEX[cat['bp']],
        DM_INDEX[cat['dm']],
        BMI_GOAL_INDEX[cat['bmi_goal']],
    ], dtype=np.int32)
    key = cat['life_stage']
    sex = 'f' if key.startswith(('pregnant', 'lactating')) else key.rsplit('_', 1)[1]
    z = anthro_z_features(cont['age_yr'], sex, cont['weight_kg'], cont['height_cm'])
    cont_arr = np.array([
        z['weight_z'], z['height_z'], z['bmi'], cont['age_yr'], cont['pal'],
    ], dtype=np.float32)
    return cat_idx, cont_arr


# ───────────────────────────────────────────────────────────────────────────
# 2.  SERVING SIZE SAMPLER
# ───────────────────────────────────────────────────────────────────────────

_REGIMES = ['snack', 'meal', 'large']
_REGIME_P = [0.30, 0.50, 0.20]
_REGIME_RANGES = {'snack': (20, 50), 'meal': (80, 200), 'large': (200, 350)}


def _sample_serving(food_100g: dict, rng: np.random.Generator) -> dict:
    """Scale a per-100g food dict by a randomly sampled serving weight (g)."""
    regime = rng.choice(_REGIMES, p=_REGIME_P)
    lo, hi = _REGIME_RANGES[regime]
    weight_g = rng.uniform(lo, hi)
    scale = weight_g / 100.0
    result: dict[str, float] = {}
    for n in NUTRIENTS:
        v = food_100g.get(n)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            result[n] = max(0.0, float(v) * scale)
        else:
            result[n] = 0.0
    return result


# ───────────────────────────────────────────────────────────────────────────
# 3.  DATASET GENERATION
# ───────────────────────────────────────────────────────────────────────────

def generate_dataset(
    off_df: pd.DataFrame,
    n_samples: int = 200_000,
    n_perturb: int = 5,
    max_log_k: int = 15,
    log_k_probs: list[float] | None = None,
    persona_weights: dict | None = None,
    seed: int = 42,
    progress_cb: Callable[[float, str], None] | None = None,
    perturb_frac: float = 0.05,
) -> tuple[
    list[np.ndarray], np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
]:
    """
    Build the training dataset via random set construction with personalized
    persona resolution.

    For each sample:
      1. Draw life_stage from PDRI_PERSONAS (uniform by default).
      2. Draw BP, DM, BMI_goal categorical axes (BMI_goal locked to 'maintain'
         for child / teen / pregnant / lactating life stages).
      3. Draw continuous anthropometrics (weight, height, age, PAL) uniformly
         within the life-stage's anthro range (PDRI Table 2 anchored, WHO
         Asian-BMI bounded).
      4. Resolve via personalize_persona(...) → effective PDRI dict with
         Schofield + clinical funnel applied (Schofield bypassed for
         pregnant/lactating; clinical clamps still apply).
      5. Draw log size K and K log foods + 1 new food (random servings).
      6. Run teacher → 27 binary flags + 4-class soft ordinal label using
         the effective PDRI dict.

    Parameters
    ----------
    off_df          : DataFrame with columns = NUTRIENTS (per-100g values).
    n_samples       : number of training samples to generate.
    n_perturb       : PDRI perturbations per sample for soft ordinal label.
    max_log_k       : maximum log size (uniform draw in [0, max_log_k]).
    log_k_probs     : probability distribution over log sizes 0..max_log_k.
    persona_weights : {persona_key: float} life-stage sampling weights.
    seed            : random seed for reproducibility.
    progress_cb     : optional callable(fraction, message) for Streamlit.

    Returns
    -------
    log_arrays      : list of np.ndarray (K_i, 19) — variable-length log
    new_arrays      : np.ndarray (N, 19)
    flag_labels     : np.ndarray (N, 27)
    soft_labels     : np.ndarray (N, 4)
    persona_cat_idx : np.ndarray (N, 4) int32
                      [life_stage_idx, bp_idx, dm_idx, bmi_goal_idx]
    persona_cont    : np.ndarray (N, 5) float32
                      [weight_kg, height_cm, age_yr, pal]
    """
    rng = np.random.default_rng(seed)
    persona_keys  = LIFE_STAGE_KEYS
    n_personas    = N_LIFE_STAGES

    # Persona sampling weights
    if persona_weights:
        pw = np.array([persona_weights.get(k, 1.0) for k in persona_keys], dtype=float)
    else:
        pw = np.ones(n_personas, dtype=float)
    pw /= pw.sum()

    # Log size distribution
    k_range = np.arange(0, max_log_k + 1)
    if log_k_probs is None:
        # Decaying (geometric) default instead of uniform: a uniform draw on
        # [0, 15] keeps the budget ~half-spent on average, so almost every
        # sample is already over-budget on some nutrient → teacher returns
        # class 4 (Budget Breaker) and the middle classes never appear. A
        # geometric decay (mean ~3 items) spreads samples across the whole
        # day — empty budget through nearly-full — so all four classes arise.
        k_probs = 0.75 ** k_range.astype(float)
        k_probs /= k_probs.sum()
    else:
        k_probs = np.array(log_k_probs, dtype=float)
        k_probs /= k_probs.sum()

    # Build per-100g food pool as list of dicts (fast lookup)
    foods_100g = off_df[NUTRIENTS].to_dict('records')
    pool_size  = len(foods_100g)
    if pool_size < 2:
        raise ValueError(f"OFF pool too small ({pool_size} rows).  Load more data.")

    # Pre-allocate output arrays
    log_arrays:      list[np.ndarray] = []
    new_arrays       = np.zeros((n_samples, N_NUTRIENTS), dtype=np.float32)
    flag_labels      = np.zeros((n_samples, N_FLAGS),     dtype=np.float32)
    soft_labels      = np.zeros((n_samples, N_CLASSES),   dtype=np.float32)
    persona_cat_idx  = np.zeros((n_samples, 4),           dtype=np.int32)
    persona_cont     = np.zeros((n_samples, N_CONT_ANTHROS), dtype=np.float32)

    t0 = time.time()
    for i in range(n_samples):
        # ── 1. Draw life_stage
        pk = persona_keys[rng.choice(n_personas, p=pw)]
        base_pdri = PDRI_PERSONAS[pk]

        # ── 2-3. Draw 4-axis persona + 4-axis continuous anthros
        cat, cont = sample_persona_axes(pk, rng)

        # ── 4. Resolve effective PDRI via the personalization funnel
        eff_pdri = personalize_persona(
            pk,
            weight_kg=cont['weight_kg'],
            height_cm=cont['height_cm'],
            age_yr=cont['age_yr'],
            pal=cont['pal'],
            goal=cat['bmi_goal'],
            bp=cat['bp'],
            dm=cat['dm'],
        )

        # ── 5. Draw log size K + K foods + 1 new food
        K = int(rng.choice(k_range, p=k_probs))
        log_foods: list[dict] = []
        if K > 0:
            log_idxs = rng.integers(0, pool_size, size=K)
            for li in log_idxs:
                log_foods.append(_sample_serving(foods_100g[int(li)], rng))

        new_idx  = int(rng.integers(0, pool_size))
        new_food = _sample_serving(foods_100g[new_idx], rng)

        # ── 6. Teacher labels using effective PDRI
        flags, soft = label_sample(log_foods, new_food, eff_pdri, n_perturb, rng,
                                   perturb_frac=perturb_frac)

        # ── Store
        if K > 0:
            log_arr = np.array(
                [[_v2(f, n) for n in NUTRIENTS] for f in log_foods],
                dtype=np.float32,
            )
        else:
            log_arr = np.zeros((0, N_NUTRIENTS), dtype=np.float32)

        log_arrays.append(log_arr)
        new_arrays[i]      = [_v2(new_food, n) for n in NUTRIENTS]
        flag_labels[i]     = flags
        soft_labels[i]     = soft
        cat_idx, cont_arr  = encode_persona(cat, cont)
        persona_cat_idx[i] = cat_idx
        persona_cont[i]    = cont_arr

        # ── Progress callback every 1 %
        if progress_cb and (i + 1) % max(1, n_samples // 100) == 0:
            frac = (i + 1) / n_samples
            elapsed = time.time() - t0
            eta = elapsed / frac * (1 - frac)
            progress_cb(frac, f"Sample {i+1:,}/{n_samples:,} — ETA {eta:.0f}s")

    if progress_cb:
        progress_cb(1.0, "Dataset generation complete.")

    return (
        log_arrays, new_arrays, flag_labels, soft_labels,
        persona_cat_idx, persona_cont,
    )


def _v2(d: dict, key: str, default: float = 0.0) -> float:
    """Safe nutrient getter used during array conversion."""
    val = d.get(key, default)
    if val is None: return default
    try:
        f = float(val)
        return default if np.isnan(f) else f
    except (TypeError, ValueError):
        return default


# ───────────────────────────────────────────────────────────────────────────
# 4.  TRAINING LOOP
# ───────────────────────────────────────────────────────────────────────────

def train_model_pytorch(
    log_arrays:      list[np.ndarray],
    new_arrays:      np.ndarray,
    flag_labels:     np.ndarray,
    soft_labels:     np.ndarray,
    persona_cat_idx: np.ndarray,
    persona_cont:    np.ndarray,
    # Model hyper-parameters
    encoder_hidden: int = 128,
    encoder_out:    int = 64,
    trunk_hidden:   int = 128,
    head_hidden:    int = 64,
    dropout:        float = 0.2,
    use_persona:    bool = True,        # set False to train ablation baseline (study 1)
    pool:           str  = 'deepsets',  # 'deepsets' | 'naive' aggregation (study 3)
    # Loss weights
    w_flag: float = 1.0,
    w_ord:  float = 1.0,
    # Optimiser
    lr:         float = 1e-3,
    batch_size: int   = 512,
    n_epochs:   int   = 50,
    patience:   int   = 7,
    # Data split
    val_frac:  float = 0.10,
    test_frac: float = 0.10,
    # Misc
    save_path: str | None = None,
    device_str: str = 'auto',
    progress_cb: Callable[[float, str, dict], None] | None = None,
    seed: int = 42,
) -> tuple[NutriContextNet, dict]:
    """
    Full training pipeline.

    Parameters
    ----------
    log_arrays, new_arrays, flag_labels, soft_labels, persona_cat_idx, persona_cont
        Six arrays from generate_dataset().
    save_path
        If provided, saves best model weights here (e.g. 'nutricontext.pt').
    progress_cb
        Callable(fraction, message, metrics_dict) for Streamlit progress display.

    Returns
    -------
    (model, metrics_dict)  where metrics_dict contains train/val/test history.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Device
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
    print(f"[NutriContext] Training on {device}")

    # ── Dataset + splits
    full_ds = NutriContextDataset(
        log_arrays, new_arrays, flag_labels, soft_labels,
        persona_cat_idx, persona_cont,
    )
    N       = len(full_ds)
    n_val   = int(N * val_frac)
    n_test  = int(N * test_frac)
    n_train = N - n_val - n_test

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(full_ds, [n_train, n_val, n_test], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    # ── Model
    model = NutriContextNet(
        encoder_hidden=encoder_hidden,
        encoder_out=encoder_out,
        trunk_hidden=trunk_hidden,
        head_hidden=head_hidden,
        dropout=dropout,
        use_persona=use_persona,
        pool=pool,
    ).to(device)

    if not use_persona:
        print("[NutriContext] ABLATION: persona pathway is zero-masked.")

    # Fit persona-continuous normalization stats on TRAINING split only
    # (not the full dataset — keeps val/test honest).
    train_idx = list(train_ds.indices)
    model.persona_encoder.fit_stats(persona_cont[train_idx])
    print(f"[NutriContext] Persona-cont normalization fit on {len(train_idx):,} samples.")
    print(f"  cont_mean = {model.persona_encoder.cont_mean.tolist()}")
    print(f"  cont_std  = {model.persona_encoder.cont_std.tolist()}")

    # Fit food-feature normalization stats on the TRAINING split only, mirroring
    # the persona path (no val/test leakage). The new food and the log foods are
    # drawn from the same OFF pool, so the new-food marginal is representative of
    # both; the shared encoder applies these stats to every food it sees.
    model.encoder.fit_stats(np.asarray(new_arrays)[train_idx])
    print(f"[NutriContext] Food-feature normalization fit on {len(train_idx):,} foods.")
    print(f"  feat_mean = {[round(v, 3) for v in model.encoder.feat_mean.tolist()]}")
    print(f"  feat_std  = {[round(v, 3) for v in model.encoder.feat_std.tolist()]}")

    criterion = NutriContextLoss(w_flag=w_flag, w_ord=w_ord)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='min', factor=0.5, patience=3,
    )

    # ── History
    history: dict[str, list] = {
        'train_loss': [], 'val_loss': [],
        'val_macro_f1': [], 'val_qwk': [],
    }
    best_val_loss = float('inf')
    patience_count = 0
    best_state     = None

    total_steps = n_epochs * len(train_loader)
    step        = 0

    # ── Epoch loop
    for epoch in range(1, n_epochs + 1):
        # ── Train
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            log_t  = batch['log'].to(device)
            mask_t = batch['mask'].to(device)
            new_t  = batch['new'].to(device)
            pcat_t = batch['persona_cat'].to(device)
            pcon_t = batch['persona_con'].to(device)
            flag_t = batch['flags'].to(device)
            soft_t = batch['soft'].to(device)

            optimiser.zero_grad()
            flag_logits, ord_logp = model(log_t, mask_t, new_t, pcat_t, pcon_t)
            loss, bce, kl = criterion(flag_logits, ord_logp, flag_t, soft_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()

            epoch_loss += loss.item()
            step += 1

        avg_train_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # ── Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                log_t  = batch['log'].to(device)
                mask_t = batch['mask'].to(device)
                new_t  = batch['new'].to(device)
                pcat_t = batch['persona_cat'].to(device)
                pcon_t = batch['persona_con'].to(device)
                flag_t = batch['flags'].to(device)
                soft_t = batch['soft'].to(device)
                flag_logits, ord_logp = model(log_t, mask_t, new_t, pcat_t, pcon_t)
                loss, _, _ = criterion(flag_logits, ord_logp, flag_t, soft_t)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)

        scheduler.step(avg_val_loss)

        # Compute val metrics every 5 epochs (expensive)
        if epoch % 5 == 0 or epoch == n_epochs:
            flag_metrics  = evaluate_flags(model, val_loader, device)
            ord_metrics   = evaluate_ordinal(model, val_loader, device)
            history['val_macro_f1'].append(flag_metrics['macro_f1'])
            history['val_qwk'].append(ord_metrics['qwk'])
        else:
            history['val_macro_f1'].append(history['val_macro_f1'][-1] if history['val_macro_f1'] else 0.0)
            history['val_qwk'].append(history['val_qwk'][-1] if history['val_qwk'] else 0.0)

        # ── Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_count = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1

        print(
            f"Epoch {epoch:3d}/{n_epochs} | "
            f"train={avg_train_loss:.4f} | val={avg_val_loss:.4f} | "
            f"patience={patience_count}/{patience}"
        )

        if progress_cb:
            frac = epoch / n_epochs
            metrics_snapshot = {
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_macro_f1': history['val_macro_f1'][-1],
                'val_qwk': history['val_qwk'][-1],
            }
            progress_cb(frac, f"Epoch {epoch}/{n_epochs}", metrics_snapshot)

        if patience_count >= patience:
            print(f"[NutriContext] Early stopping at epoch {epoch}.")
            break

    # ── Restore best weights
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # ── Test evaluation
    test_flag_metrics = evaluate_flags(model, test_loader, device)
    test_ord_metrics  = evaluate_ordinal(model, test_loader, device)

    print("\n── Test Results ──────────────────────────────")
    print(f"  Flag macro-F1 : {test_flag_metrics['macro_f1']:.4f}")
    print(f"  Ordinal QWK   : {test_ord_metrics['qwk']:.4f}")
    print(f"  Ordinal KL    : {test_ord_metrics['mean_kl']:.4f}")

    history['test_flag_macro_f1'] = test_flag_metrics['macro_f1']
    history['test_ord_qwk']       = test_ord_metrics['qwk']
    history['test_ord_kl']        = test_ord_metrics['mean_kl']
    history['test_per_flag_f1']   = {
        k: v for k, v in test_flag_metrics.items() if k.startswith('f1_flag_')
    }

    # ── Save
    if save_path:
        torch.save({
            'model_state':  model.state_dict(),
            'hparams': {
                'encoder_hidden': encoder_hidden, 'encoder_out': encoder_out,
                'trunk_hidden': trunk_hidden, 'head_hidden': head_hidden,
                'dropout': dropout, 'use_persona': use_persona, 'pool': pool,
            },
            'history': history,
        }, save_path)
        print(f"[NutriContext] Model saved to {save_path}")

    return model, history


# ───────────────────────────────────────────────────────────────────────────
# 5.  INFERENCE HELPERS  (used by Streamlit Tab 3)
# ───────────────────────────────────────────────────────────────────────────

def build_inference_tensors(
    log_foods: list[dict],
    new_food: dict,
    persona_cat: dict | None = None,
    persona_cont: dict | None = None,
    max_log_len: int = MAX_LOG_LEN,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert a (log_foods, new_food, persona) triple into model-ready tensors
    (batch=1).

    Parameters
    ----------
    log_foods    : list of {nutrient: value_in_serving_amount}
    new_food     : {nutrient: value_in_serving_amount}
    persona_cat  : {'life_stage': str, 'bp': str, 'dm': str, 'bmi_goal': str}
                   If None, defaults to ('adult_19_29_m', normal, normal, maintain).
    persona_cont : {'weight_kg': float, 'height_cm': float,
                    'age_yr':    float, 'pal':       float}
                   If None, defaults to PDRI reference Filipino adult M
                   (60.5 kg, 166 cm, 25 y, PAL=1.55).

    Returns
    -------
    log_tensor  : (1, max_log_len, 19)
    log_mask    : (1, max_log_len)
    new_tensor  : (1, 19)
    persona_cat : (1, 4) int64
    persona_con : (1, 4) float32
    """
    K = min(len(log_foods), max_log_len)

    log_arr  = np.zeros((max_log_len, N_NUTRIENTS), dtype=np.float32)
    mask_arr = np.zeros(max_log_len, dtype=bool)

    for j, food in enumerate(log_foods[:K]):
        log_arr[j]  = [_v2(food, n) for n in NUTRIENTS]
        mask_arr[j] = True

    new_arr = np.array([[_v2(new_food, n) for n in NUTRIENTS]], dtype=np.float32)

    # Persona defaults: PDRI reference Filipino adult male (healthy, maintain).
    if persona_cat is None:
        persona_cat = {'life_stage': '19-29_m', 'bp': 'normal',
                       'dm': 'normal', 'bmi_goal': 'maintain'}
    if persona_cont is None:
        persona_cont = {'weight_kg': 60.5, 'height_cm': 166.0,
                        'age_yr': 25.0, 'pal': 1.55}

    cat_idx, cont_arr = encode_persona(persona_cat, persona_cont)

    return (
        torch.from_numpy(log_arr[np.newaxis]),               # (1, L, 19)
        torch.from_numpy(mask_arr[np.newaxis]),              # (1, L)
        torch.from_numpy(new_arr),                           # (1, 19)
        torch.from_numpy(cat_idx[np.newaxis]).long(),        # (1, 4)
        torch.from_numpy(cont_arr[np.newaxis]),              # (1, 5)
    )


def load_model(path: str, device_str: str = 'cpu') -> NutriContextNet:
    """Load a saved NutriContextNet checkpoint."""
    device = torch.device(device_str)
    ckpt   = torch.load(path, map_location=device)
    hp     = ckpt.get('hparams', {})
    model  = NutriContextNet(
        encoder_hidden=hp.get('encoder_hidden', 128),
        encoder_out   =hp.get('encoder_out',    64),
        trunk_hidden  =hp.get('trunk_hidden',   128),
        head_hidden   =hp.get('head_hidden',    64),
        dropout       =hp.get('dropout',        0.2),
        use_persona   =hp.get('use_persona',    True),
        pool          =hp.get('pool',           'deepsets'),
    )
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    return model


# ───────────────────────────────────────────────────────────────────────────
# 6.  STANDALONE ENTRY POINT
# ───────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train NutriContext model')
    parser.add_argument('--off',       required=True,         help='Path to OFF TSV/ZIP')
    parser.add_argument('--n_samples', type=int, default=200_000)
    parser.add_argument('--n_perturb', type=int, default=5)
    parser.add_argument('--epochs',    type=int, default=50)
    parser.add_argument('--batch',     type=int, default=512)
    parser.add_argument('--lr',        type=float, default=1e-3)
    parser.add_argument('--device',    default='auto', help="'auto', 'cuda', or 'cpu'")
    parser.add_argument('--device',    default='auto', choices=['auto', 'cuda', 'cpu'],
                        help="Force compute device. 'auto' uses cuda if available, "
                             "else cpu. 'cuda' errors out if no GPU is visible.")
    parser.add_argument(
        '--no-persona', dest='no_persona', action='store_true',
        help='Train an ablation baseline with the persona pathway zero-masked. '
             'When set, the default --save path becomes nutricontext_ablation.pt; '
             'when not set, default is nutricontext_full.pt.',
    )
    parser.add_argument(
        '--save', default=None,
        help='Checkpoint output path. Defaults to nutricontext_full.pt or '
             'nutricontext_ablation.pt based on --no-persona.',
    )
    args = parser.parse_args()

    # Resolve save path default after parsing so --no-persona can influence it
    if args.save is None:
        args.save = ('nutricontext_ablation.pt' if args.no_persona
                     else 'nutricontext_full.pt')

    use_persona = not args.no_persona
    print(f"[NutriContext] use_persona = {use_persona}  →  save = {args.save}")

    # Load OFF data
    print(f"[NutriContext] Loading OFF data from {args.off} …")
    if args.off.lower().endswith('.zip'):
        import zipfile
        with zipfile.ZipFile(args.off) as zf:
            csv_name = [f for f in zf.namelist() if f.endswith(('.csv', '.tsv'))][0]
            with zf.open(csv_name) as f:
                raw = pd.read_csv(f, sep='\t', low_memory=False, on_bad_lines='skip')
    else:
        raw = pd.read_csv(args.off, sep='\t', low_memory=False, on_bad_lines='skip')

    # Minimal column mapping for standalone use
    col_map = {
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
    off_df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    off_df = off_df[[n for n in NUTRIENTS if n in off_df.columns]].copy()
    for n in NUTRIENTS:
        if n not in off_df.columns:
            off_df[n] = np.nan
    off_df = off_df.dropna(subset=['energy_kcal', 'protein_g', 'fat_g', 'carbs_g'])
    off_df = off_df.loc[off_df['energy_kcal'].between(1, 900)]
    off_df = off_df.reset_index(drop=True)
    print(f"[NutriContext] OFF pool: {len(off_df):,} valid rows.")

    # Generate
    print(f"[NutriContext] Generating {args.n_samples:,} samples …")
    logs, news, flags, softs, persona_cat, persona_cont = generate_dataset(
        off_df, n_samples=args.n_samples, n_perturb=args.n_perturb,
    )
    print(f"[NutriContext] Persona arrays: cat_idx={persona_cat.shape}, "
          f"cont={persona_cont.shape}")

    # Train
    model, history = train_model_pytorch(
        logs, news, flags, softs, persona_cat, persona_cont,
        n_epochs=args.epochs, batch_size=args.batch, lr=args.lr,
        save_path=args.save,
        use_persona=use_persona,
        device_str=args.device,
    )

    print("\nDone.")
    print(f"  Test flag macro-F1 : {history['test_flag_macro_f1']:.4f}")
    print(f"  Test ordinal QWK   : {history['test_ord_qwk']:.4f}")