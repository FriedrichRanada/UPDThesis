#!/usr/bin/env python3
"""
off_loader.py  —  the single canonical Open Food Facts loader.

ONE place that converts a raw OFF export (original column names + original units:
energy in kJ, sodium/minerals in g, ...) into the canonical 19-nutrient schema in
canonical units (energy kcal; sodium/minerals mg; vitamins mg/ug). Used by the
training/eval loader (eval_ablation), by preprocess_off's filter+output, and
(ideally) by app.py — so all consumers scale identically and a survivors file is
consistent everywhere.

Two correctness properties:
  * Energy is handled explicitly — explicit kcal columns win; energy_100g (kJ) is
    converted (/4.184) only as a fallback. (The older inline loaders let the kJ
    column win the generic merge before any conversion, which silently produced
    kJ values labelled "kcal".)
  * Unit scaling is median-aware and therefore IDEMPOTENT: feeding already-canonical
    data is a no-op (no double-scaling). That's what lets preprocess_off emit
    canonical output that app.py's loader still accepts unchanged.
"""
from __future__ import annotations
import zipfile
import numpy as np
import pandas as pd

# Canonical nutrient list — single source is the rulebook; fall back to a literal
# so this module also works standalone (bare numpy/pandas environment).
try:
    from warning_teacher import NUTRIENTS
except Exception:  # pragma: no cover
    NUTRIENTS = [
        'energy_kcal', 'protein_g', 'carbs_g', 'fat_g', 'sugars_g',
        'saturated_fat_g', 'sodium_mg', 'dietary_fiber_g', 'iron_mg', 'calcium_mg',
        'potassium_mg', 'vitamin_c_mg', 'vitamin_a_ug', 'magnesium_mg',
        'phosphorus_mg', 'zinc_mg', 'vitamin_d_ug', 'trans_fat_g', 'cholesterol_mg',
    ]

FLAG_ONLY = {'cholesterol_mg'}
NAME_CANDIDATES = ['product_name', 'product_name_en', 'abbreviated_product_name']

# OFF source column (lowercased) -> canonical nutrient. Energy columns are handled
# separately (see _energy_kcal) and are intentionally NOT in this map.
OFF_COLUMN_MAP = {
    'proteins_100g': 'protein_g', 'protein_100g': 'protein_g',
    'carbohydrates_100g': 'carbs_g', 'carbs_100g': 'carbs_g',
    'fat_100g': 'fat_g', 'sugars_100g': 'sugars_g',
    'saturated-fat_100g': 'saturated_fat_g', 'saturated_fat_100g': 'saturated_fat_g',
    'trans-fat_100g': 'trans_fat_g', 'trans_fat_100g': 'trans_fat_g',
    'fiber_100g': 'dietary_fiber_g', 'dietary-fiber_100g': 'dietary_fiber_g',
    'sodium_100g': 'sodium_mg', 'iron_100g': 'iron_mg', 'calcium_100g': 'calcium_mg',
    'potassium_100g': 'potassium_mg', 'magnesium_100g': 'magnesium_mg',
    'phosphorus_100g': 'phosphorus_mg', 'zinc_100g': 'zinc_mg',
    'cholesterol_100g': 'cholesterol_mg', 'vitamin-c_100g': 'vitamin_c_mg',
    'vitamin_c_100g': 'vitamin_c_mg', 'vitamin-a_100g': 'vitamin_a_ug',
    'vitamin_a_100g': 'vitamin_a_ug', 'vitamin-d_100g': 'vitamin_d_ug',
    'vitamin_d_100g': 'vitamin_d_ug',
    # identity entries — so an already-canonical file is recognized unchanged
    'protein_g': 'protein_g', 'carbs_g': 'carbs_g', 'fat_g': 'fat_g',
    'sugars_g': 'sugars_g', 'saturated_fat_g': 'saturated_fat_g',
    'trans_fat_g': 'trans_fat_g', 'dietary_fiber_g': 'dietary_fiber_g',
    'sodium_mg': 'sodium_mg', 'iron_mg': 'iron_mg', 'calcium_mg': 'calcium_mg',
    'potassium_mg': 'potassium_mg', 'vitamin_c_mg': 'vitamin_c_mg',
    'vitamin_a_ug': 'vitamin_a_ug', 'magnesium_mg': 'magnesium_mg',
    'phosphorus_mg': 'phosphorus_mg', 'zinc_mg': 'zinc_mg',
    'vitamin_d_ug': 'vitamin_d_ug', 'cholesterol_mg': 'cholesterol_mg',
}

# Energy source columns (lowercased), in PREFERENCE order. Explicit kcal first.
_ENERGY_KCAL_SRC = ['energy-kcal_100g', 'energy_kcal_100g', 'energy_kcal']
_ENERGY_KJ_SRC = ['energy_100g', 'energy-kj_100g', 'energy_kj_100g']


def _smart_unit_scale(col_name: str, series: pd.Series) -> float:
    """Detect the actual unit from the column median and return the multiplier
    that brings it to canonical units. Idempotent (returns 1.0 if already canonical)."""
    median = series.dropna().median()
    if pd.isna(median):
        return 1.0
    if col_name in ('sodium_mg', 'calcium_mg', 'potassium_mg', 'magnesium_mg', 'phosphorus_mg'):
        return 1000.0 if median < 5.0 else 1.0         # stored in g if tiny
    if col_name in ('iron_mg', 'zinc_mg', 'vitamin_c_mg'):
        return 1000.0 if median < 0.05 else 1.0
    if col_name in ('vitamin_a_ug', 'vitamin_d_ug'):
        return 1_000_000.0 if median < 0.001 else 1.0
    return 1.0


def _lower_index(df: pd.DataFrame) -> dict[str, str]:
    return {c.lower(): c for c in df.columns}


def _energy_kcal(df_raw: pd.DataFrame, low: dict[str, str]) -> pd.Series:
    """Per-row energy in kcal: explicit kcal columns fill first; rows still missing
    are filled from energy_100g (kJ) /4.184. Coalescing (not column-wins) so a
    sparse kcal column doesn't blank out rows that only have kJ."""
    kcal = pd.Series(np.nan, index=df_raw.index, dtype='float64')
    for key in _ENERGY_KCAL_SRC:
        if key in low:
            kcal = kcal.fillna(pd.to_numeric(df_raw[low[key]], errors='coerce'))
    for key in _ENERGY_KJ_SRC:
        if key in low:
            kj = pd.to_numeric(df_raw[low[key]], errors='coerce')
            m = kj.dropna().median()
            kj_kcal = kj / 4.184 if (pd.notna(m) and m > 100) else kj
            kcal = kcal.fillna(kj_kcal)
    return kcal


def scale_raw_off(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Raw (or already-canonical) OFF dataframe -> canonical 19-nutrient columns
    in canonical units (+ a coalesced product_name if available)."""
    low = _lower_index(df_raw)
    merged: dict[str, pd.Series] = {}

    # non-energy nutrients via the column map (bfill across duplicate sources)
    target_to_sources: dict[str, list[str]] = {}
    for cl, actual in low.items():
        if cl in OFF_COLUMN_MAP:
            target_to_sources.setdefault(OFF_COLUMN_MAP[cl], []).append(actual)
    for tgt, srcs in target_to_sources.items():
        if len(srcs) == 1:
            merged[tgt] = pd.to_numeric(df_raw[srcs[0]], errors='coerce')
        else:
            stacked = pd.concat([pd.to_numeric(df_raw[s], errors='coerce') for s in srcs], axis=1)
            merged[tgt] = stacked.bfill(axis=1).iloc[:, 0]

    merged['energy_kcal'] = _energy_kcal(df_raw, low)

    df = pd.DataFrame(merged, index=df_raw.index)

    # coalesce a product name
    name_cols = [low[n] for n in NAME_CANDIDATES if n in low]
    if name_cols:
        s = df_raw[name_cols[0]].replace('', pd.NA)
        for nc in name_cols[1:]:
            s = s.fillna(df_raw[nc].replace('', pd.NA))
        df['product_name'] = s.values

    for n in NUTRIENTS:
        if n not in df.columns:
            df[n] = np.nan

    # median-aware (idempotent) unit scaling
    for n in NUTRIENTS:
        if n not in FLAG_ONLY:
            scale = _smart_unit_scale(n, df[n])
            if scale != 1.0:
                df[n] = df[n] * scale
    return df


def _read_raw(path: str, nrows: int | None = None) -> pd.DataFrame:
    kw = dict(sep='\t', low_memory=False, nrows=nrows, on_bad_lines='skip',
              encoding='utf-8', encoding_errors='replace')
    if path.lower().endswith('.zip'):
        with zipfile.ZipFile(path) as zf:
            inner = [f for f in zf.namelist() if f.endswith(('.csv', '.tsv'))][0]
            with zf.open(inner) as fh:
                return pd.read_csv(fh, **kw)
    return pd.read_csv(path, compression='infer', **kw)


def load_off(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Load an OFF file (raw OR already-canonical) -> canonical-units dataframe.
    Does NOT filter rows; callers apply their own mandatory-macro/energy filters."""
    return scale_raw_off(_read_raw(path, nrows))
