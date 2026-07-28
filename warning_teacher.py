"""
warning_teacher.py — NutriContext Teacher Module
=================================================
Computes 27 binary warning flags and a soft 4-class ordinal label
from a (log_foods, new_food, persona) triple.

Sources:
  [PDRI18]  FNRI-DOST PDRI 2018  — targets, ULs, AMDR
  [CPG20]   Ona et al. 2020 PHA/PSH Hypertension CPG — sodium limits
  [WHO23]   WHO 2023 sugars guideline — 10% / 5% free-sugar thresholds
  [FAO04]   FAO/WHO/UNU 2004 — Schofield BMR, PAL multipliers
  [WHO04A]  WHO 2004 Western Pacific — Asian-specific BMI cutoffs
  [PASOO08] Sy 2008, Compendium of Philippine Medicine 10th ed., 249–256
  [JS14]    Jasul & Sy 2014, J ASEAN Fed Endocr Soc 26(2)
  [NIH98]   NIH NHLBI 1998 — Clinical Guidelines on Overweight & Obesity
  [SM25]    Stevenson-Marsh et al. 2025, Nutrients 4(2):13 — sports nutrition

Flag layout (27 total)
──────────────────────
  Indices  0–18  One flag per nutrient (same order as NUTRIENTS list).
                 • Limit nutrients  → 1 if (log + new_food) > UL
                 • Beneficial       → 1 if (log + new_food) < 50 % of daily target
  Indices 19–26  Pattern flags: log-level contextual signals that are
                 invisible to a single-food model.

Usage
─────
  from warning_teacher import (
      NUTRIENTS, ALL_FLAG_NAMES, N_FLAGS,
      compute_warning_flags, generate_soft_ordinal,
  )
"""

from __future__ import annotations
import numpy as np

# ───────────────────────────────────────────────────────────────────────────
# 1.  SHARED CONSTANTS  (mirrors nutridss_app.py — keep in sync)
# ───────────────────────────────────────────────────────────────────────────

NUTRIENTS: list[str] = [
    'energy_kcal',      # 0   beneficial
    'protein_g',        # 1   beneficial
    'carbs_g',          # 2   beneficial
    'fat_g',            # 3   beneficial
    'sugars_g',         # 4   LIMIT
    'saturated_fat_g',  # 5   LIMIT
    'sodium_mg',        # 6   LIMIT
    'dietary_fiber_g',  # 7   beneficial
    'iron_mg',          # 8   beneficial
    'calcium_mg',       # 9   beneficial
    'potassium_mg',     # 10  beneficial
    'vitamin_c_mg',     # 11  beneficial
    'vitamin_a_ug',     # 12  beneficial
    'magnesium_mg',     # 13  beneficial
    'phosphorus_mg',    # 14  beneficial
    'zinc_mg',          # 15  beneficial
    'vitamin_d_ug',     # 16  beneficial
    'trans_fat_g',      # 17  LIMIT
    'cholesterol_mg',   # 18  LIMIT (FLAG_ONLY — > 300 mg threshold)
]

# Nutrients where exceeding the UL is the primary concern
LIMIT_NUTRIENTS: set[str] = {
    'sugars_g', 'saturated_fat_g', 'sodium_mg', 'trans_fat_g', 'cholesterol_mg',
}

BENEFICIAL_NUTRIENTS: list[str] = [n for n in NUTRIENTS if n not in LIMIT_NUTRIENTS]

CRITICALITY_WEIGHTS: dict[str, float] = {
    'iron_mg': 1.5, 'vitamin_a_ug': 1.5, 'zinc_mg': 1.5, 'sodium_mg': 1.5,
    'vitamin_d_ug': 1.2, 'calcium_mg': 1.2, 'vitamin_c_mg': 1.2,
    'sugars_g': 1.2,
    'energy_kcal': 1.0, 'protein_g': 1.0, 'carbs_g': 1.0, 'fat_g': 1.0,
    'dietary_fiber_g': 1.0, 'potassium_mg': 1.0, 'magnesium_mg': 1.0,
    'phosphorus_mg': 1.0, 'saturated_fat_g': 1.0, 'trans_fat_g': 1.0,
}

INTERACTIONS: dict[tuple, float] = {
    ('vitamin_c_mg', 'iron_mg'):     +0.20,
    ('vitamin_d_ug', 'calcium_mg'):  +0.15,
    ('fat_g',        'vitamin_a_ug'):+0.15,
    ('fat_g',        'vitamin_d_ug'):+0.15,
    ('magnesium_mg', 'vitamin_d_ug'):+0.10,
    ('zinc_mg',      'vitamin_a_ug'):+0.10,
    ('calcium_mg',   'iron_mg'):     -0.15,
    ('calcium_mg',   'zinc_mg'):     -0.10,
    ('sodium_mg',    'potassium_mg'):-0.20,
}

CLASS_LABELS: list[str] = [
    'Slots In', 'Acceptable', 'Caution', 'Budget Breaker',
]
N_CLASSES: int = len(CLASS_LABELS)   # single source for the ordinal class count (4)

# ── TEACHER v2: positively-defined Caution (severity-count classifier) ───────
# v1 left Caution as a near-empty residual band. v2 defines it by a single
# severity count: graded breach + an approaching-limit trigger. The geometric
# mean is demoted to splitting Slots In vs Acceptable. Set TEACHER_VERSION = 1
# to fall back to the v1 residual classifier (keep it for the baseline arm).
# These knobs are the nutritionist-strictness dial; tune on real OFF data with
# check_label_distribution.py, then freeze before retraining.
TEACHER_VERSION = 2
# v2 puts ALL nutrients on ONE severity scale and cuts it into the four ordinal
# classes with three tunable thresholds. Each nutrient contributes stress points
# by tier. LIMIT nutrients are judged by cumulative total-vs-UL ratio (the
# clinical "how close is the day to the cap"); BENEFICIAL nutrients by fit score.
# This avoids v1's knife-edge: no class is a residual, every boundary is a dial.
#   limit ratio:  >=1.0 breach | [WARN,1.0) approaching | [MILD,WARN) mild
#   beneficial fit: <5 breach  | [5,WARN_FIT) approaching | [WARN_FIT,MILD_FIT) mild
WARN_UL_FRAC = 0.80   # limit total >= this*UL (but < UL) -> approaching the cap
MILD_UL_FRAC = 0.50   # limit total in [this*UL, WARN_UL_FRAC*UL) -> mild
BREACH_FIT   = 5.0     # beneficial fit < this        -> breach
WARN_FIT     = 40.0    # beneficial [BREACH_FIT, this) -> approaching
MILD_FIT     = 70.0    # beneficial [WARN_FIT, this)   -> mild
BREACH_PTS = 2.0       # stress points per tier
WARN_PTS   = 1.0
MILD_PTS   = 0.5
# class = severity band (tune these three on real OFF with check_label_distribution)
CUT_ACCEPTABLE = 0.5   # severity >= this -> at least Acceptable
CUT_CAUTION    = 1.0   # severity >= this -> at least Caution
CUT_BUDGET     = 4.0   # severity >= this -> Budget Breaker

MICRONUTRIENTS: set[str] = {
    'iron_mg', 'calcium_mg', 'potassium_mg', 'vitamin_c_mg',
    'vitamin_a_ug', 'magnesium_mg', 'phosphorus_mg', 'zinc_mg', 'vitamin_d_ug',
}

# ───────────────────────────────────────────────────────────────────────────
# 2.  FLAG NAMES
# ───────────────────────────────────────────────────────────────────────────

# 19 per-nutrient flags (indices 0–18)
NUTRIENT_FLAG_NAMES: list[str] = [f'nut_{n}' for n in NUTRIENTS]

# 8 pattern flags (indices 19–26)
PATTERN_FLAG_NAMES: list[str] = [
    'pat_repeated_high_sodium',        # 19
    'pat_repeated_high_sugar',         # 20
    'pat_persistent_protein_deficit',  # 21
    'pat_fiber_log_absent',            # 22
    'pat_calcium_iron_antagonism',     # 23
    'pat_vitc_iron_synergy_missed',    # 24
    'pat_energy_near_cap',             # 25
    'pat_micronutrient_sparse_log',    # 26
]

ALL_FLAG_NAMES: list[str] = NUTRIENT_FLAG_NAMES + PATTERN_FLAG_NAMES
N_FLAGS: int = len(ALL_FLAG_NAMES)   # 27

# Human-readable warning sentences for the UI
FLAG_MESSAGES: dict[str, str] = {
    # Nutrient deficiency flags (beneficial nutrients)
    'nut_energy_kcal':     'Daily energy intake still below half your target.',
    'nut_protein_g':       'Protein remains very low for the day.',
    'nut_carbs_g':         'Total carbohydrate intake is still very low.',
    'nut_fat_g':           'Total fat intake is still very low.',
    'nut_dietary_fiber_g': 'Dietary fiber is critically low for the day.',
    'nut_iron_mg':         'Iron intake is well below your daily requirement.',
    'nut_calcium_mg':      'Calcium intake is still very low.',
    'nut_potassium_mg':    'Potassium intake is well below your daily target.',
    'nut_vitamin_c_mg':    'Vitamin C intake is critically low for the day.',
    'nut_vitamin_a_ug':    'Vitamin A intake is well below your daily requirement.',
    'nut_magnesium_mg':    'Magnesium intake is still very low.',
    'nut_phosphorus_mg':   'Phosphorus intake is well below your daily target.',
    'nut_zinc_mg':         'Zinc intake is critically low for the day.',
    'nut_vitamin_d_ug':    'Vitamin D intake is well below your daily requirement.',
    # Nutrient excess flags (limit nutrients)
    'nut_sugars_g':        'This food pushes total free sugars past your daily limit.',
    'nut_saturated_fat_g': 'Saturated fat will exceed your daily limit with this food.',
    'nut_sodium_mg':       'Sodium intake would exceed your daily safe limit.',
    'nut_trans_fat_g':     'Trans fat limit exceeded — avoid this food today.',
    'nut_cholesterol_mg':  'Total cholesterol would exceed the 300 mg daily guideline.',
    # Pattern flags
    'pat_repeated_high_sodium':
        'This is your 3rd+ high-sodium food today — cumulative risk rises.',
    'pat_repeated_high_sugar':
        'Multiple high-sugar foods in your log — consider a lower-sugar option.',
    'pat_persistent_protein_deficit':
        'Despite multiple foods, protein is still well below your daily target.',
    'pat_fiber_log_absent':
        'No dietary fiber in any food logged today — this pattern is concerning.',
    'pat_calcium_iron_antagonism':
        'High calcium intake may be reducing iron absorption from your meals.',
    'pat_vitc_iron_synergy_missed':
        'Low Vitamin C in your log may be limiting iron absorption from foods.',
    'pat_energy_near_cap':
        'Your food log is already near your daily energy limit before this food.',
    'pat_micronutrient_sparse_log':
        'Very few micronutrients have been logged today — dietary diversity is low.',
}

# ───────────────────────────────────────────────────────────────────────────
# 3.  UTILITY HELPERS
# ───────────────────────────────────────────────────────────────────────────

def _v(d: dict, key: str, default: float = 0.0) -> float:
    """Safe nutrient getter: None and NaN → default."""
    val = d.get(key, default)
    if val is None:
        return default
    try:
        f = float(val)
        return default if np.isnan(f) else f
    except (TypeError, ValueError):
        return default


def _log_totals(log_foods: list[dict]) -> dict[str, float]:
    """Sum nutrient values across all foods already consumed in the log."""
    totals: dict[str, float] = {n: 0.0 for n in NUTRIENTS}
    for food in log_foods:
        for n in NUTRIENTS:
            totals[n] += _v(food, n)
    return totals


def _pdri_pair(pdri: dict, nutrient: str) -> tuple[float, float | None]:
    """Return (target, ul) for a nutrient from a PDRI persona dict."""
    pair = pdri.get(nutrient)
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        return float(pair[0]), (float(pair[1]) if pair[1] is not None else None)
    return 0.0, None


# ---------------------------------------------------------------------------
# 3.5  PERSONA PERSONALIZATION  ->  moved to pdri_reference.py (single source)
# ---------------------------------------------------------------------------
# The PDRI rulebook, the 27-persona table, per-band PAL_ref, and the
# anchor-scaling personalization layer now live in pdri_reference.py. They are
# imported and re-exported here so existing `from warning_teacher import ...`
# sites keep resolving. NOTE: personalize_persona's signature changed - it now
# takes a persona KEY (e.g. '19-29_m') instead of (base_dict, sex=...,
# use_pdri_baseline=...); the call sites in train_nutricontext.py and app.py
# are rewired to match.
from pdri_reference import (  # noqa: E402,F401
    PDRI_PERSONAS, PAL_REF, PAL_LEVELS, N_LIFE_STAGES,
    schofield_bmr, bmi, bmi_category_asian, energy_target_kcal,
    persona_summary, personalize_persona,
)



# ───────────────────────────────────────────────────────────────────────────
# 4.  WARNING FLAG COMPUTATION
# ───────────────────────────────────────────────────────────────────────────

def compute_warning_flags(
    log_foods: list[dict],
    new_food: dict,
    pdri: dict,
) -> np.ndarray:
    """
    Compute the 27-element binary warning flag vector.

    Parameters
    ----------
    log_foods : list[dict]
        Foods already consumed today, each as {nutrient: value_in_serving_amount}.
        Values are absolute amounts (not per-100g).  May be empty.
    new_food : dict
        Candidate food being assessed, in serving amounts.
    pdri : dict
        PDRI persona dict from PDRI_PERSONAS.
        Each nutrient key maps to (daily_target, upper_limit).
        'label' key is ignored.

    Returns
    -------
    np.ndarray  shape (27,), dtype float32, values 0.0 or 1.0
    """
    flags = np.zeros(N_FLAGS, dtype=np.float32)
    log_t = _log_totals(log_foods)

    # ── Flags 0–18: per-nutrient ──────────────────────────────────────
    for i, nutrient in enumerate(NUTRIENTS):
        target, ul = _pdri_pair(pdri, nutrient)
        new_val = _v(new_food, nutrient)
        total_after = log_t[nutrient] + new_val

        if nutrient in LIMIT_NUTRIENTS:
            # Flag: adding this food would push the running total over the UL
            if ul and ul > 0 and total_after > ul:
                flags[i] = 1.0
        else:
            # Flag: still below 50 % of daily target even after eating this food
            if target > 0 and total_after < 0.50 * target:
                flags[i] = 1.0

    # ── Flags 19–26: log-level pattern flags ─────────────────────────

    # 19  repeated_high_sodium
    #     ≥2 log foods individually had sodium > 400 mg AND the new food also does.
    #     Signals an escalating sodium pattern across the eating session.
    high_na_count = sum(1 for f in log_foods if _v(f, 'sodium_mg') > 400)
    if high_na_count >= 2 and _v(new_food, 'sodium_mg') > 400:
        flags[19] = 1.0

    # 20  repeated_high_sugar
    #     ≥2 log foods individually exceeded 10 g sugars AND the new food does too.
    high_sug_count = sum(1 for f in log_foods if _v(f, 'sugars_g') > 10.0)
    if high_sug_count >= 2 and _v(new_food, 'sugars_g') > 10.0:
        flags[20] = 1.0

    # 21  persistent_protein_deficit
    #     ≥3 foods already in the log AND total protein still < 50 % of target.
    #     Detects a sustained failure to reach protein goals across a meal sequence.
    if len(log_foods) >= 3:
        prot_target, _ = _pdri_pair(pdri, 'protein_g')
        total_prot = log_t['protein_g'] + _v(new_food, 'protein_g')
        if prot_target > 0 and total_prot < 0.50 * prot_target:
            flags[21] = 1.0

    # 22  fiber_log_absent
    #     The entire log (≥2 foods) plus the new food contributes < 1 g fiber.
    #     Indicates a systematically fiber-free eating pattern.
    total_fiber = log_t['dietary_fiber_g'] + _v(new_food, 'dietary_fiber_g')
    if len(log_foods) >= 2 and total_fiber < 1.0:
        flags[22] = 1.0

    # 23  calcium_iron_antagonism
    #     Running calcium total > 800 mg AND iron is still < 50 % of target.
    #     High Ca2+ competitively inhibits non-haem iron absorption [PDRI18 T3].
    iron_target, _ = _pdri_pair(pdri, 'iron_mg')
    total_iron = log_t['iron_mg'] + _v(new_food, 'iron_mg')
    total_ca   = log_t['calcium_mg'] + _v(new_food, 'calcium_mg')
    if total_ca > 800 and iron_target > 0 and total_iron < 0.50 * iron_target:
        flags[23] = 1.0

    # 24  vitc_iron_synergy_missed
    #     Vitamin C is < 30 % of daily target AND iron is still < 50 % of target.
    #     Ascorbic acid enhances non-haem iron absorption [PDRI18 T3]; absence
    #     of VitC in the log is a missed dietary synergy opportunity.
    vitc_target, _ = _pdri_pair(pdri, 'vitamin_c_mg')
    total_vitc = log_t['vitamin_c_mg'] + _v(new_food, 'vitamin_c_mg')
    if (vitc_target > 0 and total_vitc < 0.30 * vitc_target
            and iron_target > 0 and total_iron < 0.50 * iron_target):
        flags[24] = 1.0

    # 25  energy_near_cap
    #     The log (before the new food) already covers > 80 % of the daily
    #     energy target.  Warns that caloric headroom is almost exhausted.
    energy_target, _ = _pdri_pair(pdri, 'energy_kcal')
    if energy_target > 0 and log_t['energy_kcal'] > 0.80 * energy_target:
        flags[25] = 1.0

    # 26  micronutrient_sparse_log
    #     With ≥2 foods in the log, fewer than 3 distinct micronutrients have
    #     any non-zero value.  Indicates a nutritionally narrow eating pattern.
    declared_micros = sum(1 for mn in MICRONUTRIENTS if log_t.get(mn, 0.0) > 0)
    if len(log_foods) >= 2 and declared_micros < 3:
        flags[26] = 1.0

    return flags


# ───────────────────────────────────────────────────────────────────────────
# 5.  SOFT ORDINAL LABEL GENERATION
#     (scoring logic copied verbatim from nutridss_app.py for standalone use)
# ───────────────────────────────────────────────────────────────────────────

def _compute_strictness(consumed: dict, pdri: dict) -> dict:
    k: dict[str, float] = {}
    for nutrient in NUTRIENTS:
        if nutrient == 'cholesterol_mg':
            k[nutrient] = 0.0
            continue
        target, ul = _pdri_pair(pdri, nutrient)
        c = max(0.0, _v(consumed, nutrient))
        if nutrient in LIMIT_NUTRIENTS:
            ratio = (c / ul) if ul and ul > 0 else 0.0
            k[nutrient] = min(1.0, max(0.0, ratio) ** 0.4)
        else:
            ratio = (c / target) if target and target > 0 else 0.0
            k[nutrient] = min(1.0, max(0.0, ratio) ** 0.4)
    return k


def _compute_global_k(k: dict) -> float:
    total_w = wsum = 0.0
    for nutrient, w in CRITICALITY_WEIGHTS.items():
        if nutrient in k and nutrient != 'cholesterol_mg':
            wsum   += w * k[nutrient]
            total_w += w
    return wsum / total_w if total_w > 0 else 0.0


def _compute_fit_scores(food: dict, consumed: dict, pdri: dict, k: dict) -> dict:
    fit: dict[str, float | None] = {}
    for nutrient in NUTRIENTS:
        val = _v(food, nutrient, default=None)   # type: ignore[arg-type]
        raw = food.get(nutrient)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            fit[nutrient] = None
            continue
        if nutrient == 'cholesterol_mg':
            fit[nutrient] = 100.0 if float(raw) <= 300 else 50.0
            continue

        target, ul = _pdri_pair(pdri, nutrient)
        c   = _v(consumed, nutrient)
        k_i = k.get(nutrient, 0.0)

        if nutrient in LIMIT_NUTRIENTS:
            if ul and ul > 0:
                total_after = c + float(raw)
                if total_after > ul:
                    excess = (total_after - ul) / ul
                    fit[nutrient] = max(1.0, 20.0 * np.exp(-3.0 * excess))
                else:
                    fit[nutrient] = max(0.0, 100.0 * (1.0 - (float(raw) / ul) * k_i))
            else:
                fit[nutrient] = 100.0
        else:
            gap_i      = target - c
            headroom_i = (ul - c) if ul else (target * 3)
            rv = float(raw)
            if headroom_i <= 0:
                excess = rv / max(ul, 1e-9) if ul else 1.0
                fit[nutrient] = max(1.0, 20.0 * np.exp(-3.0 * excess))
            elif gap_i < 0:
                overshoot = rv / max(headroom_i, 1e-9)
                fit[nutrient] = max(1.0, 100.0 * (1.0 - k_i * overshoot) ** 2)
            elif rv <= gap_i:
                fit[nutrient] = 100.0
            elif rv <= headroom_i:
                overshoot = (rv - gap_i) / headroom_i
                fit[nutrient] = max(1.0, 100.0 * (1.0 - k_i * overshoot))
            else:
                excess = (rv - headroom_i) / max(ul or target, 1e-9)
                fit[nutrient] = max(1.0, 20.0 * np.exp(-3.0 * excess))
    return fit


def _apply_interactions(fit: dict, food: dict, consumed: dict, pdri: dict) -> dict:
    fit_mod = dict(fit)
    for (na, nb), modifier in INTERACTIONS.items():
        ra = food.get(na); rb = food.get(nb)
        if ra is None or rb is None: continue
        if isinstance(ra, float) and np.isnan(ra): continue
        if isinstance(rb, float) and np.isnan(rb): continue
        if fit_mod.get(nb) is None: continue
        target_b, _ = _pdri_pair(pdri, nb)
        c_b = _v(consumed, nb)
        k_b = min(1.0, (c_b / target_b) ** 0.4) if target_b > 0 else 0.0
        if modifier > 0:
            deficit = max(0.0, 1.0 - (c_b / target_b)) if target_b > 0 else 0.0
            fit_mod[nb] = min(100.0, fit_mod[nb] * (1.0 + modifier * deficit))
        else:
            fit_mod[nb] = max(0.0, fit_mod[nb] * (1.0 + modifier * k_b))
    return fit_mod


def _compute_slot_score(fit: dict) -> float:
    log_sum = weight_sum = 0.0
    for nutrient, val in fit.items():
        if val is None or nutrient == 'cholesterol_mg':
            continue
        w = CRITICALITY_WEIGHTS.get(nutrient, 1.0)
        log_sum    += w * np.log(max(val, 1e-6))
        weight_sum += w
    return float(np.exp(log_sum / weight_sum)) if weight_sum > 0 else 0.0


def _classify_slot(s_slot: float, K: float, fit: dict) -> int:
    # 4-class ordinal: Poor Fit merged into Budget Breaker (class 3). A single
    # breached nutrient (fit < 5) and a low overall slot score both mean "over
    # budget" and now map to the same top class. The old standalone Poor Fit
    # band was measure-zero by the rulebook's own geometry (a geometric-mean
    # slot score can't sink that low without some nutrient breaching first).
    for n, v in fit.items():
        if v is not None and v < 5.0 and n != 'cholesterol_mg':
            return 3
    thresh_g = 70 + 25 * K
    thresh_y = 50 + 20 * K
    thresh_o = 30 + 15 * K
    if   s_slot >= thresh_g: return 0
    elif s_slot >= thresh_y: return 1
    elif s_slot >= thresh_o: return 2
    else:                    return 3


def _severity_points(fit: dict, food: dict, consumed: dict, pdri: dict) -> float:
    """Total stress points across nutrients. LIMIT nutrients scored by cumulative
    total-vs-UL ratio; BENEFICIAL nutrients by fit score. Each nutrient adds at
    most one tier's points (breach > approaching > mild > none)."""
    pts = 0.0
    for n, v in fit.items():
        if v is None or n == 'cholesterol_mg':
            continue
        if n in LIMIT_NUTRIENTS:
            _, ul = _pdri_pair(pdri, n)
            if not (ul and ul > 0):
                continue
            ratio = (_v(consumed, n) + _v(food, n)) / ul
            if   ratio >= 1.0:            pts += BREACH_PTS   # over the daily cap
            elif ratio >= WARN_UL_FRAC:   pts += WARN_PTS     # approaching the cap
            elif ratio >= MILD_UL_FRAC:   pts += MILD_PTS     # mild
        else:
            if   v < BREACH_FIT:          pts += BREACH_PTS   # badly off
            elif v < WARN_FIT:            pts += WARN_PTS     # off
            elif v < MILD_FIT:            pts += MILD_PTS     # mildly off
    return pts


def _classify_severity(severity: float) -> int:
    """v2 ordinal classifier: one severity scale cut into four bands. Monotone by
    construction; no class is a residual. Boundaries are the tunable knobs."""
    if severity >= CUT_BUDGET:      return 3   # Budget Breaker
    if severity >= CUT_CAUTION:     return 2   # Caution
    if severity >= CUT_ACCEPTABLE:  return 1   # Acceptable
    return 0                                   # Slots In


def _classify(s_slot: float, K: float, fit: dict,
              food: dict, consumed: dict, pdri: dict) -> int:
    """Version dispatch: v2 severity-band classifier (headline) or v1 residual."""
    if TEACHER_VERSION == 2:
        return _classify_severity(_severity_points(fit, food, consumed, pdri))
    return _classify_slot(s_slot, K, fit)


def _score_food_class(food: dict, consumed: dict, pdri: dict) -> int:
    k      = _compute_strictness(consumed, pdri)
    K      = _compute_global_k(k)
    fit    = _compute_fit_scores(food, consumed, pdri, k)
    fit    = _apply_interactions(fit, food, consumed, pdri)
    s_slot = _compute_slot_score(fit)
    return _classify(s_slot, K, fit, food, consumed, pdri)


def score_food(food: dict, consumed: dict, pdri: dict,
               use_interactions: bool = True) -> dict:
    """Explainable single-food score: the rulebook's full reasoning for one food
    in one context. Returns per-nutrient strictness (k), fit scores, global
    strictness K, slot score, and the ordinal class (index + label). This is the
    same scoring chain compute_warning_flags / generate_soft_ordinal rely on,
    surfaced for the UI and for defense transparency."""
    k      = _compute_strictness(consumed, pdri)
    K      = _compute_global_k(k)
    fit    = _compute_fit_scores(food, consumed, pdri, k)
    if use_interactions:
        fit = _apply_interactions(fit, food, consumed, pdri)
    s_slot  = _compute_slot_score(fit)
    cls_idx = _classify(s_slot, K, fit, food, consumed, pdri)
    declared = sum(1 for n in NUTRIENTS
                   if n != 'cholesterol_mg' and food.get(n) is not None
                   and not (isinstance(food.get(n), float) and np.isnan(food[n])))
    return dict(fit_scores=fit, k_values=k, K_global=K, s_slot=s_slot,
                class_idx=cls_idx, class_label=CLASS_LABELS[cls_idx],
                declaration_count=declared)


def generate_soft_ordinal(
    new_food: dict,
    log_foods: list[dict],
    pdri: dict,
    n_perturb: int = 5,
    rng: np.random.Generator | None = None,
    perturb_frac: float = 0.05,
) -> np.ndarray:
    """
    Generate a soft 4-class probability distribution for the ordinal label.

    Perturbs PDRI target/UL values by ±5 % (uniform) `n_perturb` times and
    scores the new_food against the accumulated log total each time.
    The empirical class-frequency vector is returned as the soft label.

    Parameters
    ----------
    new_food   : serving-amount nutrient dict for the candidate food
    log_foods  : list of already-consumed serving-amount nutrient dicts
    pdri       : PDRI persona dict (targets and ULs)
    n_perturb  : number of Monte-Carlo perturbations (5 is fast; 20 is smooth)
    rng        : optional numpy Generator for reproducibility

    Returns
    -------
    np.ndarray  shape (5,), dtype float32, sums to 1.0
    """
    if rng is None:
        rng = np.random.default_rng()

    consumed = {n: sum(_v(f, n) for f in log_foods) for n in NUTRIENTS}
    counts   = np.zeros(N_CLASSES, dtype=np.float32)

    # n_perturb == 0 means HARD labels: score once against the unperturbed PDRI
    # and return a one-hot of the deterministic class. (Without this, range(0)
    # leaves counts all-zero and the function would fall through to a uniform
    # vector — which silently trains the ordinal head on noise.)
    if n_perturb == 0:
        ci = _score_food_class(new_food, consumed, pdri)
        counts[ci] = 1.0
        return counts

    for _ in range(n_perturb):
        # Perturb each nutrient's (target, UL) independently
        p: dict = {'label': pdri.get('label', '')}
        for nutrient in NUTRIENTS:
            target, ul = _pdri_pair(pdri, nutrient)
            p_target = target * rng.uniform(1.0 - perturb_frac, 1.0 + perturb_frac)
            p_ul     = (ul * rng.uniform(1.0 - perturb_frac, 1.0 + perturb_frac)) if ul else ul
            p[nutrient] = (p_target, p_ul)

        ci = _score_food_class(new_food, consumed, p)
        counts[ci] += 1.0

    total = counts.sum()
    return counts / total if total > 0 else np.full(N_CLASSES, 1.0 / N_CLASSES, dtype=np.float32)


# ───────────────────────────────────────────────────────────────────────────
# 6.  CONVENIENCE: GENERATE BOTH OUTPUTS FOR ONE SAMPLE
# ───────────────────────────────────────────────────────────────────────────

def label_sample(
    log_foods: list[dict],
    new_food: dict,
    pdri: dict,
    n_perturb: int = 5,
    rng: np.random.Generator | None = None,
    perturb_frac: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run the teacher on one (log, new_food, persona) triple.

    Returns
    -------
    flags        : np.ndarray shape (27,) float32 — binary warning flags
    soft_ordinal : np.ndarray shape  (5,) float32 — soft class distribution
    """
    flags        = compute_warning_flags(log_foods, new_food, pdri)
    soft_ordinal = generate_soft_ordinal(new_food, log_foods, pdri, n_perturb, rng,
                                         perturb_frac=perturb_frac)
    return flags, soft_ordinal