#!/usr/bin/env python3
"""
growth_reference.py  —  ANTHROPOMETRY standard (parallel to pdri_reference.py).

Two regimes behind one interface, exactly as Philippine policy mandates:

  Adults (>= 19 y)   : height is static; weight status from BMI against the
                       WHO 2004 Asian-specific cut-offs. Reference physique
                       from PDRI 2018 Table 1 (BMI ~ 22): 165 cm / 60.5 kg (M),
                       154 cm / 52.5 kg (F).
  Children (< 19 y)  : WHO LMS z-scores. Height-for-Age (HAZ) and BMI-for-Age
                       (BAZ). 0-5 y = WHO Child Growth Standards 2006;
                       5-19 y = WHO Growth Reference 2007.
                       Mandated by DOH Administrative Order 2010-0015.

z-score per WHO (LMS / Box-Cox), with the official |z|>3 adjustment:
    z = ((X/M)^L - 1) / (L*S)               for L != 0
    if z >  3 :  z = 3 + (X - SD3pos)/(SD3pos - SD2pos)
    if z < -3 :  z = -3 + (X - SD3neg)/(SD2neg - SD3neg)
    SDkpos/neg = M * (1 + L*S*k)^(1/L)

This module has NO dependency on pdri_reference; pdri_reference imports the
anthropometry it needs from here.
"""
from __future__ import annotations
import csv, math, os, bisect

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'who_lms')

# ── adult reference + WHO 2004 Asian BMI cut-offs ───────────────────────────
ADULT_REF_HEIGHT_CM = {'m': 165.0, 'f': 154.0}   # PDRI 2018 Table 1 (BMI ~ 22)
ADULT_REF_WEIGHT_KG = {'m': 60.5,  'f': 52.5}
BMI_UNDERWEIGHT, BMI_OVERWEIGHT_ASIAN, BMI_OBESE_ASIAN = 18.5, 23.0, 27.5  # [WHO04A]

ADULT_MIN_AGE = 19

# ── LMS table loading: who2006_{hfa,bfa}.csv (0-60mo) + who2007_* (61-228mo) ─
def _load_indicator(ind: str) -> dict[str, list[tuple]]:
    tab: dict[str, list[tuple]] = {'m': [], 'f': []}
    for src in (f'who2006_{ind}.csv', f'who2007_{ind}.csv'):
        p = os.path.join(_DATA, src)
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            for r in csv.DictReader(fh):
                tab[r['sex']].append((int(r['month']), float(r['L']),
                                      float(r['M']), float(r['S'])))
    for s in tab:
        tab[s] = sorted(set(tab[s]))
    return tab

HFA = _load_indicator('hfa')   # height-for-age
BFA = _load_indicator('bfa')   # BMI-for-age

def _coverage(table, sex):
    return (table[sex][0][0], table[sex][-1][0]) if table[sex] else None

def _lms(table, sex, month):
    rows = table[sex]
    if not rows:
        raise FileNotFoundError(
            "WHO 5-19 (2007) LMS tables not installed. Run fetch_who2007.py "
            "once on a machine with internet to who.int.")
    months = [r[0] for r in rows]
    month = max(months[0], min(months[-1], month))   # clamp (WHO: use 228 mo >19)
    i = bisect.bisect_left(months, month)
    if i < len(months) and months[i] == month:
        return rows[i][1], rows[i][2], rows[i][3]
    lo, hi = rows[i - 1], rows[i]                      # linear interp between months
    f = (month - lo[0]) / (hi[0] - lo[0])
    return tuple(lo[k] + f * (hi[k] - lo[k]) for k in (1, 2, 3))

def _sd(M, L, S, k):
    return M * (1 + L * S * k) ** (1.0 / L) if L != 0 else M * math.exp(S * k)

def _zscore(table, sex, month, X):
    L, M, S = _lms(table, sex, month)
    z = math.log(X / M) / S if L == 0 else ((X / M) ** L - 1) / (L * S)
    if z > 3:
        sd3, sd2 = _sd(M, L, S, 3), _sd(M, L, S, 2)
        z = 3 + (X - sd3) / (sd3 - sd2)
    elif z < -3:
        sd3, sd2 = _sd(M, L, S, -3), _sd(M, L, S, -2)
        z = -3 + (X - sd3) / (sd2 - sd3)
    return z

# ── public anthropometry interface ──────────────────────────────────────────
def bmi(weight_kg, height_cm):
    return weight_kg / (height_cm / 100.0) ** 2

def haz(age_yr, sex, height_cm):
    """Height-for-Age z-score (children < 19 y)."""
    return _zscore(HFA, sex.lower()[0], age_yr * 12.0, height_cm)

def baz(age_yr, sex, weight_kg, height_cm):
    """BMI-for-Age z-score (children < 19 y)."""
    return _zscore(BFA, sex.lower()[0], age_yr * 12.0, bmi(weight_kg, height_cm))

def height_status(age_yr, sex, height_cm):
    if age_yr >= ADULT_MIN_AGE:
        return 'adult'
    z = haz(age_yr, sex, height_cm)
    if z < -3: return 'severely_stunted'
    if z < -2: return 'stunted'
    if z >  3: return 'very_tall'
    if z >  2: return 'tall'
    return 'normal'

def _child_bmi_status(z, age_yr):
    # 0-5 y (WHO 2006): overweight >+2, obese >+3, wasting <-2
    if age_yr < 5:
        if z < -3: return 'severe_wasting'
        if z < -2: return 'wasting'
        if z >  3: return 'obese'
        if z >  2: return 'overweight'
        return 'normal'
    # 5-19 y (WHO 2007): overweight >+1, obese >+2, thinness <-2
    if z < -3: return 'severe_thinness'
    if z < -2: return 'thinness'
    if z >  2: return 'obese'
    if z >  1: return 'overweight'
    return 'normal'

def adult_bmi_status(weight_kg, height_cm):
    b = bmi(weight_kg, height_cm)
    if b < BMI_UNDERWEIGHT:      return 'underweight'
    if b < BMI_OVERWEIGHT_ASIAN: return 'normal'
    if b < BMI_OBESE_ASIAN:      return 'overweight'
    return 'obese'

def bmi_category_asian(bmi_val):
    """WHO 2004 Asian-specific BMI category as a display label [WHO04A]."""
    if bmi_val < BMI_UNDERWEIGHT:      return 'Underweight (CED)'
    if bmi_val < BMI_OVERWEIGHT_ASIAN: return 'Normal (Asian)'
    if bmi_val < BMI_OBESE_ASIAN:      return 'Overweight (Asian)'
    return 'Obese (Asian)'

def weight_status(age_yr, sex, weight_kg, height_cm):
    """Unified status: adult Asian-BMI (>=19) or WHO BMI-for-age (<19)."""
    if age_yr >= ADULT_MIN_AGE:
        return adult_bmi_status(weight_kg, height_cm)
    return _child_bmi_status(baz(age_yr, sex, weight_kg, height_cm), age_yr)

# A single boolean the goal layer can consult: may this person target loss?
def overweight_or_obese(age_yr, sex, weight_kg, height_cm):
    return weight_status(age_yr, sex, weight_kg, height_cm) in ('overweight', 'obese')

def ref_height_cm(age_yr, sex):
    """Reference height: PDRI Table 1 for adults; WHO median height-for-age (M)
    at the child's age otherwise."""
    s = sex.lower()[0]
    if age_yr >= ADULT_MIN_AGE:
        return ADULT_REF_HEIGHT_CM[s]
    _, M, _ = _lms(HFA, s, age_yr * 12.0)
    return M

def anthro_z_features(age_yr, sex, weight_kg, height_cm):
    """Unified z-features for the model's persona encoder, defined for ALL ages.
       height_z : HAZ for children; 0.0 for adults (static height, captured by
                  band + BMI).
       weight_z : BAZ for children; for adults a pseudo-z anchored at the PDRI
                  reference BMI 22 (so 'normal Filipino adult' ~ 0)."""
    if age_yr < ADULT_MIN_AGE:
        return {'bmi': bmi(weight_kg, height_cm),
                'height_z': haz(age_yr, sex, height_cm),
                'weight_z': baz(age_yr, sex, weight_kg, height_cm)}
    b = bmi(weight_kg, height_cm)
    return {'bmi': b, 'height_z': 0.0, 'weight_z': (b - 22.0) / 4.0}  # ~SD of adult BMI


if __name__ == '__main__':
    print("HFA coverage (months):", "m", _coverage(HFA, 'm'), "| 2007 5-19 present:",
          bool(HFA['m'] and HFA['m'][-1][0] > 60))
    print("BFA coverage (months):", "m", _coverage(BFA, 'm'))

    # self-consistency: a height set exactly at the -2 SD cut-off must give HAZ = -2
    L, M, S = _lms(HFA, 'm', 36)
    h_at_minus2 = _sd(M, L, S, -2)
    print(f"\nLMS check (boy 36 mo): height at -2SD = {h_at_minus2:.2f} cm -> "
          f"HAZ = {haz(3.0,'m',h_at_minus2):+.3f} (expect -2.000)")
    h_at_plus2 = _sd(M, L, S, 2)
    print(f"                       height at +2SD = {h_at_plus2:.2f} cm -> "
          f"HAZ = {haz(3.0,'m',h_at_plus2):+.3f} (expect +2.000)")

    # statuses across ages
    print("\nstatus checks:")
    print("  4y boy, 14kg/96cm  :", weight_status(4,'m',14,96), "| height:", height_status(4,'m',96))
    print("  adult M 80kg/175cm :", weight_status(30,'m',80,175))
    print("  adult F 45kg/154cm :", weight_status(30,'f',45,154))
    print("  ref height 4y boy  :", round(ref_height_cm(4,'m'),1), "cm | adult M:", ref_height_cm(30,'m'))
