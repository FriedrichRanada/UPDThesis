#!/usr/bin/env python3
"""
pdri_reference.py  —  THE RULEBOOK, in code.

Every base value is transcribed verbatim from the published FNRI-DOST
Philippine Dietary Reference Intakes 2015 (revised Sept 2018) Summary Tables,
with the source page noted. The persona table is GENERATED from these tables
(see build_persona / PDRI_PERSONAS), so "the code is an exact image of the
published rulebook" is a checkable claim.

Source-of-each-field map
------------------------
  energy ............ p.1 (Recommended Energy Intakes), (M, F)
  reference weight .. p.1
  protein RNI ....... p.2 (Recommended Nutrient Intakes - Macronutrients)
  dietary fibre ..... p.2 (published range)
  AMDR (%E) ......... p.1 (protein / fat / carbohydrate)
  vit A, D, C RNI ... p.3 (Recommended Nutrient Intakes - Vitamins)
  Fe,Zn,Ca,Mg,P,Na .. p.4 (Recommended Nutrient Intakes - Minerals)
  Tolerable ULs ..... p.6 (Tolerable Upper Intake Levels)
  sugars/Na/K recs .. p.7 (Additional Recommendations, WHO-derived)
Fields NOT from the PDRI life-stage tables are flagged inline as derived:
  energy-proportional macro grams (AMDR x energy), saturated/trans-fat caps
  (WHO %E), cholesterol cap (general dietary guideline).

Scope: infants (0-5, 6-11 mo) excluded (breastfed; app is food-logging).
Pregnancy/lactation split finer than PDRI as a documented refinement.
"""

# ── bands (PDRI order), labels, reference anthropometrics ───────────────────
BANDS = ['1-2','3-5','6-9','10-12','13-15','16-18','19-29','30-49','50-59','60-69','70+']
ADULT_BANDS = {'19-29','30-49','50-59','60-69','70+'}

PDRI_LABEL = {'1-2':'1–2 y','3-5':'3–5 y','6-9':'6–9 y','10-12':'10–12 y',
    '13-15':'13–15 y','16-18':'16–18 y','19-29':'19–29 y','30-49':'30–49 y',
    '50-59':'50–59 y','60-69':'60–69 y','70+':'≥ 70 y'}

REF_WEIGHT_KG = {'1-2':(12.0,11.5),'3-5':(17.5,17.0),'6-9':(23.0,22.5),
    '10-12':(33.0,36.0),'13-15':(48.5,46.0),'16-18':(59.0,51.5),
    '19-29':(60.5,52.5),'30-49':(60.5,52.5),'50-59':(60.5,52.5),
    '60-69':(60.5,52.5),'70+':(60.5,52.5)}
REF_AGE_YR = {'1-2':2,'3-5':4,'6-9':7,'10-12':11,'13-15':14,'16-18':17,
    '19-29':24,'30-49':40,'50-59':55,'60-69':65,'70+':75}

# ── macros (p.1, p.2) ───────────────────────────────────────────────────────
PDRI_ENERGY_KCAL = {'1-2':(1000,920),'3-5':(1350,1260),'6-9':(1600,1470),
    '10-12':(2060,1980),'13-15':(2700,2170),'16-18':(3010,2280),
    '19-29':(2530,1930),'30-49':(2420,1870),'50-59':(2420,1870),
    '60-69':(2140,1610),'70+':(1960,1540)}
PDRI_PROTEIN_G = {'1-2':(18,17),'3-5':(22,21),'6-9':(30,29),'10-12':(43,46),
    '13-15':(62,57),'16-18':(72,61),'19-29':(71,62),'30-49':(71,62),
    '50-59':(71,62),'60-69':(71,62),'70+':(71,62)}
PDRI_FIBER_G = {'1-2':(6,7),'3-5':(8,10),'6-9':(11,14),'10-12':(15,17),
    '13-15':(18,20),'16-18':(21,23),'19-29':(20,25),'30-49':(20,25),
    '50-59':(20,25),'60-69':(20,25),'70+':(20,25)}

def amdr_for(band):
    if band == '1-2':                     return dict(protein=(6,15), fat=(25,35), carb=(50,69))
    if band in ('3-5','6-9','10-12','13-15','16-18'):
                                          return dict(protein=(6,15), fat=(15,30), carb=(55,79))
    return dict(protein=(10,15), fat=(15,30), carb=(55,75))   # >= 19 y

# ── vitamins (p.3) and minerals (p.4): RNI/AI, (M, F) ───────────────────────
VIT_A_RNI={'1-2':(400,400),'3-5':(400,400),'6-9':(400,400),'10-12':(500,500),
    '13-15':(700,500),'16-18':(800,600),'19-29':(700,600),'30-49':(700,600),
    '50-59':(700,600),'60-69':(700,600),'70+':(700,600)}
VIT_D_RNI={'1-2':(5,5),'3-5':(5,5),'6-9':(5,5),'10-12':(5,5),'13-15':(5,5),
    '16-18':(5,5),'19-29':(5,5),'30-49':(5,5),'50-59':(10,10),'60-69':(15,15),'70+':(15,15)}
VIT_C_RNI={'1-2':(45,45),'3-5':(45,45),'6-9':(45,45),'10-12':(45,45),
    '13-15':(60,55),'16-18':(70,60),'19-29':(70,60),'30-49':(70,60),
    '50-59':(70,60),'60-69':(70,60),'70+':(70,60)}
IRON_RNI={'1-2':(8,8),'3-5':(9,9),'6-9':(10,9),'10-12':(12,20),'13-15':(19,28),
    '16-18':(14,28),'19-29':(12,28),'30-49':(12,28),'50-59':(12,10),
    '60-69':(12,10),'70+':(12,10)}   # F 13-49 = 28 (bracketed in PDRI: diet alone insufficient)
ZINC_RNI={'1-2':(4.1,4.0),'3-5':(5.0,4.8),'6-9':(5.1,5.0),'10-12':(6.6,6.1),
    '13-15':(9.2,7.4),'16-18':(9.0,7.2),'19-29':(6.5,4.6),'30-49':(6.5,4.6),
    '50-59':(6.5,4.6),'60-69':(6.5,4.6),'70+':(6.5,4.6)}
CALCIUM_RNI={'1-2':(500,500),'3-5':(550,550),'6-9':(700,700),'10-12':(1000,1000),
    '13-15':(1000,1000),'16-18':(1000,1000),'19-29':(750,750),'30-49':(750,750),
    '50-59':(750,800),'60-69':(800,800),'70+':(800,800)}
MAGNESIUM_RNI={'1-2':(60,60),'3-5':(70,70),'6-9':(90,90),'10-12':(150,160),
    '13-15':(220,210),'16-18':(265,230),'19-29':(240,210),'30-49':(240,210),
    '50-59':(240,210),'60-69':(240,210),'70+':(240,210)}
PHOSPHORUS_RNI={'1-2':(460,460),'3-5':(500,500),'6-9':(500,500),'10-12':(1250,1250),
    '13-15':(1250,1250),'16-18':(1250,1250),'19-29':(700,700),'30-49':(700,700),
    '50-59':(700,700),'60-69':(700,700),'70+':(700,700)}
SODIUM_AI={'1-2':225,'3-5':300,'6-9':400,'10-12':500,'13-15':500,'16-18':500,
    '19-29':500,'30-49':500,'50-59':500,'60-69':500,'70+':500}   # p.4 AI floor

# ── Tolerable Upper Intake Levels (p.6), single value per band. Where a band
#    spans two PDRI UL sub-rows, the LOWER (more restrictive, safer) is used. ─
UL_VIT_A={'1-2':600,'3-5':600,'6-9':900,'10-12':1700,'13-15':1700,'16-18':2800,
    '19-29':3000,'30-49':3000,'50-59':3000,'60-69':3000,'70+':3000}
UL_VIT_D={b:50 for b in BANDS}
UL_VIT_C={'1-2':400,'3-5':400,'6-9':650,'10-12':1200,'13-15':1200,'16-18':1800,
    '19-29':1000,'30-49':1000,'50-59':1000,'60-69':1000,'70+':1000}
UL_IRON={'1-2':40,'3-5':40,'6-9':40,'10-12':40,'13-15':40,'16-18':45,
    '19-29':45,'30-49':45,'50-59':45,'60-69':45,'70+':45}
UL_ZINC={'1-2':7,'3-5':7,'6-9':12,'10-12':23,'13-15':23,'16-18':34,
    '19-29':45,'30-49':45,'50-59':45,'60-69':45,'70+':45}
UL_CALCIUM={'1-2':2500,'3-5':2500,'6-9':2500,'10-12':3000,'13-15':3000,'16-18':3000,
    '19-29':3000,'30-49':3000,'50-59':3000,'60-69':3000,'70+':2000}
UL_MAGNESIUM={'1-2':65,'3-5':65,'6-9':110,'10-12':350,'13-15':350,'16-18':350,
    '19-29':350,'30-49':350,'50-59':350,'60-69':350,'70+':350}  # supplemental forms (p.6 fn b)
UL_PHOSPHORUS={'1-2':3000,'3-5':3000,'6-9':3000,'10-12':4000,'13-15':4000,'16-18':4000,
    '19-29':4000,'30-49':4000,'50-59':4000,'60-69':4000,'70+':3000}

# ── additional recommendations (p.7, WHO). children: rec*E_child/E_adult ─────
SUGARS_MAX_FRAC, SAT_FAT_MAX_FRAC, TRANS_FAT_MAX_FRAC = 0.10, 0.10, 0.01   # %E
SODIUM_MAX_MG_ADULT, POTASSIUM_MG_ADULT = 2000.0, 3510.0
ADULT_ENERGY_REF = (2530, 1930)   # 19-29 (M,F) anchor for the energy-ratio rule
CHOLESTEROL_MAX_MG = 300.0        # general dietary guideline (not PDRI)

# ── Schofield BMR (FAO/WHO/UNU 2004): BMR = a*W + b ─────────────────────────
SCHOFIELD={('m',0,3):(60.9,-54),('m',3,10):(22.7,495),('m',10,18):(17.5,651),
    ('m',18,30):(15.3,679),('m',30,60):(11.6,879),('m',60,200):(13.5,487),
    ('f',0,3):(61.0,-51),('f',3,10):(22.5,499),('f',10,18):(12.2,746),
    ('f',18,30):(14.7,496),('f',30,60):(8.7,829),('f',60,200):(10.5,596)}

def schofield_bmr(weight_kg, age_yr, sex):
    s = sex.lower()[0]
    for (bs,lo,hi),(a,b) in SCHOFIELD.items():
        if bs==s and lo<=age_yr<hi: return a*weight_kg+b
    raise ValueError(f"no Schofield band for sex={sex} age={age_yr}")

def pal_ref(band, sex):
    """Per-band activity/energy factor that reproduces PDRI energy at the
    reference weight by construction (children: absorbs growth energy)."""
    si = 0 if sex.lower().startswith('m') else 1
    return PDRI_ENERGY_KCAL[band][si] / schofield_bmr(
        REF_WEIGHT_KG[band][si], REF_AGE_YR[band], sex)

# ── pregnancy / lactation additive deltas (pp.1-4) ──────────────────────────
PREG_ENERGY_DELTA = {'1st':0,'2nd':300,'3rd':300}     # +300 kcal 2nd/3rd ONLY
LACT_ENERGY_DELTA = {'0-6':500,'7-12':500}
PREG_PROTEIN_DELTA = LACT_PROTEIN_DELTA = 27          # g, throughout
PREG_BASELINE_BAND = '19-29'                          # documented pre-pregnancy reference (F)
# micro deltas for the model's nutrients (pp.3-4). Ca preg = +50 (3rd tri only).
PREG_MICRO_DELTA = dict(iron_mg=10, zinc_mg=5.1, vitamin_a_ug=300, vitamin_c_mg=10)
LACT_MICRO_DELTA = dict(iron_mg=2, zinc_mg=7.0, magnesium_mg=50, vitamin_a_ug=400, vitamin_c_mg=35)

# ── persona generator: assemble the (target, UL) dict the teacher consumes ──
def build_persona(band, sex, energy_override=None):
    si = 0 if sex.lower().startswith('m') else 1
    E = float(energy_override if energy_override is not None else PDRI_ENERGY_KCAL[band][si])
    a = amdr_for(band)
    adultE = ADULT_ENERGY_REF[si]
    na_ul = SODIUM_MAX_MG_ADULT if band in ADULT_BANDS else SODIUM_MAX_MG_ADULT*E/adultE
    k_tg  = POTASSIUM_MG_ADULT  if band in ADULT_BANDS else POTASSIUM_MG_ADULT *E/adultE
    return {
        'label': f"{PDRI_LABEL[band]} ({'M' if si==0 else 'F'})",
        # macros
        'energy_kcal':     (E, E*1.10),                                  # p.1; UL = +10% soft cap (derived)
        'protein_g':       (float(PDRI_PROTEIN_G[band][si]),
                            max(a['protein'][1]/100*E/4, float(PDRI_PROTEIN_G[band][si]))),  # p.2 RNI; UL = max(AMDR upper, RNI)
        'carbs_g':         (a['carb'][0]/100*E/4, a['carb'][1]/100*E/4),  # AMDR x E (p.1, derived)
        'fat_g':           (a['fat'][0]/100*E/9,  a['fat'][1]/100*E/9),   # AMDR x E (p.1, derived)
        'sugars_g':        (0.0, SUGARS_MAX_FRAC*E/4),                    # p.7 WHO (derived)
        'saturated_fat_g': (0.0, SAT_FAT_MAX_FRAC*E/9),                   # WHO/AHA (derived)
        'trans_fat_g':     (0.0, TRANS_FAT_MAX_FRAC*E/9),                 # WHO 2018 (derived)
        'dietary_fiber_g': (float(PDRI_FIBER_G[band][0]), float(PDRI_FIBER_G[band][1])),  # p.2
        # minerals (p.4 RNI/AI, p.6 UL)
        'sodium_mg':       (0.0, na_ul),                                 # p.7 WHO (+energy-ratio for children)
        'potassium_mg':    (k_tg, None),                                 # p.7 WHO (+energy-ratio for children)
        'iron_mg':         (float(IRON_RNI[band][si]),       float(UL_IRON[band])),
        'calcium_mg':      (float(CALCIUM_RNI[band][si]),    float(UL_CALCIUM[band])),
        'magnesium_mg':    (float(MAGNESIUM_RNI[band][si]),  float(UL_MAGNESIUM[band])),
        'phosphorus_mg':   (float(PHOSPHORUS_RNI[band][si]), float(UL_PHOSPHORUS[band])),
        'zinc_mg':         (float(ZINC_RNI[band][si]),       float(UL_ZINC[band])),
        # vitamins (p.3 RNI, p.6 UL)
        'vitamin_a_ug':    (float(VIT_A_RNI[band][si]), float(UL_VIT_A[band])),
        'vitamin_c_mg':    (float(VIT_C_RNI[band][si]), float(UL_VIT_C[band])),
        'vitamin_d_ug':    (float(VIT_D_RNI[band][si]), float(UL_VIT_D[band])),
        # general guideline
        'cholesterol_mg':  (0.0, CHOLESTEROL_MAX_MG),
    }

def _apply_deltas(p, energy, protein_delta, micro_delta, label):
    """Rebuild energy-proportional fields at a new energy, add protein/micro deltas."""
    out = dict(p)
    out['label'] = label
    out['energy_kcal']     = (energy, energy*1.10)
    a = amdr_for(PREG_BASELINE_BAND)
    new_protein = p['protein_g'][0] + protein_delta
    out['protein_g']       = (new_protein, max(a['protein'][1]/100*energy/4, new_protein))
    out['carbs_g']         = (a['carb'][0]/100*energy/4, a['carb'][1]/100*energy/4)
    out['fat_g']           = (a['fat'][0]/100*energy/9,  a['fat'][1]/100*energy/9)
    out['sugars_g']        = (0.0, SUGARS_MAX_FRAC*energy/4)
    out['saturated_fat_g'] = (0.0, SAT_FAT_MAX_FRAC*energy/9)
    out['trans_fat_g']     = (0.0, TRANS_FAT_MAX_FRAC*energy/9)
    for k, d in micro_delta.items():
        out[k] = (p[k][0] + d, p[k][1])
    return out

def build_pregnant(trimester):
    base = build_persona(PREG_BASELINE_BAND, 'f')
    E = PDRI_ENERGY_KCAL[PREG_BASELINE_BAND][1] + PREG_ENERGY_DELTA[trimester]
    micro = dict(PREG_MICRO_DELTA)
    if trimester == '3rd': micro['calcium_mg'] = 50      # PDRI: Ca +50 in 3rd trimester only
    return _apply_deltas(base, E, PREG_PROTEIN_DELTA, micro, f"Pregnant ({trimester} trimester)")

def build_lactating(stage):
    base = build_persona(PREG_BASELINE_BAND, 'f')
    E = PDRI_ENERGY_KCAL[PREG_BASELINE_BAND][1] + LACT_ENERGY_DELTA[stage]
    return _apply_deltas(base, E, LACT_PROTEIN_DELTA, dict(LACT_MICRO_DELTA), f"Lactating ({stage} mo)")

# ── the generated persona table (27 entries, deterministic order) ───────────
PDRI_PERSONAS = {}
for _b in BANDS:
    for _s in ('m','f'):
        PDRI_PERSONAS[f"{_b}_{_s}"] = build_persona(_b, _s)
for _t in PREG_ENERGY_DELTA:  PDRI_PERSONAS[f"pregnant_{_t}"]  = build_pregnant(_t)
for _g in LACT_ENERGY_DELTA:  PDRI_PERSONAS[f"lactating_{_g}"] = build_lactating(_g)

# PAL_ref lookup for the personalization layer (None for preg/lact: use_pdri_baseline)
PAL_REF = {f"{b}_{s}": pal_ref(b, s) for b in BANDS for s in ('m','f')}

N_LIFE_STAGES = len(PDRI_PERSONAS)


# ── Layer 2: anchor-scaling personalization (reads Layer 1, never mutates it) ─
# Anthropometry (BMI cut-offs, bmi(), bmi_category_asian, weight_status,
# ref_height_cm, z-features) lives in growth_reference.py; pdri_reference owns
# only the NUTRITION side. Imported here and re-exported for downstream callers.
from growth_reference import (   # noqa: E402,F401
    bmi, bmi_category_asian, weight_status, ref_height_cm, anthro_z_features,
    BMI_UNDERWEIGHT, BMI_OVERWEIGHT_ASIAN, BMI_OBESE_ASIAN, ADULT_MIN_AGE,
)

SODIUM_HYPERTENSIVE_UL = 1500.0        # [CPG20] §4.1.1
SUGARS_DIABETIC_FRAC   = 0.05          # [WHO23] conditional recommendation
PROTEIN_DEFICIT_FLOOR_G_PER_KG = 1.2   # lean-mass protection under deficit (× ref weight)

PAL_LEVELS = {'sedentary': 1.40, 'low_active': 1.55, 'active': 1.75,
              'very_active': 2.00, 'vigorously_active': 2.20}   # [FAO04]

# Adult goal modifier: BMI-status-tiered (lose floored at BMR).
_ADULT_LOSE = {'underweight': 300., 'normal': 300., 'overweight': 500., 'obese': 750.}
_ADULT_GAIN = {'underweight': 500., 'normal': 300., 'overweight': 0., 'obese': 0.}

def adult_energy_target(tdee, bmr, status, goal):
    if goal == 'maintain': return tdee
    if goal == 'lose':  return max(tdee - _ADULT_LOSE.get(status, 300.), bmr)
    if goal == 'gain':  return tdee + _ADULT_GAIN.get(status, 0.)
    raise ValueError(f"goal must be maintain/lose/gain, got {goal!r}")

# Child goal modifier: growth-protective. Overweight/obese children may target
# loss, but are only eased toward a normal-weight peer's intake (the PDRI band
# energy) and never below it; underweight children may catch up; everyone else
# maintains (growth) — children are NEVER floored at BMR like adults.
_CHILD_OVERWEIGHT = ('overweight', 'obese')
_CHILD_THIN = ('thinness', 'severe_thinness', 'wasting', 'severe_wasting')

def child_energy_target(tdee, pdri_band_energy, status, goal):
    if goal == 'lose' and status in _CHILD_OVERWEIGHT:
        return max(tdee - 250.0, pdri_band_energy)    # growth-adequate floor
    if goal == 'gain' and status in _CHILD_THIN:
        return tdee + 300.0                           # catch-up growth
    return tdee                                        # maintain (growth)

def energy_target_kcal(tdee, bmr, bmi_val, goal):
    """Backward-compatible adult modifier (BMI-value form). Prefer
    adult_energy_target(tdee, bmr, status, goal)."""
    status = ('underweight' if bmi_val < BMI_UNDERWEIGHT else
              'normal' if bmi_val < BMI_OVERWEIGHT_ASIAN else
              'overweight' if bmi_val < BMI_OBESE_ASIAN else 'obese')
    return adult_energy_target(tdee, bmr, status, goal)

def personalize_persona(persona_key, *, weight_kg, height_cm, age_yr,
                        pal=1.55, goal='maintain', bp='normal', dm='normal'):
    """
    Scale the PDRI baseline (Layer 1) to an individual. Anchor-scaling: at the
    band's reference weight, reference age, the band's PAL_ref, and goal
    'maintain', the returned energy and protein equal the PDRI table EXACTLY;
    only departures from that reference person move the targets. Pregnancy and
    lactation keep their PDRI baseline energy (Schofield does not model
    gestation). Clinical clamps (BP -> sodium UL, DM -> sugars UL) apply in all
    cases and only ever tighten a limit.
    """
    base = PDRI_PERSONAS[persona_key]
    out = dict(base)
    preg_lact = persona_key.startswith(('pregnant', 'lactating'))
    pal_val = PAL_LEVELS[pal] if isinstance(pal, str) else float(pal)

    if not preg_lact:
        band, sex = persona_key.rsplit('_', 1)
        si = 0 if sex == 'm' else 1
        W_ref   = REF_WEIGHT_KG[band][si]
        bmr     = schofield_bmr(weight_kg, age_yr, sex)
        bmr_ref = schofield_bmr(W_ref, REF_AGE_YR[band], sex)
        E_pdri  = PDRI_ENERGY_KCAL[band][si]
        tdee    = E_pdri * (bmr / bmr_ref) * (pal_val / PAL_REF[persona_key])
        status  = weight_status(age_yr, sex, weight_kg, height_cm)
        e_tgt   = (adult_energy_target(tdee, bmr, status, goal) if age_yr >= ADULT_MIN_AGE
                   else child_energy_target(tdee, E_pdri, status, goal))
        a = amdr_for(band)
        out['energy_kcal']     = (e_tgt, e_tgt * 1.10)
        out['carbs_g']         = (a['carb'][0] / 100 * e_tgt / 4, a['carb'][1] / 100 * e_tgt / 4)
        out['fat_g']           = (a['fat'][0] / 100 * e_tgt / 9,  a['fat'][1] / 100 * e_tgt / 9)
        out['saturated_fat_g'] = (0.0, SAT_FAT_MAX_FRAC * e_tgt / 9)
        out['trans_fat_g']     = (0.0, TRANS_FAT_MAX_FRAC * e_tgt / 9)
        sug = SUGARS_DIABETIC_FRAC if dm in ('prediabetic', 'diabetic') else SUGARS_MAX_FRAC
        out['sugars_g']        = (0.0, sug * e_tgt / 4)
        p_t = PDRI_PROTEIN_G[band][si] * (weight_kg / W_ref)         # body-weight-proportional
        if goal == 'lose':                                           # protect lean mass under deficit
            p_t = max(p_t, PROTEIN_DEFICIT_FLOOR_G_PER_KG * W_ref)
        out['protein_g']       = (p_t, max(a['protein'][1] / 100 * e_tgt / 4, p_t))
    else:
        if dm in ('prediabetic', 'diabetic'):
            E = base['energy_kcal'][0]
            out['sugars_g'] = (0.0, SUGARS_DIABETIC_FRAC * E / 4)

    if bp in ('borderline', 'hypertensive'):
        out['sodium_mg'] = (base['sodium_mg'][0],
                            min(base['sodium_mg'][1], SODIUM_HYPERTENSIVE_UL))
    return out


def persona_summary(*, weight_kg, height_cm, age_yr, sex, pal=1.55, goal='maintain'):
    """BMI/BMR/TDEE/energy-target summary for the UI rule-engine card."""
    pal_val  = PAL_LEVELS[pal] if isinstance(pal, str) else float(pal)
    bmr_val  = schofield_bmr(weight_kg, age_yr, sex)
    tdee_val = bmr_val * pal_val
    bmi_val  = bmi(weight_kg, height_cm)
    status   = weight_status(age_yr, sex, weight_kg, height_cm)
    if age_yr >= ADULT_MIN_AGE:
        e_tgt   = adult_energy_target(tdee_val, bmr_val, status, goal)
        blocked = (goal == 'gain' and status in ('overweight', 'obese'))
    else:
        e_tgt   = child_energy_target(tdee_val, tdee_val, status, goal)
        blocked = (goal == 'lose' and status not in _CHILD_OVERWEIGHT)
    return {'bmi': bmi_val, 'bmi_category': bmi_category_asian(bmi_val),
            'weight_status': status, 'bmr_kcal': bmr_val, 'tdee_kcal': tdee_val,
            'pal': pal_val, 'energy_target': e_tgt, 'goal_blocked': blocked}


if __name__ == '__main__':
    print(f"N_LIFE_STAGES = {N_LIFE_STAGES}")
    print("keys:", list(PDRI_PERSONAS)[:4], "...", list(PDRI_PERSONAS)[-4:])

    # 1. anchor consistency: reference person -> exact PDRI energy & protein
    print("\nanchor check (reference anthropometrics, maintain, normal/normal):")
    bad = 0
    for band in BANDS:
        for si, sex in ((0, 'm'), (1, 'f')):
            key = f"{band}_{sex}"
            r = personalize_persona(key, weight_kg=REF_WEIGHT_KG[band][si],
                                    height_cm=160, age_yr=REF_AGE_YR[band],
                                    pal=PAL_REF[key], goal='maintain')
            e, p = r['energy_kcal'][0], r['protein_g'][0]
            E0, P0 = PDRI_ENERGY_KCAL[band][si], PDRI_PROTEIN_G[band][si]
            ok = abs(e - E0) < 0.5 and abs(p - P0) < 0.5
            bad += not ok
    print(f"  {0 if bad==0 else bad} mismatches across all {2*len(BANDS)} bands "
          f"(energy+protein reproduced exactly at the anchor)")

    # 2. off-reference scaling + clinical clamps
    print("\nadult M 19-29, 80 kg / 175 cm, lose goal, hypertensive + diabetic:")
    r = personalize_persona('19-29_m', weight_kg=80, height_cm=175, age_yr=30,
                            pal=1.55, goal='lose', bp='hypertensive', dm='diabetic')
    print(f"  energy {r['energy_kcal'][0]:.0f} (vs PDRI 2530)   protein {r['protein_g'][0]:.1f} (vs 71)")
    print(f"  sodium UL {r['sodium_mg'][1]:.0f} (clamped to 1500)   "
          f"sugars UL {r['sugars_g'][1]:.1f} g (5% of energy)")

    # 3. pregnancy keeps baseline energy; DM still clamps sugar
    r = personalize_persona('pregnant_3rd', weight_kg=65, height_cm=158, age_yr=30, dm='diabetic')
    print(f"\npregnant_3rd (diabetic): energy {r['energy_kcal'][0]:.0f} (PDRI baseline kept)  "
          f"protein {r['protein_g'][0]:.0f}  sugars UL {r['sugars_g'][1]:.1f} g")
