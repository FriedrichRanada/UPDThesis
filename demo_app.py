"""
NutriContext — Demo App (Grader · Recommender · Architecture)
=============================================================
Trimmed successor of the pre-recommender app.py, wired to the current v2
modules. Three tabs:

  1. Food Grader   — OCR/manual/pool intake, persona + clinical funnel,
                     teacher v2 score + deterministic flags, student fidelity.
  2. Recommender   — gap-targeted, gate-compliant top-k from the OFF pool
                     (recommender/ranker.py), optional policy proposal + snap.
  3. Architecture  — live SVG of the Deep Sets dual-head student, driven by
                     the real teacher; dims/pooling read from the checkpoint.

Expected sibling files (project root):
    warning_teacher.py, pdri_reference.py, growth_reference.py, off_loader.py,
    nutricontext_model.py, train_nutricontext.py, recommender/
    nutricontext_headline_v2.pt          (deploy student checkpoint)
    recommender/policy_v2.pt             (optional target policy)
    off_surviving/off_surviving.tsv      (preprocessed OFF pool)

Run:
    streamlit run demo_app.py
"""

import io
import os
import re
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy.stats import entropy as scipy_entropy

warnings.filterwarnings('ignore')

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ── Project modules (current v2 layout) ──────────────────────────────
NC_IMPORT_ERROR = ""
try:
    import torch

    from warning_teacher import (
        ALL_FLAG_NAMES,
        CLASS_LABELS,
        FLAG_MESSAGES,
        LIMIT_NUTRIENTS,
        N_CLASSES,
        N_FLAGS,
        NUTRIENTS,
        _log_totals,
        compute_warning_flags,
        generate_soft_ordinal,
        score_food,
    )
    from pdri_reference import (
        PAL_LEVELS,
        PDRI_PERSONAS,
        personalize_persona,
        persona_summary,
    )
    from train_nutricontext import (
        BMI_GOAL_LEVELS,
        BP_LEVELS,
        DM_LEVELS,
        LIFE_STAGE_ANTHRO,
        build_inference_tensors,
        encode_persona,
    )
    from nutricontext_model import DIM_PERSONA
    from off_loader import load_off
    from recommender.ranker import (
        _limit_ceilings,
        compute_gaps,
        load_frozen_student,
        rank,
        snap_to_food,
        student_risk,
    )
    from recommender.policy import TargetPolicy
    import plate_tuner as pt

    NC_AVAILABLE = True
except ImportError as _nc_err:
    NC_AVAILABLE = False
    NC_IMPORT_ERROR = str(_nc_err)
    NUTRIENTS = [
        'energy_kcal', 'protein_g', 'carbs_g', 'fat_g', 'sugars_g',
        'saturated_fat_g', 'sodium_mg', 'dietary_fiber_g', 'iron_mg',
        'calcium_mg', 'potassium_mg', 'vitamin_c_mg', 'vitamin_a_ug',
        'magnesium_mg', 'phosphorus_mg', 'zinc_mg', 'vitamin_d_ug',
        'trans_fat_g', 'cholesterol_mg',
    ]
    CLASS_LABELS = ['Slots In', 'Acceptable', 'Caution', 'Budget Breaker']
    N_CLASSES = 4
    ALL_FLAG_NAMES = []
    FLAG_MESSAGES = {}
    N_FLAGS = 27
    LIMIT_NUTRIENTS = {'sodium_mg', 'sugars_g', 'saturated_fat_g', 'trans_fat_g'}
    BP_LEVELS = ['normal', 'borderline', 'hypertensive']
    DM_LEVELS = ['normal', 'prediabetic', 'diabetic']
    BMI_GOAL_LEVELS = ['maintain', 'lose', 'gain']
    PAL_LEVELS = {'sedentary': 1.40, 'low_active': 1.55, 'active': 1.75,
                  'very_active': 2.00, 'vigorously_active': 2.20}
    LIFE_STAGE_ANTHRO = {}
    PDRI_PERSONAS = {}
    DIM_PERSONA = 18

# Nearby tab helpers (torch-free; safe to import even if the model stack isn't)
try:
    import nearby_demo as nd
    ND_AVAILABLE = True
    ND_IMPORT_ERROR = ""
except Exception as _nd_err:
    ND_AVAILABLE = False
    ND_IMPORT_ERROR = str(_nd_err)

# ═══════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════

STUDENT_CKPT_DEFAULT = 'nutricontext_headline_v2.pt'
POLICY_CKPT_DEFAULT  = os.path.join('recommender', 'policy_v2.pt')
POOL_PATH_DEFAULT    = os.path.join('off_surviving', 'off_surviving.tsv')

# Display-only: cholesterol is flag-only in the teacher (no target/UL scoring).
FLAG_ONLY = ['cholesterol_mg']

# 4-class ordinal (teacher v2). Single source = warning_teacher.CLASS_LABELS.
CLASS_COLORS = ['#10322C', '#5E7D6D', '#C08434', '#7B1E24']
CLASS_ICONS  = ['', '', '', '']
BG_MAP = {
    'Slots In':       ('#10322C', '#F7F4EE'),
    'Acceptable':     ('#5E7D6D', '#F7F4EE'),
    'Caution':        ('#E0A458', '#10322C'),
    'Budget Breaker': ('#7B1E24', '#F7F4EE'),
}
MAX_ENTROPY = float(np.log(N_CLASSES))   # ln(4) ≈ 1.386

POOL_LABELS = {
    'deepsets':     'mean+max = 128',
    'deepsets_sum': 'sum+max = 128',
    'deepsets_all': 'mean+max+sum = 192',
    'naive':        'naive mean-enc = 128',
}

# One-click profile presets: {display: {session_state field: value}}
PRESETS = {
    'Healthy woman, 19–29':      dict(persona_key='19-29_f',      bp_level='normal',       dm_level='normal',   bmi_goal='maintain', pal_str='low_active'),
    'Healthy man, 19–29':        dict(persona_key='19-29_m',      bp_level='normal',       dm_level='normal',   bmi_goal='maintain', pal_str='low_active'),
    'Hypertensive man, 30–49':   dict(persona_key='30-49_m',      bp_level='hypertensive', dm_level='normal',   bmi_goal='maintain', pal_str='sedentary'),
    'Diabetic woman, 50–59':     dict(persona_key='50-59_f',      bp_level='normal',       dm_level='diabetic', bmi_goal='maintain', pal_str='sedentary'),
    'Pregnant, 2nd trimester':   dict(persona_key='pregnant_2nd', bp_level='normal',       dm_level='normal',   bmi_goal='maintain', pal_str='low_active'),
    'Teen girl, 13–15':          dict(persona_key='13-15_f',      bp_level='normal',       dm_level='normal',   bmi_goal='maintain', pal_str='active'),
    'Child boy, 6–9':            dict(persona_key='6-9_m',        bp_level='normal',       dm_level='normal',   bmi_goal='maintain', pal_str='active'),
    'Elderly woman, 70+':        dict(persona_key='70+_f',        bp_level='borderline',   dm_level='normal',   bmi_goal='maintain', pal_str='sedentary'),
}

# One-click demo foods (per-serving values, PH staples; approximate label data).
# Absent nutrients = None = "not on label" — exactly how the teacher treats them.
STAPLES = [
    ('', 'White rice, 1 cup', 158,
     dict(energy_kcal=205, protein_g=4.3, carbs_g=44.5, fat_g=0.4, sugars_g=0.1,
          saturated_fat_g=0.1, sodium_mg=2, dietary_fiber_g=0.6)),
    ('', 'Pandesal, 2 pcs', 60,
     dict(energy_kcal=170, protein_g=5.4, carbs_g=31.0, fat_g=2.6, sugars_g=4.0,
          saturated_fat_g=1.2, sodium_mg=230, dietary_fiber_g=1.2)),
    ('', 'Pancit canton, 1 pack', 80,
     dict(energy_kcal=371, protein_g=7.4, carbs_g=51.4, fat_g=15.4, sugars_g=6.3,
          saturated_fat_g=7.7, sodium_mg=1030, dietary_fiber_g=1.7)),
    ('', 'Instant noodle soup', 55,
     dict(energy_kcal=250, protein_g=5.0, carbs_g=33.0, fat_g=10.5, sugars_g=1.5,
          saturated_fat_g=5.0, sodium_mg=1150, dietary_fiber_g=1.0)),
    ('', 'Fried chicken, 1 pc', 120,
     dict(energy_kcal=290, protein_g=26.0, carbs_g=8.0, fat_g=17.0, sugars_g=0.3,
          saturated_fat_g=4.5, sodium_mg=540, cholesterol_mg=105)),
    ('', 'Sardines in tomato, 1 can', 155,
     dict(energy_kcal=170, protein_g=19.0, carbs_g=5.0, fat_g=8.0, sugars_g=3.0,
          saturated_fat_g=2.5, sodium_mg=540, calcium_mg=350, iron_mg=3.5)),
    ('', 'Banana, 1 medium', 100,
     dict(energy_kcal=89, protein_g=1.1, carbs_g=22.8, fat_g=0.3, sugars_g=12.2,
          saturated_fat_g=0.1, sodium_mg=1, dietary_fiber_g=2.6,
          potassium_mg=358, vitamin_c_mg=8.7)),
    ('', '3-in-1 coffee, 1 sachet', 20,
     dict(energy_kcal=90, protein_g=0.6, carbs_g=15.0, fat_g=3.0, sugars_g=12.0,
          saturated_fat_g=2.8, sodium_mg=65)),
    ('', 'Soft drink, 330 ml', 330,
     dict(energy_kcal=139, protein_g=0.0, carbs_g=35.0, fat_g=0.0, sugars_g=35.0,
          saturated_fat_g=0.0, sodium_mg=15)),
    ('', 'Boiled egg, 1 pc', 50,
     dict(energy_kcal=78, protein_g=6.3, carbs_g=0.6, fat_g=5.3, sugars_g=0.6,
          saturated_fat_g=1.6, sodium_mg=62, cholesterol_mg=187,
          vitamin_a_ug=75, vitamin_d_ug=1.1)),
    ('', 'Milk, 1 glass', 250,
     dict(energy_kcal=155, protein_g=8.0, carbs_g=12.0, fat_g=8.5, sugars_g=12.0,
          saturated_fat_g=5.0, sodium_mg=105, calcium_mg=300, vitamin_d_ug=2.5)),
    ('', 'Chicken adobo + rice', 350,
     dict(energy_kcal=620, protein_g=32.0, carbs_g=65.0, fat_g=24.0, sugars_g=4.0,
          saturated_fat_g=7.0, sodium_mg=1350, dietary_fiber_g=2.0, iron_mg=3.0)),
]

# ═══════════════════════════════════════════════════════════════════
# OCR — NUTRITION LABEL PARSING
# ═══════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def get_ocr_reader():
    """Load EasyOCR reader once and cache it."""
    return easyocr.Reader(['en'], gpu=False, verbose=False)


def parse_nutrition_ocr(ocr_results: list) -> tuple:
    """
    Parse EasyOCR result list into {nutrient_key: float} dict.
    Returns (nutrients_dict, detected_serving_g or None).
    Handles: comma decimals, unit variations (g/mg/mcg/µg),
    sodium in grams, "Vit." abbreviations, and common PH label formats.
    """
    lines = [r[1] for r in ocr_results]
    full  = ' '.join(lines).lower()
    full  = re.sub(r'\s+', ' ', full)
    full  = re.sub(r'(\d),(\d)', r'\1.\2', full)   # "1,5 g" → "1.5 g"

    def find(patterns):
        for pat in patterns:
            m = re.search(pat, full)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    nutrients = {}

    v = find([r'(?:calories?|energy)[^0-9]*([0-9]+\.?[0-9]*)\s*(?:kcal|cal)',
              r'([0-9]+\.?[0-9]*)\s*(?:kcal|calories?)',
              r'([0-9]+\.?[0-9]*)\s*cal(?:orie)?s?'])
    if v: nutrients['energy_kcal'] = v

    v = find([r'protein[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['protein_g'] = v

    v = find([r'total\s*fat[^0-9]*([0-9]+\.?[0-9]*)\s*g',
              r'(?<!\w)fat[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['fat_g'] = v

    v = find([r'total\s*carb[a-z]*[^0-9]*([0-9]+\.?[0-9]*)\s*g',
              r'carb[a-z]*[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['carbs_g'] = v

    v = find([r'(?:total\s*)?sugars?[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['sugars_g'] = v

    v = find([r'saturated[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['saturated_fat_g'] = v

    v = find([r'trans\s*fat[^0-9]*([0-9]+\.?[0-9]*)\s*g',
              r'trans[^a-z][^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['trans_fat_g'] = v

    v = find([r'(?:dietary\s*)?fib(?:er|re)[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
    if v: nutrients['dietary_fiber_g'] = v

    # Sodium: check mg first, then g (convert g→mg)
    v = find([r'sodium[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v:
        nutrients['sodium_mg'] = v
    else:
        v = find([r'sodium[^0-9]*([0-9]+\.?[0-9]*)\s*g'])
        if v: nutrients['sodium_mg'] = v * 1000.0

    v = find([r'cholesterol[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['cholesterol_mg'] = v

    v = find([r'calcium[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['calcium_mg'] = v

    v = find([r'iron[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['iron_mg'] = v

    v = find([r'potassium[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['potassium_mg'] = v

    v = find([r'vit(?:amin)?\.?\s*c[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['vitamin_c_mg'] = v

    v = find([r'vit(?:amin)?\.?\s*a[^0-9]*([0-9]+\.?[0-9]*)\s*(?:mcg|µg|ug|μg)'])
    if v: nutrients['vitamin_a_ug'] = v

    v = find([r'vit(?:amin)?\.?\s*d[^0-9]*([0-9]+\.?[0-9]*)\s*(?:mcg|µg|ug|μg)'])
    if v: nutrients['vitamin_d_ug'] = v

    v = find([r'magnesium[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['magnesium_mg'] = v

    v = find([r'phosphor(?:us|ous)[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['phosphorus_mg'] = v

    v = find([r'zinc[^0-9]*([0-9]+\.?[0-9]*)\s*mg'])
    if v: nutrients['zinc_mg'] = v

    srv = find([r'serving\s*size[^0-9]*([0-9]+\.?[0-9]*)\s*g',
                r'per\s*serving[^0-9]*([0-9]+\.?[0-9]*)\s*g',
                r'per\s*([0-9]+\.?[0-9]*)\s*g\s*serving'])

    return nutrients, srv


# ═══════════════════════════════════════════════════════════════════
# PLOT HELPERS (deck theme — cream / forest / maroon / gold)
# ═══════════════════════════════════════════════════════════════════

BG   = '#F7F4EE'
CARD = '#EFE9DC'
GRID = '#DED6C4'
TEXT = '#5A554B'
HEAD = '#10322C'

def dark_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return fig, ax


# ═══════════════════════════════════════════════════════════════════
# CACHED RESOURCE LOADERS (pool, student, policy)
# ═══════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_pool_cached(path: str, nrows):
    """OFF pool via the canonical off_loader. Returns (df, pool_matrix).
    pool_matrix: (P, 19) float32 per-100g, missing=0 (matches distillation)."""
    df = load_off(path, nrows=nrows)
    mat = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32), nan=0.0)
    return df, mat


@st.cache_resource(show_spinner=False)
def load_student_cached(path: str):
    """Frozen deploy student (hparams incl. pooling read from the ckpt)."""
    return load_frozen_student(path, device='cpu')


@st.cache_resource(show_spinner=False)
def load_policy_cached(path: str, _student):
    """TargetPolicy head over the frozen student (eval_policy.load_policy)."""
    ckpt = torch.load(path, map_location='cpu')
    pol = TargetPolicy(_student)
    pol.head.load_state_dict(ckpt['head_state'])
    pol.eval()
    return pol, ckpt.get('hparams', {})


def get_pool():
    """Resolve the OFF pool per sidebar settings; None if unavailable."""
    path = st.session_state.pool_path
    if not os.path.exists(path):
        return None, None
    with st.spinner("Loading OFF pool (all rows — first load takes a while)…"):
        return load_pool_cached(path, None)


def get_student():
    path = st.session_state.student_path
    if not (NC_AVAILABLE and os.path.exists(path)):
        return None
    try:
        return load_student_cached(path)
    except Exception as e:
        st.sidebar.error(f"Student load failed: {e}")
        return None


def get_policy(student):
    path = st.session_state.policy_path
    if not (NC_AVAILABLE and student is not None and os.path.exists(path)):
        return None, {}
    try:
        return load_policy_cached(path, student)
    except Exception as e:
        st.sidebar.error(f"Policy load failed: {e}")
        return None, {}


# ═══════════════════════════════════════════════════════════════════
# STREAMLIT APP
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title='NutriContext · Demo',
    page_icon=None,
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Spectral:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"]  { font-family: 'IBM Plex Sans', sans-serif; }
.stApp                      { background: #F7F4EE; }
[data-testid="stSidebar"]   { background: #EFE9DC; }
.block-container            { padding-top: 1.8rem; }
h1,h2,h3                    { color: #10322C; font-family: 'Spectral', serif; }
.card { background:#EFE9DC; border:1px solid #DED6C4; border-radius:14px;
        padding:1.2rem 1.5rem; margin-bottom:0.9rem; }
.card-label { font-size:0.70rem; color:#8A857A; text-transform:uppercase;
              letter-spacing:0.1em; font-family:'IBM Plex Mono',monospace; }
.card-val   { font-size:2.1rem; font-weight:800; line-height:1.1; }
.pill { display:inline-block; padding:2px 12px; border-radius:999px;
        font-size:0.78rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────
defaults = dict(
    # resource paths / pool sizing
    pool_path        = POOL_PATH_DEFAULT,
    student_path     = STUDENT_CKPT_DEFAULT,
    policy_path      = POLICY_CKPT_DEFAULT,
    pool_nrows       = None,    # always full pool
    pool_all         = True,
    # profile
    persona_key      = '19-29_f',
    bp_level         = 'normal',
    dm_level         = 'normal',
    bmi_goal         = 'maintain',
    weight_kg        = 52.5,
    height_cm        = 154.5,
    age_yr           = 25.0,
    pal_str          = 'low_active',
    # session log
    session_consumed = {n: 0.0 for n in NUTRIENTS},
    session_log      = [],
    prior_intake     = [],      # per-serving nutrient dicts (model + ranker input)
    ocr_prefill      = {},
    # persist last score so Add/Skip survive reruns
    last_score_result  = None,
    last_score_food    = None,
    last_score_ml_prob = None,
    last_score_name    = "",
    # recommender cached result
    reco_result      = None,
)
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if NC_AVAILABLE and PDRI_PERSONAS and st.session_state.persona_key not in PDRI_PERSONAS:
    st.session_state.persona_key = next(iter(PDRI_PERSONAS))


def current_profile():
    """Resolve the effective PDRI + persona encodings from session state.
    Returns (pk, cat_dict, cont_dict, eff_pdri, base_pdri, summary, sex)."""
    pk = st.session_state.persona_key
    base = PDRI_PERSONAS[pk]
    if pk.endswith('_m'):
        sex = 'm'
    else:
        sex = 'f'   # '_f' bands and pregnant_/lactating_
    cat = {'life_stage': pk, 'bp': st.session_state.bp_level,
           'dm': st.session_state.dm_level, 'bmi_goal': st.session_state.bmi_goal}
    cont = {'weight_kg': float(st.session_state.weight_kg),
            'height_cm': float(st.session_state.height_cm),
            'age_yr':    float(st.session_state.age_yr),
            'pal':       float(PAL_LEVELS.get(st.session_state.pal_str, 1.55))}
    try:
        eff = personalize_persona(
            pk, weight_kg=cont['weight_kg'], height_cm=cont['height_cm'],
            age_yr=cont['age_yr'], pal=st.session_state.pal_str,
            goal=cat['bmi_goal'], bp=cat['bp'], dm=cat['dm'])
    except Exception as e:
        st.error(f"Personalization failed: {e}")
        eff = base
    try:
        summary = persona_summary(
            weight_kg=cont['weight_kg'], height_cm=cont['height_cm'],
            age_yr=cont['age_yr'], sex=sex, pal=st.session_state.pal_str,
            goal=cat['bmi_goal'])
    except Exception:
        summary = None
    return pk, cat, cont, eff, base, summary, sex


def build_log_arr(log_foods):
    if log_foods:
        return np.array([[float(f.get(n) or 0.0) for n in NUTRIENTS]
                         for f in log_foods], dtype=np.float32)
    return np.zeros((0, len(NUTRIENTS)), dtype=np.float32)


# ── Sidebar: profile lives here (shared by all tabs) ────────────────
def _snap_anthros():
    """Snap anthros to the life-stage reference values. Runs as an on_change
    callback (before widget instantiation), so keyed widgets pick the new
    values up on the same rerun — no one-click lag, no ID churn."""
    pk_side = st.session_state.persona_key
    anthro = LIFE_STAGE_ANTHRO.get(pk_side, {})
    st.session_state.weight_kg = float(anthro.get('w_ref', 52.5))
    st.session_state.height_cm = float(anthro.get('h_ref', 154.5))
    st.session_state.age_yr = float(
        (anthro.get('age_lo', 19) + anthro.get('age_hi', 30)) / 2)
    is_pl = pk_side.startswith(('pregnant', 'lactating'))
    is_minor = (not is_pl) and float(anthro.get('age_hi', 99)) <= 19
    if is_pl or is_minor:
        st.session_state.bmi_goal = 'maintain'


def _apply_preset():
    p = PRESETS.get(st.session_state.get('preset_sel'))
    if p and p.get('persona_key') in PDRI_PERSONAS:
        for field, val in p.items():
            st.session_state[field] = val
        _snap_anthros()


with st.sidebar:
    st.markdown("## NutriContext")

    if not NC_AVAILABLE:
        st.error(f"Project modules not importable:\n\n`{NC_IMPORT_ERROR}`\n\n"
                 "Run from the project root so `warning_teacher.py` & co. resolve.")

    student = get_student() if NC_AVAILABLE else None
    policy, policy_hp = get_policy(student)

    if NC_AVAILABLE and PDRI_PERSONAS:
        st.markdown("### Who's eating?")
        st.selectbox(
            "Quick preset", ['Custom…'] + list(PRESETS.keys()),
            key='preset_sel', on_change=_apply_preset,
            help="One click sets life stage, clinical status, activity and goal. "
                 "Fine-tune anything below afterwards.")

        # Keyed widgets: session_state is the single source of truth. No
        # index=/value= args, no manual write-back — that anti-pattern gave
        # widgets identity churn (args change -> widget silently rebuilt ->
        # edits lost / one-click lag / controls "turning each other off").
        st.selectbox(
            "Life stage", options=list(PDRI_PERSONAS.keys()),
            format_func=lambda k: PDRI_PERSONAS[k]['label'],
            key='persona_key', on_change=_snap_anthros,
            help="PDRI 2018 life-stage persona — base targets and ULs.")
        pk_side = st.session_state.persona_key
        chosen_label = PDRI_PERSONAS[pk_side]['label']   # used by grader tab

        is_pl = pk_side.startswith(('pregnant', 'lactating'))
        anthro = LIFE_STAGE_ANTHRO.get(pk_side, {})
        is_minor = (not is_pl) and float(anthro.get('age_hi', 99)) <= 19
        bmi_goal_locked = is_pl or is_minor

        cbp, cdm = st.columns(2)
        cbp.selectbox(
            "Blood pressure", BP_LEVELS, key='bp_level',
            help="Borderline/Hypertensive clamps sodium UL to 1500 mg/day (PHA/PSH CPG 2020).")
        cdm.selectbox(
            "Diabetes", DM_LEVELS, key='dm_level',
            help="Pre/diabetic clamps free sugars to 5% of energy (WHO 2023).")

        cw, ch = st.columns(2)
        cw.number_input("Weight (kg)", min_value=5.0, max_value=200.0,
                        step=0.5, key='weight_kg')
        ch.number_input("Height (cm)", min_value=50.0, max_value=220.0,
                        step=0.5, key='height_cm')
        ca, cp = st.columns(2)
        ca.number_input("Age (yr)", min_value=1.0, max_value=100.0,
                        step=0.5, key='age_yr')
        cp.selectbox(
            "Activity (PAL)", list(PAL_LEVELS.keys()), key='pal_str',
            help=" · ".join(f"{k}={v}" for k, v in PAL_LEVELS.items()))

        if bmi_goal_locked:
            st.session_state.bmi_goal = 'maintain'
            st.selectbox("Goal", BMI_GOAL_LEVELS, key='bmi_goal',
                         disabled=True)
            st.caption("Goal locked to **maintain** — weight management is "
                       "contraindicated during growth / pregnancy / lactation.")
        else:
            st.selectbox(
                "Goal", BMI_GOAL_LEVELS, key='bmi_goal',
                help="Lose / Gain triggers the BMI-tiered energy modifier.")

    st.divider()
    _stu = "✓" if student is not None else "—"
    _pol = "✓" if policy is not None else "—"
    _poo = "✓" if os.path.exists(st.session_state.pool_path) else "—"
    st.caption(f"student {_stu} · policy {_pol} · pool file {_poo}")

    with st.expander("Data & model", expanded=False):
        if student is not None:
            st.success(f"Student `{getattr(student, 'pool', '?')}` loaded")
        elif NC_AVAILABLE:
            st.warning(f"Student ckpt not found: `{st.session_state.student_path}`")
        if policy is None and NC_AVAILABLE:
            st.info(f"No policy at `{st.session_state.policy_path}` (optional)")
        st.caption("Pool: all surviving rows (~2.1 M), loaded once and cached.")
        if not os.path.exists(st.session_state.pool_path):
            st.warning(f"Pool file not found: `{st.session_state.pool_path}`")
        if not EASYOCR_AVAILABLE:
            st.caption("EasyOCR not installed — label scan disabled")
        st.caption("Flags are served by the deterministic teacher at deploy; "
                   "the student's flag head is shown for comparison only.")

# ── Tabs ─────────────────────────────────────────────────────────────
tab_grade, tab_reco, tab_arch, tab_tune = st.tabs([
    "Food Grader",
    "Recommender",
    "Architecture",
    "Portions",
])


# ════════════════════════════════════════════════════════════════════
# TAB 1 — FOOD GRADER
# ════════════════════════════════════════════════════════════════════
with tab_grade:
    st.header("Food Grader")

    if not NC_AVAILABLE:
        st.error("Project modules not importable — see sidebar.")
        st.stop()

    pk_active, persona_cat, persona_cont, pdri_active, base_pdri, summary, sex_inferred = current_profile()

    def _grade(food_dict: dict, name: str = ""):
        """One-shot grade: score against today's log and persist for display."""
        res_ = score_food(food_dict, st.session_state.session_consumed.copy(), pdri_active)
        st.session_state.last_score_result  = res_
        st.session_state.last_score_food    = dict(food_dict)
        st.session_state.last_score_name    = name
        st.session_state.last_score_ml_prob = None
        st.rerun()

    # ── Profile strip (editing lives in the sidebar) ──────────────────
    if summary is not None:
        strip_color = {
            'Underweight (CED)':  ('#F0E0C8', '#8A5A22'),
            'Normal (Asian)':     ('#DCE5DE', '#10322C'),
            'Overweight (Asian)': ('#F2DDBB', '#7A5218'),
            'Obese (Asian)':      ('#EFD6D3', '#7B1E24'),
        }.get(summary['bmi_category'], ('#E7E1D5', '#3D3A34'))
        blocked_html = (
            ' · <span style="color:#7B1E24;">goal blocked — target stays at TDEE</span>'
            if summary['goal_blocked'] else '')
        st.markdown(f"""
        <div style="background:#EFE9DC;border:1px solid #DED6C4;border-radius:12px;
                    padding:.65rem 1rem;margin:0 0 1rem 0;display:flex;flex-wrap:wrap;
                    gap:.9rem;align-items:center;font-size:.9rem;">
          <b style="color:#10322C;">{PDRI_PERSONAS[pk_active]['label']}</b>
          <span style="background:{strip_color[0]};color:{strip_color[1]};
                padding:.15rem .6rem;border-radius:999px;font-weight:700;">
                BMI {summary['bmi']:.1f} · {summary['bmi_category']}</span>
          <span style="color:#5A554B;">TDEE {summary['tdee_kcal']:,.0f} kcal</span>
          <span style="color:#2E5D4B;">→ target {summary['energy_target']:,.0f} kcal
                ({st.session_state.bmi_goal})</span>
          <span style="color:#8A857A;font-size:.78rem;">edit in sidebar{blocked_html}</span>
        </div>""", unsafe_allow_html=True)

    with st.expander("Personalized daily targets (after Schofield + clinical funnel)"):
        rows_p = []
        for n in NUTRIENTS:
            if n in pdri_active:
                eff_t, eff_u = pdri_active[n]
                base_t, base_u = base_pdri.get(n, (None, None))
                changed = (
                    base_t is None or eff_t is None or
                    abs(float(eff_t) - float(base_t)) > 1e-3 or
                    (base_u is not None and eff_u is not None and
                     abs(float(eff_u) - float(base_u)) > 1e-3)
                )
                rows_p.append({
                    'Nutrient':        n,
                    'PDRI Target':     f"{base_t:.2f}" if base_t is not None else "—",
                    'PDRI UL':         f"{base_u:.2f}" if base_u is not None else "—",
                    'Personal Target': f"{eff_t:.2f}" if eff_t is not None else "—",
                    'Personal UL':     f"{eff_u:.2f}" if eff_u is not None else "—",
                    'Δ': '✓' if changed else '',
                })
        st.dataframe(pd.DataFrame(rows_p), use_container_width=True, hide_index=True)
        st.caption("Δ marks fields modified by personalization. Pass-through micronutrients "
                   "(iron, calcium, vitamins) are intentionally unchanged — they reflect "
                   "physiological need, not energy intake.")

    # ── Add a food — four ways, lowest friction first ─────────────────
    st.subheader("Add a food")
    mode = st.radio(
        "How?", ["Quick picks", "Search pool", "Manual", "Scan label"],
        horizontal=True, label_visibility="collapsed")

    food_vals = {}
    grade_name = ""

    if mode == "Quick picks":
        st.caption("Common PH foods (approximate label values) — one click grades it "
                   "against today's log instantly.")
        for row_start in range(0, len(STAPLES), 4):
            cols = st.columns(4)
            for col, (s_icon, s_name, s_serv, s_vals) in zip(cols, STAPLES[row_start:row_start + 4]):
                if col.button(s_name, key=f"stp_{row_start}_{s_name}",
                              use_container_width=True,
                              help=f"{s_serv} g · {s_vals.get('energy_kcal', 0):.0f} kcal · "
                                   f"Na {s_vals.get('sodium_mg', 0):.0f} mg · "
                                   f"sugar {s_vals.get('sugars_g', 0):.0f} g"):
                    _grade({n: s_vals.get(n) for n in NUTRIENTS}, s_name)

    elif mode == "Search pool":
        pool_df_g, _pm_g = get_pool()
        if pool_df_g is None:
            st.warning(f"OFF pool not available at `{st.session_state.pool_path}` — "
                       "use Quick picks or Manual instead.")
        else:
            sc1, sc2 = st.columns([3, 1])
            q = sc1.text_input("Search product name", label_visibility="collapsed",
                               placeholder="Search e.g. corned beef, milo, yogurt…")
            srv = sc2.number_input("Serving (g)", 10, 500, 100, 10)
            if q:
                hits = pool_df_g[pool_df_g['product_name'].str.contains(q, case=False, na=False)]
                if len(hits):
                    pick = st.selectbox("Select a product", hits['product_name'].head(30).tolist())
                    row = hits[hits['product_name'] == pick].iloc[0]
                    for n in NUTRIENTS:
                        v = row.get(n, np.nan)
                        food_vals[n] = (float(v) * srv / 100) if pd.notna(v) else None
                    grade_name = f"{str(pick)[:40]} ({srv} g)"
                    with st.expander("Values (adjusted for serving)"):
                        st.json({k: round(v, 3) if v is not None else None
                                 for k, v in food_vals.items()})
                else:
                    st.info("No matches found.")

    elif mode == "Manual":
        ocr = st.session_state.get('ocr_prefill', {})
        if ocr:
            st.info(f"OCR pre-fill active — "
                    f"{len([k for k in ocr if not k.startswith('_')])} values loaded. "
                    "Adjust below if needed.")

        st.markdown("**Tier 1 — mandatory on PH labels** (per serving, as printed)")
        t1a, t1b, t1c, t1d = st.columns(4)
        food_vals['energy_kcal']     = t1a.number_input("Energy (kcal)",     0.0, 900.0, float(ocr.get('energy_kcal', 0.0)),     1.0)
        food_vals['protein_g']       = t1b.number_input("Protein (g)",       0.0, 100.0, float(ocr.get('protein_g', 0.0)),       0.1)
        food_vals['fat_g']           = t1c.number_input("Fat (g)",           0.0, 100.0, float(ocr.get('fat_g', 0.0)),           0.1)
        food_vals['carbs_g']         = t1d.number_input("Carbs (g)",         0.0, 100.0, float(ocr.get('carbs_g', 0.0)),         0.1)
        t1e, t1f, t1g, t1h = st.columns(4)
        food_vals['sugars_g']        = t1e.number_input("Sugars (g)",        0.0, 100.0, float(ocr.get('sugars_g', 0.0)),        0.1)
        food_vals['saturated_fat_g'] = t1f.number_input("Sat. fat (g)",      0.0,  50.0, float(ocr.get('saturated_fat_g', 0.0)), 0.1)
        food_vals['sodium_mg']       = t1g.number_input("Sodium (mg)",       0.0, 5000.0, float(ocr.get('sodium_mg', 0.0)),      1.0)
        food_vals['dietary_fiber_g'] = t1h.number_input("Fiber (g) — 0 = not on label",
                                                        0.0, 50.0, float(ocr.get('dietary_fiber_g', 0.0)), 0.1)
        if food_vals['dietary_fiber_g'] == 0.0:
            food_vals['dietary_fiber_g'] = None

        _TIER3 = [
            ('iron_mg',        "Iron (mg)",       0.0,   50.0, 0.1),
            ('calcium_mg',     "Calcium (mg)",    0.0, 2000.0, 1.0),
            ('potassium_mg',   "Potassium (mg)",  0.0, 5000.0, 1.0),
            ('vitamin_c_mg',   "Vit. C (mg)",     0.0,  500.0, 0.1),
            ('vitamin_a_ug',   "Vit. A (µg)",     0.0, 3000.0, 1.0),
            ('magnesium_mg',   "Magnesium (mg)",  0.0,  700.0, 1.0),
            ('phosphorus_mg',  "Phosphorus (mg)", 0.0, 1500.0, 1.0),
            ('zinc_mg',        "Zinc (mg)",       0.0,   50.0, 0.1),
            ('vitamin_d_ug',   "Vit. D (µg)",     0.0,  100.0, 0.1),
            ('trans_fat_g',    "Trans fat (g)",   0.0,   10.0, 0.01),
        ]
        _t3_meta = {k: (lbl, lo, hi, step) for k, lbl, lo, hi, step in _TIER3}
        for k in _t3_meta:
            food_vals[k] = None
        food_vals['cholesterol_mg'] = None

        with st.expander("More nutrients — pick only what's printed on the label"):
            chosen3 = st.multiselect(
                "On the label:", list(_t3_meta.keys()),
                default=[k for k in _t3_meta if ocr.get(k)],
                format_func=lambda k: _t3_meta[k][0])
            for row_start in range(0, len(chosen3), 4):
                cols3 = st.columns(4)
                for col3, k in zip(cols3, chosen3[row_start:row_start + 4]):
                    lbl, lo, hi, step = _t3_meta[k]
                    food_vals[k] = col3.number_input(
                        lbl, lo, hi, float(ocr.get(k) or 0.0), step, key=f'val_{k}')
            chol = st.number_input("Cholesterol (mg) — flag only, 0 = not on label",
                                   0.0, 500.0, float(ocr.get('cholesterol_mg', 0.0)), 1.0)
            food_vals['cholesterol_mg'] = chol if chol > 0 else None

    else:   # Scan label
        if not EASYOCR_AVAILABLE:
            st.warning("EasyOCR not installed.  Run: `pip install easyocr`")
        elif not PIL_AVAILABLE:
            st.warning("Pillow not installed.  Run: `pip install pillow`")
        else:
            uploaded = st.file_uploader("Upload a photo of the nutrition facts panel",
                                        type=['png', 'jpg', 'jpeg', 'webp'],
                                        key='ocr_upload')
            if uploaded is not None:
                img = PILImage.open(io.BytesIO(uploaded.read())).convert('RGB')
                W, H = img.size
                st.markdown("**Crop** — cover only the nutrition facts table")
                crop_col1, crop_col2 = st.columns(2)
                x1_pct = crop_col1.slider("Left %",   0, 100,   0, key='ocr_x1')
                x2_pct = crop_col1.slider("Right %",  0, 100, 100, key='ocr_x2')
                y1_pct = crop_col2.slider("Top %",    0, 100,   0, key='ocr_y1')
                y2_pct = crop_col2.slider("Bottom %", 0, 100, 100, key='ocr_y2')
                x1, x2 = int(W * x1_pct / 100), int(W * x2_pct / 100)
                y1, y2 = int(H * y1_pct / 100), int(H * y2_pct / 100)
                if x2 > x1 and y2 > y1:
                    cropped_img = img.crop((x1, y1, x2, y2))
                    prev1, prev2 = st.columns(2)
                    prev1.image(img, caption=f"Original ({W}×{H}px)", use_container_width=True)
                    prev2.image(cropped_img, caption="Crop preview", use_container_width=True)
                    if st.button("Extract values from crop", type="primary",
                                 use_container_width=True):
                        with st.spinner("Loading OCR model (first run downloads ~100 MB)…"):
                            reader = get_ocr_reader()
                        with st.spinner("Running OCR…"):
                            ocr_result = reader.readtext(np.array(cropped_img))
                        if not ocr_result:
                            st.warning("No text detected. Adjust the crop or use a clearer image.")
                        else:
                            parsed, srv_ocr = parse_nutrition_ocr(ocr_result)
                            if parsed:
                                st.session_state.ocr_prefill = parsed
                                if srv_ocr:
                                    st.session_state.ocr_prefill['_serving_g'] = srv_ocr
                                st.rerun()
                            else:
                                st.warning("Could not parse nutrient values — check that "
                                           "mg/g units are visible.")
                else:
                    st.warning("Invalid crop range — right must be > left, bottom must be > top.")

            ocr_now = st.session_state.get('ocr_prefill', {})
            if ocr_now:
                n_ex = len([k for k in ocr_now if not k.startswith('_')])
                st.success(f"{n_ex} nutrient values extracted"
                           + (f" · serving {ocr_now['_serving_g']:.0f} g" if ocr_now.get('_serving_g') else "")
                           + " — grade directly, or switch to Manual to adjust first.")
                st.dataframe(pd.DataFrame(
                    [{'Nutrient': k, 'Value': v} for k, v in ocr_now.items()
                     if not k.startswith('_')]),
                    use_container_width=False, hide_index=True)
                if st.button("Grade extracted values now", type="primary",
                             use_container_width=True):
                    _grade({n: ocr_now.get(n) for n in NUTRIENTS}, "Scanned label")

    if mode in ("Search pool", "Manual") and food_vals:
        if st.button("Grade this food", type="primary", use_container_width=True):
            _grade(food_vals, grade_name)

    # ── (removed) OCR Scanner expander — now the Scan label mode ───

    result = st.session_state.last_score_result

    if result is not None:
        food_vals_display = st.session_state.last_score_food or {}
        consumed = st.session_state.session_consumed.copy()

        st.subheader("Grading Results")
        cls    = result['class_label']
        s_slot = result['s_slot']
        K      = result['K_global']
        bg, fg = BG_MAP[cls]
        icon   = CLASS_ICONS[result['class_idx']]

        st.markdown(f"""
        <div style="background:{bg};border-radius:16px;padding:2rem;text-align:center;margin-bottom:1rem;">
          <div style="font-size:.75rem;color:{fg};opacity:.7;font-family:'IBM Plex Mono',monospace;
               text-transform:uppercase;letter-spacing:.12em;">Teacher v2 — severity-band classifier (deterministic)</div>
          <div style="font-size:3.5rem;font-weight:800;color:{fg};line-height:1.1;">
               {cls}</div>
          <div style="font-size:1rem;color:{fg};opacity:.65;font-family:'IBM Plex Mono',monospace;">
               S_slot = {s_slot:.1f} &nbsp;·&nbsp; K_global = {K:.3f} &nbsp;·&nbsp;
               {result['declaration_count']}/18 declared</div>
        </div>""", unsafe_allow_html=True)

        # ── One-tap logging: verdict → decide → done ──────────────────
        nm_col, add_col, skip_col = st.columns([2.2, 1, 1])
        fname = nm_col.text_input(
            "Food name", value=st.session_state.get('last_score_name', ''),
            label_visibility="collapsed", placeholder="Name this food (optional)")
        do_add  = add_col.button("Add to log", type="primary", use_container_width=True)
        do_skip = skip_col.button("Skip", use_container_width=True)
        if do_add:
            for n in NUTRIENTS:
                v = food_vals_display.get(n)
                if v is not None:
                    st.session_state.session_consumed[n] = \
                        st.session_state.session_consumed.get(n, 0.0) + v
            st.session_state.prior_intake.append({
                n: float(food_vals_display.get(n) or 0.0) for n in NUTRIENTS})
            _ml = st.session_state.last_score_ml_prob
            st.session_state.session_log.append({
                'Food':          fname or '(unnamed)',
                'Teacher Class': cls,
                'S_slot':        round(s_slot, 1),
                'Student Class': CLASS_LABELS[int(np.argmax(_ml))] if _ml is not None else '—',
                'Student Conf':  f"{float(np.max(_ml)):.1%}" if _ml is not None else '—',
            })
            st.session_state.ocr_prefill        = {}
            st.session_state.last_score_result  = None
            st.session_state.last_score_food    = None
            st.session_state.last_score_ml_prob = None
            st.session_state.last_score_name    = ""
            st.rerun()
        if do_skip:
            st.session_state.last_score_result  = None
            st.session_state.last_score_food    = None
            st.session_state.last_score_ml_prob = None
            st.session_state.last_score_name    = ""
            st.rerun()

        # ── Deterministic warnings (deploy semantics: flags come from the teacher)
        try:
            teacher_flags = compute_warning_flags(
                st.session_state.prior_intake, food_vals_display, pdri_active)
        except Exception as e:
            teacher_flags = None
            st.warning(f"Teacher flag computation failed: {e}")

        if teacher_flags is not None:
            active_idx = [i for i, v in enumerate(teacher_flags) if v > 0.5]
            st.markdown("#### Warnings — deterministic teacher (served at deploy)")
            if active_idx:
                for i in active_idx:
                    fname = ALL_FLAG_NAMES[i] if i < len(ALL_FLAG_NAMES) else f"flag_{i}"
                    st.markdown(f"- {FLAG_MESSAGES.get(fname, fname)}")
                st.caption(f"{len(active_idx)} of {N_FLAGS} flags active "
                           "(19 nutrient + 8 pattern).")
            else:
                st.success("No active warnings — this food fits your day well.")

        # ── Student (Deep Sets) assessment + distillation fidelity ────
        if student is None:
            st.info(f"Place `{STUDENT_CKPT_DEFAULT}` in the project root to see the ML assessment.")
        else:
            log_tensor, log_mask, new_tensor, p_cat_t, p_con_t = build_inference_tensors(
                log_foods    = st.session_state.prior_intake,
                new_food     = food_vals_display,
                persona_cat  = persona_cat,
                persona_cont = persona_cont,
            )
            nc_result = student.predict(log_tensor, log_mask, new_tensor,
                                        p_cat_t, p_con_t, flag_threshold=0.5)
            ordinal_probs  = nc_result["ordinal_probs"][0]    # (4,)
            flag_probs_arr = nc_result["flag_probs"][0]       # (27,)
            active_flags   = nc_result["active_flags"][0]
            nc_top_cls     = int(nc_result["ordinal_class"][0])

            st.markdown("#### NutriContext — Deep Sets Student Assessment")
            nc_icon = CLASS_ICONS[nc_top_cls]
            nc_lbl  = CLASS_LABELS[nc_top_cls]
            nc_conf = float(ordinal_probs[nc_top_cls])
            nc_ent  = float(scipy_entropy(ordinal_probs))
            agree   = (nc_top_cls == result['class_idx'])

            pc1, pc2, pc3, pc4 = st.columns(4)
            pc1.metric("Student Class", f"{nc_icon} {nc_lbl}",
                       delta="matches teacher" if agree else "≠ teacher",
                       delta_color="normal" if agree else "inverse")
            pc2.metric("Confidence", f"{nc_conf:.1%}")
            pc3.metric("Entropy", f"{nc_ent:.3f}",
                       help=f"0 = certain · {MAX_ENTROPY:.2f} = max uncertainty (ln 4)")
            pc4.metric("Log size", f"{len(st.session_state.prior_intake)} foods",
                       help="Prior foods in today's log fed to the model")

            # Teacher soft label vs student distribution (distillation fidelity)
            try:
                teacher_soft = generate_soft_ordinal(
                    food_vals_display, st.session_state.prior_intake,
                    pdri_active, n_perturb=20)
            except Exception:
                teacher_soft = None

            fig_p, ax_p = dark_fig(9, 3)
            xs = np.arange(N_CLASSES)
            if teacher_soft is not None:
                ax_p.bar(xs - 0.19, teacher_soft, width=0.38, color='#8A857A',
                         alpha=0.9, label='Teacher soft label (20 perturb.)')
                ax_p.bar(xs + 0.19, ordinal_probs, width=0.38, color=CLASS_COLORS,
                         alpha=0.95, label='Student prediction')
            else:
                ax_p.bar(xs, ordinal_probs, color=CLASS_COLORS, alpha=0.95)
            for x, v in zip(xs, ordinal_probs):
                ax_p.text(x + 0.19 if teacher_soft is not None else x, v + 0.02,
                          f'{v:.0%}', ha='center', color=TEXT, fontsize=9)
            ax_p.set_xticks(xs); ax_p.set_xticklabels(CLASS_LABELS)
            ax_p.set_ylim(0, 1.15)
            ax_p.set_ylabel('Probability', color=TEXT)
            ax_p.set_title('Ordinal distribution — teacher vs student', color=HEAD, fontweight='bold')
            if teacher_soft is not None:
                ax_p.legend(frameon=False, labelcolor=TEXT, fontsize=8)
            plt.tight_layout(); st.pyplot(fig_p); plt.close()

            if nc_conf > 0.80 and nc_top_cls == 3:
                st.error("High-confidence Budget Breaker.")
            elif nc_conf > 0.80 and nc_top_cls <= 1:
                st.success("High-confidence Slots In / Acceptable.")
            elif ordinal_probs[0] > 0.25 and ordinal_probs[3] > 0.25:
                st.warning("Bimodal — strongly helps some nutrients, strongly hurts others.")
            elif nc_ent > 0.9 * MAX_ENTROPY:
                st.info("Plateau — genuinely neutral food for the current session state.")
            else:
                st.info(f"Moderate-confidence {nc_lbl}.")

            with st.expander("Student flag head — approximate, NOT served at deploy"):
                st.caption("The 27 flags are a deterministic function of (log, food, persona); "
                           "at deploy they come from the teacher above. The head exists as an "
                           "auxiliary training signal — shown here only to inspect fidelity.")
                st.dataframe(pd.DataFrame([
                    {"Flag": fn, "Type": "Pattern" if i >= 19 else "Nutrient",
                     "Student Prob": f"{flag_probs_arr[i]*100:.1f}%",
                     "Student ≥0.5": "✓" if active_flags[i] > 0.5 else "",
                     "Teacher": "✓" if (teacher_flags is not None and teacher_flags[i] > 0.5) else ""}
                    for i, fn in enumerate(ALL_FLAG_NAMES)
                ]), use_container_width=True, hide_index=True)

            st.session_state.last_score_ml_prob = ordinal_probs

        # ── Per-nutrient fit table (details on demand) ────────────────
        with st.expander("Per-nutrient fit detail"):
            fit_rows = []
            for n in NUTRIENTS:
                fv_    = result['fit_scores'].get(n)
                food_v = food_vals_display.get(n)
                tgt, ul = pdri_active.get(n, (0.0, None))
                c = consumed.get(n, 0.0)
                fit_rows.append({
                    'Nutrient':        n,
                    'In Food':         f"{food_v:.2f}" if food_v is not None else "—",
                    'Consumed Before': f"{c:.2f}",
                    'Target':          f"{tgt:.2f}",
                    'UL':              f"{ul:.2f}" if ul else "—",
                    'Remaining After': f"{tgt - c - (food_v or 0):.2f}",
                    'Fit Score':       f"{fv_:.1f}" if fv_ is not None else "—",
                })
            st.dataframe(pd.DataFrame(fit_rows), use_container_width=True, hide_index=True)

        alerts = []
        for n, v in result['fit_scores'].items():
            if v == 0.0 and food_vals_display.get(n) is not None and n not in FLAG_ONLY:
                alerts.append(f"**{n}** — ceiling breached (fit = 0)")
            elif v is not None and v < 40:
                alerts.append(f"**{n}** — low fit ({v:.1f})")
        cho = food_vals_display.get('cholesterol_mg') or 0
        if cho > 300:
            alerts.append(f"**cholesterol_mg** = {cho:.0f} mg — exceeds 300 mg flag")
        if alerts:
            st.markdown("#### Alerts")
            for a in alerts:
                st.markdown(a)

    # ── Session dashboard ─────────────────────────────────────────────
    consumed = st.session_state.session_consumed
    if any(v > 0 for v in consumed.values()):
        st.divider()
        st.subheader("Session Budget Dashboard")

        rst1, rst2 = st.columns([3, 1])
        if rst2.button("Reset Session"):
            st.session_state['_reset_confirm'] = True
        if st.session_state.get('_reset_confirm', False):
            st.warning(f"This will clear **{len(st.session_state.session_log)} logged foods** "
                       "and all accumulated nutrients. This cannot be undone.")
            rc1, rc2 = st.columns(2)
            if rc1.button("Yes, reset", type="primary"):
                st.session_state.session_consumed = {n: 0.0 for n in NUTRIENTS}
                st.session_state.session_log      = []
                st.session_state.prior_intake     = []
                st.session_state.ocr_prefill      = {}
                st.session_state.reco_result      = None
                st.session_state['pt_tune_res']   = None
                st.session_state['_reset_confirm'] = False
                st.rerun()
            if rc2.button("Cancel"):
                st.session_state['_reset_confirm'] = False
                st.rerun()

        prog_rows = []
        for n in NUTRIENTS:
            if n in FLAG_ONLY:
                continue
            tgt, ul = pdri_active.get(n, (0.0, None))
            c   = consumed.get(n, 0.0)
            pct = (c / tgt * 100) if tgt > 0 else 0
            ul_pct = (c / ul * 100) if (ul and ul > 0) else None
            prog_rows.append({
                'Nutrient':    n,
                'Consumed':    round(c, 2),
                'Target':      round(tgt, 2),
                '% of Target': round(pct, 1),
                '% of UL':     round(ul_pct, 1) if ul_pct is not None else '—',
                'Remaining':   round(tgt - c, 2),
                'Status':      'on track' if pct >= 80 else ('low' if pct >= 40 else 'short'),
            })

        prog_df = pd.DataFrame(prog_rows)
        fig_dash, ax_dash = dark_fig(11, 8)
        pcts = prog_df['% of Target'].values
        colors_d = ['#2E5D4B' if p >= 80 else ('#C08434' if p >= 40 else '#7B1E24') for p in pcts]
        ax_dash.barh(prog_df['Nutrient'], pcts, color=colors_d, alpha=0.9, height=0.65)
        ax_dash.axvline(100, color='#10322C', ls='--', alpha=0.5, lw=1.5, label='100% Target')
        ax_dash.set_xlabel('% of Daily Target', color=TEXT)
        ax_dash.set_title(f'Session Budget — {chosen_label}', color=HEAD, fontweight='bold')
        ax_dash.legend(frameon=False, labelcolor=TEXT)
        plt.tight_layout(); st.pyplot(fig_dash); plt.close()

        with st.expander("Dashboard numbers"):
            st.dataframe(prog_df, use_container_width=True, hide_index=True)

        if st.session_state.session_log:
            st.subheader("Session Log")
            st.dataframe(pd.DataFrame(st.session_state.session_log),
                         use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════
# TAB 3 — ARCHITECTURE VISUALIZER
# (rendered before the recommender in source so its output is unaffected
#  by the recommender's early exits; display order is fixed by st.tabs)
# ════════════════════════════════════════════════════════════════════
with tab_arch:
    st.header("Architecture — Teacher, Student, and Where Each Runs")
    st.caption(
        "Top: how the system is trained and which piece serves which tab of "
        "this app, with future work dashed. Bottom: the student network live "
        "— the real v2 teacher and the real checkpoint score the meal you "
        "configure here.")

    if not NC_AVAILABLE:
        st.error("NutriContext modules not loaded. Cannot display the "
                 "interactive demo.")
    else:
        pool_kind  = getattr(student, 'pool', 'deepsets_sum') if student is not None else 'deepsets_sum'
        n_pools    = 3 if pool_kind == 'deepsets_all' else 2
        concat_dim = 64 * n_pools + 64 + DIM_PERSONA
        agg_label  = POOL_LABELS.get(pool_kind, pool_kind)
        try:
            n_params  = sum(p.numel() for p in student.parameters())
            n_persona = sum(p.numel()
                            for p in student.persona_encoder.parameters())
        except Exception:
            n_params, n_persona = 57_000, 2_600
        if student is None:
            st.info(f"No checkpoint loaded — showing headline defaults "
                    f"(`{pool_kind}`). Dims update automatically once "
                    f"`{STUDENT_CKPT_DEFAULT}` is present.")

        # ── System pipeline v2: training → deployment → future work ──
        st.markdown("#### System pipeline")

        _INK  = "rgba(30,28,24,0.85)"
        _MUT  = "rgba(61,58,52,0.60)"
        _DIM  = "rgba(61,58,52,0.38)"
        _EDGE = "rgba(61,58,52,0.45)"
        _AMBER, _BLUE, _GREEN, _VIOLET, _TEAL = (
            "#C08434", "#10322C", "#5E7D6D", "#7B1E24", "#4E7A70")

        def _pbox(x, y, w, h, stroke, dash=""):
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" '
                    f'fill="rgba(16,50,44,0.03)" stroke="{stroke}" '
                    f'stroke-width="1"{extra}/>')

        def _ptxt(x, y, s, size=9.5, fill=_INK, weight="500",
                  anchor="middle"):
            return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                    f'font-size="{size}" font-weight="{weight}" '
                    f'fill="{fill}">{s}</text>')

        def _parr(x1, y1, x2, y2, dash="", color=_EDGE):
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                    f'stroke="{color}" stroke-width="1"{extra} '
                    f'marker-end="url(#parr)"/>')

        def _bus(x1, x2, y, color, dash="6 4"):
            return (f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" '
                    f'stroke="{color}" stroke-width="1" '
                    f'stroke-dasharray="{dash}"/>')

        pipe_svg = (
            '<svg viewBox="0 0 760 372" xmlns="http://www.w3.org/2000/svg" '
            'style="width:100%;height:auto;display:block;">'
            '<defs><marker id="parr" viewBox="0 0 10 10" refX="8" refY="5" '
            'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M2 1L8 5L2 9" fill="none" stroke="rgba(61,58,52,0.55)" '
            'stroke-width="1.4" stroke-linecap="round"/></marker></defs>'
            # ── training row ──
            + _ptxt(14, 18, 'TRAINING (once)', 9, _DIM, '700', 'start')
            + _pbox(14, 30, 106, 46, 'rgba(61,58,52,0.35)')
            + _ptxt(67, 49, 'OFF pool')
            + _ptxt(67, 63, '2.1 M foods', 8, _MUT)
            + _pbox(148, 30, 146, 46, 'rgba(61,58,52,0.35)')
            + _ptxt(221, 49, 'context sampler')
            + _ptxt(221, 63, '(log, food, persona)', 8, _MUT)
            + _pbox(324, 22, 180, 62, _AMBER)
            + _ptxt(414, 40, 'Teacher v2 — rule engine', 9.5, '#8A5A22', '700')
            + _ptxt(414, 55, 'PDRI + CPG clamps', 8, _MUT)
            + _ptxt(414, 69, 'severity bands · 4 classes · 27 flags', 8, _MUT)
            + _pbox(556, 22, 190, 62, _BLUE)
            + _ptxt(651, 40, 'Student — Deep Sets', 9.5, '#12403A', '700')
            + _ptxt(651, 55, f'pool {pool_kind} · {n_params:,} params', 8, _MUT)
            + _ptxt(651, 69, 'dual head: ordinal + flags', 8, _MUT)
            + _parr(120, 53, 146, 53)
            + _parr(294, 53, 322, 53)
            + _parr(504, 40, 554, 40)
            + _ptxt(529, 33, 'KL · soft ordinal', 7.5, _MUT)
            + _parr(504, 68, 554, 68)
            + _ptxt(529, 81, 'BCE · flags (aux)', 7.5, _MUT)
            # ── buses: who serves the deployed row ──
            + _ptxt(14, 94, 'teacher — exact flags · re-grades', 7.5,
                    '#8A5A22', '500', 'start')
            + '<line x1="414" y1="84" x2="414" y2="100" '
              'stroke="#C08434" stroke-width="1" stroke-dasharray="4 3"/>'
            + _bus(180, 609, 100, '#C08434', '4 3')
            + _parr(180, 100, 180, 138, dash="4 3", color="#C08434")
            + _parr(356, 100, 356, 138, dash="4 3", color="#C08434")
            + _parr(609, 100, 609, 138, dash="4 3", color="#C08434")
            + _ptxt(14, 111, 'student — frozen scorer', 7.5, _MUT, '500',
                    'start')
            + '<line x1="651" y1="84" x2="651" y2="114" '
              f'stroke="{_EDGE}" stroke-width="1"/>'
            + _bus(226, 665, 114, _EDGE, '1 0')
            + _parr(226, 114, 226, 138, color=_EDGE)
            + _parr(412, 114, 412, 138, color=_EDGE)
            + _parr(665, 114, 665, 138, color=_EDGE)
            # ── deployed row ──
            + _pbox(14, 142, 226, 104, _GREEN)
            + _ptxt(127, 160, 'Food grader', 9.5, '#3E5C4B', '700')
            + _ptxt(127, 177, 'ordinal: student (graded)', 8.5, _MUT)
            + _ptxt(127, 191, 'flags: teacher — exact', 8.5, _MUT)
            + _ptxt(127, 205, 'personalized daily targets', 8.5, _MUT)
            + _ptxt(127, 219, 'session budget tracking', 8.5, _MUT)
            + _pbox(266, 142, 236, 104, _BLUE)
            + _ptxt(384, 160, 'Recommender', 9.5, '#12403A', '700')
            + _ptxt(384, 177, 'scopes: whole pool · nearby map', 8.5, _MUT)
            + _ptxt(384, 191, 'clock-paced gate + gap-fill', 8.5, _MUT)
            + _ptxt(384, 205, 'rank by student risk a₁', 8.5, _MUT)
            + _ptxt(384, 219, 'policy compare: propose → snap', 8.5, _MUT)
            + _pbox(528, 142, 218, 104, _VIOLET)
            + _ptxt(637, 160, 'Portions tuner', 9.5, '#7B1E24', '700')
            + _ptxt(637, 177, 'grams by gradient descent', 8.5, _MUT)
            + _ptxt(637, 191, 'through the frozen student', 8.5, _MUT)
            + _ptxt(637, 205, 'grid search cross-check', 8.5, _MUT)
            + _ptxt(637, 219, 'teacher re-grades the plate', 8.5, _MUT)
            # ── future row ──
            + '<line x1="10" y1="262" x2="750" y2="262" '
              'stroke="rgba(61,58,52,0.25)" stroke-width="1" '
              'stroke-dasharray="6 5"/>'
            + _ptxt(14, 280, 'FUTURE WORK (dashed)', 9, _DIM, '700', 'start')
            + _parr(146, 292, 146, 272, dash="4 3", color=_DIM)
            + _parr(388, 292, 388, 272, dash="4 3", color=_DIM)
            + _parr(627, 292, 627, 272, dash="4 3", color=_DIM)
            + _pbox(40, 294, 212, 58, _AMBER, dash="5 4")
            + _ptxt(146, 313, 'FNRI / RND corrections', 9, '#8A5A22')
            + _ptxt(146, 329, 'edit teacher thresholds', 8, _MUT)
            + _ptxt(146, 343, 'teacher stays a rule engine', 8, _MUT)
            + _pbox(288, 294, 200, 58, _BLUE, dash="5 4")
            + _ptxt(388, 313, 'RND meal gradings', 9, '#12403A')
            + _ptxt(388, 329, 'augment student labels', 8, _MUT)
            + _ptxt(388, 343, 'retrain, same pipeline', 8, _MUT)
            + _pbox(524, 294, 206, 58, _TEAL, dash="5 4")
            + _ptxt(627, 313, 'PhilFCT dish table', 9, '#4E7A70')
            + _ptxt(627, 329, 'verified karinderya pool', 8, _MUT)
            + _ptxt(627, 343, 'sparse-pool test bed', 8, _MUT)
            + '</svg>'
        )
        _PIPE_FONT = (
            "<style>@import url('https://fonts.googleapis.com/css2?"
            "family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');"
            "svg text{font-family:'IBM Plex Sans',ui-sans-serif,system-ui,sans-serif;}"
            "</style>")
        components.html(
            _PIPE_FONT
            + '<div style="max-width:880px;margin:0 auto;">'
            + pipe_svg + '</div>',
            height=460, scrolling=False)
        st.caption(
            "The teacher labels the training data and stays in the loop at "
            "deployment: it serves the exact warning flags and re-grades "
            "every recommendation and tuned plate. The student provides what "
            "the rule engine cannot: graded, calibrated scores and a "
            "differentiable risk surface.")

        st.divider()
        st.markdown("#### Student network — live "
                    "(real teacher, real checkpoint)")

        # ── Controls ──────────────────────────────────────────────
        _VIZ_PRESETS = {
            'slots':   dict(viz_kcal=450, viz_protein=25, viz_carbs=55,
                            viz_fat=12, viz_sodium=300, viz_sugar=6,
                            viz_fiber=8),
            'caution': dict(viz_kcal=550, viz_protein=12, viz_carbs=70,
                            viz_fat=18, viz_sodium=1700, viz_sugar=30,
                            viz_fiber=2),
            'breaker': dict(viz_kcal=950, viz_protein=8, viz_carbs=115,
                            viz_fat=38, viz_sodium=2600, viz_sugar=65,
                            viz_fiber=1),
        }

        def _apply_viz_preset(name):
            for k_, v_ in _VIZ_PRESETS[name].items():
                st.session_state[k_] = v_

        cc1, cc2 = st.columns([1.15, 1.0])
        with cc1:
            st.markdown("**Meal nutrients (per serving)**")
            pb1, pb2, pb3 = st.columns(3)
            pb1.button(f"{CLASS_ICONS[0]} Slots In", key='viz_p0',
                       use_container_width=True,
                       on_click=_apply_viz_preset, args=('slots',))
            pb2.button(f"{CLASS_ICONS[2]} Caution", key='viz_p2',
                       use_container_width=True,
                       on_click=_apply_viz_preset, args=('caution',))
            pb3.button(f"{CLASS_ICONS[3]} Breaker", key='viz_p3',
                       use_container_width=True,
                       on_click=_apply_viz_preset, args=('breaker',))
            st.caption("Presets target each class for a healthy adult on an "
                       "empty day. Flip the clinical toggles or the log "
                       "checkbox and the same sliders re-grade — that is "
                       "the conditionality being demonstrated.")
            m1, m2 = st.columns(2)
            kcal_v    = m1.slider("Energy (kcal)", 0, 1200, 500, 25,
                                  key="viz_kcal")
            protein_v = m2.slider("Protein (g)", 0, 60, 15, 1,
                                  key="viz_protein")
            carbs_v   = m1.slider("Carbs (g)", 0, 150, 70, 5,
                                  key="viz_carbs")
            fat_v     = m2.slider("Fat (g)", 0, 50, 15, 1, key="viz_fat")
            sodium_mg = st.slider("Sodium (mg)", 0, 3000, 1200, 50,
                                  key="viz_sodium")
            sugar_g   = st.slider("Sugar (g)", 0, 80, 18, 1, key="viz_sugar")
            fiber_g   = st.slider("Fiber (g)", 0, 30, 3, 1, key="viz_fiber")
        with cc2:
            st.markdown("**Persona and clinical status**")
            persona_labels_v = {k: v.get('label', k)
                                for k, v in PDRI_PERSONAS.items()}
            viz_pk = st.selectbox(
                "Who is eating this?", list(PDRI_PERSONAS.keys()),
                format_func=lambda k: persona_labels_v[k], key="viz_persona")
            vb1, vb2 = st.columns(2)
            viz_bp = vb1.selectbox("Blood pressure", BP_LEVELS, key="viz_bp",
                                   help="Borderline/hypertensive clamps the "
                                        "sodium UL to 1,500 mg (CPG 2020).")
            viz_dm = vb2.selectbox("Diabetes", DM_LEVELS, key="viz_dm",
                                   help="Pre/diabetic halves the free-sugar "
                                        "allowance (WHO).")
            viz_uselog = st.checkbox(
                f"Score on top of today's log "
                f"({len(st.session_state.prior_intake)} foods)",
                key="viz_uselog",
                help="Same meal, different verdict as the day fills — the "
                     "set-input behavior.")
            st.caption("Flip blood pressure or diabetes and watch the same "
                       "meal change class — the clinical clamp at work.")

        food_viz = {
            'energy_kcal': kcal_v, 'protein_g': protein_v, 'fat_g': fat_v,
            'carbs_g': carbs_v,
            'dietary_fiber_g': fiber_g, 'sugars_g': sugar_g,
            'sodium_mg': sodium_mg, 'saturated_fat_g': 5, 'trans_fat_g': 0.1,
            'cholesterol_mg': 40, 'potassium_mg': 400, 'calcium_mg': 80,
            'iron_mg': 3, 'vitamin_c_mg': 8, 'vitamin_a_ug': 150,
            'vitamin_d_ug': 1, 'zinc_mg': 2, 'magnesium_mg': 50,
            'phosphorus_mg': 200,
        }
        a_viz = LIFE_STAGE_ANTHRO.get(viz_pk, {})
        w_viz = float(a_viz.get('w_ref', 60.5))
        h_viz = float(a_viz.get('h_ref', 166.0))
        age_viz = float((a_viz.get('age_lo', 19)
                         + a_viz.get('age_hi', 30)) / 2)
        try:
            pdri_viz = personalize_persona(
                viz_pk, weight_kg=w_viz, height_cm=h_viz, age_yr=age_viz,
                pal='low_active', goal='maintain', bp=viz_bp, dm=viz_dm)
        except Exception:
            pdri_viz = PDRI_PERSONAS[viz_pk]

        log_viz = list(st.session_state.prior_intake) if viz_uselog else []
        flags_viz  = compute_warning_flags(log_viz, food_viz, pdri_viz)
        soft_viz   = generate_soft_ordinal(food_viz, log_viz, pdri_viz,
                                           n_perturb=20)
        top_cls_v  = int(np.argmax(soft_viz))
        n_active_v = int(np.asarray(flags_viz).sum())
        tier_color = CLASS_COLORS[top_cls_v]

        # ── Student pass: soft probs + saliency ───────────────────
        s_probs = None
        sal_viz = None
        cat_viz = {'life_stage': viz_pk, 'bp': viz_bp, 'dm': viz_dm,
                   'bmi_goal': 'maintain'}
        cont_viz = {'weight_kg': w_viz, 'height_cm': h_viz,
                    'age_yr': age_viz, 'pal': 1.55}
        if student is not None:
            try:
                lt, lm, nt, pc, pn = build_inference_tensors(
                    log_foods=log_viz, new_food=food_viz,
                    persona_cat=cat_viz, persona_cont=cont_viz)
                s_out = student.predict(lt, lm, nt, pc, pn)
                s_probs = np.asarray(s_out['ordinal_probs'][0], dtype=float)
            except Exception:
                s_probs = None
            try:
                cat_idx_v, cont_arr_v = encode_persona(cat_viz, cont_viz)
                food_vec_v = np.array([float(food_viz.get(n_, 0.0) or 0.0)
                                       for n_ in NUTRIENTS], np.float32)
                sal_viz = pt.nutrient_saliency(
                    student, build_log_arr(log_viz), cat_idx_v, cont_arr_v,
                    food_vec_v)
            except Exception:
                sal_viz = None

        # ── Summary card + distributions + saliency (HTML) ────────
        ring_r = 26
        ring_c = 2 * 3.14159 * ring_r
        conf_pct = float(soft_viz[top_cls_v])
        ring_off = ring_c * (1 - conf_pct)

        def _dist_rows(teacher_p, student_p):
            rows = ""
            for ci in range(N_CLASSES):
                tp = float(teacher_p[ci])
                sp = float(student_p[ci]) if student_p is not None else None
                col = CLASS_COLORS[ci]
                srow = ""
                if sp is not None:
                    srow = (f'<div class="dbar"><div class="dfill" '
                            f'style="width:{sp*100:.0f}%;background:#10322C;">'
                            f'</div></div><span class="dpct">{sp:.0%}</span>')
                rows += (
                    f'<div class="drow">'
                    f'<span class="dlbl" style="color:{col};">'
                    f'{CLASS_LABELS[ci]}</span>'
                    f'<div class="dbar"><div class="dfill" '
                    f'style="width:{tp*100:.0f}%;background:#C08434;">'
                    f'</div></div><span class="dpct">{tp:.0%}</span>'
                    f'{srow}</div>')
            return rows

        sal_html = ""
        if sal_viz is not None:
            picks = [('sodium_mg', 'sodium'), ('sugars_g', 'sugar'),
                     ('dietary_fiber_g', 'fiber')]
            order_v = np.argsort(-np.abs(sal_viz['contrib']))
            extra = [i for i in order_v
                     if NUTRIENTS[i] not in dict(picks)][:2]
            entries = [(NUTRIENTS.index(k), lbl) for k, lbl in picks] + \
                      [(int(i), NUTRIENTS[int(i)].replace('nut_', '')
                        .replace('_mg', '').replace('_g', '')
                        .replace('_ug', '').replace('_', ' ')) for i in extra]
            mx = max(1e-6, float(np.abs(sal_viz['contrib']).max()))
            bars = ""
            for idx_v, lbl in entries:
                c_v = float(sal_viz['contrib'][idx_v])
                wpct = abs(c_v) / mx * 100
                colr = '#7B1E24' if c_v > 0 else '#2E5D4B'
                sign = '+' if c_v > 0 else '−'
                bars += (f'<div class="srow"><span class="slbl">{lbl}</span>'
                         f'<div class="sbar"><div class="sfill" '
                         f'style="width:{wpct:.0f}%;background:{colr};">'
                         f'</div></div>'
                         f'<span class="spct">{sign}{abs(c_v):.2f}</span>'
                         f'</div>')
            sal_html = (
                '<div class="panel"><div class="ptitle">Risk sensitivity — '
                '∂risk/∂nutrient × amount (one backward pass through the '
                'frozen student)</div>' + bars +
                '<div class="pnote">maroon pushes risk up · green pulls it '
                'down — graded sensitivity the step-function rule engine '
                'cannot emit</div></div>')

        log_note = (f"today's log ({len(log_viz)} foods)"
                    if viz_uselog else "empty day")
        summary_html = f"""
<div class="nn-viz">
  <div class="summary">
    <div class="col"><div class="lbl">Meal</div>
      <b>{kcal_v} kcal · Na {sodium_mg} mg · sugar {sugar_g} g</b>
      <div class="sub">P {protein_v} · C {carbs_v} · F {fat_v} g ·
        fiber {fiber_g} g · scored on {log_note}</div></div>
    <div class="arrow">→</div>
    <div class="col"><div class="lbl">Persona</div>
      <b>{persona_labels_v[viz_pk]}</b>
      <div class="sub">BP {viz_bp} · DM {viz_dm}</div></div>
    <div class="arrow">→</div>
    <div class="res">
      <svg width="64" height="64" viewBox="0 0 64 64">
        <circle cx="32" cy="32" r="{ring_r}" fill="none"
                stroke="rgba(61,58,52,0.12)" stroke-width="5"/>
        <circle cx="32" cy="32" r="{ring_r}" fill="none"
                stroke="{tier_color}" stroke-width="5"
                stroke-dasharray="{ring_c:.1f}"
                stroke-dashoffset="{ring_off:.1f}"
                stroke-linecap="round"
                transform="rotate(-90 32 32)"
                style="transition: stroke-dashoffset 0.8s ease, stroke 0.8s ease;"/>
        <text x="32" y="37" text-anchor="middle" font-size="13"
              font-weight="700" fill="{tier_color}">{conf_pct:.0%}</text>
      </svg>
      <div class="big" style="color:{tier_color};">{CLASS_LABELS[top_cls_v]}</div>
      <div class="small">{n_active_v} of 27 flags firing</div>
    </div>
  </div>
  <div class="panel">
    <div class="ptitle">Teacher (gold) vs student (green) — soft class
      distribution</div>
    {_dist_rows(soft_viz, s_probs)}
    <div class="pnote">{('student ' + ('agrees' if s_probs is not None and int(np.argmax(s_probs)) == top_cls_v else 'disagrees') + ' on the top class · thesis calibration: ECE 0.0045') if s_probs is not None else 'checkpoint not loaded — teacher only'}</div>
  </div>
  {sal_html}
</div>"""

        css = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.nn-viz, .nn-viz svg text { font-family: 'IBM Plex Sans', ui-sans-serif,
                            system-ui, sans-serif; }
.nn-viz { color: #3D3A34; max-width: 880px; margin: 0 auto;
          padding: 6px 2px; box-sizing: border-box; }
.summary { display: flex; gap: 14px; align-items: center;
           background: rgba(16,50,44,0.04);
           border: 1px solid rgba(61,58,52,0.18);
           border-radius: 10px; padding: 12px 16px;
           margin-bottom: 10px; font-size: 13px; }
.summary .col { flex: 1; }
.summary .lbl { opacity: 0.5; font-size: 10px; text-transform: uppercase;
                letter-spacing: 0.6px; margin-bottom: 2px; }
.summary .sub { opacity: 0.55; font-size: 11px; margin-top: 2px; }
.summary b { color: #10322C; font-size: 13.5px; }
.summary .arrow { opacity: 0.3; font-size: 18px; }
.summary .res { flex: 0.9; text-align: center; }
.res .big { font-size: 19px; font-weight: 700; margin-top: 2px; }
.res .small { font-size: 10.5px; opacity: 0.6; margin-top: 2px; }
.panel { background: rgba(16,50,44,0.04);
         border: 1px solid rgba(61,58,52,0.18);
         border-radius: 10px; padding: 10px 14px; margin-bottom: 10px; }
.ptitle { font-size: 10.5px; opacity: 0.6; text-transform: uppercase;
          letter-spacing: 0.6px; margin-bottom: 8px; }
.pnote { font-size: 10.5px; opacity: 0.5; margin-top: 6px; }
.drow { display: flex; align-items: center; gap: 8px; margin: 3px 0; }
.dlbl { width: 104px; font-size: 11.5px; font-weight: 600; }
.dbar { flex: 1; height: 9px; background: rgba(61,58,52,0.10);
        border-radius: 5px; overflow: hidden; }
.dfill { height: 100%; border-radius: 5px;
         transition: width 0.5s ease; }
.dpct { width: 36px; font-size: 10.5px; opacity: 0.7; text-align: right; }
.srow { display: flex; align-items: center; gap: 8px; margin: 3px 0; }
.slbl { width: 104px; font-size: 11.5px; }
.sbar { flex: 1; height: 8px; background: rgba(61,58,52,0.10);
        border-radius: 4px; overflow: hidden; }
.sfill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
.spct { width: 44px; font-size: 10.5px; opacity: 0.7; text-align: right; }
.grid-title { font-size: 10.5px; opacity: 0.6; margin: 10px 0 5px;
              text-transform: uppercase; letter-spacing: 0.6px; }
.flag-grid  { display: grid; gap: 4px; }
.fg-nut { grid-template-columns: repeat(10, 1fr); }
.fg-pat { grid-template-columns: repeat(8, 1fr); }
.flag-tile { font-size: 9px; padding: 5px 3px; border-radius: 4px;
             text-align: center; background: rgba(61,58,52,0.05);
             border: 1px solid rgba(61,58,52,0.14);
             color: rgba(61,58,52,0.60); overflow: hidden;
             text-overflow: ellipsis; white-space: nowrap;
             transition: background 0.4s ease, color 0.4s ease; }
.flag-tile.active { background: rgba(123,30,36,0.14);
                    border-color: rgba(123,30,36,0.5);
                    color: #7B1E24; font-weight: 600; }
.arch-svg line { stroke: rgba(61,58,52,0.13); stroke-width: 0.7; }
.arch-lbl { font-size: 9px; fill: rgba(61,58,52,0.80); }
.arch-sub { font-size: 7.5px; fill: rgba(61,58,52,0.55); }
</style>"""

        # ── Network diagram (dims from the checkpoint) ─────────────
        # Deck-styled, self-contained SVG (internal <style>): also reused
        # verbatim on appendix slide A4 of the defense deck.
        X_IN, X_ENC1, X_ENC2 = 80, 180, 240
        X_AGG, X_CAT, X_TRUNK = 330, 405, 480
        X_H64, X_OUT = 565, 665
        Y_LOG  = [78, 106, 134, 162]
        Y_NEW  = [196]
        Y_PIN  = [238, 262]          # persona input dots
        P_ENC  = (X_ENC2, 250)       # persona encoder node
        Y_AGG  = [106, 134]
        Y_CAT  = [100, 140, 180]     # concat segments: agg Â· candidate Â· persona
        Y_TRK  = [90, 124, 158, 192]
        Y_FH64 = [66, 90, 114]
        Y_OH64 = [168, 192, 216]
        Y_FLAG_OUT = [58, 74, 90, 106, 122]
        Y_ORD_OUT  = [168, 192, 216, 240]

        def _ln(x1, y1, x2, y2):
            return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'

        lines_ = []
        for y in Y_LOG + Y_NEW:
            lines_.append(_ln(X_IN, y, X_ENC1, y))
            lines_.append(_ln(X_ENC1, y, X_ENC2, y))
        for y in Y_PIN:
            lines_.append(_ln(X_IN, y, *P_ENC))
        for y1 in Y_LOG:                       # log rows pool into Î£
            for y2 in Y_AGG:
                lines_.append(_ln(X_ENC2, y1, X_AGG, y2))
        for y1 in Y_AGG:                       # concat segment 1: pooled log
            lines_.append(_ln(X_AGG, y1, X_CAT, Y_CAT[0]))
        lines_.append(_ln(X_ENC2, Y_NEW[0], X_CAT, Y_CAT[1]))   # 2: candidate
        lines_.append(_ln(*P_ENC, X_CAT, Y_CAT[2]))             # 3: persona
        for y1 in Y_CAT:
            for y2 in Y_TRK:
                lines_.append(_ln(X_CAT, y1, X_TRUNK, y2))
        for y1 in Y_TRK:
            for y2 in Y_FH64 + Y_OH64:
                lines_.append(_ln(X_TRUNK, y1, X_H64, y2))
        for y1 in Y_FH64:
            for y2 in Y_FLAG_OUT:
                lines_.append(_ln(X_H64, y1, X_OUT, y2))
        for y1 in Y_OH64:
            for y2 in Y_ORD_OUT:
                lines_.append(_ln(X_H64, y1, X_OUT, y2))
        conn_svg = "".join(lines_)

        def _dots(cx, ys, color, r=5):
            return "".join(
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}" '
                f'opacity="0.92"/>' for cy in ys)

        _pulse_paths = [
            (f"M {X_IN} 78 L {X_ENC1} 78 L {X_ENC2} 78 L {X_AGG} 106 "
             f"L {X_CAT} 100 L {X_TRUNK} 90 L {X_H64} 66 L {X_OUT} 58",
             "0s"),
            (f"M {X_IN} 134 L {X_ENC1} 134 L {X_ENC2} 134 L {X_AGG} 134 "
             f"L {X_CAT} 100 L {X_TRUNK} 158 L {X_H64} 192 L {X_OUT} 192",
             "-2s"),
            (f"M {X_IN} 196 L {X_ENC1} 196 L {X_ENC2} 196 "
             f"L {X_CAT} 140 L {X_TRUNK} 124 L {X_H64} 216 L {X_OUT} 216",
             "-4s"),
            (f"M {X_IN} 238 L {P_ENC[0]} {P_ENC[1]} L {X_CAT} 180 "
             f"L {X_TRUNK} 192 L {X_H64} 168 L {X_OUT} 168",
             "-3s"),
        ]
        pulses = "".join(
            f'<circle r="2.6" fill="#E0A458" opacity="0.9">'
            f'<animateMotion dur="6s" repeatCount="indefinite" '
            f'begin="{begin}" path="{path}"/></circle>'
            for path, begin in _pulse_paths)

        _CLS_SHORT = ['Slots In', 'Acceptable', 'Caution', 'Budget Brk']
        _CLS_DARK  = ['#7FB89A', '#A9B8AF', '#E0A458', '#CE7A76']
        _legend = [
            ('#9AA5A0', 'log foods'), ('#C5D1CB', 'candidate'),
            ('#E0A458', 'persona'), ('#F7F4EE', 'shared φ / trunk ρ'),
            ('#CE7A76', 'flag path'), ('#A9B8AF', 'ordinal path'),
        ]
        _LEG_X = [80, 168, 262, 350, 486, 574]
        legend_svg = "".join(
            f'<circle cx="{x}" cy="326" r="4" fill="{c}" opacity="0.92"/>'
            f'<text x="{x + 9}" y="329" class="arch-sub" '
            f'text-anchor="start">{lbl}</text>'
            for (c, lbl), x in zip(_legend, _LEG_X))

        def _col(x, y, txt, cls='arch-lbl', anchor='middle', fill=''):
            f = f' fill="{fill}"' if fill else ''
            return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                    f'class="{cls}"{f}>{txt}</text>')

        arch_style = (
            '<style>'
            '.arch-svg line { stroke: rgba(247,244,238,0.20); '
            'stroke-width: 0.8; }'
            '.arch-lbl { font-size: 9.5px; font-weight: 600; '
            'fill: rgba(247,244,238,0.92); }'
            '.arch-sub { font-size: 8px; fill: rgba(247,244,238,0.55); }'
            '</style>')

        arch_svg = (
            '<svg class="arch-svg" viewBox="0 0 760 344" '
            'xmlns="http://www.w3.org/2000/svg" '
            'style="width:100%;height:auto;">'
            + arch_style
            + '<rect x="0" y="0" width="760" height="344" rx="12" fill="#10322C"/>'
            + conn_svg
            # input cluster
            + _dots(X_IN, Y_LOG, '#9AA5A0')
            + _dots(X_IN, Y_NEW, '#C5D1CB')
            + _dots(X_IN, Y_PIN, '#E0A458')
            # encoder columns (shared weights)
            + _dots(X_ENC1, Y_LOG + Y_NEW, '#F7F4EE')
            + _dots(X_ENC2, Y_LOG + Y_NEW, '#F7F4EE')
            + _dots(P_ENC[0], [P_ENC[1]], '#E0A458')
            # aggregation / concat / trunk
            + _dots(X_AGG, Y_AGG, '#A9B8AF')
            + _dots(X_CAT, Y_CAT, '#F7F4EE')
            + _dots(X_TRUNK, Y_TRK, '#F7F4EE')
            # heads
            + _dots(X_H64, Y_FH64, '#CE7A76')
            + _dots(X_H64, Y_OH64, '#A9B8AF')
            # outputs
            + _dots(X_OUT, Y_FLAG_OUT, '#CE7A76', r=3.5)
            + "".join(f'<circle cx="{X_OUT}" cy="{cy}" r="5" '
                      f'fill="{c}" opacity="0.92"/>'
                      for cy, c in zip(Y_ORD_OUT, _CLS_DARK))
            + "".join(_col(X_OUT + 12, cy + 3, lbl, 'arch-sub', 'start', c)
                      for cy, c, lbl in zip(Y_ORD_OUT, _CLS_DARK,
                                            _CLS_SHORT))
            + pulses
            # column headers
            + _col(X_IN, 34, 'inputs')
            + _col(X_IN, 46, 'log K×19 · food 19 · persona',
                   'arch-sub')
            + _col((X_ENC1 + X_ENC2) // 2, 34, 'shared encoder φ')
            + _col((X_ENC1 + X_ENC2) // 2, 46, 'log1p+z → 128 → 64',
                   'arch-sub')
            + _col(X_AGG, 34, 'set agg Σ')
            + _col(X_AGG, 46, agg_label, 'arch-sub')
            + _col(X_CAT, 34, f'concat {concat_dim}')
            + _col(X_TRUNK, 34, 'trunk ρ 128')
            + _col(X_TRUNK, 46, 'dropout 0.2', 'arch-sub')
            + _col(X_H64, 40, 'flag head 64', fill='#DE9B96')
            + _col(X_OUT, 40, '27 flags', fill='#DE9B96')
            + _col(X_OUT, 138, 'aux — teacher serves', 'arch-sub')
            + _col(X_H64, 240, 'ordinal head 64', fill='#A9B8AF')
            + _col(X_OUT, 264, '4 classes', fill='#A9B8AF')
            # persona encoder caption
            + _col(P_ENC[0], 284,
                   f'persona encoder → 18 ({n_persona:,} params)',
                   'arch-sub')
            # footer
            + _col(740, 306, f'total {n_params:,} parameters · '
                   '&lt; 1 MB', 'arch-sub', 'end')
            + legend_svg
            + '</svg>')

        FLAG_SHORT = {fn: fn.replace('nut_', '').replace('pat_', '')
                      .replace('_', ' ')[:9] for fn in ALL_FLAG_NAMES}
        nut_tiles, pat_tiles = "", ""
        for i, fn in enumerate(ALL_FLAG_NAMES):
            active = flags_viz[i] > 0.5
            tile = (f'<div class="flag-tile {"active" if active else ""}" '
                    f'title="{fn}">{FLAG_SHORT.get(fn, fn[:9])}</div>')
            if fn.startswith('nut_'):
                nut_tiles += tile
            else:
                pat_tiles += tile

        grids_html = (
            f'<div class="grid-title">Nutrient flags (19) — served by the '
            f'teacher, exactly</div>'
            f'<div class="flag-grid fg-nut">{nut_tiles}</div>'
            f'<div class="grid-title">Pattern flags (8) — log-level, '
            f'invisible to single-food scoring</div>'
            f'<div class="flag-grid fg-pat">{pat_tiles}</div>')

        components.html(
            css + summary_html
            + '<div class="nn-viz">' + arch_svg + grids_html + '</div>',
            height=980, scrolling=False)

        with st.expander("Layer dimensions and parameter budget"):
            st.dataframe(pd.DataFrame([
                {'Block': 'Food encoder (shared)',
                 'Shape': '19 → 128 → 64', 'Notes': 'log1p + z-norm input'},
                {'Block': 'Set aggregation', 'Shape': agg_label,
                 'Notes': 'permutation-invariant over the log'},
                {'Block': 'Persona encoder',
                 'Shape': '4 cat emb + 5 cont → 18',
                 'Notes': f'{n_persona:,} params'},
                {'Block': 'Interaction trunk',
                 'Shape': f'{concat_dim} → 128', 'Notes': 'dropout 0.2'},
                {'Block': 'Flag head', 'Shape': '128 → 64 → 27',
                 'Notes': 'auxiliary; deploy serves teacher flags'},
                {'Block': 'Ordinal head', 'Shape': '128 → 64 → 4',
                 'Notes': 'KL-trained soft output'},
                {'Block': 'Total', 'Shape': f'{n_params:,} parameters',
                 'Notes': 'under 1 MB on disk'},
            ]), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════
# TAB 2 — RECOMMENDER (merged: whole-pool and nearby scopes, paced budget)
# ════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def build_world_cached(seed: int, pool_path: str, nrows_key: str):
    """Synthetic neighborhood stocked from the real OFF pool + karinderya TSV.
    Cached on (seed, pool settings) — reruns of sliders don't rebuild it."""
    nrows = None if nrows_key == 'all' else int(nrows_key)
    df, mat = load_pool_cached(pool_path, nrows)
    kar = nd.load_karinderya()
    return nd.build_world(df, mat, kar, seed=int(seed))


with tab_reco:
    st.header("Recommender — What Should I Eat Next?")
    st.caption(
        "One engine, two candidate pools. The frozen student gates and ranks "
        "either the whole OFF pool or only what is reachable on a synthetic "
        "neighborhood map. The gate and gap-fill run against this eating "
        "occasion's share of the remaining day budget, inferred from the "
        "clock; the student and teacher remain day-cumulative. Karinderya "
        "values are illustrative pending PhilFCT lookup.")

    if not NC_AVAILABLE:
        st.error("Project modules not importable — see sidebar.")
    elif not ND_AVAILABLE:
        st.error(f"`nearby_demo.py` not importable: `{ND_IMPORT_ERROR}`")
    elif student is None:
        st.warning(f"The recommender needs the student checkpoint. Place "
                   f"`{STUDENT_CKPT_DEFAULT}` in the project root.")
    elif not os.path.exists(st.session_state.pool_path):
        st.warning(f"OFF pool not found at `{st.session_state.pool_path}`.")
    else:
        scope_nearby = st.radio(
            "Candidate pool", ["Nearby (synthetic map)", "Whole OFF pool"],
            horizontal=True, key='rc_scope',
        ) == "Nearby (synthetic map)"

        # ── Shared controls: clock pacing ─────────────────────────────
        nb1, nb2, nb3 = st.columns([2, 2, 1])
        hour_nb = nb1.slider(
            "Time of day", 5.0, 23.0, 18.5, 0.25, format="%.2f h",
            key='nb_hour',
            help="Drives pacing: occasions left = scheduled Filipino eating "
                 "occasions (almusal · merienda · tanghalian · merienda · "
                 "hapunan) still ahead of this time.")
        if scope_nearby:
            radius_nb = nb2.slider(
                "Walking radius (km)", 0.25, 5.0, 1.0, 0.25, key='nb_radius',
                help="Defines the reachable pool. A small radius gives a "
                     "sparse pool (the future-work-3 regime).")
            seed_nb = nb3.number_input("Map seed", 0, 9999, 7, key='nb_seed',
                                       help="Re-rolls store placement and stock.")
        else:
            cap_nb = nb2.select_slider(
                "Candidates scored (subsample cap)",
                options=[500, 1000, 2000, 5000, 10000, 20000],
                value=2000, key='rc_cap',
                help="Candidates scored per query; larger is slower and "
                     "more thorough.")
            seed_nb = nb3.number_input("Sampling seed", 0, 9999, 0,
                                       key='rc_seed')
        with st.expander("Pacing override (night-shift escape hatch)"):
            use_ovr = st.checkbox("Override the clock — set meals left manually",
                                  key='nb_ovr')
            ovr_n = st.slider("Meals left today", 1, 4, 1, key='nb_ovr_n',
                              disabled=not use_ovr)

        pace = nd.pacing_info(float(hour_nb),
                              int(ovr_n) if use_ovr else None)

        pk_n, cat_n, cont_n, eff_n, _b, _s, _x = current_profile()
        log_foods_n = st.session_state.prior_intake
        log_arr_n   = build_log_arr(log_foods_n)
        consumed_n  = _log_totals(log_foods_n)
        paced_n     = nd.paced_pdri(eff_n, consumed_n, pace['share'])

        # ── Candidate pool by scope ───────────────────────────────────
        world = None
        pool_df = None
        pool_matrix = None
        idx_in = None
        if scope_nearby:
            with st.spinner("Stocking the neighborhood…"):
                world = build_world_cached(int(seed_nb),
                                           st.session_state.pool_path, 'all')
            idx_in = nd.radius_item_indices(world, float(radius_nb))
            n_stores_in = sum(1 for s in world['stores']
                              if s['dist_km'] <= float(radius_nb))
            cand_matrix = world['item_matrix'][idx_in]
            pool_label = f"{n_stores_in} stores / {idx_in.size} items"
        else:
            pool_df, pool_matrix = get_pool()
            cand_matrix = pool_matrix
            pool_label = f"{pool_matrix.shape[0]:,} products"

        pc1, pc2, pc3, pc4 = st.columns(4)
        pc1.metric("Next occasion", pace['next_label'],
                   help="From the clock (or your override).")
        pc2.metric("Occasions left", f"{pace['n_left']}",
                   help=" → ".join(pace['labels']))
        pc3.metric("This meal's share", f"{pace['share']:.0%}",
                   help="Share of the remaining day budget allotted to the "
                        "next occasion (weighted: meals 28%, merienda 8%).")
        pc4.metric("Candidate pool", pool_label)

        with st.expander("This meal's budget (paced gate ceilings)"):
            rows_b = []
            for n_ in ['sodium_mg', 'sugars_g', 'saturated_fat_g', 'energy_kcal']:
                day_t = eff_n.get(n_)
                pc_t  = paced_n.get(n_)
                if not (isinstance(day_t, (list, tuple)) and isinstance(pc_t, (list, tuple))):
                    continue
                cap_day = day_t[1] if day_t[1] else day_t[0]
                cap_now = pc_t[1] if pc_t[1] else pc_t[0]
                c_ = consumed_n.get(n_, 0.0)
                rows_b.append({
                    'Nutrient': n_, 'Consumed today': round(c_, 1),
                    'Day cap': round(float(cap_day), 1) if cap_day else '—',
                    'This-meal cap': round(float(cap_now), 1) if cap_now else '—',
                    'Headroom now': round(float(cap_now) - c_, 1) if cap_now else '—',
                })
            st.dataframe(pd.DataFrame(rows_b), use_container_width=True,
                         hide_index=True)
            st.caption("This-meal cap = consumed + (day cap − consumed) × share. "
                       "Already-breached caps keep the true day UL so the gate "
                       "correctly fails into the R2a fallback.")

        if cand_matrix.shape[0] == 0:
            st.warning("Nothing inside this radius — widen it.")
        else:
            cat_idx_n, cont_arr_n = encode_persona(cat_n, cont_n)
            _cap = (int(max(2000, cand_matrix.shape[0])) if scope_nearby
                    else int(cap_nb))
            with st.spinner("Scoring candidates with the frozen student…"):
                res_n = rank(student, log_foods_n, log_arr_n, paced_n,
                             cat_idx_n, cont_arr_n, cand_matrix,
                             device='cpu', topk=5, cap=_cap,
                             rng=np.random.default_rng(int(seed_nb)))

            if res_n['gate_empty']:
                st.error("No compliant food for this meal's budget "
                         "(R2a fallback): showing closest-to-compliant, "
                         "ranked by limit overshoot.")
            if scope_nearby:
                regime, blurb = nd.pool_regime(res_n['n_compliant'])
                {'dense': st.success, 'mid': st.info,
                 'sparse': st.warning}[regime](
                    f"Pool regime: {regime} ({res_n['n_compliant']} compliant "
                    f"of {res_n['n_scored']} scored). {blurb}")
            else:
                st.caption(f"{res_n['n_compliant']:,} compliant of "
                           f"{res_n['n_scored']:,} scored (cap {_cap:,}).")

            def _cand_meta(si):
                """(name, where, serving_g, candidate-space idx) for a rank
                result index. Candidate space = cand_matrix rows."""
                si = int(si)
                if scope_nearby:
                    gi = int(idx_in[si])
                    stre = world['stores'][int(world['item_store'][gi])]
                    return (str(world['item_name'][gi]),
                            f"{stre['name']} ({stre['type']}, "
                            f"{stre['dist_km']:.1f} km)",
                            float(world['item_serving'][gi]), si)
                nm = pool_df.iloc[si].get('product_name', '')
                nm = (str(nm)[:60] if pd.notna(nm) and str(nm).strip()
                      else f"(unnamed #{si})")
                return (nm, "OFF pool", 100.0, si)

            top_name, top_where, top_serv, top_ci = _cand_meta(res_n['topk_idx'][0])
            top_vec = cand_matrix[top_ci]

            if scope_nearby:
                best_store_i = int(world['item_store'][int(idx_in[top_ci])])
                mcol, tcol = st.columns([1, 1.2])
                with mcol:
                    fig_nb = nd.map_figure(world, float(radius_nb),
                                           best_store=best_store_i)
                    st.pyplot(fig_nb, use_container_width=True)
                    plt.close(fig_nb)
            else:
                tcol = st.container()

            with tcol:
                st.markdown(f"**Top picks** — targeting "
                            f"`{res_n['worst_nutrient']}` "
                            f"(deficit {res_n['worst_rel']:.0%} of this "
                            f"meal's share)")
                rows_n = []
                for rk, (si, a1v, a2v) in enumerate(
                        zip(res_n['topk_idx'], res_n['topk_a1'],
                            res_n['topk_a2']), start=1):
                    nm_, wh_, sv_, ci_ = _cand_meta(si)
                    food_ = {n_: float(cand_matrix[ci_, j])
                             for j, n_ in enumerate(NUTRIENTS)}
                    try:
                        t_ = score_food(food_, consumed_n, eff_n)
                        chip = f"{CLASS_ICONS[t_['class_idx']]} {t_['class_label']}"
                    except Exception:
                        chip = '—'
                    rows_n.append({
                        '#': rk, 'Food': nm_[:44], 'Where': wh_,
                        'Serving': f"{sv_:.0f} g",
                        'Risk a₁': round(float(a1v), 3),
                        'Teacher (day)': chip,
                    })
                st.dataframe(pd.DataFrame(rows_n), use_container_width=True,
                             hide_index=True)
                st.caption(
                    "Risk a₁ = student's expected ordinal class (lower is "
                    "better), scored at the listed serving. 'Teacher (day)' "
                    "re-grades the pick against the full day budget with the "
                    "rule engine. OFF items score at 100 g; karinderya dishes "
                    "at their serving size.")

                top_food = {n_: float(top_vec[j])
                            for j, n_ in enumerate(NUTRIENTS)}
                if st.button(f"Eat it — add {top_name[:40]} to today's log",
                             use_container_width=True, key='nb_add'):
                    for n_, v_ in top_food.items():
                        st.session_state.session_consumed[n_] = \
                            st.session_state.session_consumed.get(n_, 0.0) + v_
                    st.session_state.prior_intake.append(top_food)
                    try:
                        t_ = score_food(top_food, consumed_n, eff_n)
                        lbl_ = t_['class_label']
                    except Exception:
                        lbl_ = '—'
                    st.session_state.session_log.append({
                        'Food': f"[reco] {top_name[:40]}",
                        'Teacher Class': lbl_,
                        'S_slot': '—', 'Student Class': '—',
                        'Student Conf': '—'})
                    st.success("Added — the grader tab sees it in the log. "
                               "Slide the clock forward to plan the next meal.")
                    st.rerun()

            # ── Ranker vs policy on this candidate pool ───────────────
            st.divider()
            st.subheader("Ranker vs policy on this pool")
            if policy is None:
                st.info(f"Trained policy not loaded "
                        f"(`{st.session_state.policy_path}`) "
                        "— the comparison needs it.")
            else:
                st.caption(
                    "Ranker: score every candidate, keep the compliant ones, "
                    "take the lowest risk. Policy: propose a 19-d nutrient "
                    "target from (log, persona), snap it to the nearest "
                    "compliant candidate. The proposal does not see the pool; "
                    "only the snap does, so any gap between the two isolates "
                    "pool density.")
                try:
                    log_t_nb, mask_t_nb, _nt, pcat_t_nb, pcon_t_nb = \
                        build_inference_tensors(
                            log_foods=log_foods_n, new_food={},
                            persona_cat=cat_n, persona_cont=cont_n)
                    with torch.no_grad():
                        prop_nb = policy(log_t_nb, mask_t_nb, pcat_t_nb,
                                         pcon_t_nb)[0].cpu().numpy()

                    prop_ln = np.log1p(np.clip(np.nan_to_num(prop_nb), 0,
                                               None)).astype(np.float32)
                    comp_loc = np.asarray(res_n.get('compliant_idx',
                                                    np.empty(0, int)),
                                          dtype=int)
                    if comp_loc.size > 0:
                        comp_mat = cand_matrix[comp_loc]
                        cn = np.log1p(np.clip(np.nan_to_num(comp_mat), 0, None))
                        dcand = np.linalg.norm(cn - prop_ln[None, :], axis=1)
                        j_ = int(np.argmin(dcand))
                        snap_ci = int(comp_loc[j_])
                        snap_d_nb = float(dcand.min())
                        scope_txt = f"compliant set (n = {comp_loc.size:,})"
                    else:
                        cn = np.log1p(np.clip(np.nan_to_num(cand_matrix), 0,
                                              None))
                        dcand = np.linalg.norm(cn - prop_ln[None, :], axis=1)
                        snap_ci = int(np.argmin(dcand))
                        snap_d_nb = float(dcand.min())
                        scope_txt = "all candidates (gate empty — indicative)"

                    a1_pol_arr, _a2p = student_risk(
                        student, log_arr_n, cat_idx_n, cont_arr_n,
                        cand_matrix[[snap_ci]], device='cpu')
                    a1_pol_nb = float(a1_pol_arr[0])
                    a1_rank_nb = float(res_n['topk_a1'][0])
                    d_nb = a1_pol_nb - a1_rank_nb

                    nn_d = None
                    if scope_nearby and 2 <= cand_matrix.shape[0] <= 1500:
                        cn_all = np.log1p(np.clip(np.nan_to_num(cand_matrix),
                                                  0, None))
                        dm = np.linalg.norm(
                            cn_all[:, None, :] - cn_all[None, :, :], axis=-1)
                        np.fill_diagonal(dm, np.inf)
                        nn_d = float(dm.min(axis=1).mean())

                    pol_name, pol_where, _sv2, _ci2 = _cand_meta(snap_ci)
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("Ranker pick (filter)", top_name[:26],
                              f"a₁ {a1_rank_nb:.3f}", delta_color="off")
                    q2.metric("Policy pick (propose → snap)", pol_name[:26],
                              f"a₁ {a1_pol_nb:.3f}", delta_color="off",
                              help=f"{pol_where} · snapped within: {scope_txt}")
                    q3.metric("Δ policy − ranker", f"{d_nb:+.3f}",
                              help="Negative = directed proposal beat "
                                   "exhaustive filtering. Thesis full-pool "
                                   "result: ≈ 0, a tie.")
                    ratio_txt = (f"{snap_d_nb / nn_d:.1f}× local NN"
                                 if nn_d and nn_d > 0 else None)
                    q4.metric("Snap distance", f"{snap_d_nb:.2f}", ratio_txt,
                              delta_color="off",
                              help="Distance from the proposed target to the "
                                   "snapped real food. Thesis full-pool "
                                   "figures: 6.5 vs 1.38 (4.7x).")

                    if d_nb < -1e-3:
                        st.success("Policy pick scored lower risk than the "
                                   "ranker on this pool — the sparse-pool "
                                   "regime of future work 3.")
                    elif d_nb > 1e-3:
                        st.info("Ranker pick scored at or below the policy's, "
                                "consistent with the full-pool result.")
                    else:
                        st.info("Tie: both systems realized the same food "
                                "quality.")

                    if scope_nearby:
                        with st.expander("Radius sweep: ranker vs policy across pool sizes"):
                            st.caption("Re-runs both systems at each radius "
                                       "with the current log, persona, and "
                                       "clock.")
                            if st.button("Run sweep", key='nb_sweep'):
                                radii_sw = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
                                sw_rows = []
                                prog = st.progress(0.0)
                                for i_r, r_ in enumerate(radii_sw):
                                    ii = nd.radius_item_indices(world, r_)
                                    if ii.size == 0:
                                        prog.progress((i_r + 1) / len(radii_sw))
                                        continue
                                    sm_ = world['item_matrix'][ii]
                                    rr_ = rank(student, log_foods_n, log_arr_n,
                                               paced_n, cat_idx_n, cont_arr_n,
                                               sm_, device='cpu', topk=1,
                                               cap=int(max(2000, ii.size)),
                                               rng=np.random.default_rng(0))
                                    sn_ = np.log1p(np.clip(np.nan_to_num(sm_),
                                                           0, None))
                                    cl_ = np.asarray(
                                        rr_.get('compliant_idx',
                                                np.empty(0, int)), int)
                                    pool_ = (cl_ if cl_.size > 0
                                             else np.arange(sm_.shape[0]))
                                    dd_ = np.linalg.norm(
                                        sn_[pool_] - prop_ln[None, :], axis=1)
                                    jj_ = int(pool_[int(np.argmin(dd_))])
                                    ap_, _ = student_risk(
                                        student, log_arr_n, cat_idx_n,
                                        cont_arr_n, sm_[[jj_]], device='cpu')
                                    sw_rows.append(
                                        (r_, float(rr_['topk_a1'][0]),
                                         float(ap_[0]),
                                         int(rr_['n_compliant'])))
                                    prog.progress((i_r + 1) / len(radii_sw))
                                prog.empty()
                                if sw_rows:
                                    fig_sw, ax_sw = dark_fig(8, 3.4)
                                    rs_ = [r for r, _, _, _ in sw_rows]
                                    ar_ = [a for _, a, _, _ in sw_rows]
                                    ap2 = [b for _, _, b, _ in sw_rows]
                                    nc_ = [c for _, _, _, c in sw_rows]
                                    ax_sw.plot(rs_, ar_, 'o-', color='#10322C',
                                               label='ranker (filter)')
                                    ax_sw.plot(rs_, ap2, 's--',
                                               color='#C08434',
                                               label='policy (propose → snap)')
                                    for x_, y_, c_ in zip(rs_, ap2, nc_):
                                        ax_sw.annotate(
                                            f"{c_} ok", (x_, y_),
                                            textcoords='offset points',
                                            xytext=(0, 9), fontsize=7,
                                            color='#8A857A', ha='center')
                                    ax_sw.set_xlabel('radius (km)', color=TEXT)
                                    ax_sw.set_ylabel('risk a₁ (lower = better)',
                                                     color=TEXT)
                                    ax_sw.legend(facecolor=CARD,
                                                 edgecolor=GRID,
                                                 labelcolor=TEXT, fontsize=8)
                                    st.pyplot(fig_sw,
                                              use_container_width=True)
                                    plt.close(fig_sw)
                                    st.caption(
                                        "Annotations show compliant foods per "
                                        "radius. Green below blue on the "
                                        "sparse side would indicate the "
                                        "policy outperforming the filter.")
                                else:
                                    st.warning("No radius in the sweep had "
                                               "reachable food.")
                except Exception as e:
                    st.error(f"Policy comparison failed: {e}")

            # ── Risk drivers of the top pick (gradient saliency) ──────
            st.divider()
            try:
                sal = pt.nutrient_saliency(
                    student, log_arr_n, cat_idx_n, cont_arr_n,
                    top_vec.astype(np.float32))
                order_s = np.argsort(-np.abs(sal['contrib']))[:3]
                chips = " · ".join(
                    f"`{NUTRIENTS[i]}` {'▲' if sal['contrib'][i] > 0 else '▼'}"
                    f"{abs(sal['contrib'][i]):.2f}"
                    for i in order_s if abs(sal['contrib'][i]) > 1e-4)
                if chips:
                    st.markdown(
                        f"**Risk drivers of the top pick** (∂risk/∂nutrient × "
                        f"amount): {chips}")
            except Exception as e:
                st.caption(f"(saliency unavailable: {e})")

        st.caption(
            "Notes: the nearby scope uses synthetic geography (seeded store "
            "placement, not real locations) and illustrative karinderya "
            "values pending PhilFCT lookup; store archetypes are "
            "keyword-matched over OFF product names. Scope and pacing are "
            "demo-layer choices; no thesis result depends on them.")


# ════════════════════════════════════════════════════════════════════
# TAB 5 — PORTIONS (future work: continuous portion optimization)
# ════════════════════════════════════════════════════════════════════
with tab_tune:
    st.header("Portions — How Much of Each?")
    st.caption(
        "Future-work extension, separate from the recommender. The recommender "
        "answers a discrete question (which food, from an enumerable pool), "
        "where exhaustive scoring is optimal. This tab answers a continuous "
        "one (how many grams of each item on a planned plate), where no "
        "candidate list exists. Portions are optimized by projected gradient "
        "descent through the frozen student (torch.autograd on the portion "
        "vector; model weights unchanged). An independent grid search "
        "cross-checks small plates; the teacher re-grades every result. "
        "Karinderya values are illustrative pending PhilFCT lookup.")

    if not NC_AVAILABLE:
        st.error("Project modules not importable — see sidebar.")
    elif not ND_AVAILABLE:
        st.error(f"`nearby_demo.py` not importable: `{ND_IMPORT_ERROR}`")
    elif student is None:
        st.warning(f"This tab needs the student checkpoint. Place "
                   f"`{STUDENT_CKPT_DEFAULT}` in the project root.")
    else:
        pk_t, cat_t, cont_t, eff_t, _bt, _st_, _xt = current_profile()
        log_foods_t = st.session_state.prior_intake
        log_arr_t = build_log_arr(log_foods_t)
        consumed_t = _log_totals(log_foods_t)
        cat_idx_t, cont_arr_t = encode_persona(cat_t, cont_t)

        tt1, tt2 = st.columns([3, 1])
        pace_on = tt2.checkbox("Pace budget by clock", value=True,
                               key='pt_pace')
        hour_t = tt1.slider("Time of day", 5.0, 23.0, 18.5, 0.25,
                            key='pt_hour', disabled=not pace_on)
        if pace_on:
            pace_t = nd.pacing_info(float(hour_t))
            budget_t = nd.paced_pdri(eff_t, consumed_t, pace_t['share'])
            st.caption(f"Next occasion: {pace_t['next_label']} · this meal's "
                       f"share: {pace_t['share']:.0%} of the remaining day "
                       f"budget · foods logged today: {len(log_foods_t)}")
        else:
            budget_t = eff_t
            st.caption(f"Budget: full remaining day · foods logged today: "
                       f"{len(log_foods_t)}")

        # Menu: staples + the full karinderya dish table (pool-independent)
        pick_opts = {}
        for _emo, _nm, _g, _d in STAPLES:
            vec_s = np.array([float(_d.get(n_, 0.0) or 0.0)
                              for n_ in NUTRIENTS], np.float32)
            pick_opts[_nm] = (vec_s, float(_g))
        _kar_names = set()
        try:
            kar_df_t = nd.load_karinderya()
            for _ir, row_k in kar_df_t.iterrows():
                sv_ = float(row_k['serving_g'])
                vec_k = np.array([float(row_k.get(n_, 0.0) or 0.0)
                                  for n_ in NUTRIENTS], np.float32)
                _nm_k = row_k['product_name']
                pick_opts[_nm_k] = (vec_k * (sv_ / 100.0), sv_)
                _kar_names.add(_nm_k)
        except Exception as e:
            st.caption(f"(karinderya table unavailable: {e})")

        _labels_t = list(pick_opts.keys())
        _default_t = _labels_t[:1]
        _kar_t = [l_ for l_ in _labels_t if l_ in _kar_names]
        if _kar_t:
            _default_t = _default_t + _kar_t[:1]
        sel_plate = st.multiselect(
            "Build a plate (2–4 items: staples · karinderya dishes)",
            _labels_t, default=_default_t, max_selections=4,
            key='pt_plate_sel')

        plate_specs = []   # (label, per-serving vec, listed g, planned g)
        if sel_plate:
            gcols = st.columns(len(sel_plate))
            for ci_, lbl_ in enumerate(sel_plate):
                vec_, g_listed = pick_opts[lbl_]
                short_ = lbl_ if len(lbl_) <= 22 else lbl_[:21] + '…'
                g_plan = gcols[ci_].number_input(
                    f"{short_} (g)", min_value=10.0, max_value=2000.0,
                    value=float(g_listed), step=10.0,
                    key=f"pt_g_{lbl_}")
                plate_specs.append((lbl_, vec_, float(g_listed),
                                    float(g_plan)))
            st.caption("Set the grams you plan to eat; the tuner adjusts "
                       "each portion.")

        if len(sel_plate) >= 2:
            if st.button("Tune my plate (gradient descent)",
                         use_container_width=True, key='pt_tune'):
                plate_base = np.stack(
                    [v_ * (gp_ / gl_) for _l, v_, gl_, gp_ in plate_specs])
                with st.spinner("Optimizing portions (80 Adam steps)…"):
                    tres = pt.tune_plate(student, plate_base, log_arr_t,
                                         cat_idx_t, cont_arr_t, budget_t,
                                         s_lo=0.1, s_hi=3.0)
                    gres = pt.grid_search(student, plate_base, log_arr_t,
                                          cat_idx_t, cont_arr_t, budget_t,
                                          s_lo=0.1, s_hi=3.0)
                st.session_state['pt_tune_res'] = (
                    [(l_, gp_) for l_, _v, _gl, gp_ in plate_specs],
                    tres, gres)
        else:
            st.info("Pick at least 2 items to tune a plate.")

        _pack = st.session_state.get('pt_tune_res')
        if _pack:
            sel_p, tres, gres = _pack
            if {l_ for l_, _g in sel_p} != set(sel_plate):
                st.caption("(showing last tuned plate — press the button "
                           "to re-tune the new selection)")

            rows_t = []
            advice = []
            plate_before = np.zeros(len(NUTRIENTS), np.float32)
            plate_after = np.zeros(len(NUTRIENTS), np.float32)
            for i_, (lbl_, gp_) in enumerate(sel_p):
                vec_, g_listed = pick_opts.get(lbl_, (None, None))
                if vec_ is None:
                    continue
                gp_ = float(gp_) if gp_ else float(g_listed)
                base_vec = vec_ * (gp_ / g_listed)
                sc_ = float(tres['scales'][i_])
                plate_before += base_vec
                plate_after += base_vec * sc_
                rows_t.append({
                    'Item': lbl_,
                    'Portion': f"{gp_:.0f} g → {gp_ * sc_:.0f} g",
                    'Scale': f"×{sc_:.2f}",
                })
                _short = lbl_.split('—')[0].strip()[:28]
                if sc_ <= 0.85:
                    advice.append(f"scale back **{_short}** to "
                                  f"~{gp_ * sc_:.0f} g")
                elif sc_ >= 1.15:
                    advice.append(f"add more **{_short}** "
                                  f"(~{gp_ * sc_:.0f} g)")
            st.dataframe(pd.DataFrame(rows_t), use_container_width=True,
                         hide_index=True)
            if advice:
                st.markdown("**Suggested adjustments:** " + " · ".join(advice))
            else:
                st.markdown("**Suggested adjustments:** none — planned "
                            "portions are already near the optimum.")

            def _teacher_chip_t(vec_):
                try:
                    d_ = {n_: float(v_) for n_, v_ in zip(NUTRIENTS, vec_)}
                    t_ = score_food(d_, consumed_t, eff_t)
                    return f"{CLASS_ICONS[t_['class_idx']]} {t_['class_label']}"
                except Exception:
                    return '—'

            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Risk a₁ (student)",
                      f"{tres['a1_after']:.3f}",
                      delta=f"{tres['a1_after'] - tres['a1_before']:+.3f}",
                      delta_color="inverse",
                      help=f"Before tuning: {tres['a1_before']:.3f}")
            w2.metric("Objective (risk+gaps+limits)",
                      f"{tres['obj_after']:.3f}",
                      delta=f"{tres['obj_after'] - tres['obj_before']:+.3f}",
                      delta_color="inverse",
                      help=f"Before: {tres['obj_before']:.3f} · "
                           f"λ={tres['lam']}, μ={tres['mu']}, "
                           f"ν={tres.get('nu', 0)}")
            w3.metric("Teacher grade (whole plate, day)",
                      _teacher_chip_t(plate_after),
                      help=f"Before tuning: {_teacher_chip_t(plate_before)} — "
                           "rule-engine verdict on the summed plate.")
            w4.metric("Evaluations",
                      f"{tres['n_evals']} (gradient)",
                      f"grid needs {pt.grid_cost(tres['k']):,}",
                      delta_color="off",
                      help="Gradient cost grows linearly with plate size; "
                           "grid cost grows as 14^k.")

            if gres is not None:
                agree = abs(gres['best_obj'] - tres['obj_after']) < 0.05
                (st.success if agree else st.warning)(
                    f"Grid search cross-check ({gres['n_evals']:,} "
                    f"evaluations of the same objective): best objective "
                    f"{gres['best_obj']:.3f} vs gradient "
                    f"{tres['obj_after']:.3f}. "
                    + ("The optima agree." if agree else
                       "The optima differ; consider more steps or a "
                       "different starting point."))
            else:
                st.info(f"Grid search skipped: a {tres['k']}-item plate "
                        f"needs {pt.grid_cost(tres['k']):,} evaluations "
                        f"(cap 20,000). Gradient descent used "
                        f"{tres['n_evals']}.")

            fig_cv, ax_cv = dark_fig(8, 2.8)
            ax_cv.plot(tres['history'][:, 0], color='#2E5D4B', lw=1.8,
                       label='objective')
            ax_cv.plot(tres['history'][:, 1], color='#7B1E24', lw=1.2,
                       ls='--', label='risk a₁ term')
            ax_cv.set_xlabel('Adam step', color=TEXT)
            ax_cv.set_ylabel('value', color=TEXT)
            ax_cv.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT,
                         fontsize=8)
            st.pyplot(fig_cv, use_container_width=True)
            plt.close(fig_cv)
            st.caption("Objective value per optimizer step.")

        st.caption(
            "Notes: this tab is future work, not a thesis result. It uses the "
            "same frozen student, the same pacing rules, and the shared "
            "session log; only the decision variable changes — from which "
            "food to how much of each.")