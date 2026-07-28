"""
nearby_demo.py — synthetic geofenced pool + clock pacing for the Nearby tab.
============================================================================
Demo-layer module: builds a made-up neighborhood of stores stocked with REAL
foods (OFF packaged products + a hand-curated karinderya dish table), and
converts the day-level personalized PDRI into a per-eating-occasion "paced"
budget inferred from the clock.

Notes:
  * Pacing lives entirely in this rule layer. The Student and Teacher remain
    day-cumulative; nothing is retrained. paced_pdri() only reshapes the dict
    that the ranker's gate/gap layer reads.
  * OFF items are scored at a fixed 100 g serving (matches eval protocol B1);
    karinderya dishes are scored at their listed serving_g. Serving-scaled
    vectors are in-distribution for the Student (training servings: 20-350 g).
  * Karinderya nutrient values are illustrative (see source column) until
    replaced with PhilFCT lookups. Geography is synthetic by design.

No torch imports here — this module is pure numpy/pandas/matplotlib so it can
be unit-tested without the model stack.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUTRIENT_COLS = [
    'energy_kcal', 'protein_g', 'carbs_g', 'fat_g', 'sugars_g',
    'saturated_fat_g', 'sodium_mg', 'dietary_fiber_g', 'iron_mg',
    'calcium_mg', 'potassium_mg', 'vitamin_c_mg', 'vitamin_a_ug',
    'magnesium_mg', 'phosphorus_mg', 'zinc_mg', 'vitamin_d_ug',
    'trans_fat_g', 'cholesterol_mg',
]

# ───────────────────────────────────────────────────────────────────────────
# 1. EATING-OCCASION SCHEDULE  (Filipino pattern: 3 meals + 2 merienda)
#    weights ≈ share of daily energy per occasion; meals 28 %, merienda 8 %.
# ───────────────────────────────────────────────────────────────────────────

OCCASIONS: list[tuple[str, float, float]] = [
    ('almusal',      7.0,  0.28),
    ('merienda AM', 10.0,  0.08),
    ('tanghalian',  12.5,  0.28),
    ('merienda PM', 16.0,  0.08),
    ('hapunan',     19.5,  0.28),
]


def occasions_left(hour: float) -> list[tuple[str, float, float]]:
    """Occasions at or after `hour`. Floor of one: past dinner you are still
    choosing ONE closing meal (late hapunan), never zero."""
    rem = [o for o in OCCASIONS if o[1] >= hour - 0.75]   # 45-min grace window
    return rem if rem else [('late hapunan', hour, 0.28)]


def pacing_info(hour: float, override_occasions: int | None = None) -> dict:
    """Resolve the pacing state for the current clock time.

    share = weight of the NEXT occasion / total weight of remaining occasions.
    With override_occasions=k, remaining occasions are forced to k equal meals
    (the manual escape hatch for night-shift schedules)."""
    if override_occasions is not None and override_occasions >= 1:
        k = int(override_occasions)
        return dict(next_label=f'meal 1 of {k} (manual)', n_left=k,
                    share=1.0 / k, labels=[f'meal {i+1}' for i in range(k)])
    rem = occasions_left(hour)
    wsum = sum(w for _, _, w in rem)
    nxt = rem[0]
    return dict(next_label=nxt[0], n_left=len(rem),
                share=(nxt[2] / wsum) if wsum > 0 else 1.0,
                labels=[r[0] for r in rem])


def paced_pdri(eff_pdri: dict, consumed: dict, share: float) -> dict:
    """Reshape a day-level personalized PDRI into a per-occasion budget dict
    with the SAME (target, ul) tuple schema, so ranker.compute_gaps and
    ranker._limit_ceilings consume it unchanged.

      target' = consumed + (target - consumed) * share    (this meal's slice
                of the remaining gap; if the target is already met, keep it)
      ul'     = consumed + (ul - consumed) * share        (this meal's slice
                of the remaining headroom; if already breached, keep the true
                UL so the gate correctly fails -> R2a fallback)
    """
    out: dict = {'label': str(eff_pdri.get('label', '')) + ' · paced'}
    for k, v in eff_pdri.items():
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            if k != 'label':
                out[k] = v
            continue
        t, ul = v
        c = float(consumed.get(k, 0.0))
        t2 = t
        if t is not None and t > 0 and t > c:
            t2 = c + (float(t) - c) * share
        ul2 = ul
        if ul is not None and ul > 0 and ul > c:
            ul2 = c + (float(ul) - c) * share
        out[k] = (t2, ul2)
    return out


# ───────────────────────────────────────────────────────────────────────────
# 2. ARCHETYPES  (name-keyword classifier over OFF product_name)
# ───────────────────────────────────────────────────────────────────────────

ARCHETYPE_KEYWORDS: dict[str, list[str]] = {
    'noodles':  ['noodle', 'pancit', 'canton', 'ramen', 'bihon', 'mami',
                 'instant', 'udon', 'pasta', 'spaghetti', 'macaroni'],
    'snacks':   ['chips', 'chicharon', 'cracker', 'biscuit', 'cookie', 'nuts',
                 'cornick', 'pretzel', 'popcorn', 'crisps', 'peanut', 'snack'],
    'drinks':   ['juice', 'soda', 'cola', 'tea', 'coffee', 'drink', 'nectar',
                 'soy milk', 'soymilk', 'choco', 'shake', 'water', 'ade'],
    'canned':   ['sardine', 'tuna', 'corned', 'luncheon', 'spam', 'canned',
                 'meat loaf', 'soup', 'beans in', 'paté', 'pate'],
    'bakery':   ['bread', 'pandesal', 'bun', 'cake', 'ensaymada', 'loaf',
                 'muffin', 'croissant', 'roll', 'pastry', 'pie'],
    'dairy':    ['milk', 'yogurt', 'yoghurt', 'cheese', 'butter', 'cream'],
    'sweets':   ['chocolate', 'candy', 'gum', 'wafer', 'jelly', 'ice cream',
                 'caramel', 'toffee', 'marshmallow', 'candies', 'sweet'],
    'staples':  ['rice', 'oat', 'cereal', 'corn', 'mongo', 'flour', 'granola',
                 'muesli', 'dried fruit', 'raisin', 'mango', 'banana'],
}
ARCHETYPE_ORDER = list(ARCHETYPE_KEYWORDS.keys()) + ['general']


def classify_archetypes(names: pd.Series) -> np.ndarray:
    """First-keyword-match archetype per product name; 'general' if no hit."""
    low = names.fillna('').astype(str).str.lower()
    out = np.full(len(low), 'general', dtype=object)
    unset = np.ones(len(low), dtype=bool)
    for arch, kws in ARCHETYPE_KEYWORDS.items():
        hit = np.zeros(len(low), dtype=bool)
        for kw in kws:
            hit |= low.str.contains(kw, regex=False).to_numpy()
        take = hit & unset
        out[take] = arch
        unset &= ~take
    return out


# Store types: mixture over archetypes + how many items each store stocks.
STORE_TYPES: dict[str, dict] = {
    'sari-sari':   dict(mix={'snacks': .30, 'drinks': .25, 'noodles': .20,
                             'canned': .15, 'sweets': .10}, n_items=25,
                        marker='s'),
    'karinderya':  dict(mix=None, n_items=12, marker='^'),   # dish table only
    'bakery':      dict(mix={'bakery': .60, 'drinks': .15, 'sweets': .15,
                             'dairy': .10}, n_items=15, marker='P'),
    'fruit stand': dict(mix={'staples': .80, 'drinks': .20}, n_items=8,
                        marker='D'),
    'grocery':     dict(mix={a: 1.0 / len(ARCHETYPE_ORDER)
                             for a in ARCHETYPE_ORDER}, n_items=300,
                        marker='o'),
}

STORE_NAMES = {
    'sari-sari':   ["Aling Nena's", "Mang Tomas store", "Tindahan ni Aling Baby",
                    "JM sari-sari", "Bahay Tindahan", "Aling Rosa's"],
    'karinderya':  ["Lutong Bahay ni Ate Fe", "Kainan sa Kanto",
                    "Karinderya ni Mang Ben", "Tita Malou's eatery"],
    'bakery':      ["Pan de Kanto", "Star Bakery"],
    'fruit stand': ["Prutas ni Kuya", "Fruit cart"],
    'grocery':     ["NCCC minimart"],
}

# (type, distance range km) — closer things are the small stores.
DEFAULT_LAYOUT = [
    ('sari-sari', 0.15, 0.9), ('sari-sari', 0.2, 1.0), ('sari-sari', 0.6, 1.8),
    ('sari-sari', 1.2, 2.8), ('sari-sari', 2.0, 4.5),
    ('karinderya', 0.3, 1.1), ('karinderya', 0.9, 2.2), ('karinderya', 2.5, 4.8),
    ('bakery', 0.5, 1.5), ('bakery', 2.2, 4.0),
    ('fruit stand', 0.4, 1.3), ('fruit stand', 1.8, 3.5),
    ('grocery', 2.4, 4.8),
]


# ───────────────────────────────────────────────────────────────────────────
# 3. WORLD BUILDING
# ───────────────────────────────────────────────────────────────────────────

def load_karinderya(path: str = 'karinderya_dishes.tsv') -> pd.DataFrame:
    df = pd.read_csv(path, sep='\t')
    for c in NUTRIENT_COLS:
        if c not in df.columns:
            df[c] = 0.0
    return df


def build_world(off_df: pd.DataFrame, off_matrix: np.ndarray,
                kar_df: pd.DataFrame, seed: int = 7,
                layout=None) -> dict:
    """Assemble the synthetic neighborhood.

    Returns dict with:
      stores       : list of dicts (name, type, x, y, dist_km, marker)
      item_matrix  : (M, 19) float32, serving-scaled nutrient vectors
      item_name    : (M,) object — display names
      item_serving : (M,) float32 — grams the row represents
      item_store   : (M,) int — index into stores
      item_src     : (M,) object — 'OFF' | 'karinderya'
      item_dist    : (M,) float32 — km from the user (== store distance)
    """
    rng = np.random.default_rng(seed)
    layout = layout or DEFAULT_LAYOUT

    arch = classify_archetypes(off_df['product_name']
                               if 'product_name' in off_df.columns
                               else pd.Series([''] * len(off_df)))
    arch_idx = {a: np.nonzero(arch == a)[0] for a in ARCHETYPE_ORDER}

    kar_mat = np.nan_to_num(
        kar_df[NUTRIENT_COLS].to_numpy(dtype=np.float32), nan=0.0)
    kar_serv = kar_df['serving_g'].to_numpy(dtype=np.float32)
    kar_scaled = kar_mat * (kar_serv[:, None] / 100.0)

    stores, mats, names, servs, sids, srcs, dists = [], [], [], [], [], [], []
    name_cyc = {t: 0 for t in STORE_TYPES}

    for stype, dlo, dhi in layout:
        spec = STORE_TYPES[stype]
        d = float(rng.uniform(dlo, dhi))
        ang = float(rng.uniform(0, 2 * np.pi))
        pool_names = STORE_NAMES[stype]
        sname = pool_names[name_cyc[stype] % len(pool_names)]
        name_cyc[stype] += 1
        sid = len(stores)
        stores.append(dict(name=sname, type=stype, x=d * np.cos(ang),
                           y=d * np.sin(ang), dist_km=d,
                           marker=spec['marker']))

        if spec['mix'] is None:                      # karinderya: dish table
            k = min(spec['n_items'], len(kar_df))
            take = rng.choice(len(kar_df), size=k, replace=False)
            for j in take:
                mats.append(kar_scaled[j]); servs.append(float(kar_serv[j]))
                names.append(str(kar_df.iloc[j]['product_name']))
                sids.append(sid); srcs.append('karinderya'); dists.append(d)
            continue

        mix = spec['mix']
        archs = list(mix.keys())
        probs = np.array([mix[a] for a in archs], dtype=float)
        probs = probs / probs.sum()
        for _ in range(spec['n_items']):
            a = archs[int(rng.choice(len(archs), p=probs))]
            cand = arch_idx.get(a)
            if cand is None or cand.size == 0:
                cand = np.arange(len(off_df))
            j = int(rng.choice(cand))
            mats.append(off_matrix[j].astype(np.float32))  # 100 g serving (B1)
            servs.append(100.0)
            nm = off_df.iloc[j].get('product_name', '')
            nm = str(nm).strip() if pd.notna(nm) and str(nm).strip() else f'(unnamed #{j})'
            names.append(nm[:60])
            sids.append(sid); srcs.append('OFF'); dists.append(d)

    return dict(
        stores=stores,
        item_matrix=np.asarray(mats, dtype=np.float32),
        item_name=np.asarray(names, dtype=object),
        item_serving=np.asarray(servs, dtype=np.float32),
        item_store=np.asarray(sids, dtype=int),
        item_src=np.asarray(srcs, dtype=object),
        item_dist=np.asarray(dists, dtype=np.float32),
    )


def radius_item_indices(world: dict, radius_km: float) -> np.ndarray:
    return np.nonzero(world['item_dist'] <= radius_km)[0]


def pool_regime(n_compliant: int) -> tuple[str, str]:
    """(regime, blurb) from the compliant count — mirrors the thesis story."""
    if n_compliant >= 25:
        return ('dense', 'Dense pool: exhaustive filtering reaches the risk '
                         'floor; directed proposal is not expected to help.')
    if n_compliant >= 8:
        return ('mid', 'Mid-density pool: filtering still suffices, with '
                       'fewer compliant options.')
    return ('sparse', 'Sparse pool: few compliant options. This is the regime '
                      'where future work 3 predicts directed proposal could '
                      'outperform filtering.')


# ───────────────────────────────────────────────────────────────────────────
# 4. MAP FIGURE  (matplotlib, dark theme to match demo_app)
# ───────────────────────────────────────────────────────────────────────────

TYPE_COLORS = {
    'sari-sari': '#f39c12', 'karinderya': '#2ecc71', 'bakery': '#e07be0',
    'fruit stand': '#5dade2', 'grocery': '#e74c3c',
}


def map_figure(world: dict, radius_km: float, best_store: int | None = None,
               bg='#0d0f14', card='#16191f', grid='#2a2d35', text='#9ca3af'):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(card)
    ax.set_xlim(-5.3, 5.3); ax.set_ylim(-5.3, 5.3)
    ax.set_aspect('equal'); ax.axis('off')

    for km in range(1, 6):
        ax.add_patch(plt.Circle((0, 0), km, fill=False, color=grid,
                                lw=0.8, zorder=1))
        ax.text(0.08, km - 0.12, f'{km} km', color=text, fontsize=7, zorder=1)
    ax.add_patch(plt.Circle((0, 0), radius_km, fill=True, color='#3b82f6',
                            alpha=0.10, zorder=2))
    ax.add_patch(plt.Circle((0, 0), radius_km, fill=False, color='#3b82f6',
                            lw=1.4, ls='--', zorder=3))

    for i, s in enumerate(world['stores']):
        inside = s['dist_km'] <= radius_km
        col = TYPE_COLORS.get(s['type'], '#9ca3af')
        ax.scatter([s['x']], [s['y']], marker=s['marker'],
                   s=120 if inside else 55,
                   c=col if inside else '#4b5563',
                   edgecolors=bg, linewidths=1.2, zorder=5)
        if inside:
            ax.annotate(s['name'], (s['x'], s['y']),
                        textcoords='offset points', xytext=(0, 9),
                        ha='center', fontsize=7.5, color='#e5e7eb', zorder=6)
        if best_store is not None and i == best_store:
            ax.add_patch(plt.Circle((s['x'], s['y']), 0.30, fill=False,
                                    color='#2ecc71', lw=2.2, zorder=7))
            ax.plot([0, s['x']], [0, s['y']], color='#2ecc71', lw=1.2,
                    ls=':', zorder=4)

    ax.scatter([0], [0], marker='*', s=260, c='#3b82f6',
               edgecolors='white', linewidths=0.8, zorder=8)
    ax.text(0, -0.38, 'you', color='#93c5fd', fontsize=8.5,
            ha='center', zorder=8)

    handles = []
    from matplotlib.lines import Line2D
    for t, spec in STORE_TYPES.items():
        handles.append(Line2D([0], [0], marker=spec['marker'], ls='',
                              markersize=7, markerfacecolor=TYPE_COLORS[t],
                              markeredgecolor=bg, label=t))
    ax.legend(handles=handles, loc='lower left', fontsize=7.5,
              facecolor=card, edgecolor=grid, labelcolor=text)
    fig.tight_layout()
    return fig
