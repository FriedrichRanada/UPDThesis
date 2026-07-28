"""
recommender/contexts.py — held-out (log, persona) contexts for ranker eval.
==========================================================================
Mirrors the trainer's context resolution EXACTLY (same persona funnel, same
geometric log-size decay, same serving regimes) but additionally keeps, per
context, the resolved eff_pdri, the raw log_foods dicts, and the pool row index
of the sampled "pick" -- everything the teacher re-scoring needs. It touches no
training cache; contexts are written to their own .npz under recommender/.
"""
from __future__ import annotations
import numpy as np

from warning_teacher import NUTRIENTS
from nutricontext_model import MAX_LOG_LEN, N_NUTRIENTS
from train_nutricontext import (
    sample_persona_axes, encode_persona, _sample_serving, LIFE_STAGE_KEYS,
)
from pdri_reference import PDRI_PERSONAS, personalize_persona


def _v2(d: dict, key: str) -> float:
    v = d.get(key)
    return 0.0 if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def generate_reco_contexts(foods_100g: list[dict], pool_matrix: np.ndarray,
                           n: int, seed: int = 0,
                           max_log_k: int = MAX_LOG_LEN) -> list[dict]:
    """Draw n held-out contexts. Personas uniform over all 27 life stages."""
    rng = np.random.default_rng(seed)
    keys = LIFE_STAGE_KEYS
    n_p = len(keys)
    pool_size = len(foods_100g)

    k_range = np.arange(0, max_log_k + 1)
    k_probs = 0.75 ** k_range.astype(float)
    k_probs /= k_probs.sum()

    contexts: list[dict] = []
    for _ in range(n):
        pk = keys[rng.integers(0, n_p)]                       # uniform over 27
        cat, cont = sample_persona_axes(pk, rng)
        eff_pdri = personalize_persona(
            pk, weight_kg=cont['weight_kg'], height_cm=cont['height_cm'],
            age_yr=cont['age_yr'], pal=cont['pal'],
            goal=cat['bmi_goal'], bp=cat['bp'], dm=cat['dm'],
        )
        K = int(rng.choice(k_range, p=k_probs))
        log_foods: list[dict] = []
        if K > 0:
            for li in rng.integers(0, pool_size, size=K):
                log_foods.append(_sample_serving(foods_100g[int(li)], rng))
        if K > 0:
            log_arr = np.array([[_v2(f, n) for n in NUTRIENTS] for f in log_foods],
                               dtype=np.float32)
        else:
            log_arr = np.zeros((0, N_NUTRIENTS), dtype=np.float32)

        new_idx = int(rng.integers(0, pool_size))             # sampled "pick" origin
        cat_idx, cont_arr = encode_persona(cat, cont)
        contexts.append(dict(
            log_arr=log_arr, log_foods=log_foods, eff_pdri=eff_pdri,
            persona_cat_idx=cat_idx, persona_cont=cont_arr, new_idx=new_idx,
            persona_key=pk,
        ))
    return contexts


def save_contexts(path: str, contexts: list[dict]) -> None:
    np.savez(path, contexts=np.array(contexts, dtype=object))


def load_contexts(path: str) -> list[dict]:
    blob = np.load(path, allow_pickle=True)
    return list(blob['contexts'])
