"""
recommender/eval_ranker.py — evaluate the ranker, teacher-scored.
================================================================
Policy of honesty (flag G): the ranker chooses using the *student*; every number
reported here is re-scored with the *teacher* (warning_teacher.score_food), so the
student never grades its own homework. We report, over held-out contexts, the mean
teacher-risk REDUCTION of the recommendation vs three baselines:
    (1) sampled pick  -- the context's drawn new_food, re-scaled to 100 g (stand-in
                         for a real user pick; we have no real logs -- stated openly)
    (2) random food   -- a random pool food @100 g
    (3) median-risk   -- the median-a1 food among a random candidate sample @100 g
Both a HARD-CLASS delta (teacher ordinal 0-3) and a SEVERITY-POINTS delta are given.
We also report the GATE-EMPTY RATE: how often the hard gate finds no compliant food
(i.e. already-over-budget days where the R2a honest-fallback path fires) -- itself a
result worth a slide.

Circularity caveat for the panel: the teacher is ground truth, the student
approximates it, the ranker optimizes the student. So this measures "does routing
through the student pick teacher-better foods than the baselines" -- a proxy target,
scored by the proxy's own teacher. State it out loud.

Nothing outside recommender/ is written. Existing .npz/.pt/.csv caches are untouched.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np

from warning_teacher import NUTRIENTS, _log_totals, score_food, _severity_points
from off_loader import load_off
from recommender.ranker import load_frozen_student, student_risk, rank, _limit_ceilings
from recommender.contexts import (
    generate_reco_contexts, save_contexts, load_contexts,
)

HERE = Path(__file__).resolve().parent


def _food_dict(row: np.ndarray) -> dict:
    return {NUTRIENTS[j]: float(row[j]) for j in range(len(NUTRIENTS))}


def teacher_metrics(row: np.ndarray, consumed: dict, eff_pdri: dict) -> tuple[int, float]:
    """Teacher hard class (0-3) and severity points for a food@100g in context."""
    food = _food_dict(row)
    res = score_food(food, consumed, eff_pdri)
    sev = _severity_points(res['fit_scores'], food, consumed, eff_pdri)
    return int(res['class_idx']), float(sev)


def run_eval(off_path: str, ckpt: str, n: int = 500, seed: int = 0,
             cache: str | None = None, out_csv: str | None = None,
             topk: int = 5, cap: int = 2000, median_sample: int = 256,
             device: str = 'cpu') -> dict:
    cache = cache or str(HERE / 'reco_eval_contexts_v2.npz')
    out_csv = out_csv or str(HERE / 'reco_ranker_eval.csv')

    df = load_off(off_path)
    pool_matrix = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32), nan=0.0)  # P7: missing=0 (matches distillation)
    foods_100g = df[NUTRIENTS].to_dict('records')
    P = pool_matrix.shape[0]
    print(f"[reco] pool: {P:,} foods")

    if Path(cache).exists():
        contexts = load_contexts(cache)
        print(f"[reco] loaded {len(contexts)} cached contexts from {cache}")
    else:
        contexts = generate_reco_contexts(foods_100g, pool_matrix, n=n, seed=seed)
        save_contexts(cache, contexts)
        print(f"[reco] built {len(contexts)} contexts -> {cache}")

    model = load_frozen_student(ckpt, device=device)
    rng = np.random.default_rng(seed + 1)

    rows = []
    gate_empty = 0
    for ci, ctx in enumerate(contexts):
        consumed = _log_totals(ctx['log_foods'])
        eff = ctx['eff_pdri']

        res = rank(model, ctx['log_foods'], ctx['log_arr'], eff,
                   ctx['persona_cat_idx'], ctx['persona_cont'], pool_matrix,
                   device=device, topk=topk, cap=cap, rng=rng)
        gate_empty += int(res['gate_empty'])
        rec_idx = int(res['topk_idx'][0])

        # baselines
        rand_idx = int(rng.integers(0, P))
        samp_idx = int(ctx['new_idx'])
        med_pool = rng.choice(P, size=min(median_sample, P), replace=False)
        a1_med, _ = student_risk(model, ctx['log_arr'], ctx['persona_cat_idx'],
                                 ctx['persona_cont'], pool_matrix[med_pool], device=device)
        med_idx = int(med_pool[np.argsort(a1_med, kind='stable')[len(a1_med) // 2]])

        # already-breached: the log is over a cap BEFORE any recommendation, so
        # no non-negative food can satisfy the gate. (already_breached => gate_empty
        # necessarily; the two fallback reasons are disjoint given this.)
        already = int(any(c > ul for _, c, ul in _limit_ceilings(consumed, eff)))

        rc, rs = teacher_metrics(pool_matrix[rec_idx],  consumed, eff)   # recommendation
        pc, ps = teacher_metrics(pool_matrix[samp_idx], consumed, eff)   # sampled pick
        nc, ns = teacher_metrics(pool_matrix[rand_idx], consumed, eff)   # random
        mc, ms = teacher_metrics(pool_matrix[med_idx],  consumed, eff)   # median-risk

        rows.append(dict(
            ctx=ci, persona=ctx['persona_key'], log_len=len(ctx['log_foods']),
            worst_nutrient=res['worst_nutrient'], worst_rel=round(res['worst_rel'], 4),
            n_scored=res['n_scored'], n_compliant=res['n_compliant'],
            gate_empty=int(res['gate_empty']), already_breached=already,
            rec_a1=round(float(res['topk_a1'][0]), 4),
            rec_class=rc, rec_sev=round(rs, 3),
            pick_class=pc, pick_sev=round(ps, 3),
            rand_class=nc, rand_sev=round(ns, 3),
            med_class=mc, med_sev=round(ms, 3),
        ))
        if (ci + 1) % 100 == 0:
            print(f"[reco]  {ci + 1}/{len(contexts)} contexts")

    # ── aggregate. reduction = baseline - recommendation (positive => risk cut) ──
    arr = {k: np.array([r[k] for r in rows], dtype=np.float64)
           for k in ('rec_class', 'rec_sev', 'pick_class', 'pick_sev',
                     'rand_class', 'rand_sev', 'med_class', 'med_sev',
                     'gate_empty', 'already_breached')}
    N = len(rows)
    compliant = arr['gate_empty'] == 0                       # winnable days
    fallback  = ~compliant
    already   = arr['already_breached'] == 1                 # unsatisfiable-by-construction
    would     = fallback & ~already                          # gate correctly excluded cap-busters

    def deltas(mask):
        m = mask
        if m.sum() == 0:
            return {b: float('nan') for b in
                    ('dclass_pick', 'dclass_random', 'dclass_median',
                     'dsev_pick', 'dsev_random', 'dsev_median',
                     'mean_rec_class', 'mean_rec_sev')}
        return {
            'dclass_pick':   float((arr['pick_class'][m] - arr['rec_class'][m]).mean()),
            'dclass_random': float((arr['rand_class'][m] - arr['rec_class'][m]).mean()),
            'dclass_median': float((arr['med_class'][m]  - arr['rec_class'][m]).mean()),
            'dsev_pick':     float((arr['pick_sev'][m]  - arr['rec_sev'][m]).mean()),
            'dsev_random':   float((arr['rand_sev'][m]  - arr['rec_sev'][m]).mean()),
            'dsev_median':   float((arr['med_sev'][m]   - arr['rec_sev'][m]).mean()),
            'mean_rec_class': float(arr['rec_class'][m].mean()),
            'mean_rec_sev':   float(arr['rec_sev'][m].mean()),
        }

    summary = {
        'n_contexts': N,
        'gate_empty_rate':      float(fallback.mean()),
        'compliant_rate':       float(compliant.mean()),
        'already_breached_rate': float(already.mean()),   # epidemiology slide
        'would_breach_rate':    float(would.mean()),
        'blended': deltas(np.ones(N, bool)),
        'compliant': deltas(compliant),                   # THE load-bearing result
        'fallback': deltas(fallback),
    }

    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _seg(title, d, n):
        print(f"\n  [{title}]  n={n}")
        if n == 0:
            print("     (no contexts in this segment)")
            return
        print(f"     mean rec  class {d['mean_rec_class']:.3f} | severity {d['mean_rec_sev']:.3f}")
        print(f"     d-class   pick {d['dclass_pick']:+.3f}  random {d['dclass_random']:+.3f}  "
              f"median {d['dclass_median']:+.3f}")
        print(f"     d-sev     pick {d['dsev_pick']:+.3f}  random {d['dsev_random']:+.3f}  "
              f"median {d['dsev_median']:+.3f}")

    print("\n============== RANKER EVAL (teacher-scored, segmented) ==============")
    print(f"contexts            : {N}")
    print(f"compliant (winnable): {summary['compliant_rate']:.1%}   "
          f"fallback: {summary['gate_empty_rate']:.1%}")
    print(f"  fallback split    : already-breached {summary['already_breached_rate']:.1%}  "
          f"(over a cap on arrival — no food can help) | "
          f"would-breach {summary['would_breach_rate']:.1%}  (gate excluded cap-busters)")
    print("reduction = baseline - recommendation (higher = better):")
    _seg("COMPLIANT PATH — the result", summary['compliant'], int(compliant.sum()))
    _seg("FALLBACK PATH — least-harm on lost days", summary['fallback'], int(fallback.sum()))
    _seg("BLENDED (diluted; for reference only)", summary['blended'], N)
    print(f"\nper-context CSV     : {out_csv}")
    print("====================================================================")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Evaluate the frozen-student ranker.")
    ap.add_argument('--off', required=True, help="OFF pool, e.g. off_surviving.tsv")
    ap.add_argument('--ckpt', required=True, help="frozen student, e.g. nutricontext_headline_v2.pt")
    ap.add_argument('--n', type=int, default=500, help="held-out contexts (fresh cache only)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--out', dest='out_csv', default=None)
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--cap', type=int, default=2000, help="max candidates scored per context")
    ap.add_argument('--median-sample', type=int, default=256)
    ap.add_argument('--device', default='cuda' if _cuda() else 'cpu')
    a = ap.parse_args()
    run_eval(a.off, a.ckpt, n=a.n, seed=a.seed, cache=a.cache, out_csv=a.out_csv,
             topk=a.topk, cap=a.cap, median_sample=a.median_sample, device=a.device)


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == '__main__':
    main()
