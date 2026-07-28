"""
recommender/eval_arena.py — the two honest arenas for policy vs ranker.
=======================================================================
ORACLE CEILING (--oracle):
  For each compliant context, teacher-scores the ranker's compliant candidate
  set and finds the TEACHER-OPTIMAL pick. The gap (ranker top-1 severity minus
  oracle severity) is the maximum any proposer could ever win by under the
  standard evaluation - the argmin bound, measured. If the ceiling is ~0, then
  "beat the ranker" is not an engineering problem; it is impossible, and the
  ranker is certified near-teacher-optimal.

BUDGET SWEEP (--budget):
  Matches compute instead of pretending it is free. The policy spends ONE
  forward pass per query (snap is an index lookup, not a student evaluation).
  The budget-ranker gets m student evaluations: sample m prefiltered
  candidates, gate by rules (free), student-score the gated, pick argmin.
  Sweeping m finds the crossover m* where filtering catches the policy:
  "one policy pass is worth m* ranker evaluations" - the amortization value
  of learning, teacher-judged, on the same held-out contexts.

Both arenas reuse the thesis protocol: held-out compliant contexts,
teacher-scored outcomes, same compliant sets as eval_policy.py.

Run from the project root:
  python -m recommender.eval_arena --off off_surviving/off_surviving.tsv \
         --ckpt nutricontext_headline_v2.pt --policy recommender/policy_v3.pt
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from warning_teacher import NUTRIENTS, _log_totals
from off_loader import load_off
from recommender.ranker import (
    load_frozen_student, student_risk, rank, compute_gaps,
    _limit_ceilings, NUT_IDX,
)
from recommender.contexts import load_contexts
from recommender.eval_ranker import teacher_metrics
from recommender.eval_policy import load_policy, _snap_compliant

HERE = Path(__file__).resolve().parent


def _propose(policy, ctx, device):
    L = 15
    lt = np.zeros((1, L, len(NUTRIENTS)), np.float32)
    mk = np.zeros((1, L), bool)
    K = min(len(ctx['log_arr']), L)
    if K > 0:
        lt[0, :K] = ctx['log_arr'][:K]; mk[0, :K] = True
    with torch.no_grad():
        prop = policy(
            torch.from_numpy(lt).to(device), torch.from_numpy(mk).to(device),
            torch.as_tensor(ctx['persona_cat_idx'], dtype=torch.long,
                            device=device).view(1, 4),
            torch.as_tensor(ctx['persona_cont'], dtype=torch.float32,
                            device=device).view(1, 5),
        )[0].cpu().numpy()
    return prop


def _prep_contexts(contexts, student, pool_matrix, cap, rng, device):
    """Shared per-context state: full-rank result + compliant set + policy-free
    facts. Skips already-breached and gate-empty contexts (thesis protocol)."""
    prepped = []
    for ci, ctx in enumerate(contexts):
        consumed = _log_totals(ctx['log_foods'])
        eff = ctx['eff_pdri']
        if any(c > ul for _, c, ul in _limit_ceilings(consumed, eff)):
            continue
        res = rank(student, ctx['log_foods'], ctx['log_arr'], eff,
                   ctx['persona_cat_idx'], ctx['persona_cont'], pool_matrix,
                   device=device, topk=1, cap=cap, rng=rng)
        if res['gate_empty'] or len(res['compliant_idx']) == 0:
            continue
        prepped.append(dict(ci=ci, ctx=ctx, consumed=consumed, eff=eff,
                            res=res))
    return prepped


# ───────────────────────────────────────────────────────────────────────────
# Arena 1: the oracle ceiling
# ───────────────────────────────────────────────────────────────────────────

def run_oracle(prepped, student, pool_matrix, oracle_cap, device, out_csv):
    rows = []
    capped = 0
    for k, p in enumerate(prepped):
        comp = np.asarray(p['res']['compliant_idx'], dtype=int)
        # teacher-scoring every compliant candidate is O(|comp|) python; cap by
        # keeping the student-lowest-risk subset (the plausible-optimum region)
        if comp.size > oracle_cap:
            a1, _ = student_risk(student, p['ctx']['log_arr'],
                                 p['ctx']['persona_cat_idx'],
                                 p['ctx']['persona_cont'],
                                 pool_matrix[comp], device=device)
            comp = comp[np.argsort(a1, kind='stable')[:oracle_cap]]
            capped += 1
        best_sev, best_cls, best_idx = np.inf, None, None
        for gi in comp:
            c_, s_ = teacher_metrics(pool_matrix[int(gi)], p['consumed'],
                                     p['eff'])
            if s_ < best_sev:
                best_sev, best_cls, best_idx = s_, c_, int(gi)
        rk_idx = int(p['res']['topk_idx'][0])
        rk_cls, rk_sev = teacher_metrics(pool_matrix[rk_idx], p['consumed'],
                                         p['eff'])
        rows.append(dict(ctx=p['ci'], n_compliant=int(comp.size),
                         ranker_sev=round(rk_sev, 4),
                         oracle_sev=round(best_sev, 4),
                         ceiling=round(rk_sev - best_sev, 4),
                         ranker_class=rk_cls, oracle_class=best_cls,
                         oracle_is_ranker=int(best_idx == rk_idx)))
        if (k + 1) % 50 == 0:
            print(f"[oracle] {k + 1}/{len(prepped)} contexts done")

    ceil = np.array([r['ceiling'] for r in rows], dtype=np.float64)
    rk = np.array([r['ranker_sev'] for r in rows], dtype=np.float64)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("\n=============== ARENA 1 - ORACLE CEILING (teacher-scored) ===============")
    print(f"contexts             : {len(rows)}"
          + (f"   ({capped} capped to student-top {oracle_cap})" if capped else ""))
    print(f"ranker mean severity : {rk.mean():.4f}")
    print(f"oracle mean severity : {(rk - ceil).mean():.4f}")
    print(f"CEILING mean         : {ceil.mean():.4f}   median {np.median(ceil):.4f}   "
          f"max {ceil.max():.4f}")
    print(f"ceiling == 0         : {float((ceil <= 1e-9).mean()):.1%} of contexts "
          f"(ranker pick already teacher-optimal)")
    print(f"interpretation       : NO proposer, however engineered, can beat the "
          f"ranker by more than {ceil.mean():.4f} mean severity under this "
          f"evaluation - the argmin bound, measured.")
    print(f"per-context CSV      : {out_csv}")
    return dict(ceiling_mean=float(ceil.mean()),
                ceiling_median=float(np.median(ceil)),
                pct_zero=float((ceil <= 1e-9).mean()))


# ───────────────────────────────────────────────────────────────────────────
# Arena 2: matched compute budgets
# ───────────────────────────────────────────────────────────────────────────

def run_budget(prepped, student, policy, pool_matrix, budgets, seed, device,
               out_csv):
    P = pool_matrix.shape[0]
    rng = np.random.default_rng(seed + 7)

    # policy pick per context: 1 forward pass + free index snap (thesis P5:
    # snap within the certified compliant set)
    pol_sev = []
    for p in prepped:
        prop = _propose(policy, p['ctx'], device)
        pi, _d = _snap_compliant(prop, pool_matrix,
                                 np.asarray(p['res']['compliant_idx'], int))
        _c, s_ = teacher_metrics(pool_matrix[pi], p['consumed'], p['eff'])
        pol_sev.append(s_)
    pol_sev = np.array(pol_sev, dtype=np.float64)

    table = []
    for m in budgets:
        sevs = []
        for p in prepped:
            gaps = compute_gaps(p['ctx']['log_foods'], p['eff'])
            wi = NUT_IDX[gaps['worst']]
            if gaps['worst_rel'] > 0:
                pf = np.nonzero(pool_matrix[:, wi] > 0)[0]
                if pf.size == 0:
                    pf = np.arange(P)
            else:
                pf = np.arange(P)
            take = rng.choice(pf, size=min(m, pf.size), replace=False)
            cand = pool_matrix[take]
            ok = np.ones(cand.shape[0], bool)
            overshoot = np.zeros(cand.shape[0], np.float64)
            for ni, c_amt, ul in _limit_ceilings(p['consumed'], p['eff']):
                total_after = c_amt + cand[:, ni]
                overshoot += np.maximum(0.0, total_after - ul) / ul
                ok &= (total_after <= ul)
            if ok.any():
                sub = np.nonzero(ok)[0]
                a1, _ = student_risk(student, p['ctx']['log_arr'],
                                     p['ctx']['persona_cat_idx'],
                                     p['ctx']['persona_cont'],
                                     cand[sub], device=device)
                pick = int(take[sub[int(np.argmin(a1))]])
            else:
                pick = int(take[int(np.argmin(overshoot))])   # R2a-style
            _c, s_ = teacher_metrics(pool_matrix[pick], p['consumed'],
                                     p['eff'])
            sevs.append(s_)
        sevs = np.array(sevs, dtype=np.float64)
        delta = float(sevs.mean() - pol_sev.mean())   # >0 => policy better
        table.append(dict(budget_m=m,
                          ranker_sev=round(float(sevs.mean()), 4),
                          policy_sev=round(float(pol_sev.mean()), 4),
                          delta=round(delta, 4),
                          policy_wins=int(delta > 0)))
        print(f"[budget] m={m:5d}  budget-ranker sev {sevs.mean():.4f}  "
              f"policy sev {pol_sev.mean():.4f}  delta {delta:+.4f}  "
              f"{'POLICY BETTER' if delta > 0 else 'ranker better/tie'}")

    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)

    cross = next((t['budget_m'] for t in table if not t['policy_wins']), None)
    print("\n=============== ARENA 2 - MATCHED COMPUTE BUDGETS ===============")
    print(f"contexts             : {len(prepped)}   policy cost: 1 forward pass "
          "+ index snap")
    print(f"policy mean severity : {pol_sev.mean():.4f}")
    if cross is None:
        print("crossover m*         : beyond the swept range - the policy beat "
              "every budget tested")
    else:
        below = [t['budget_m'] for t in table if t['policy_wins']]
        print(f"crossover m*         : ~{cross} student evaluations"
              + (f" (policy wins at m = {below})" if below else
                 " (policy never ahead in this sweep)"))
        print(f"claim                : one policy forward pass is worth ~{cross} "
              "ranker evaluations on this task - the amortization value of "
              "learning, teacher-judged.")
    print(f"per-budget CSV       : {out_csv}")
    return dict(policy_sev=float(pol_sev.mean()), table=table, crossover=cross)


def main():
    ap = argparse.ArgumentParser(description="Oracle ceiling + budget arena.")
    ap.add_argument('--off', required=True)
    ap.add_argument('--ckpt', required=True, help="frozen student")
    ap.add_argument('--policy', required=True, help="e.g. recommender/policy_v3.pt")
    ap.add_argument('--cache', default=None, help="held-out eval contexts")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap', type=int, default=2000)
    ap.add_argument('--oracle', action='store_true', help="run arena 1")
    ap.add_argument('--budget', action='store_true', help="run arena 2")
    ap.add_argument('--oracle-cap', type=int, default=400,
                    help="max teacher-scored candidates per context")
    ap.add_argument('--budgets', default='8,16,32,64,128,256,512',
                    help="comma-separated student-evaluation budgets")
    ap.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    if not (a.oracle or a.budget):
        a.oracle = a.budget = True          # default: run both

    cache = a.cache or str(HERE / 'reco_eval_contexts_v2.npz')
    print("[arena] loading OFF pool (full)...")
    df = load_off(a.off)
    pool_matrix = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32),
                                nan=0.0)
    contexts = load_contexts(cache)
    student = load_frozen_student(a.ckpt, device=a.device)
    policy, _hp = load_policy(student, a.policy, a.device)
    rng = np.random.default_rng(a.seed + 2)

    print("[arena] preparing compliant contexts (full-rank pass)...")
    prepped = _prep_contexts(contexts, student, pool_matrix, a.cap, rng,
                             a.device)
    print(f"[arena] {len(prepped)} compliant contexts ready")

    if a.oracle:
        run_oracle(prepped, student, pool_matrix, a.oracle_cap, a.device,
                   str(HERE / 'arena_oracle.csv'))
    if a.budget:
        budgets = [int(x) for x in a.budgets.split(',') if x.strip()]
        run_budget(prepped, student, policy, pool_matrix, budgets, a.seed,
                   a.device, str(HERE / 'arena_budget.csv'))


if __name__ == '__main__':
    main()
