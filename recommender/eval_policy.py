"""
recommender/eval_policy.py — does PROPOSING beat FILTERING?
=========================================================
On the held-out COMPLIANT contexts (not-already-breached), compare the policy's
realized recommendation against the ranker's own top-1 (P1, the bar that matters)
plus pick/random/median for continuity. Everything teacher-scored (G).

Realization (P5): the policy proposes a 19-d target; we snap to the NEAREST food
WITHIN the ranker's compliant candidate set (log1p space, E-a), so the realized
food is always gate-legal and policy-vs-ranker is pure quality on the same set.

P6a diagnostic: mean proposal->snap distance (log1p space). Small => the policy
learned the food manifold; large => it proposed fantasy and the snap did the work.
Either way it's reportable, and it's the answer to "real food or dreaming?".

Guardrail: if the policy does not beat ranker top-1, the honest result is
"filtering suffices; proposal adds nothing at this pool size" — reported, not buried.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from warning_teacher import NUTRIENTS, _log_totals
from off_loader import load_off
from recommender.ranker import load_frozen_student, student_risk, rank, _limit_ceilings
from recommender.policy import TargetPolicy
from recommender.contexts import load_contexts
from recommender.eval_ranker import teacher_metrics

HERE = Path(__file__).resolve().parent


def load_policy(student, path, device):
    ckpt = torch.load(path, map_location=device)
    pol = TargetPolicy(student).to(device)
    pol.head.load_state_dict(ckpt['head_state'])
    pol.eval()
    return pol, ckpt.get('hparams', {})


def _snap_compliant(prop_vec, pool_matrix, compliant_idx):
    """Nearest compliant food to the proposal in log1p space (E-a). Returns
    (pool_idx, log1p_distance)."""
    cand = np.nan_to_num(pool_matrix[compliant_idx], nan=0.0)
    cn = np.log1p(np.clip(cand, 0, None)).astype(np.float32)
    pn = np.log1p(np.clip(prop_vec, 0, None)).astype(np.float32)
    d = np.linalg.norm(cn - pn[None, :], axis=1)
    j = int(np.argmin(d))
    return int(compliant_idx[j]), float(d[j])


def run_eval(off_path, ckpt, policy_path, seed=0, cache=None, out_csv=None,
             cap=2000, median_sample=256, device='cpu'):
    cache = cache or str(HERE / 'reco_eval_contexts_v2.npz')
    out_csv = out_csv or str(HERE / 'reco_policy_eval.csv')

    df = load_off(off_path)
    pool_matrix = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32), nan=0.0)  # P7: missing=0 (matches distillation)
    P = pool_matrix.shape[0]
    contexts = load_contexts(cache)

    student = load_frozen_student(ckpt, device=device)
    policy, hp = load_policy(student, policy_path, device)
    rng = np.random.default_rng(seed + 2)

    rows, skipped = [], 0
    props = []
    for ci, ctx in enumerate(contexts):
        consumed = _log_totals(ctx['log_foods'])
        eff = ctx['eff_pdri']
        if any(c > ul for _, c, ul in _limit_ceilings(consumed, eff)):
            skipped += 1                                  # already-breached -> R2a domain
            continue

        res = rank(student, ctx['log_foods'], ctx['log_arr'], eff,
                   ctx['persona_cat_idx'], ctx['persona_cont'], pool_matrix,
                   device=device, topk=5, cap=cap, rng=rng)
        if res['gate_empty'] or len(res['compliant_idx']) == 0:
            skipped += 1
            continue
        ranker_idx = int(res['topk_idx'][0])

        # policy proposes -> snap within the SAME compliant set
        with torch.no_grad():
            L = 15
            lt = np.zeros((1, L, len(NUTRIENTS)), np.float32)
            mk = np.zeros((1, L), bool)
            K = min(len(ctx['log_arr']), L)
            if K > 0:
                lt[0, :K] = ctx['log_arr'][:K]; mk[0, :K] = True
            prop = policy(
                torch.from_numpy(lt).to(device), torch.from_numpy(mk).to(device),
                torch.as_tensor(ctx['persona_cat_idx'], dtype=torch.long, device=device).view(1, 4),
                torch.as_tensor(ctx['persona_cont'], dtype=torch.float32, device=device).view(1, 5),
            )[0].cpu().numpy()
        policy_idx, snap_d = _snap_compliant(prop, pool_matrix, res['compliant_idx'])
        props.append(prop)

        # baselines
        rand_idx = int(rng.integers(0, P))
        samp_idx = int(ctx['new_idx'])
        med_pool = rng.choice(P, size=min(median_sample, P), replace=False)
        a1m, _ = student_risk(student, ctx['log_arr'], ctx['persona_cat_idx'],
                              ctx['persona_cont'], pool_matrix[med_pool], device=device)
        med_idx = int(med_pool[np.argsort(a1m, kind='stable')[len(a1m) // 2]])

        oc, os_ = teacher_metrics(pool_matrix[policy_idx], consumed, eff)   # policy
        kc, ks = teacher_metrics(pool_matrix[ranker_idx], consumed, eff)    # ranker top-1
        pc, ps = teacher_metrics(pool_matrix[samp_idx],  consumed, eff)     # pick
        nc, ns = teacher_metrics(pool_matrix[rand_idx],  consumed, eff)     # random
        mc, ms = teacher_metrics(pool_matrix[med_idx],   consumed, eff)     # median

        rows.append(dict(
            ctx=ci, persona=ctx['persona_key'], log_len=len(ctx['log_foods']),
            worst_nutrient=res['worst_nutrient'], snap_dist=round(snap_d, 4),
            same_as_ranker=int(policy_idx == ranker_idx),
            policy_class=oc, policy_sev=round(os_, 3),
            ranker_class=kc, ranker_sev=round(ks, 3),
            pick_class=pc, pick_sev=round(ps, 3),
            rand_class=nc, rand_sev=round(ns, 3),
            med_class=mc, med_sev=round(ms, 3),
        ))
        if (len(rows)) % 100 == 0:
            print(f"[policy-eval]  {len(rows)} compliant contexts scored")

    a = {k: np.array([r[k] for r in rows], dtype=np.float64)
         for k in ('policy_class', 'policy_sev', 'ranker_class', 'ranker_sev',
                   'pick_class', 'pick_sev', 'rand_class', 'rand_sev',
                   'med_class', 'med_sev', 'snap_dist', 'same_as_ranker')}
    n = len(rows)

    def d(base):  # reduction = baseline - policy (positive => policy better)
        return (float((a[f'{base}_class'] - a['policy_class']).mean()),
                float((a[f'{base}_sev'] - a['policy_sev']).mean()))

    dk_c, dk_s = d('ranker')      # THE bar
    dp_c, dp_s = d('pick')
    dr_c, dr_s = d('rand')
    dm_c, dm_s = d('med')

    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    beats = a['ranker_sev'] > a['policy_sev']

    # ── D diagnostics ─────────────────────────────────────────────────────
    props_arr = np.asarray(props, dtype=np.float64)            # (n, 19)
    prop_std = float(props_arr.std(axis=0).mean())             # cross-context spread
    prop_mag = float(np.linalg.norm(props_arr, axis=1).mean())  # mean proposal size
    # reference scale: mean nearest-neighbour log1p distance among random real foods
    ref_idx = rng.choice(P, size=min(500, P), replace=False)
    ref = np.log1p(np.clip(np.nan_to_num(pool_matrix[ref_idx]), 0, None)).astype(np.float32)
    dm = np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=2)
    np.fill_diagonal(dm, np.inf)
    ref_nn = float(dm.min(axis=1).mean())

    print("\n============ POLICY EVAL (teacher-scored, compliant only) ============")
    print(f"compliant contexts   : {n}   (skipped already-breached: {skipped})")
    print(f"lam/mu               : {hp.get('lam')}/{hp.get('mu')}")
    print(f"mean policy class    : {a['policy_class'].mean():.3f}   severity {a['policy_sev'].mean():.3f}")
    print(f"mean ranker class    : {a['ranker_class'].mean():.3f}   severity {a['ranker_sev'].mean():.3f}")
    print(f"proposal->snap dist  : {a['snap_dist'].mean():.3f}  (log1p L2; ref food-food NN {ref_nn:.3f})")
    print(f"proposal collapse    : cross-ctx std {prop_std:.4f}  mean magnitude {prop_mag:.3f}  "
          f"(std~0 => collapsed/constant proposal)")
    print(f"policy == ranker pick: {a['same_as_ranker'].mean():.1%}")
    print("reduction = baseline - policy (positive => policy better):")
    print(f"   vs RANKER top-1   : class {dk_c:+.3f}   severity {dk_s:+.3f}   "
          f"[policy beats ranker on {beats.mean():.1%} of contexts]")
    print(f"   vs sampled pick   : class {dp_c:+.3f}   severity {dp_s:+.3f}")
    print(f"   vs random         : class {dr_c:+.3f}   severity {dr_s:+.3f}")
    print(f"   vs median-risk    : class {dm_c:+.3f}   severity {dm_s:+.3f}")
    verdict = ("PROPOSAL BEATS FILTERING" if dk_s > 0.05 else
               "FILTERING SUFFICES — proposal adds nothing at this pool size"
               if dk_s >= -0.05 else "PROPOSAL LOSES to filtering")
    print(f"VERDICT              : {verdict}  (sev delta vs ranker {dk_s:+.3f})")
    print(f"per-context CSV      : {out_csv}")
    print("======================================================================")
    return dict(n=n, dsev_vs_ranker=dk_s, dclass_vs_ranker=dk_c,
                snap_dist=float(a['snap_dist'].mean()), verdict=verdict)


def main():
    ap = argparse.ArgumentParser(description="Evaluate the policy vs the ranker.")
    ap.add_argument('--off', required=True)
    ap.add_argument('--ckpt', required=True, help="frozen student")
    ap.add_argument('--policy', required=True, help="trained policy, e.g. policy_v2.pt")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default=None, help="held-out contexts (default: eval cache)")
    ap.add_argument('--out', dest='out_csv', default=None)
    ap.add_argument('--cap', type=int, default=2000)
    ap.add_argument('--median-sample', type=int, default=256)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    run_eval(a.off, a.ckpt, a.policy, seed=a.seed, cache=a.cache, out_csv=a.out_csv,
             cap=a.cap, median_sample=a.median_sample, device=a.device)


if __name__ == '__main__':
    main()
