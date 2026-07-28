"""
recommender/train_policy.py — train the target policy against the FROZEN student.
================================================================================
P2  separate training contexts (new seed, new cache); the eval 500 stay held out.
    Trains on the COMPLIANT regime only (R5) == not-already-breached contexts.
P4  loss = risk + lam * softworst_gap + mu * limit_violation   (all RELATIVE)
      risk           : student expected ordinal class E[c] of the proposed target
      softworst_gap  : log-sum-exp over C2 remaining relative deficits (tracks the
                       LARGEST gap -> matches the stated "fill the worst gap" objective)
      limit_violation: summed relative overshoot past each limit UL
    Defaults lam=1.0, mu=5.0 (cap violations hurt more); --grid sweeps {0.5,1,2}x{2,5,10}.

The student is frozen; only the policy head trains. Nothing outside recommender/.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

from warning_teacher import (
    NUTRIENTS, LIMIT_NUTRIENTS, _log_totals, _pdri_pair,
)
from nutricontext_model import MAX_LOG_LEN, N_NUTRIENTS
from off_loader import load_off
from recommender.ranker import (
    load_frozen_student, GAP_NUTRIENTS, NUT_IDX, CHOL_CEILING, _limit_ceilings,
)
from recommender.policy import TargetPolicy
from recommender.contexts import generate_reco_contexts, save_contexts, load_contexts

HERE = Path(__file__).resolve().parent
BETA = 10.0   # log-sum-exp sharpness for soft-worst gap


def _already_breached(consumed, eff) -> bool:
    return any(c > ul for _, c, ul in _limit_ceilings(consumed, eff))


def build_tensors(contexts, device):
    """Pack compliant contexts into training tensors."""
    keep = []
    for ctx in contexts:
        consumed = _log_totals(ctx['log_foods'])
        if _already_breached(consumed, ctx['eff_pdri']):
            continue
        keep.append((ctx, consumed))
    B = len(keep)
    L = MAX_LOG_LEN
    log = np.zeros((B, L, N_NUTRIENTS), np.float32)
    mask = np.zeros((B, L), bool)
    pcat = np.zeros((B, 4), np.int64)
    pcon = np.zeros((B, 5), np.float32)
    consumed_t = np.zeros((B, N_NUTRIENTS), np.float32)
    gap_tgt = np.zeros((B, N_NUTRIENTS), np.float32)   # C2 daily targets, else 0
    ul_lim = np.zeros((B, N_NUTRIENTS), np.float32)    # limit ULs, else 0

    gap_idx = [NUT_IDX[n] for n in GAP_NUTRIENTS]
    lim_idx = [NUT_IDX[n] for n in LIMIT_NUTRIENTS]
    for b, (ctx, consumed) in enumerate(keep):
        la = ctx['log_arr']
        K = min(len(la), L)
        if K > 0:
            log[b, :K] = la[:K]
            mask[b, :K] = True
        pcat[b] = ctx['persona_cat_idx']
        pcon[b] = ctx['persona_cont']
        eff = ctx['eff_pdri']
        for n in NUTRIENTS:
            consumed_t[b, NUT_IDX[n]] = consumed.get(n, 0.0)
        for j in gap_idx:
            tgt, _ = _pdri_pair(eff, NUTRIENTS[j])
            gap_tgt[b, j] = tgt if tgt > 0 else 0.0
        for j in lim_idx:
            if NUTRIENTS[j] == 'cholesterol_mg':
                continue      # P8: flag-only in teacher -> no hard cap in the loss
            _, ul = _pdri_pair(eff, NUTRIENTS[j])
            ul_lim[b, j] = ul if ul and ul > 0 else 0.0

    t = lambda a: torch.from_numpy(a).to(device)
    return dict(
        log=t(log), mask=t(mask), pcat=t(pcat), pcon=t(pcon),
        consumed=t(consumed_t), gap_tgt=t(gap_tgt), ul_lim=t(ul_lim), B=B,
    )


def loss_terms(student, policy, td, idx):
    """Return (risk, softworst_gap, limit_violation) means over a minibatch idx."""
    log, mask = td['log'][idx], td['mask'][idx]
    pcat, pcon = td['pcat'][idx], td['pcon'][idx]
    consumed, gap_tgt, ul_lim = td['consumed'][idx], td['gap_tgt'][idx], td['ul_lim'][idx]

    prop = policy(log, mask, pcat, pcon)                 # (b, 19) >= 0
    _, ord_logp = student(log, mask, prop, pcat, pcon)
    cvals = torch.arange(ord_logp.size(-1), device=ord_logp.device, dtype=torch.float32)
    risk = (ord_logp.exp() * cvals).sum(-1)              # (b,) expected class

    total = consumed + prop
    # soft-worst remaining gap over C2 nutrients (relative)
    valid_g = gap_tgt > 0
    rel_gap = torch.relu((gap_tgt - total) / gap_tgt.clamp(min=1e-6))
    masked = torch.where(valid_g, BETA * rel_gap, torch.full_like(rel_gap, -1e9))
    softworst = torch.logsumexp(masked, dim=1) / BETA    # (b,) ~ max remaining deficit
    # limit overshoot (relative), summed over limit nutrients
    valid_l = ul_lim > 0
    over = torch.relu((total - ul_lim) / ul_lim.clamp(min=1e-6)) * valid_l
    limit_viol = over.sum(dim=1)                         # (b,)
    return risk.mean(), softworst.mean(), limit_viol.mean()


def train(off_path, ckpt, n=4000, seed=1, epochs=40, batch=256,
          lam=1.0, mu=5.0, cache=None, save_path=None, device='cpu', verbose=True):
    cache = cache or str(HERE / 'reco_train_contexts_v2.npz')
    save_path = save_path or str(HERE / 'policy_v2.pt')

    if Path(cache).exists():
        contexts = load_contexts(cache)
    else:
        df = load_off(off_path)
        pool = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32), nan=0.0)  # P7: missing=0
        foods = df[NUTRIENTS].to_dict('records')
        contexts = generate_reco_contexts(foods, pool, n=n, seed=seed)
        save_contexts(cache, contexts)
    student = load_frozen_student(ckpt, device=device)
    td = build_tensors(contexts, device)
    if verbose:
        print(f"[policy] compliant training contexts: {td['B']} / {len(contexts)}")

    policy = TargetPolicy(student).to(device)
    opt = torch.optim.Adam(policy.trainable_parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    B = td['B']
    for ep in range(epochs):
        perm = rng.permutation(B)
        tot = 0.0
        for s in range(0, B, batch):
            idx = torch.as_tensor(perm[s:s + batch], device=device)
            risk, gap, viol = loss_terms(student, policy, td, idx)
            loss = risk + lam * gap + mu * viol
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(idx)
        if verbose and (ep + 1) % 10 == 0:
            with torch.no_grad():
                r, g, v = loss_terms(student, policy, td, torch.arange(B, device=device))
            print(f"[policy] ep {ep+1:3d}  loss {tot/B:.4f}  "
                  f"risk {float(r):.4f}  gap {float(g):.4f}  viol {float(v):.4f}")

    torch.save({'head_state': policy.head.state_dict(),
                'hparams': {'lam': lam, 'mu': mu, 'pool': student.pool}}, save_path)
    if verbose:
        print(f"[policy] saved -> {save_path}")
    return save_path


def main():
    ap = argparse.ArgumentParser(description="Train the target policy (frozen student).")
    ap.add_argument('--off', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=4000, help="training contexts (fresh cache only)")
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--mu', type=float, default=5.0)
    ap.add_argument('--grid', action='store_true', help="sweep lam{0.5,1,2} x mu{2,5,10}")
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    if a.grid:
        for lam in (0.5, 1.0, 2.0):
            for mu in (2.0, 5.0, 10.0):
                sp = str(HERE / f'policy_v2_l{lam}_m{mu}.pt')
                print(f"\n=== grid lam={lam} mu={mu} ===")
                train(a.off, a.ckpt, n=a.n, seed=a.seed, epochs=a.epochs, batch=a.batch,
                      lam=lam, mu=mu, save_path=sp, device=a.device)
    else:
        train(a.off, a.ckpt, n=a.n, seed=a.seed, epochs=a.epochs, batch=a.batch,
              lam=a.lam, mu=a.mu, device=a.device)


if __name__ == '__main__':
    main()
