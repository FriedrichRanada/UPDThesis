"""
recommender/train_policy_v3.py — manifold-anchored policy (commitment + STE).
=============================================================================
Fixes the v2 policy's 4.7x off-manifold pathology at its source: the v2 loss
never mentioned the food manifold, so gradient descent found minima of the
risk surface that no purchasable food occupies. v3 makes the manifold part of
the objective, VQ-VAE style:

  1. CODEBOOK   a fixed subsample of real OFF foods (log1p space).
  2. SNAP       each proposal is quantized to its nearest codebook food.
  3. STE        the task loss (risk + gap + limit) is computed on the SNAPPED
                food, with straight-through gradients to the proposal — the
                policy optimizes the deployed pipeline, not a fantasy point.
  4. COMMIT     beta_c * ||log1p(prop) - log1p(snap)||^2 pulls proposals onto
                the manifold directly.

Metric: mean proposal->snap distance divided by the mean food-to-food
nearest-neighbour distance in the same space. v2 sits at ~4.7x; success is
this ratio approaching ~1x. Reported every log interval.

Only the policy head trains. Student, teacher, datasets: untouched.
Checkpoint format is v2-compatible (head_state + hparams) -> drop-in for
eval_policy.py and the demo app.

Run from the project root:
  python -m recommender.train_policy_v3 --off off_surviving/off_surviving.tsv \
         --ckpt nutricontext_headline_v2.pt
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

from warning_teacher import NUTRIENTS
from off_loader import load_off
from recommender.ranker import load_frozen_student
from recommender.policy import TargetPolicy
from recommender.contexts import load_contexts, save_contexts, generate_reco_contexts
from recommender.train_policy import build_tensors, BETA

HERE = Path(__file__).resolve().parent


# ───────────────────────────────────────────────────────────────────────────
# Codebook: real foods as the quantization targets
# ───────────────────────────────────────────────────────────────────────────

def build_codebook(off_path: str, n_codebook: int, off_rows: int,
                   seed: int, device) -> dict:
    """Sample n_codebook real foods; return raw + log1p tensors and the
    reference food-to-food NN distance (the thesis 1.38 figure, recomputed
    on this codebook)."""
    df = load_off(off_path, nrows=off_rows)
    pool = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32), nan=0.0)
    rng = np.random.default_rng(seed)
    take = rng.choice(pool.shape[0], size=min(n_codebook, pool.shape[0]),
                      replace=False)
    raw = torch.from_numpy(pool[take]).to(device)              # (N, 19)
    ln = torch.log1p(raw.clamp(min=0))                          # (N, 19)

    # reference NN distance on a subsample (exclude self)
    m = min(2048, ln.shape[0])
    sub = ln[rng.choice(ln.shape[0], size=m, replace=False)]
    with torch.no_grad():
        dm = torch.cdist(sub, sub)
        dm.fill_diagonal_(float('inf'))
        ref_nn = float(dm.min(dim=1).values.mean())
    return dict(raw=raw, ln=ln, ref_nn=ref_nn)


# ───────────────────────────────────────────────────────────────────────────
# v3 loss: snap -> straight-through task loss -> commitment
# ───────────────────────────────────────────────────────────────────────────

def loss_terms_v3(student, policy, td, idx, code, beta_c: float):
    log, mask = td['log'][idx], td['mask'][idx]
    pcat, pcon = td['pcat'][idx], td['pcon'][idx]
    consumed = td['consumed'][idx]
    gap_tgt, ul_lim = td['gap_tgt'][idx], td['ul_lim'][idx]

    prop = policy(log, mask, pcat, pcon)                        # (b, 19) >= 0
    prop_ln = torch.log1p(prop.clamp(min=0))

    d = torch.cdist(prop_ln, code['ln'])                        # (b, N)
    nn = d.argmin(dim=1)
    snap_d = d.gather(1, nn[:, None]).squeeze(1)                # (b,) log1p dist
    snapped = code['raw'][nn]                                   # (b, 19) real foods

    # Straight-through: forward pass sees the REAL food; gradient flows to prop.
    prop_st = prop + (snapped - prop).detach()

    _, ord_logp = student(log, mask, prop_st, pcat, pcon)
    cvals = torch.arange(ord_logp.size(-1), device=ord_logp.device,
                         dtype=torch.float32)
    risk = (ord_logp.exp() * cvals).sum(-1)

    total = consumed + prop_st
    valid_g = gap_tgt > 0
    rel_gap = torch.relu((gap_tgt - total) / gap_tgt.clamp(min=1e-6))
    masked = torch.where(valid_g, BETA * rel_gap,
                         torch.full_like(rel_gap, -1e9))
    softworst = torch.logsumexp(masked, dim=1) / BETA
    valid_l = ul_lim > 0
    over = torch.relu((total - ul_lim) / ul_lim.clamp(min=1e-6)) * valid_l
    limit_viol = over.sum(dim=1)

    # Commitment: pull the proposal onto the manifold (codebook is constant,
    # so all gradient lands on prop_ln -> prop -> the head).
    commit = (snap_d ** 2).mean()

    return (risk.mean(), softworst.mean(), limit_viol.mean(), commit,
            float(snap_d.mean().detach()))


# ───────────────────────────────────────────────────────────────────────────
# Training
# ───────────────────────────────────────────────────────────────────────────

def train_v3(off_path, ckpt, n=4000, seed=1, epochs=40, batch=256,
             lam=1.0, mu=5.0, beta_c=0.25, n_codebook=16384,
             off_rows=400_000, cache=None, save_path=None,
             device='cpu', verbose=True):
    cache = cache or str(HERE / 'reco_train_contexts_v2.npz')
    save_path = save_path or str(HERE / 'policy_v3.pt')

    if Path(cache).exists():
        contexts = load_contexts(cache)
    else:
        df = load_off(off_path)
        pool = np.nan_to_num(df[NUTRIENTS].to_numpy(dtype=np.float32), nan=0.0)
        foods = df[NUTRIENTS].to_dict('records')
        contexts = generate_reco_contexts(foods, pool, n=n, seed=seed)
        save_contexts(cache, contexts)

    student = load_frozen_student(ckpt, device=device)
    td = build_tensors(contexts, device)
    code = build_codebook(off_path, n_codebook, off_rows, seed, device)
    if verbose:
        print(f"[v3] compliant training contexts: {td['B']} / {len(contexts)}")
        print(f"[v3] codebook: {code['raw'].shape[0]:,} real foods · "
              f"reference food-NN distance = {code['ref_nn']:.3f} "
              f"(thesis full-pool figure: 1.38)")

    policy = TargetPolicy(student).to(device)
    opt = torch.optim.Adam(policy.trainable_parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    B = td['B']
    for ep in range(epochs):
        perm = rng.permutation(B)
        tot, sd_sum, nb = 0.0, 0.0, 0
        for s in range(0, B, batch):
            idx = torch.as_tensor(perm[s:s + batch], device=device)
            risk, gap, viol, commit, sd = loss_terms_v3(
                student, policy, td, idx, code, beta_c)
            loss = risk + lam * gap + mu * viol + beta_c * commit
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(idx)
            sd_sum += sd; nb += 1
        if verbose and ((ep + 1) % 5 == 0 or ep == 0):
            ratio = (sd_sum / nb) / max(code['ref_nn'], 1e-6)
            print(f"[v3] ep {ep+1:3d}  loss {tot/B:.4f}  "
                  f"snap_d {sd_sum/nb:.3f}  ratio {ratio:.2f}x "
                  f"(v2 was ~4.7x; target ~1x)")

    with torch.no_grad():
        _r, _g, _v, _c, sd_final = loss_terms_v3(
            student, policy, td, torch.arange(B, device=device), code, beta_c)
    ratio_final = sd_final / max(code['ref_nn'], 1e-6)
    torch.save({'head_state': policy.head.state_dict(),
                'hparams': {'lam': lam, 'mu': mu, 'beta_c': beta_c,
                            'pool': student.pool, 'version': 'v3',
                            'n_codebook': int(code['raw'].shape[0]),
                            'snap_ratio_train': float(ratio_final)}},
               save_path)
    if verbose:
        print(f"[v3] FINAL snap ratio on all training contexts: "
              f"{ratio_final:.2f}x  (v2: ~4.7x)")
        print(f"[v3] saved -> {save_path}")
        print("[v3] next: evaluate on the held-out 500 contexts:\n"
              "     python -m recommender.eval_policy "
              f"--off {off_path} --ckpt {ckpt} "
              f"--policy {save_path} --out recommender/pol_eval_v3.csv")
    return save_path


def main():
    ap = argparse.ArgumentParser(
        description="Train the v3 (manifold-anchored) target policy.")
    ap.add_argument('--off', required=True)
    ap.add_argument('--ckpt', required=True, help="frozen student checkpoint")
    ap.add_argument('--n', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--mu', type=float, default=5.0)
    ap.add_argument('--beta', type=float, default=0.25,
                    help="commitment weight (VQ-VAE convention)")
    ap.add_argument('--codebook', type=int, default=16384,
                    help="real foods in the quantization codebook")
    ap.add_argument('--off-rows', type=int, default=400_000,
                    help="OFF rows to load for the codebook (speed)")
    ap.add_argument('--out', dest='save_path', default=None)
    ap.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    train_v3(a.off, a.ckpt, n=a.n, seed=a.seed, epochs=a.epochs,
             batch=a.batch, lam=a.lam, mu=a.mu, beta_c=a.beta,
             n_codebook=a.codebook, off_rows=a.off_rows,
             save_path=a.save_path, device=a.device)


if __name__ == '__main__':
    main()
