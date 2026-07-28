"""
plate_tuner.py — continuous portion optimization through the frozen Student.
============================================================================
Portion sizes are continuous, so plate optimization cannot be posed as
selection from an enumerable candidate list. Given k plate items, the
portion-scale vector s in R^k is optimized by projected gradient descent:
torch.autograd computes d(objective)/d(s) through the frozen Student's
forward pass and Adam updates s. The Student's weights are not modified.

Verification aids:
  * grid_search() brute-forces the same objective on a lattice; for small
    plates it serves as an independent cross-check of the optimum.
  * tune_plate() returns the per-step objective history for plotting.

The teacher rule engine is not differentiable (threshold logic gives
d(risk)/d(grams) = 0 almost everywhere), and grid search scales as n^k in
the number of plate items; gradient descent scales linearly.

Objective (mirrors the policy's composite loss):
  L(s) = a1(s) + mu * limit_overshoot(s) + lam * gap_deficit(s)
where a1 is the Student's expected ordinal class of the scaled plate in the
context of today's log, and limits/gaps are computed against the (paced)
PDRI budget. An optional nu * (s - 1)^2 term is available (off by default).
"""
from __future__ import annotations

import numpy as np
import torch

from nutricontext_model import MAX_LOG_LEN, N_NUTRIENTS
from warning_teacher import NUTRIENTS, LIMIT_NUTRIENTS, _pdri_pair

# Gap set mirrors the ranker's C2 rule: beneficial minus the energy trio.
_ENERGY_MACRO = {'energy_kcal', 'carbs_g', 'fat_g'}
GAP_IDX = [i for i, n in enumerate(NUTRIENTS)
           if n not in LIMIT_NUTRIENTS and n not in _ENERGY_MACRO]
LIMIT_IDX_NAMES = [n for n in ('sodium_mg', 'sugars_g', 'saturated_fat_g',
                               'trans_fat_g') if n in NUTRIENTS]


def _pdri_vectors(pdri: dict) -> tuple[np.ndarray, np.ndarray]:
    """(targets, uls) as 19-vectors; missing UL -> +inf (no cap)."""
    t = np.zeros(N_NUTRIENTS, dtype=np.float32)
    u = np.full(N_NUTRIENTS, np.inf, dtype=np.float32)
    for i, n in enumerate(NUTRIENTS):
        tt, uu = _pdri_pair(pdri, n)
        t[i] = float(tt) if tt else 0.0
        if uu and uu > 0:
            u[i] = float(uu)
    return t, u


def _persona_tensors(pcat_idx, pcont, batch: int):
    pcat = torch.as_tensor(np.asarray(pcat_idx), dtype=torch.long).view(1, 4)
    pcon = torch.as_tensor(np.asarray(pcont), dtype=torch.float32).view(1, 5)
    return pcat.expand(batch, -1), pcon.expand(batch, -1)


def _objective(model, scaled: torch.Tensor, log_arr: np.ndarray,
               pcat_idx, pcont, targets_t: torch.Tensor, uls_t: torch.Tensor,
               consumed_t: torch.Tensor, lam: float, mu: float,
               scales: torch.Tensor | None = None, nu: float = 0.0):
    """Differentiable objective for a batch of scaled plates.

    scaled : (B, k, 19) — plate items already multiplied by their scales.
    Returns (L, a1, limit_pen, gap_pen), each (B,).
    The plate enters the Student as: log = today's log + items 1..k-1,
    candidate = item k. Gradients flow through both pathways.
    """
    B, k, _ = scaled.shape
    R = int(min(len(log_arr), MAX_LOG_LEN - (k - 1))) if k > 1 else \
        int(min(len(log_arr), MAX_LOG_LEN))
    parts = []
    mask_parts = []
    if R > 0:
        fixed = torch.from_numpy(log_arr[:R].astype(np.float32))
        parts.append(fixed.unsqueeze(0).expand(B, -1, -1))
        mask_parts.append(torch.ones(B, R, dtype=torch.bool))
    if k > 1:
        parts.append(scaled[:, :-1, :])
        mask_parts.append(torch.ones(B, k - 1, dtype=torch.bool))
    pad = MAX_LOG_LEN - R - (k - 1 if k > 1 else 0)
    if pad > 0:
        parts.append(torch.zeros(B, pad, N_NUTRIENTS))
        mask_parts.append(torch.zeros(B, pad, dtype=torch.bool))
    log_t = torch.cat(parts, dim=1) if parts else \
        torch.zeros(B, MAX_LOG_LEN, N_NUTRIENTS)
    mask_t = torch.cat(mask_parts, dim=1) if mask_parts else \
        torch.zeros(B, MAX_LOG_LEN, dtype=torch.bool)
    new_t = scaled[:, -1, :]

    pcat_t, pcon_t = _persona_tensors(pcat_idx, pcont, B)
    _flags, ord_logp = model(log_t, mask_t, new_t, pcat_t, pcon_t)
    probs = ord_logp.exp()
    cvals = torch.arange(probs.shape[-1], dtype=probs.dtype)
    a1 = (probs * cvals).sum(-1)                                   # (B,)

    totals = consumed_t.unsqueeze(0) + scaled.sum(dim=1)           # (B, 19)
    limit_pen = torch.zeros(B)
    for n in LIMIT_IDX_NAMES:
        i = NUTRIENTS.index(n)
        ul = uls_t[i]
        if torch.isfinite(ul) and ul > 0:
            limit_pen = limit_pen + torch.relu((totals[:, i] - ul) / ul)
    gap_terms = []
    for i in GAP_IDX:
        t = targets_t[i]
        if t > 0:
            gap_terms.append(torch.relu((t - totals[:, i]) / t))
    gap_pen = torch.stack(gap_terms, dim=1).mean(dim=1) if gap_terms \
        else torch.zeros(B)

    L = a1 + mu * limit_pen + lam * gap_pen
    if nu > 0.0 and scales is not None:
        # Optional regularizer: penalizes extreme rescaling. Off by default.
        L = L + nu * ((scales - 1.0) ** 2).mean(dim=1)
    return L, a1, limit_pen, gap_pen


def tune_plate(model, plate_base: np.ndarray, log_arr: np.ndarray,
               pcat_idx, pcont, pdri: dict,
               steps: int = 80, lr: float = 0.08,
               s_lo: float = 0.25, s_hi: float = 2.5,
               lam: float = 0.5, mu: float = 5.0, nu: float = 0.0) -> dict:
    """Projected gradient descent on the portion-scale vector.

    plate_base : (k, 19) per-serving nutrient vectors (grams as listed).
    Returns dict with tuned scales, before/after metrics, and the
    per-step objective history.
    """
    model.eval()
    k = plate_base.shape[0]
    targets, uls = _pdri_vectors(pdri)
    targets_t = torch.from_numpy(targets)
    uls_t = torch.from_numpy(uls)
    consumed = log_arr.sum(axis=0) if len(log_arr) else \
        np.zeros(N_NUTRIENTS, np.float32)
    consumed_t = torch.from_numpy(consumed.astype(np.float32))
    base_t = torch.from_numpy(plate_base.astype(np.float32)).unsqueeze(0)

    with torch.no_grad():
        L0, a1_0, lim0, gap0 = _objective(
            model, base_t.clone(), log_arr, pcat_idx, pcont,
            targets_t, uls_t, consumed_t, lam, mu)   # s=1 -> reg term is 0

    s = torch.ones(1, k, requires_grad=True)
    opt = torch.optim.Adam([s], lr=lr)
    hist = []
    for _ in range(steps):
        opt.zero_grad()
        scaled = base_t * s.unsqueeze(-1)
        L, a1, lim, gap = _objective(model, scaled, log_arr, pcat_idx, pcont,
                                     targets_t, uls_t, consumed_t, lam, mu,
                                     scales=s, nu=nu)
        L.sum().backward()          # gradients w.r.t. s through the frozen Student
        opt.step()
        with torch.no_grad():
            s.clamp_(s_lo, s_hi)    # projection onto the feasible box
        hist.append((float(L.item()), float(a1.item()),
                     float(lim.item()), float(gap.item())))

    with torch.no_grad():
        scaled = base_t * s.unsqueeze(-1)
        Lf, a1_f, limf, gapf = _objective(
            model, scaled, log_arr, pcat_idx, pcont,
            targets_t, uls_t, consumed_t, lam, mu, scales=s, nu=nu)

    return dict(
        scales=s.detach().numpy()[0],
        obj_before=float(L0.item()), obj_after=float(Lf.item()),
        a1_before=float(a1_0.item()), a1_after=float(a1_f.item()),
        limit_before=float(lim0.item()), limit_after=float(limf.item()),
        gap_before=float(gap0.item()), gap_after=float(gapf.item()),
        history=np.asarray(hist, dtype=np.float32),
        n_evals=steps, k=k, s_lo=s_lo, s_hi=s_hi, lam=lam, mu=mu, nu=nu,
    )


def grid_search(model, plate_base: np.ndarray, log_arr: np.ndarray,
                pcat_idx, pcont, pdri: dict,
                n_per_dim: int = 14, s_lo: float = 0.25, s_hi: float = 2.5,
                lam: float = 0.5, mu: float = 5.0, nu: float = 0.0,
                max_combos: int = 20_000, chunk: int = 2048) -> dict | None:
    """Brute-force cross-check over the same objective.
    Returns None if n_per_dim ** k exceeds max_combos."""
    model.eval()
    k = plate_base.shape[0]
    n_combos = n_per_dim ** k
    if n_combos > max_combos:
        return None
    grid = np.linspace(s_lo, s_hi, n_per_dim, dtype=np.float32)
    combos = np.stack(np.meshgrid(*([grid] * k), indexing='ij'),
                      axis=-1).reshape(-1, k)

    targets, uls = _pdri_vectors(pdri)
    targets_t = torch.from_numpy(targets)
    uls_t = torch.from_numpy(uls)
    consumed = log_arr.sum(axis=0) if len(log_arr) else \
        np.zeros(N_NUTRIENTS, np.float32)
    consumed_t = torch.from_numpy(consumed.astype(np.float32))
    base = plate_base.astype(np.float32)

    best_obj, best_scales = np.inf, None
    with torch.no_grad():
        for s0 in range(0, n_combos, chunk):
            cs = combos[s0:s0 + chunk]                       # (b, k)
            scaled = torch.from_numpy(cs[:, :, None] * base[None, :, :])
            L, _a1, _l, _g = _objective(model, scaled, log_arr, pcat_idx,
                                        pcont, targets_t, uls_t, consumed_t,
                                        lam, mu, scales=torch.from_numpy(cs),
                                        nu=nu)
            j = int(torch.argmin(L))
            if float(L[j]) < best_obj:
                best_obj = float(L[j])
                best_scales = cs[j].copy()
    return dict(best_obj=best_obj, best_scales=best_scales,
                n_evals=n_combos, n_per_dim=n_per_dim)


def grid_cost(k: int, n_per_dim: int = 14) -> int:
    """Evaluations brute force would need for a k-item plate."""
    return n_per_dim ** k


@torch.enable_grad()
def nutrient_saliency(model, log_arr: np.ndarray, pcat_idx, pcont,
                      food_vec: np.ndarray) -> dict:
    """d(a1)/d(nutrient) for one candidate food via one backward pass.
    Returns raw gradient and grad*input contributions (19 each).
    Positive contribution = this nutrient is pushing risk UP right now."""
    model.eval()
    R = int(min(len(log_arr), MAX_LOG_LEN))
    log_t = torch.zeros(1, MAX_LOG_LEN, N_NUTRIENTS)
    mask_t = torch.zeros(1, MAX_LOG_LEN, dtype=torch.bool)
    if R > 0:
        log_t[0, :R] = torch.from_numpy(log_arr[:R].astype(np.float32))
        mask_t[0, :R] = True
    new_t = torch.tensor(food_vec.astype(np.float32),
                         requires_grad=True).unsqueeze(0)
    pcat_t, pcon_t = _persona_tensors(pcat_idx, pcont, 1)
    _flags, ord_logp = model(log_t, mask_t, new_t, pcat_t, pcon_t)
    probs = ord_logp.exp()
    cvals = torch.arange(probs.shape[-1], dtype=probs.dtype)
    a1 = (probs * cvals).sum()
    a1.backward()
    grad = new_t.grad[0].detach().numpy()
    contrib = grad * food_vec
    return dict(grad=grad, contrib=contrib, a1=float(a1))
