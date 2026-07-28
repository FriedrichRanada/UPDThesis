"""
recommender/ranker.py — inference-only ranker over the FROZEN student.
=====================================================================
Scores candidate foods for a (log, persona) context with the frozen
NutriContext student, gates them by the C2 gap-fill + limit-ceiling rules,
and returns the top-k lowest-risk *compliant* foods.

Design decisions (cleared with author; see chat flags A-G, R1-R3):
  A1  risk = expected ordinal class  E[c] = sum_c c * p_c   (report A2 = P(Caution)+P(BB) alongside)
  B1  candidates scored at a FIXED 100 g serving (per-100g row == 100 g). Pure food-identity.
  C2  gap-fill target set = beneficial nutrients MINUS {energy, carbs, fat}
      -> v1 objective is "nutrient density under a risk ceiling". Energy-goal-aware
         (drop/keep energy gap by bmi_goal) is C3, FUTURE.
  D   gaps are RELATIVE deficits (target - consumed)/target. Hard filter lives here
      in the ranker (soft Lagrangian lives in the policy, later).
  R1c candidate PREFILTER: keep only foods with > 0 of the current worst-gap nutrient
      (a food with none of it cannot fill the gap), then cap the scored set.
  R2a if the gate empties (already-over-budget day), return "no compliant food" plus
      the three closest-to-compliant candidates (smallest limit overshoot).

The student is loaded, its weights frozen (requires_grad_(False)) and kept in
.eval() (dropout off, normalization buffers locked). It is NEVER modified.
"""
from __future__ import annotations
import numpy as np
import torch

from warning_teacher import (
    NUTRIENTS, LIMIT_NUTRIENTS, BENEFICIAL_NUTRIENTS,
    _pdri_pair, _log_totals, N_CLASSES,
)
from nutricontext_model import MAX_LOG_LEN, N_NUTRIENTS
from train_nutricontext import load_model

# ── C2 gap-fill target set ────────────────────────────────────────────────
# Beneficial minus the energy/macro-energy trio. Filling an "energy gap" would
# push calories up and fight the risk term for lose/diabetic personas, so v1
# targets nutrient density only. Naming the limit out loud is the honest slide.
_ENERGY_MACRO = {'energy_kcal', 'carbs_g', 'fat_g'}
GAP_NUTRIENTS: list[str] = [n for n in BENEFICIAL_NUTRIENTS if n not in _ENERGY_MACRO]

NUT_IDX: dict[str, int] = {n: i for i, n in enumerate(NUTRIENTS)}
CHOL_CEILING = 300.0   # cholesterol is flag-only in the teacher; gate ceiling mirrors it


# ── load + freeze ─────────────────────────────────────────────────────────
def load_frozen_student(path: str, device: str = 'cpu'):
    """Load the student checkpoint, freeze every weight, keep in eval().
    load_model already restores hparams (incl. pool='deepsets_sum') and the
    feat_/cont_ normalization buffers, then calls .eval()."""
    model = load_model(path, device_str=str(device))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


# ── gaps (C2, relative) ───────────────────────────────────────────────────
def compute_gaps(log_foods: list[dict], eff_pdri: dict) -> dict:
    """Relative deficit (target-consumed)/target over the C2 nutrient set.
    Empty log -> consumed 0 -> every gap == 1.0 (full deficit)."""
    consumed = _log_totals(log_foods)
    rel: dict[str, float] = {}
    for n in GAP_NUTRIENTS:
        target, _ = _pdri_pair(eff_pdri, n)
        c = consumed.get(n, 0.0)
        rel[n] = max(0.0, (target - c) / target) if target > 0 else 0.0
    worst = max(rel, key=rel.get)
    return {'consumed': consumed, 'rel': rel, 'worst': worst, 'worst_rel': rel[worst]}


def _limit_ceilings(consumed: dict, eff_pdri: dict) -> list[tuple[int, float, float]]:
    """Return [(nutrient_idx, consumed_amount, ceiling)] for limit nutrients that
    have a usable ceiling. cholesterol falls back to the teacher's 300 mg rule."""
    out = []
    for n in LIMIT_NUTRIENTS:
        if n == 'cholesterol_mg':
            continue          # P8: flag-only in the teacher (0 severity) -> not a hard gate cap
        _, ul = _pdri_pair(eff_pdri, n)
        if ul and ul > 0:
            out.append((NUT_IDX[n], consumed.get(n, 0.0), float(ul)))
    return out


# ── student risk (A1 + A2), batched over candidates for ONE context ───────
@torch.no_grad()
def student_risk(model, log_arr: np.ndarray, persona_cat_idx, persona_cont,
                 cand_matrix: np.ndarray, device: str = 'cpu',
                 batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Score M candidates against a single (log, persona). Candidates are fed as
    100 g servings == their per-100g row. Returns (a1, a2) numpy arrays.
      a1 = expected ordinal class in [0, 3]   (ranking key)
      a2 = P(Caution)+P(Budget Breaker)        (audit)"""
    dev = torch.device(device)
    M = cand_matrix.shape[0]
    L = MAX_LOG_LEN
    log_pad = np.zeros((L, N_NUTRIENTS), np.float32)
    mask = np.zeros((L,), bool)
    K = min(len(log_arr), L)
    if K > 0:
        log_pad[:K] = np.asarray(log_arr[:K], np.float32)
        mask[:K] = True
    log_t = torch.from_numpy(log_pad).unsqueeze(0).to(dev)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(dev)
    pcat = torch.as_tensor(np.asarray(persona_cat_idx), dtype=torch.long, device=dev).view(1, 4)
    pcon = torch.as_tensor(np.asarray(persona_cont), dtype=torch.float32, device=dev).view(1, 5)
    cvals = torch.arange(N_CLASSES, dtype=torch.float32, device=dev)

    a1 = np.empty(M, np.float32)
    a2 = np.empty(M, np.float32)
    for s in range(0, M, batch):
        e = min(s + batch, M)
        b = e - s
        new_t = torch.from_numpy(cand_matrix[s:e].astype(np.float32)).to(dev)
        _, ord_logp = model(
            log_t.expand(b, -1, -1), mask_t.expand(b, -1),
            new_t, pcat.expand(b, -1), pcon.expand(b, -1),
        )
        probs = ord_logp.exp()
        a1[s:e] = (probs * cvals).sum(-1).cpu().numpy()
        a2[s:e] = probs[:, 2:].sum(-1).cpu().numpy()
    return a1, a2


# ── rank ──────────────────────────────────────────────────────────────────
def rank(model, log_foods: list[dict], log_arr: np.ndarray, eff_pdri: dict,
         persona_cat_idx, persona_cont, pool_matrix: np.ndarray,
         device: str = 'cpu', topk: int = 5, cap: int = 2000,
         rng: np.random.Generator | None = None) -> dict:
    """Rank the pool for one context.

    pool_matrix : (P, 19) per-100g nutrient matrix (float32) = candidate foods @100g.

    Returns a dict:
      topk_idx      : pool indices of chosen foods (<=topk), best first
      topk_a1/a2    : their risk scores
      worst_nutrient: the gap nutrient being targeted
      worst_rel     : its relative deficit (0 => log already meets it)
      n_scored      : candidates actually scored (post prefilter + cap)
      n_compliant   : candidates passing the gate
      gate_empty    : True => R2a fallback fired (over-budget/no compliant food)
    """
    if rng is None:
        rng = np.random.default_rng()
    gaps = compute_gaps(log_foods, eff_pdri)
    worst, wi, worst_rel = gaps['worst'], NUT_IDX[gaps['worst']], gaps['worst_rel']
    ceilings = _limit_ceilings(gaps['consumed'], eff_pdri)

    P = pool_matrix.shape[0]
    # R1c prefilter: only foods containing the worst-gap nutrient can fill it.
    # If the gap is already met (worst_rel == 0) there is nothing to fill -> no
    # prefilter, rank on risk alone.
    if worst_rel > 0:
        cand_idx = np.nonzero(pool_matrix[:, wi] > 0)[0]
        if cand_idx.size == 0:            # nothing carries it -> fall back to all
            cand_idx = np.arange(P)
    else:
        cand_idx = np.arange(P)
    # R1b: only subsample when the set is still large; never "millions live".
    if cand_idx.size > cap:
        cand_idx = rng.choice(cand_idx, size=cap, replace=False)

    cand = pool_matrix[cand_idx]                       # (n_scored, 19)
    a1, a2 = student_risk(model, log_arr, persona_cat_idx, persona_cont,
                          cand, device=device)

    # Gate (i): strictly reduce the worst-gap deficit -> carry >0 of it
    #           (trivially satisfied when worst_rel == 0).
    gap_ok = np.ones(cand.shape[0], bool) if worst_rel == 0 else (cand[:, wi] > 0)
    # Gate (ii): keep every limit nutrient at/under its ceiling given the log.
    limit_ok = np.ones(cand.shape[0], bool)
    overshoot = np.zeros(cand.shape[0], np.float32)    # for the R2a fallback ranking
    for ni, c_amt, ul in ceilings:
        total_after = c_amt + cand[:, ni]
        over = np.maximum(0.0, total_after - ul) / ul
        overshoot += over
        limit_ok &= (total_after <= ul)
    gate = gap_ok & limit_ok

    if gate.any():
        comp = np.nonzero(gate)[0]
        order = comp[np.argsort(a1[comp], kind='stable')][:topk]
        return dict(
            topk_idx=cand_idx[order], topk_a1=a1[order], topk_a2=a2[order],
            worst_nutrient=worst, worst_rel=float(worst_rel),
            n_scored=int(cand.shape[0]), n_compliant=int(comp.size),
            gate_empty=False, compliant_idx=cand_idx[comp],
        )

    # R2a fallback: no compliant food. Return the three closest to compliant,
    # ranked by total limit overshoot (then by risk). Over-budget day = feature.
    order = np.lexsort((a1, overshoot))[:3]
    return dict(
        topk_idx=cand_idx[order], topk_a1=a1[order], topk_a2=a2[order],
        worst_nutrient=worst, worst_rel=float(worst_rel),
        n_scored=int(cand.shape[0]), n_compliant=0, gate_empty=True,
        compliant_idx=np.empty(0, dtype=int),
    )


# ── E-a snap primitive (used by the POLICY harness later; not by the ranker) ─
def snap_to_food(target_vec: np.ndarray, pool_matrix: np.ndarray,
                 pool_norm: np.ndarray | None = None) -> int:
    """Nearest real food to a proposed 19-d nutrient target, in log1p space
    (E-a, explainable). Returns a pool row index. E-b (embedding-space snap) is
    an optional future flag. pool_norm may be precomputed to avoid recompute."""
    t = np.log1p(np.clip(np.nan_to_num(target_vec), 0, None)).astype(np.float32)
    if pool_norm is None:
        pool_norm = np.log1p(np.clip(np.nan_to_num(pool_matrix), 0, None)).astype(np.float32)
    d = np.linalg.norm(pool_norm - t[None, :], axis=1)
    return int(np.argmin(d))
