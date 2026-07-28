"""
nutricontext_model.py — NutriContext Deep Sets Architecture
===========================================================
Dual-head neural network for log-aware, persona-conditioned nutritional
risk assessment.

Architecture overview
─────────────────────
                     ┌──────────────────┐
  log food i (19) ──►│  FoodEncoder     │──► h_i  (64)
                     │  Dense 128 ReLU  │
                     │  Dense  64 ReLU  │    (shared weights)
                     └──────────────────┘
                              ↓ × K foods
                     ┌──────────────────┐
                     │  Set Aggregation │
                     │  mean-pool (64)  │
                     │  max-pool  (64)  │──► log_summary (128)
                     └──────────────────┘

  new food  (19) ──► FoodEncoder (same) ────────────► new_emb (64)

  persona_cat_idx (4) ──► PersonaEncoder ───────────► persona_emb (18)
  persona_cont    (5) ──► (4 Embeddings + MLP)
                                                     ┌──────────────────┐
                                                     │  Concat (210)    │
                                                     │  Dense 128 ReLU  │──► z (128)
                                                     └──────────────────┘
                                                               ↙        ↘
                                              ┌────────────────┐  ┌─────────────┐
                                              │  Flag Head     │  │ Ordinal Head│
                                              │  Dense 64 ReLU │  │ Dense 64    │
                                              │  Dense 27 sig  │  │ Dense  4 sm │
                                              └────────────────┘  └─────────────┘
                                              Binary flags (27)   Soft probs (5)

Persona conditioning
────────────────────
  Categorical axes (4):
    life_stage  ∈ 27 PDRI personas         → Embedding(27, 4)
    bp          ∈ {normal, borderline, hypertensive} → Embedding(3, 2)
    dm          ∈ {normal, prediabetic, diabetic}    → Embedding(3, 2)
    bmi_goal    ∈ {maintain, lose, gain}             → Embedding(3, 2)
    Concat → 10-d categorical persona vector

  Continuous axes (4):
    weight_kg, height_cm, age_yr, pal
    z-score normalized inside PersonaEncoder using fixed dataset stats
    Linear(4, 16) → ReLU → Linear(16, 8) → ReLU → 8-d continuous vector

  Combined persona embedding: 18-d, concatenated into the trunk input.

Loss
────
  L = w_flag * BCE(flags) + w_ord * KL(soft_teacher ‖ soft_pred)
  Default: w_flag=1.0, w_ord=1.0

References
──────────
  Zaheer et al. 2017 — Deep Sets (permutation-invariant set function)
  Kingma & Ba 2015   — Adam optimiser
  Ratner  et al. 2016 — Programmatic weak supervision
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np

from warning_teacher import N_FLAGS, NUTRIENTS, N_CLASSES
from pdri_reference import N_LIFE_STAGES   # single source: rulebook persona count (27)

N_NUTRIENTS = len(NUTRIENTS)   # 19
MAX_LOG_LEN = 15               # maximum foods in a log (pad shorter logs)
# N_CLASSES is imported from warning_teacher (single source for the class count)

# ── Persona dimensions (must match train_nutricontext.py categorical enums) ─
# N_LIFE_STAGES is imported from pdri_reference above (currently 27)
N_BP_LEVELS     = 3            # normal / borderline / hypertensive
N_DM_LEVELS     = 3            # normal / prediabetic / diabetic
N_BMI_GOALS     = 3            # maintain / lose / gain
N_CONT_ANTHROS  = 5            # weight_z, height_z, bmi, age_yr, pal

# Embedding dimensions per categorical axis
DIM_LIFE_STAGE  = 4
DIM_BP          = 2
DIM_DM          = 2
DIM_BMI_GOAL    = 2
DIM_PERSONA_CAT = DIM_LIFE_STAGE + DIM_BP + DIM_DM + DIM_BMI_GOAL   # 10
DIM_PERSONA_CONT = 8           # MLP output for continuous anthros
DIM_PERSONA      = DIM_PERSONA_CAT + DIM_PERSONA_CONT               # 18

# Default normalization stats for continuous anthros.  These are the
# midpoint and half-spread of the LIFE_STAGE_ANTHRO ranges, chosen so a
# typical adult value lands near 0 and the typical clinical span maps to
# roughly [-1, 1].  Recomputed per dataset in fit_persona_stats() below.
ANTHRO_DEFAULT_MEAN = (0.0, 0.0, 20.0, 30.0, 1.65)  # weight_z, height_z, bmi, age, pal
ANTHRO_DEFAULT_STD  = (1.5, 1.2,  5.0, 20.0, 0.30)


# ───────────────────────────────────────────────────────────────────────────
# 1.  FOOD ENCODER  (shared across all log positions and new_food)
# ───────────────────────────────────────────────────────────────────────────

class FoodEncoder(nn.Module):
    """Maps a single food nutrient vector (19-d) → embedding (64-d).

    Input normalization
    ───────────────────
    Raw per-100g nutrient values span wildly different scales (energy in the
    hundreds, sodium/potassium in the thousands of mg, vitamins in micrograms).
    Fed in raw, they blow the first Linear's activations up by orders of
    magnitude, which makes flag logits explode and the BCE/KL losses start in
    the millions. We therefore normalize the input the same way the persona
    pathway does: a fixed transform with buffer-stored stats.

    Transform: x → log1p(x) → (x - feat_mean) / feat_std
      * log1p compresses the heavy nutrient tails and maps the many exact
        zeros to 0 cleanly (log1p(0) = 0), so a few outlier foods don't
        dominate the standardization.
      * feat_mean / feat_std are non-learnable buffers (persisted in the
        state_dict, applied identically at inference). Defaults (0 / 1) make
        the untrained transform a plain log1p — already bounded and safe —
        and fit_stats(...) overwrites them with population stats before
        training. Fit on the TRAINING split only (see train_nutricontext).

    Masking note: callers apply the log mask to the *embeddings* after this
    encoder runs, so padded (all-zero) log slots may encode to a nonzero value
    here but are still zeroed out downstream — normalization does not disturb
    the masked pooling.
    """

    def __init__(self, in_dim: int = N_NUTRIENTS, hidden: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )

        # Input-normalization buffers (set via fit_stats or load_state_dict).
        # Defaults: mean 0 / std 1 → untrained transform is a bare log1p.
        self.register_buffer('feat_mean', torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer('feat_std',  torch.ones(in_dim,  dtype=torch.float32))

    def fit_stats(self, food_matrix: np.ndarray) -> None:
        """
        Compute per-nutrient mean/std of log1p(food_matrix) from an (N, 19)
        array of raw nutrient vectors and overwrite the normalization buffers.
        Call once before training, on the training split only.
        """
        food_matrix = np.asarray(food_matrix, dtype=np.float64)
        if food_matrix.ndim != 2 or food_matrix.shape[1] != self.feat_mean.numel():
            raise ValueError(
                f"food_matrix shape must be (N, {self.feat_mean.numel()}), "
                f"got {food_matrix.shape}"
            )
        # Match the forward transform: clamp negatives, log1p, then standardize.
        x = np.log1p(np.clip(np.nan_to_num(food_matrix, nan=0.0), 0.0, None))
        mean = x.mean(axis=0).astype(np.float32)
        std  = x.std(axis=0).astype(np.float32)
        std  = np.where(std < 1e-6, 1.0, std)   # guard zero-variance nutrients
        device = self.feat_mean.device
        self.feat_mean.copy_(torch.from_numpy(mean).to(device))
        self.feat_std.copy_(torch.from_numpy(std).to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (..., 19)  — any leading batch/sequence dimensions
        Returns : (..., 64)
        """
        # log1p(clamped) → z-score with frozen buffers. nan_to_num guards
        # against any stray missing values leaking in from the loader.
        x = torch.log1p(torch.nan_to_num(x, nan=0.0).clamp(min=0.0))
        x = (x - self.feat_mean) / self.feat_std
        return self.net(x)


# ───────────────────────────────────────────────────────────────────────────
# 1B. PERSONA ENCODER  (categorical embeddings + continuous MLP)
# ───────────────────────────────────────────────────────────────────────────

class PersonaEncoder(nn.Module):
    """
    Encode a persona (4 categorical axes + 5 continuous anthros) into an
    18-d vector that conditions the trunk.

    Categorical axes are looked up in 4 nn.Embedding tables and concatenated
    (10-d).  Continuous anthros are z-score normalized using buffer-stored
    mean/std and passed through a small MLP (8-d).  The two are concatenated.

    Normalization buffers
    ─────────────────────
    The mean/std for continuous anthros are stored as non-learnable buffers
    so they are persisted with the model state and applied identically at
    inference.  Call fit_persona_stats(...) on the training dataset before
    training to compute population-specific stats.
    """

    def __init__(
        self,
        n_life_stages:    int = N_LIFE_STAGES,
        n_bp_levels:      int = N_BP_LEVELS,
        n_dm_levels:      int = N_DM_LEVELS,
        n_bmi_goals:      int = N_BMI_GOALS,
        dim_life_stage:   int = DIM_LIFE_STAGE,
        dim_bp:           int = DIM_BP,
        dim_dm:           int = DIM_DM,
        dim_bmi_goal:     int = DIM_BMI_GOAL,
        n_cont_anthros:   int = N_CONT_ANTHROS,
        cont_hidden:      int = 16,
        dim_cont_out:     int = DIM_PERSONA_CONT,
    ):
        super().__init__()
        self.life_stage_emb = nn.Embedding(n_life_stages, dim_life_stage)
        self.bp_emb         = nn.Embedding(n_bp_levels,   dim_bp)
        self.dm_emb         = nn.Embedding(n_dm_levels,   dim_dm)
        self.bmi_goal_emb   = nn.Embedding(n_bmi_goals,   dim_bmi_goal)

        self.cont_mlp = nn.Sequential(
            nn.Linear(n_cont_anthros, cont_hidden),
            nn.ReLU(),
            nn.Linear(cont_hidden, dim_cont_out),
            nn.ReLU(),
        )

        # Normalization buffers (set via fit_persona_stats or load_state_dict).
        self.register_buffer(
            'cont_mean',
            torch.tensor(ANTHRO_DEFAULT_MEAN, dtype=torch.float32),
        )
        self.register_buffer(
            'cont_std',
            torch.tensor(ANTHRO_DEFAULT_STD, dtype=torch.float32),
        )

    def fit_stats(self, persona_cont: np.ndarray) -> None:
        """
        Compute per-feature mean/std from a (N, 5) array of continuous anthros
        and overwrite the normalization buffers.  Call once before training.
        """
        if persona_cont.ndim != 2 or persona_cont.shape[1] != N_CONT_ANTHROS:
            raise ValueError(
                f"persona_cont shape must be (N, {N_CONT_ANTHROS}), "
                f"got {persona_cont.shape}"
            )
        mean = persona_cont.mean(axis=0).astype(np.float32)
        std  = persona_cont.std(axis=0).astype(np.float32)
        std  = np.where(std < 1e-6, 1.0, std)   # guard against zero variance
        device = self.cont_mean.device
        self.cont_mean.copy_(torch.from_numpy(mean).to(device))
        self.cont_std.copy_(torch.from_numpy(std).to(device))

    def forward(
        self,
        cat_idx:  torch.Tensor,   # (B, 4) int64 — life_stage/bp/dm/bmi_goal
        cont:     torch.Tensor,   # (B, 5) float — weight_z/height_z/bmi/age/pal
    ) -> torch.Tensor:
        """
        Returns persona_emb : (B, 18)
        """
        ls  = self.life_stage_emb(cat_idx[:, 0])   # (B, 4)
        bp  = self.bp_emb        (cat_idx[:, 1])   # (B, 2)
        dm  = self.dm_emb        (cat_idx[:, 2])   # (B, 2)
        bg  = self.bmi_goal_emb  (cat_idx[:, 3])   # (B, 2)
        cat_emb = torch.cat([ls, bp, dm, bg], dim=1)   # (B, 10)

        # z-score normalize continuous anthros and pass through MLP
        cont_z   = (cont - self.cont_mean) / self.cont_std
        cont_emb = self.cont_mlp(cont_z)               # (B, 8)

        return torch.cat([cat_emb, cont_emb], dim=1)   # (B, 18)


# ───────────────────────────────────────────────────────────────────────────
# 2.  NUTRICONTEXT MODEL
# ───────────────────────────────────────────────────────────────────────────

class NutriContextNet(nn.Module):
    """
    Log-aware dual-head classifier.

    Inputs
    ------
    log_tensor : (B, MAX_LOG_LEN, 19)  — per-100g-scaled nutrient vectors
    log_mask   : (B, MAX_LOG_LEN)       — True where food is present (False = padding)
    new_tensor : (B, 19)                — new candidate food

    Outputs
    -------
    flag_logits  : (B, 27) raw logits (apply sigmoid for probabilities)
    ordinal_logp : (B,  4) log-probabilities (apply exp for probs)
    """

    def __init__(
        self,
        n_nutrients:  int = N_NUTRIENTS,
        encoder_hidden: int = 128,
        encoder_out:    int = 64,
        trunk_hidden:   int = 128,
        head_hidden:    int = 64,
        n_flags:        int = N_FLAGS,
        n_classes:      int = N_CLASSES,
        dropout:        float = 0.2,
        # Persona conditioning
        n_life_stages:  int = N_LIFE_STAGES,
        dim_persona:    int = DIM_PERSONA,
        use_persona:    bool = True,    # ablation knob — see note below
        pool:           str  = 'deepsets',  # 'deepsets'      mean+max over food embeddings (128-d)
                                             # | 'deepsets_sum' SUM+max — swap mean→sum, param-matched
                                             #                  128-d. Clean pooling contrast vs deepsets:
                                             #                  same capacity, only the aggregate changes.
                                             # | 'deepsets_all' mean+max+SUM — adds the additive sufficient
                                             #                  statistic the teacher labels on (+~8k params,
                                             #                  192-d). Feature-parity with the GBT floor
                                             #                  (which had mean+max+count ⇒ sum).
                                             # | 'naive'       mean of raw nutrients, encoded once (128-d)
    ):
        super().__init__()

        # Persona ablation
        # ────────────────
        # When use_persona=False, the persona pathway is replaced with a
        # zero-tensor of shape (B, dim_persona) at forward time.  The
        # PersonaEncoder is still constructed (so state_dict shapes match
        # across ablation/full models for clean comparison), but its output
        # is masked out.  Useful for defense: train two checkpoints with
        # the same data, compare flag F1 / ordinal QWK to demonstrate the
        # persona pathway is load-bearing rather than ignored by the model.
        self.use_persona = use_persona
        # Aggregation ablation (study 3): 'deepsets' encodes each log food and
        # pools the embeddings (mean+max); 'naive' averages the raw nutrient
        # vectors first and encodes that single aggregate — discarding the
        # per-food set structure. Both keep a 128-d log summary so the trunk
        # width (and the rest of the network) is identical across the contrast.
        self.pool = pool

        # Shared per-food encoder (weights shared across all log positions and new_food)
        self.encoder = FoodEncoder(n_nutrients, encoder_hidden, encoder_out)

        # Persona encoder (4 categorical embeddings + continuous MLP)
        self.persona_encoder = PersonaEncoder(n_life_stages=n_life_stages)

        # log_summary  = [mean(64), max(64)]        → 128-d  (deepsets / naive)
        #              = [sum(64),  max(64)]        → 128-d  (deepsets_sum, param-matched swap)
        #              = [mean(64), max(64), sum(64)] → 192-d (deepsets_all, +~8k params)
        # new_food embedding = 64-d ; persona_emb = 18-d (or zeros if ablated)
        n_log_pools = 3 if pool == 'deepsets_all' else 2
        interaction_in = encoder_out * n_log_pools + encoder_out + dim_persona

        # Interaction trunk: 210 → 128
        self.trunk = nn.Sequential(
            nn.Linear(interaction_in, trunk_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Flag head: 128 → 64 → 27
        self.flag_head = nn.Sequential(
            nn.Linear(trunk_hidden, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, n_flags),
            # NOTE: no sigmoid here — BCEWithLogitsLoss is numerically stable
        )

        # Ordinal head: 128 → 64 → 4
        self.ordinal_head = nn.Sequential(
            nn.Linear(trunk_hidden, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, n_classes),
            # log_softmax applied in forward; matches F.kl_div expectation
        )

    # ── forward ──────────────────────────────────────────────────────────

    def forward(
        self,
        log_tensor:      torch.Tensor,
        log_mask:        torch.Tensor,
        new_tensor:      torch.Tensor,
        persona_cat_idx: torch.Tensor,
        persona_cont:    torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        log_tensor      : (B, MAX_LOG_LEN, 19)
        log_mask        : (B, MAX_LOG_LEN) bool — True where food present
        new_tensor      : (B, 19)
        persona_cat_idx : (B, 4) int64 — life_stage / bp / dm / bmi_goal indices
        persona_cont    : (B, 5) float — weight_z / height_z / bmi / age / pal
        """
        B = log_tensor.size(0)

        # ── Encode all log positions at once: (B, MAX_LOG_LEN, 64)
        log_emb = self.encoder(log_tensor)
        mask_f  = log_mask.unsqueeze(-1).float()              # (B, L, 1)
        any_valid = log_mask.any(dim=1, keepdim=True).float() # (B, 1)

        if self.pool == 'naive':
            # Ablation (study 3): collapse the log to its mean RAW-nutrient
            # profile and encode it once — no per-food embeddings, no set
            # pooling, no max highlighting. Tests whether reasoning over
            # individual foods (Deep Sets) actually helps.
            n_valid  = mask_f.sum(dim=1).clamp(min=1)         # (B, 1)
            mean_raw = (log_tensor * mask_f).sum(dim=1) / n_valid   # (B, 19)
            agg_emb  = self.encoder(mean_raw) * any_valid     # (B, 64)
            log_summary = torch.cat([agg_emb, agg_emb], dim=1)     # (B, 128)
        else:
            # Deep Sets: masked pooling over per-food embeddings.
            sum_emb   = (log_emb * mask_f).sum(dim=1)         # (B, 64) — total load
            n_valid   = mask_f.sum(dim=1).clamp(min=1)        # (B, 1)
            mean_pool = (sum_emb / n_valid) * any_valid       # (B, 64)
            masked_for_max = log_emb + (1.0 - mask_f) * (-1e9)
            max_pool, _    = masked_for_max.max(dim=1)        # (B, 64)
            max_pool  = max_pool * any_valid
            sum_pool  = sum_emb * any_valid                   # (B, 64) — masked sum
            if self.pool == 'deepsets_sum':
                # SWAP mean→sum, param-matched (128-d). Isolates the pooling
                # effect with no capacity change: only the aggregate differs
                # from the canonical deepsets arm.
                log_summary = torch.cat([sum_pool, max_pool], dim=1)             # (B, 128)
            elif self.pool == 'deepsets_all':
                # ADD sum alongside mean+max (192-d, +~8k params). Gives the
                # set-net the same total-load access the GBT had (mean+max+count
                # ⇒ sum), so the architecture floor is a feature-fair fight.
                log_summary = torch.cat([mean_pool, max_pool, sum_pool], dim=1)  # (B, 192)
            else:
                log_summary = torch.cat([mean_pool, max_pool], dim=1)           # (B, 128)

        # ── Encode new food: (B, 64)
        new_emb = self.encoder(new_tensor)

        # ── Encode persona: (B, 18); zero-mask when ablated
        if self.use_persona:
            persona_emb = self.persona_encoder(persona_cat_idx, persona_cont)
        else:
            persona_emb = torch.zeros(
                B, DIM_PERSONA, device=log_tensor.device, dtype=log_tensor.dtype,
            )

        # ── Interaction: (B, 210) → (B, 128)
        z = torch.cat([log_summary, new_emb, persona_emb], dim=1)  # (B, 210)
        z = self.trunk(z)                                           # (B, 128)

        # ── Heads
        flag_logits  = self.flag_head(z)                                  # (B, 27)
        ordinal_logp = F.log_softmax(self.ordinal_head(z), dim=-1)        # (B, 4)

        return flag_logits, ordinal_logp

    # ── inference helpers ─────────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self,
        log_tensor:      torch.Tensor,
        log_mask:        torch.Tensor,
        new_tensor:      torch.Tensor,
        persona_cat_idx: torch.Tensor,
        persona_cont:    torch.Tensor,
        flag_threshold: float = 0.5,
    ) -> dict:
        """
        Convenience method for a single-sample or batched inference.

        Returns
        -------
        dict with keys:
          'flag_probs'   : np.ndarray (B, 27) — sigmoid probabilities
          'active_flags' : np.ndarray (B, 27) — 0/1 at threshold
          'ordinal_probs': np.ndarray (B, 4)  — softmax class probabilities
          'ordinal_class': np.ndarray (B,)    — argmax class index
        """
        self.eval()
        flag_logits, ordinal_logp = self(
            log_tensor, log_mask, new_tensor,
            persona_cat_idx, persona_cont,
        )
        flag_probs    = torch.sigmoid(flag_logits).cpu().numpy()
        ordinal_probs = torch.exp(ordinal_logp).cpu().numpy()
        return {
            'flag_probs':    flag_probs,
            'active_flags':  (flag_probs >= flag_threshold).astype(np.float32),
            'ordinal_probs': ordinal_probs,
            'ordinal_class': ordinal_probs.argmax(axis=-1),
        }


# ───────────────────────────────────────────────────────────────────────────
# 3.  LOSS FUNCTION
# ───────────────────────────────────────────────────────────────────────────

class NutriContextLoss(nn.Module):
    """
    Combined loss for the dual-head model.

    L = w_flag * BCE_with_logits(flag_logits, flag_targets)
      + w_ord  * KL(soft_teacher ‖ soft_pred)

    KL divergence: F.kl_div(log_pred, target, reduction='batchmean')
      — expects log-probabilities as first arg, probabilities as second.
    """

    def __init__(self, w_flag: float = 1.0, w_ord: float = 1.0):
        super().__init__()
        self.w_flag = w_flag
        self.w_ord  = w_ord
        self.bce    = nn.BCEWithLogitsLoss()

    def forward(
        self,
        flag_logits:  torch.Tensor,   # (B, 27)
        ordinal_logp: torch.Tensor,   # (B, 4)  — log-probs
        flag_targets: torch.Tensor,   # (B, 27) — float 0/1
        soft_targets: torch.Tensor,   # (B, 4)  — teacher soft distribution
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (total_loss, bce_component, kl_component).
        """
        bce_loss = self.bce(flag_logits, flag_targets)

        # Clamp soft_targets to avoid log(0) in KL
        soft_targets_safe = soft_targets.clamp(min=1e-8)
        kl_loss = F.kl_div(
            ordinal_logp,
            soft_targets_safe,
            reduction='batchmean',
        )

        total = self.w_flag * bce_loss + self.w_ord * kl_loss
        return total, bce_loss, kl_loss


# ───────────────────────────────────────────────────────────────────────────
# 4.  PYTORCH DATASET
# ───────────────────────────────────────────────────────────────────────────

class NutriContextDataset(Dataset):
    """
    In-memory dataset for (log, new_food, persona, flags, soft_ordinal) tuples.

    Parameters
    ----------
    log_arrays      : list of np.ndarray (K_i, 19) — variable-length logs
    new_arrays      : np.ndarray (N, 19)
    flag_labels     : np.ndarray (N, 27)
    soft_labels     : np.ndarray (N, 4)
    persona_cat_idx : np.ndarray (N, 4) int — categorical persona indices
                      [life_stage, bp, dm, bmi_goal]
    persona_cont    : np.ndarray (N, 5) float — continuous anthros
                      [weight_z, height_z, bmi, age_yr, pal]
    max_log_len     : int — pad/truncate logs to this length
    """

    def __init__(
        self,
        log_arrays:      list[np.ndarray],
        new_arrays:      np.ndarray,
        flag_labels:     np.ndarray,
        soft_labels:     np.ndarray,
        persona_cat_idx: np.ndarray,
        persona_cont:    np.ndarray,
        max_log_len:     int = MAX_LOG_LEN,
    ):
        N = len(new_arrays)
        assert (
            len(log_arrays) == N == len(flag_labels) == len(soft_labels)
            == len(persona_cat_idx) == len(persona_cont)
        ), "All input arrays must have the same first dimension."
        if persona_cat_idx.shape[1] != 4 or persona_cont.shape[1] != N_CONT_ANTHROS:
            raise ValueError(
                f"persona_cat_idx must have second dim = 4 and persona_cont "
                f"second dim = {N_CONT_ANTHROS}"
            )

        self.logs        = log_arrays
        self.news        = new_arrays.astype(np.float32)
        self.flags       = flag_labels.astype(np.float32)
        self.soft        = soft_labels.astype(np.float32)
        self.persona_cat = persona_cat_idx.astype(np.int64)   # for nn.Embedding
        self.persona_con = persona_cont.astype(np.float32)
        self.max_log     = max_log_len

    def __len__(self) -> int:
        return len(self.news)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        log_raw = self.logs[idx]   # (K, 19) or empty (0, 19)
        K = min(len(log_raw), self.max_log)

        log_tensor = np.zeros((self.max_log, N_NUTRIENTS), dtype=np.float32)
        log_mask   = np.zeros(self.max_log, dtype=bool)

        if K > 0:
            log_tensor[:K] = log_raw[:K].astype(np.float32)
            log_mask[:K]   = True

        return {
            'log':         torch.from_numpy(log_tensor),
            'mask':        torch.from_numpy(log_mask),
            'new':         torch.from_numpy(self.news[idx]),
            'flags':       torch.from_numpy(self.flags[idx]),
            'soft':        torch.from_numpy(self.soft[idx]),
            'persona_cat': torch.from_numpy(self.persona_cat[idx]),
            'persona_con': torch.from_numpy(self.persona_con[idx]),
        }


# ───────────────────────────────────────────────────────────────────────────
# 5.  EVALUATION METRICS
# ───────────────────────────────────────────────────────────────────────────

def evaluate_flags(
    model: NutriContextNet,
    loader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute per-flag F1 and macro-average F1 on a DataLoader.
    Returns dict with 'macro_f1' and per-flag F1s.
    """
    from sklearn.metrics import f1_score

    model.eval()
    all_pred, all_true = [], []

    with torch.no_grad():
        for batch in loader:
            log_t  = batch['log'].to(device)
            mask_t = batch['mask'].to(device)
            new_t  = batch['new'].to(device)
            pcat_t = batch['persona_cat'].to(device)
            pcon_t = batch['persona_con'].to(device)
            true_f = batch['flags'].cpu().numpy()

            flag_logits, _ = model(log_t, mask_t, new_t, pcat_t, pcon_t)
            pred_f = (torch.sigmoid(flag_logits).cpu().numpy() >= threshold).astype(int)

            all_pred.append(pred_f)
            all_true.append(true_f.astype(int))

    y_pred = np.concatenate(all_pred, axis=0)
    y_true = np.concatenate(all_true, axis=0)

    results: dict[str, float] = {}
    per_flag = f1_score(y_true, y_pred, average=None, zero_division=0)
    results['macro_f1'] = float(np.mean(per_flag))
    for i, f1 in enumerate(per_flag):
        results[f'f1_flag_{i}'] = float(f1)
    return results


def evaluate_ordinal(
    model: NutriContextNet,
    loader,
    device: torch.device,
) -> dict[str, float]:
    """
    Compute QWK, macro-F1 (hard label from argmax) and mean KL divergence.
    """
    from sklearn.metrics import cohen_kappa_score, f1_score

    model.eval()
    all_logp, all_soft, all_pred, all_true = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            log_t  = batch['log'].to(device)
            mask_t = batch['mask'].to(device)
            new_t  = batch['new'].to(device)
            pcat_t = batch['persona_cat'].to(device)
            pcon_t = batch['persona_con'].to(device)
            soft_t = batch['soft'].cpu().numpy()

            _, ord_logp = model(log_t, mask_t, new_t, pcat_t, pcon_t)
            probs = torch.exp(ord_logp).cpu().numpy()

            all_logp.append(ord_logp.cpu().numpy())
            all_soft.append(soft_t)
            all_pred.append(probs.argmax(axis=-1))
            all_true.append(soft_t.argmax(axis=-1))

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    logp   = np.concatenate(all_logp, axis=0)
    soft   = np.concatenate(all_soft, axis=0)

    # KL divergence (nats)
    soft_safe  = np.clip(soft, 1e-8, 1.0)
    kl_per_row = np.sum(soft_safe * (np.log(soft_safe) - logp), axis=1)
    mean_kl    = float(np.mean(kl_per_row))

    qwk    = float(cohen_kappa_score(y_true, y_pred, weights='quadratic'))
    mac_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    return {'qwk': qwk, 'macro_f1': mac_f1, 'mean_kl': mean_kl}