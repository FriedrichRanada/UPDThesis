"""
recommender/policy.py — target-proposing policy over the FROZEN student.
=======================================================================
The policy reads the SAME representation the student scores on (P3): it borrows
the frozen student's FoodEncoder (for the log) and PersonaEncoder, reproduces the
student's own log pooling, and feeds [log_summary, persona_emb] to a small MLP
that emits a 19-d nutrient TARGET through softplus (>= 0, keeps gradients alive —
the student's input transform clamps at 0, which would otherwise kill them).

Only the MLP head trains. The borrowed encoders stay frozen; gradient from the
student's risk flows THROUGH them to the proposed target and stops at the head.
"""
from __future__ import annotations
import torch
import torch.nn as nn

from nutricontext_model import N_NUTRIENTS, DIM_PERSONA


def log_summary(model, log_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
    """Reproduce the student's own log pooling using its frozen encoder, for
    whichever pool the checkpoint uses (headline = 'deepsets_sum' = sum+max)."""
    log_emb = model.encoder(log_t)                       # (B, L, 64)
    mask_f = mask_t.unsqueeze(-1).float()
    any_valid = mask_t.any(dim=1, keepdim=True).float()
    if model.pool == 'naive':
        n_valid = mask_f.sum(dim=1).clamp(min=1)
        mean_raw = (log_t * mask_f).sum(dim=1) / n_valid
        agg = model.encoder(mean_raw) * any_valid
        return torch.cat([agg, agg], dim=1)
    sum_emb = (log_emb * mask_f).sum(dim=1)
    n_valid = mask_f.sum(dim=1).clamp(min=1)
    mean_pool = (sum_emb / n_valid) * any_valid
    masked_for_max = log_emb + (1.0 - mask_f) * (-1e9)
    max_pool, _ = masked_for_max.max(dim=1)
    max_pool = max_pool * any_valid
    sum_pool = sum_emb * any_valid
    if model.pool == 'deepsets_sum':
        return torch.cat([sum_pool, max_pool], dim=1)
    if model.pool == 'deepsets_all':
        return torch.cat([mean_pool, max_pool, sum_pool], dim=1)
    return torch.cat([mean_pool, max_pool], dim=1)


class TargetPolicy(nn.Module):
    """(log, persona) -> proposed 19-d nutrient target. Uses the frozen student's
    encoders; only `head` is trainable."""

    def __init__(self, student, hidden: int = 128):
        super().__init__()
        self.student = student                # frozen; not registered as trainable
        # infer log-summary width from the student's pool
        n_pools = 3 if student.pool == 'deepsets_all' else 2
        enc_out = student.encoder.net[-2].out_features  # 64
        ctx_dim = enc_out * n_pools + DIM_PERSONA
        self.head = nn.Sequential(
            nn.Linear(ctx_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_NUTRIENTS),
            nn.Softplus(),                    # target >= 0, differentiable
        )

    def forward(self, log_t, mask_t, pcat, pcon) -> torch.Tensor:
        ls = log_summary(self.student, log_t, mask_t)
        pe = self.student.persona_encoder(pcat, pcon)
        return self.head(torch.cat([ls, pe], dim=1))     # (B, 19), >= 0

    # keep the student out of the policy's own parameter set / state_dict
    def trainable_parameters(self):
        return self.head.parameters()
