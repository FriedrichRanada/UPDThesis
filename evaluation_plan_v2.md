# Evaluation Plan v2 — Component Contribution & Validation

**Project:** ClinicalNutri / NutriContext — personalized nutritional risk assessment (Deep Sets student approximating a deterministic PDRI/CPG/WHO teacher).
**Ordinal head:** 4 classes — Slots In, Acceptable, Caution, Budget Breaker.
**What changed from v1 of this plan:** evidence is sorted into tiers by *the kind of claim it supports*. Only genuine in/out design ablations that are honestly judged on QWK enter the ranked contribution ladder. Soft-vs-hard, though a real ablation, is judged on **calibration** (its actual effect), so it lives in a calibration panel — not the QWK ladder — with its unranked ΔQWK still shown for transparency. Sweeps and curves (λ_f, training size) are supporting panels. Teacher-side changes (v1→v2) are **out of scope for this document** and deferred to a separate comparison study. This stops the ladder from mixing "does X earn its place on ordinal accuracy" with "how much data / which setting / how well-calibrated."

---

## 0. Why this structure

A contribution ladder (tornado chart) makes exactly one claim: *ranked by effect on ordinal accuracy (QWK)*. A bar belongs only if (i) it's a component you can turn **on or off** with everything else fixed, **and** (ii) its honest effect is on QWK. Soft-vs-hard fails (ii): its real effect is on *calibration*, not QWK. Putting it on a QWK-ranked ladder — even with an annotation — tells the reader "judge this by QWK" while whispering "but actually don't," which buries the result one layer down. So it moves to the calibration panel where its result lives, with its ΔQWK still shown unranked so nothing looks hidden. Sweeps (λ_f, training size) answer *what setting / how much* — curves, not single Δs. A lever that changes the teacher's labels moves the answer key, so its Δ is not a performance comparison at all (out of scope here).

So: ranked QWK ladder (A), supporting panels including the calibration panel where soft-vs-hard lives (B), and teacher-side work deferred out of scope (C).

---

## 1. Shared protocol (applies to every study in every tier)

1. **One fixed held-out eval set.** Generated once, scored in every run, never regenerated between conditions. **This batch reuses the certified-v2 `study_evalset.npz`** (verified: per-class prevalence 25/25/25/25 — only reachable when all four classes populate quota, which is the v2 property; a v1 cache with Caution at 0.2% would starve and skew). The persona arm (A1) already scored on this exact cache, so every later arm (A2 and all Tier B panels) must load the *same* file. **Never delete or regenerate `study_evalset.npz` mid-sweep** — doing so silently re-grounds the already-run arms and breaks comparability. This is the last contamination surface.
2. **The deterministic teacher is ground truth.** Every model is scored against the teacher's RNG-free outputs (27 binary flags from `compute_warning_flags`; the deterministic 4-class ordinal from `_score_food_class`). Training-label smoothing never changes the evaluation key.
3. **Primary metric:** quadratic weighted kappa (QWK) on the ordinal head. **Secondary:** flag macro-F1, plus EMD / macro-MAE (ordinal-aware) and calibration (Brier / ECE) where relevant.
4. **Seeds:** every condition trained with ≥ 3 seeds. Report mean ± std and a paired test (paired *t* or Wilcoxon across seeds) for each Δ vs baseline.
5. **One baseline:** every Δ measured against a single full-model reference (`persona_on`, deepsets, soft, λ_f = 1.0), trained under canonical settings.
6. **Honesty rule:** a Δ whose error bars cross zero is reported as *no significant effect* (n.s.), not ranked as if it mattered. A null is a valid result.
7. **Interaction caveat:** leave-one-out measures each part's *marginal* contribution given everything else present. Bars do not sum.

**Validity rule (what may enter the ladder):** *model-side* levers change the model or the training labels but leave the eval ground truth fixed → comparable Δs → ladder-eligible. *Teacher-side* levers change the teacher's labels (the answer key itself) → Tier C, never the ladder. The soft-label perturbation is model-side *only because* evaluation is always against the fixed deterministic hard class (rule 2).

---

## Tier A — Contribution ladder (ranked design ablations)

In/out levers whose honest effect is on QWK, scored against the fixed teacher, seed-averaged, n.s.-annotated. **This is the tornado chart.** Soft-vs-hard is a real ablation but is judged on calibration, so it is **not** here — see Tier B's calibration panel.

### A1. Persona conditioning — *is clinical-profile conditioning load-bearing?*  **[DONE]**
- **Vary:** `use_persona = True` vs `False` (zero-mask the persona embedding at forward time; identical parameter count).
- **Measure:** QWK overall and stratified across clinical bins (hypertensive / diabetic / child / pregnant / BMI-goal).
- **Result:** persona_on QWK 0.9667 ± 0.0004 vs persona_off 0.8910 ± 0.0031 → **Δqwk −0.076**, n = 3, non-overlapping. flag-F1 also drops (0.908 → 0.891). Gap is real, not noise.
- **Claim it buys:** the headline. The model conditions on profile rather than ignoring it.
- **Basis:** Ablation study (Meyes et al., 2019).

### A2. Set aggregation — *does Deep Sets beat naive pooling?*
- **Vary:** Deep Sets mean+max pooling vs naive sum/mean "bag-of-nutrients."
- **Measure:** QWK and flag macro-F1.
- **Framing (honest):** this is a **sanity baseline**, not a close contest. A large win is expected and is table-stakes; the only surprising outcome would be naive coming close, which would itself be worth investigating. Pre-empts the examiner's "why not just average the food vectors?"
- **Basis:** Deep Sets (Zaheer et al., 2017).

> **Ladder = A1, A2.** Ranked by |ΔQWK|, seed error bars, n.s. annotated. Soft-vs-hard's ΔQWK appears unranked in the all-arms strip (Reporting), not as a ranked bar. Nothing else goes in this figure.

---

## Tier B — Supporting panels (calibration, curves & sweeps; not ranked)

Each answers a question the QWK ladder can't. Reported as their own plots, explicitly **not** ladder bars.

### B1. Soft vs hard labels — *do soft ordinal targets help, and how?*  **[calibration panel — A2's real home]**
- **Vary:** `n_perturb = 0` (hard, deterministic) vs `n_perturb = 10` (soft). Binary existence contrast.
- **Measure — all three ordinal-calibration metrics: ACE, EMD, and mean-KL** (not just one), plus ΔQWK reported unranked for completeness.
- **Why here, not the ladder:** the teacher *natively* produces soft ordinal labels (the MC-perturbation distribution); hard labels discard that. On QWK the gap is usually small, but on calibration soft labels typically win clearly — that is their whole point. Judging this on ΔQWK alone would bar the project's most-defensible soft-label result. **Predicted direction:** soft wins on calibration. If it wins on all three metrics it's unimpeachable; if it splits, that's an honest, interesting result about *which kind* of calibration soft labels buy.
- **Basis:** Label smoothing / soft targets (Müller et al., 2019; Szegedy et al., 2016).
- **Note:** the 2.5–20% *bandwidth sweep* is separate again — see B4 (robustness), distinct from this *existence* contrast.

### B2. Flag-head weight λ_f sweep — *is the dual-head design justified as a regularizer?*
- **Vary:** λ_f ∈ {0, 0.25, 0.5, 1.0}. **The λ_f = 0 arm is the load-bearing one** — flag head fully off, trunk on the ordinal task alone. Without it the panel cannot answer the question its own existence raises.
- **Measure:** ordinal QWK vs λ_f (does the aux task regularize the trunk?) **and** flag macro-F1 vs λ_f.
- **The question this panel must answer:** warnings are served from the deterministic teacher at inference, never from this head — so if λ_f turns out n.s. on QWK *and* the flag output is never used downstream, a sharp examiner asks "why is the flag head in the architecture at all?" The defensible answer is auxiliary-task regularization of the shared trunk — **but only if λ_f > 0 shows *some* effect over λ_f = 0** (a QWK lift, faster convergence, or a cleaner trunk representation). Report that comparison explicitly. If λ_f = 0 matches λ_f = 1 on every axis, state plainly that the flag head is not load-bearing for the ordinal head and is justified (if at all) on engineering grounds, not QWK.
- **Basis:** Multi-task / auxiliary-task learning (Ruder, 2017).

### B3. Training-set-size learning curve — *how much data is enough?*
- **Vary:** N ∈ {50k, 100k, 250k, 500k} (extend to 1M if time); fixed eval set; ≥ 3 seeds per size.
- **Measure:** QWK and **working-flag** macro-F1 vs N on log axes; mark the knee.
- **Trap to avoid:** structurally absent flags (trans-fat, cholesterol; F1 ≈ 0 from OFF declaration sparsity) flatten an all-flag curve and hide the real plateau — report the **working-flag subset** separately from the all-flag aggregate.
- **Why a panel, not a bar:** answers data sufficiency, not component contribution. Justifies the chosen training size and the 32 GB-laptop footprint.
- **Basis:** Learning curves (Viering & Loog, 2022; Hestness et al., 2017).

### B4. Soft-label bandwidth robustness — *why 5%?*
- **Vary:** perturbation magnitude ∈ {2.5%, 5%, 10%, 20%}.
- **Measure:** QWK and ECE vs magnitude (sensitivity plot).
- **Claim it buys:** if metrics are flat across the band, 5% is not load-bearing and is a defensible conservative midpoint. The robustness defense, distinct from B1's *existence* contrast.

---

## Tier C — Teacher-side & fidelity — **OUT OF SCOPE for this document**

Teacher-side levers (v1→v2 teacher redefinition; `PAL_ref` per-band vs fixed; persona-definition fidelity) move the answer key itself, so a Δ across them is not a performance comparison and cannot enter the ladder. **They are deferred to a separate teacher-comparison study** and are not run or reported in this batch.

One forward-compatibility note so that future study shares ground truth: it should reuse the same certified-v2 `study_evalset.npz` used here, so the eventual v1→v2 contrast sits on one provenance-certain eval set with Tier A and the Tier B panels. Do not regenerate that cache.

> The v1→v2 contrast remains the project's biggest single Δ (Caution 0.2% → 28%) and the spine of the overall thesis argument — it simply lives in the teacher-validation chapter, not this evaluation plan.

---

## Validation results already in hand (cite, don't re-run)

- **Thin-class natural-prevalence diagnostic** (`thin_class_diagnostic.py`, 3 seeds, v2 persona_on checkpoints):
  - Acceptable: recall **0.835 ± 0.011**, pool ACE **0.023 ± 0.002**, prevalence 5.53% → 5.50%.
  - Caution: recall **0.928 ± 0.006**, pool ACE **0.055 ± 0.001**, prevalence 28.16% → 28.42%.
  - **Reads as:** both thin classes are genuinely learned at natural prevalence, well-calibrated, prevalence-matched — not merely separable on a balanced eval. Recall measured on rejection-sampled true-class slices (n = 2000); calibration/prevalence on the 30k representative pool.
- **Headline student:** QWK 0.97 (confirm seed-averaged before final write-up; the single-seed 50k eval is separability evidence, not natural-prevalence accuracy).

---

## Reporting & figures

- **Contribution ladder (tornado):** A1, A2 only, sorted by |ΔQWK|, seed error bars, n.s. annotated.
- **All-arms ΔQWK strip:** every model-side arm's ΔQWK including soft-vs-hard — *unranked*, for transparency, so nothing looks hidden. Distinct from the ranked ladder.
- **Calibration panel:** B1 — soft vs hard on ACE, EMD, and mean-KL (+ unranked ΔQWK).
- **Flag-head panel:** B2 — QWK and flag-F1 vs λ_f, with the λ_f=0 vs λ_f>0 comparison called out.
- **Learning curve:** B3 — QWK and working-flag F1 vs N, log axes, knee marked.
- **Robustness panel:** B4 — QWK and ECE vs bandwidth.
- All figures from real results only — no placeholder bars.

---

## What is owed before write-up

1. **Run the four unrun model-side studies, 3 seeds each, reusing the certified-v2 `study_evalset.npz`:** `aggregation` (A2), `softlabel` (B1), `flagweight` (B2), `samplesize` (B3). Do **not** pass `--off` in a way that regenerates the eval cache — the existing certified cache must be loaded so every arm shares A1's ground truth.
2. **Confirm headline QWK is seed-averaged** (the earlier summary had n_seeds = 1, blank std).
3. **Persona sub-group (deferred):** anthropometric vs clinical vs life-stage masking is **not wired** in `eval_ablation.py` and needs new variants. Include only if the methods chapter explicitly claims "which part of persona." Otherwise roadmap.
4. **v1→v2 teacher contrast — not this document.** Deferred to the separate teacher-comparison study (Tier C), to reuse this same eval cache when run.

---

## Roadmap (run only if core leaves time)

1. Persona sub-group ablation (anthro vs clinical vs life-stage) — needs new registry variants.
2. Ordinal-aware loss: KL-to-soft vs CE vs CORAL/CORN.
3. Class-weighting / focal loss for the weak flags (e.g. persistent-protein-deficit, F1 ≈ 0.385).
4. Capacity sweep (trunk width / embedding dims) to support the ~57k-param right-sizing story.
5. Permutation feature importance over the 19 nutrients (no retraining).

---

## References

- Meyes, R., Lu, M., de Puiseau, C. W., & Meisen, T. (2019). *Ablation Studies in Artificial Neural Networks.* arXiv:1901.08644.
- Zaheer, M., et al. (2017). *Deep Sets.* NeurIPS 30. arXiv:1703.06114.
- Ruder, S. (2017). *An Overview of Multi-Task Learning in Deep Neural Networks.* arXiv:1706.05098.
- Müller, R., Kornblith, S., & Hinton, G. (2019). *When Does Label Smoothing Help?* NeurIPS 32. arXiv:1906.02629.
- Szegedy, C., et al. (2016). *Rethinking the Inception Architecture for Computer Vision.* CVPR. arXiv:1512.00567.
- Viering, T., & Loog, M. (2022). *The Shape of Learning Curves: A Review.* IEEE TPAMI. arXiv:2103.10948.
- Hestness, J., et al. (2017). *Deep Learning Scaling is Predictable, Empirically.* arXiv:1712.00409.
- *Using learning curves to evaluate sample size for ML prediction models* (Malaria Journal, 2025). PMC12291394.

*QWK = Cohen's quadratic weighted kappa; ECE = expected calibration error; ACE = absolute calibration error (mass-level).*
