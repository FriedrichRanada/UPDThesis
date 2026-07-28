#!/usr/bin/env python3
"""
thin_class_diagnostic.py — is a thin ordinal class actually broken, or just badly measured?

Any thin ordinal class (set by --class_idx; e.g. Acceptable=1, Caution=2) is a
narrow band in the teacher rulebook. Under random sampling it may be the argmax
of only a small fraction of triples, so a stratified eval set gathers too few
rows for a stable per-class F1. This script settles the question, at natural
prevalence, before any retraining:

  1. REJECTION-SAMPLE Caution. Generate triples in bulk with the real teacher,
     keep the ones whose soft-label argmax == Caution (and, for free, the ones
     that merely carry real Caution mass), recycle the rest.
  2. MEASURE three mixture-free ways:
       (a) recall + confusion FROM true-Caution   — where do real Cautions go?
       (b) calibration of predicted P(Caution)     — on Caution-PRESENT samples
       (c) spurious-Caution rate on a random pool   — false-positive tendency
  3. VERDICT: measurement artifact vs genuine model weakness vs structural.

It also caches the balanced Caution sets (.npz) so the same draws can rebuild a
trustworthy eval set OR be injected into training if a retrain is warranted.

NOTE: the teacher is CPU/numpy — a GPU does NOT speed up sampling, only model
inference. Rejection sampling is the time cost; it is a one-time, cached build.

Run:
    python thin_class_diagnostic.py \
        --off_path data/off_clean.parquet \
        --ckpt checkpoints/persona_on_s0.pt \
        --class_idx 1 \
        --target_argmax 2000 --target_present 4000 --tau 0.20 \
        --n_random 30000 --device cuda --out accept_diag

Outputs (under --out): target_argmax_eval.npz, target_present_eval.npz,
thin_class_diagnostic.txt (the printed report).
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

# --- reuse the project's real machinery (no reimplementation, no divergence) ---
from train_nutricontext import generate_dataset, load_model
from nutricontext_model import NutriContextDataset, N_CLASSES
from eval_ablation import load_off, EvalSet, collect_predictions
from warning_teacher import CLASS_LABELS

TARGET_IDX = 2   # which ordinal class to diagnose; override via --class_idx


def _label(c: int) -> str:
    return CLASS_LABELS[c] if c < len(CLASS_LABELS) else f"class_{c}"


# ───────────────────────────────────────────────────────────────────────────
# 1.  REJECTION SAMPLING
# ───────────────────────────────────────────────────────────────────────────
def collect_target(off_df, target_argmax, target_present, tau,
                    n_perturb, seed, chunk, max_draws):
    """Draw triples in chunks; keep Caution-argmax rows and Caution-present rows.

    Returns two slices (argmax, present), each a dict of stacked arrays, plus
    sampling stats. `present` excludes rows already in `argmax` to avoid double
    counting (argmax rows trivially carry mass)."""
    A = {k: [] for k in ('logs', 'news', 'flags', 'softs', 'pcat', 'pcont')}
    P = {k: [] for k in ('logs', 'news', 'flags', 'softs', 'pcat', 'pcont')}
    n_a = n_p = drawn = it = 0
    t0 = time.time()

    while n_a < target_argmax and drawn < max_draws:
        logs, news, flags, softs, pcat, pcont = generate_dataset(
            off_df, n_samples=chunk, n_perturb=n_perturb, seed=seed + it,
        )
        it += 1
        drawn += chunk
        cls = softs.argmax(axis=1)
        am = cls == TARGET_IDX                       # argmax is Caution
        pr = (softs[:, TARGET_IDX] >= tau) & ~am     # carries mass, not argmax

        def _take(dst, mask, cap):
            idx = np.where(mask)[0]
            cur = sum(len(s) for s in dst['softs'])   # rows kept so far
            room = (cap - cur) if cap is not None else len(idx)
            if room <= 0:
                return 0
            idx = idx[:room]
            dst['logs'].append([logs[i] for i in idx])
            for key, arr in (('news', news), ('flags', flags),
                             ('softs', softs), ('pcat', pcat), ('pcont', pcont)):
                dst[key].append(arr[idx])
            return len(idx)

        n_a += _take(A, am, target_argmax)
        n_p += _take(P, pr, target_present)

        rate = n_a / max(drawn, 1)
        eta = ((target_argmax - n_a) / rate / chunk * (time.time() - t0) / it
               if rate > 0 else float('inf'))
        print(f"  draws={drawn:>10,}  caution_argmax={n_a:>5,}/{target_argmax}  "
              f"present={n_p:>6,}  hit={rate*100:.3f}%  eta~{eta/60:5.1f} min",
              flush=True)

    def _stack(d):
        if not d['softs']:
            return None
        logs = [row for chunk_list in d['logs'] for row in chunk_list]
        out = {'logs': logs}
        for key in ('news', 'flags', 'softs', 'pcat', 'pcont'):
            out[key] = np.concatenate(d[key], axis=0)
        return out

    stats = dict(drawn=drawn, hit_rate=n_a / max(drawn, 1),
                 n_argmax=n_a, n_present=n_p, chunks=it)
    return _stack(A), _stack(P), stats


# ───────────────────────────────────────────────────────────────────────────
# 2.  INFERENCE
# ───────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, slice_dict, device, batch=512):
    """Run the model on a slice → (ord_logp [N,5], soft_true [N,5])."""
    ds = EvalSet(
        dataset=NutriContextDataset(
            slice_dict['logs'], slice_dict['news'], slice_dict['flags'],
            slice_dict['softs'], slice_dict['pcat'], slice_dict['pcont'],
        ),
        persona_cat=slice_dict['pcat'],
    )
    _, op, _, st = collect_predictions(model, ds.loader(batch), device)
    return op, st


# ───────────────────────────────────────────────────────────────────────────
# 3.  METRICS
# ───────────────────────────────────────────────────────────────────────────
def recall_and_confusion(op, st):
    """On a true-Caution slice: recall + normalized prediction distribution."""
    y_true = st.argmax(1)
    y_pred = op.argmax(1)
    K = st.shape[1]                         # class count from the data, not a constant
    m = y_true == TARGET_IDX
    n = int(m.sum())
    if n == 0:
        return dict(n=0)
    dist = np.bincount(y_pred[m], minlength=K).astype(float) / n
    return dict(n=n, recall=float((y_pred[m] == TARGET_IDX).mean()),
                pred_dist={_label(c): round(float(dist[c]), 4) for c in range(K)})


def calibration(op, st, n_bins=10):
    """On Caution-present samples: predicted P(Caution) vs true Caution mass."""
    p_pred = np.exp(op[:, TARGET_IDX])     # op is log-softmax
    p_true = st[:, TARGET_IDX]
    if len(p_pred) == 0:
        return dict(n=0)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(p_pred, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            rows.append((round(float(p_pred[sel].mean()), 3),
                         round(float(p_true[sel].mean()), 3), int(sel.sum())))
    ece = float(np.mean(np.abs(p_pred - p_true)))  # mass-level abs calib error
    return dict(n=len(p_pred), mean_pred=float(p_pred.mean()),
                mean_true=float(p_true.mean()), abs_calib_err=ece,
                reliability=rows)


def spurious_rate(op, st):
    """On a representative pool: predicted vs true target-class prevalence."""
    return dict(n=len(st),
                true_prev=float((st.argmax(1) == TARGET_IDX).mean()),
                pred_prev=float((op.argmax(1) == TARGET_IDX).mean()))


# ───────────────────────────────────────────────────────────────────────────
# 4.  VERDICT
# ───────────────────────────────────────────────────────────────────────────
def verdict(rec, cal, tlabel="the target class"):
    r = rec.get('recall', 0.0)
    ace = cal.get('abs_calib_err', 1.0)
    if r >= 0.50 and ace <= 0.12:
        return (f"MEASUREMENT ARTIFACT. The model recovers {tlabel} well; the tiny "
                "stratified n was purely an eval-sampling problem. Rebuild the eval "
                "set from the cached balanced slice and re-report. No retraining needed.")
    if r < 0.50 and ace <= 0.12:
        return (f"STRUCTURAL, NOT BROKEN. The model puts well-calibrated mass on "
                f"{tlabel} but rarely argmaxes it — expected for a thin boundary "
                "class under soft labels. Report it via calibration/KL, not "
                "argmax-F1. Retraining is optional and may cost headline QWK.")
    return (f"GENUINE WEAKNESS. The model under-represents {tlabel} mass "
            "(poor calibration). A class-balanced retrain (inject the cached "
            "draws, upweight their KL) is justified. Watch QWK for "
            "trade-off, and report the balancing as its own ablation arm.")


# ───────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--off_path', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--class_idx', type=int, default=2,
                    help='Ordinal class to diagnose (e.g. 1=Acceptable, 2=Caution).')
    ap.add_argument('--target_argmax', type=int, default=500,
                    help='How many true-argmax rows of the target class to collect.')
    ap.add_argument('--target_present', type=int, default=2000)
    ap.add_argument('--tau', type=float, default=0.20)
    ap.add_argument('--n_random', type=int, default=30000)
    ap.add_argument('--n_perturb', type=int, default=5)
    ap.add_argument('--chunk', type=int, default=50000)
    ap.add_argument('--max_draws', type=int, default=8_000_000)
    ap.add_argument('--seed', type=int, default=777)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--calib_on_present', action='store_true',
                    help='Use the censored present-slice for the verdict ACE (old '
                         'behaviour). Default: calibrate on the representative pool.')
    ap.add_argument('--out', default='thin_class_diag')
    args = ap.parse_args()

    # Windows consoles default to cp1252, which can't encode the arrows/ellipses
    # this script prints — force UTF-8 so redirected logs don't crash mid-run.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    global TARGET_IDX
    TARGET_IDX = args.class_idx
    TLABEL = _label(TARGET_IDX)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    log_lines: list[str] = []

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True); log_lines.append(s)

    say(f"[diag] loading OFF: {args.off_path}")
    off_df = load_off(args.off_path)
    say(f"[diag] loading checkpoint: {args.ckpt} (device={device})")
    model = load_model(args.ckpt, device_str=str(device)); model.eval()

    say(f"[diag] rejection-sampling {TLABEL} "
        f"(target argmax={args.target_argmax}, present={args.target_present}, "
        f"tau={args.tau}) — teacher is CPU-bound, be patient …")
    A, P, stats = collect_target(
        off_df, args.target_argmax, args.target_present, args.tau,
        args.n_perturb, args.seed, args.chunk, args.max_draws,
    )
    say(f"[diag] sampling done: {stats}")
    if A is None:
        say("[diag] FATAL: collected zero Caution-argmax rows. Raise "
            "--max_draws or lower --tau."); sys.exit(1)

    # cache balanced sets for eval-rebuild / training injection
    for name, S in (('target_argmax_eval', A), ('target_present_eval', P)):
        if S is None:
            continue
        np.savez_compressed(out / f"{name}.npz",
                            logs=np.array(S['logs'], dtype=object),
                            news=S['news'], flags=S['flags'], softs=S['softs'],
                            pcat=S['pcat'], pcont=S['pcont'])
        say(f"[diag] cached → {out / (name + '.npz')}  (n={len(S['softs']):,})")

    # representative pool for prevalence / spurious rate
    say(f"[diag] drawing representative pool (n={args.n_random:,}) …")
    rlogs, rnews, rflags, rsofts, rpcat, rpcont = generate_dataset(
        off_df, n_samples=args.n_random, n_perturb=args.n_perturb,
        seed=args.seed - 1)
    R = dict(logs=rlogs, news=rnews, flags=rflags, softs=rsofts,
             pcat=rpcat, pcont=rpcont)

    # ---- inference ----
    op_a, st_a = predict(model, A, device)
    op_p, st_p = (predict(model, P, device) if P is not None else (None, None))
    op_r, st_r = predict(model, R, device)

    rec = recall_and_confusion(op_a, st_a)
    cal_present = (calibration(op_p, st_p) if op_p is not None
                   else calibration(op_a, st_a))   # censored slice (reference only)
    cal_pool = calibration(op_r, st_r)             # representative calibration
    spur = spurious_rate(op_r, st_r)

    # Verdict keys off the representative pool unless --calib_on_present forces the
    # old (censored) behaviour. The present slice undercounts true mass by
    # construction (mass>=tau AND not-argmax), so its ACE is not trustworthy.
    cal_for_verdict = cal_present if args.calib_on_present else cal_pool

    say("\n" + "=" * 70)
    say(f"THIN-CLASS DIAGNOSTIC REPORT — target: {TLABEL} (idx {TARGET_IDX})")
    say("=" * 70)
    say(f"sampling hit-rate (argmax=={TLABEL}): {stats['hit_rate']*100:.4f}%  "
        f"({stats['n_argmax']:,} kept of {stats['drawn']:,} drawn)")
    say(f"\n(a) RECALL on true-{TLABEL}  (n={rec['n']:,})")
    say(f"    recall({TLABEL}) = {rec.get('recall', float('nan')):.3f}")
    say(f"    where true-{TLABEL} rows are predicted: {rec.get('pred_dist')}")
    say(f"\n(b) CALIBRATION on random pool  (n={cal_pool['n']:,}) — HEADLINE")
    say(f"    mean predicted P({TLABEL}) = {cal_pool.get('mean_pred', float('nan')):.3f}")
    say(f"    mean true    P({TLABEL})  = {cal_pool.get('mean_true', float('nan')):.3f}")
    say(f"    abs calibration error    = {cal_pool.get('abs_calib_err', float('nan')):.3f}")
    say(f"    reliability [pred, true, n]: {cal_pool.get('reliability')}")
    say(f"\n(b') CALIBRATION on {TLABEL}-present  (n={cal_present['n']:,}, tau={args.tau}) "
        f"— CENSORED slice, reference only")
    say(f"    abs calibration error    = {cal_present.get('abs_calib_err', float('nan')):.3f}")
    say(f"\n(c) PREVALENCE on random pool  (n={spur['n']:,})")
    say(f"    true {TLABEL} prevalence = {spur['true_prev']*100:.3f}%")
    say(f"    pred {TLABEL} prevalence = {spur['pred_prev']*100:.3f}%")
    say("\n" + "-" * 70)
    say("VERDICT: " + verdict(rec, cal_for_verdict, TLABEL))
    say("=" * 70)

    (out / "thin_class_diagnostic.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\n[diag] report saved → {out / 'thin_class_diagnostic.txt'}")


if __name__ == '__main__':
    main()
