#!/usr/bin/env python3
"""Scan study_ckpts/ and write manifest.json for `eval_ablation.py eval`.

Each checkpoint is named  <study>__<label>.pt  (e.g. persona__persona_on_s0.pt),
so the eval label is the part after '__', minus '.pt' — exactly the format
parse_label()/infer_w_flag() expect (group + _s<seed>, and wflag<λ> for the
flag-weight sweep). Optional CLI arg picks one study; default = all.
"""
import json, glob, os, sys

root = 'study_ckpts'
only = sys.argv[1] if len(sys.argv) > 1 else None   # e.g. "flagweight"

paths = glob.glob(os.path.join(root, '**', '*.pt'), recursive=True)
man = []
for p in sorted(paths):
    base = os.path.basename(p)
    if '__' not in base:
        continue
    label = base.split('__', 1)[1][:-3]             # strip leading 'study__' and '.pt'
    study = os.path.basename(os.path.dirname(p))
    if only and study != only:
        continue
    man.append({'label': label, 'path': p.replace(os.sep, '/')})

out = 'manifest.json' if not only else f'manifest_{only}.json'
with open(out, 'w') as fh:
    json.dump(man, fh, indent=2)
print(f"{len(man)} checkpoints → {out}")
