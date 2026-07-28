#!/usr/bin/env python3
"""
preprocess_off.py — Slim the full Open Food Facts dump down to a small,
training/Tab-1-compatible dataset containing ALL surviving rows.
=============================================================================

Why this exists
---------------
The raw OFF export is ~9 GB uncompressed (~4M rows x ~200 columns). This script
streams it in chunks (low peak RAM, reads .csv.gz directly), keeps only rows that
pass the mandatory-macro filters, and writes a slim zipped TSV.

Units (IMPORTANT — changed)
---------------------------
Output is now in CANONICAL units and canonical column names (energy in kcal,
sodium/minerals in mg, vitamins in mg/ug), produced by the single canonical
loader `off_loader.scale_raw_off`. This is what the TRAINING loader
(eval_ablation.load_off) and the teacher expect, and app.py's loader is
median-aware/idempotent so it accepts canonical input unchanged (no double-scale).
This fixes the earlier inconsistency where raw units (energy in kJ, sodium in g)
were emitted and then mis-read by the unit-naive training loader.

What it does
------------
  1. Reads only the OFF columns the canonical loader recognizes (+ energy + name).
  2. Per chunk, converts to canonical units via off_loader.scale_raw_off.
  3. Keeps rows passing the mandatory-macro filter:
       non-null energy/protein/fat/carbs; energy 1-900 kcal; macros 0-100 g.
  4. Shuffles (so a prefix read is an unbiased sample) and writes a zipped TSV
     (or plain .tsv with --format tsv).

Usage
-----
    python preprocess_off.py --input en.openfoodfacts.org.products.csv.gz
    python preprocess_off.py --input off.csv.gz --output off_surviving.zip
    python preprocess_off.py --input off.tsv --format tsv --chunksize 100000
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile

import pandas as pd

# Single source for the OFF schema + unit scaling.
from off_loader import (
    NUTRIENTS, OFF_COLUMN_MAP, NAME_CANDIDATES, scale_raw_off,
    _ENERGY_KCAL_SRC, _ENERGY_KJ_SRC,
)

MANDATORY = ['energy_kcal', 'protein_g', 'fat_g', 'carbs_g']
# Raw OFF columns worth reading: mapped nutrients + energy sources + name candidates.
_READ_LOWER = set(OFF_COLUMN_MAP) | set(_ENERGY_KCAL_SRC) | set(_ENERGY_KJ_SRC) | set(NAME_CANDIDATES)


def get_header(path: str) -> list[str]:
    """Read just the header row, handling .gz / .zip / plain."""
    if path.lower().endswith('.zip'):
        with zipfile.ZipFile(path) as zf:
            inner = [n for n in zf.namelist() if n.endswith(('.csv', '.tsv'))]
            if not inner:
                raise ValueError("No .csv/.tsv found inside the ZIP.")
            with zf.open(inner[0]) as fh:
                return pd.read_csv(fh, sep='\t', nrows=0,
                                   encoding='utf-8', encoding_errors='replace').columns.tolist()
    return pd.read_csv(path, sep='\t', nrows=0, compression='infer',
                       encoding='utf-8', encoding_errors='replace').columns.tolist()


def iter_chunks(path: str, usecols: list[str], chunksize: int):
    """Yield DataFrame chunks of `usecols` (read as str to preserve originals)."""
    read_kw = dict(sep='\t', usecols=usecols, dtype=str, chunksize=chunksize,
                   on_bad_lines='skip', encoding='utf-8', encoding_errors='replace')
    if path.lower().endswith('.zip'):
        with zipfile.ZipFile(path) as zf:
            inner = [n for n in zf.namelist() if n.endswith(('.csv', '.tsv'))][0]
            with zf.open(inner) as fh:
                yield from pd.read_csv(fh, **read_kw)
    else:
        yield from pd.read_csv(path, compression='infer', **read_kw)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Slim the full OFF dump to all surviving rows (canonical units).")
    ap.add_argument('--input', required=True,
                    help="Raw OFF file: .csv.gz, .csv, .tsv, or .zip")
    ap.add_argument('--output', default='off_surviving.zip',
                    help="Output path (default: off_surviving.zip)")
    ap.add_argument('--format', choices=['zip', 'tsv'], default='zip',
                    help="Output format. 'zip' is smaller and Tab 1 accepts it.")
    ap.add_argument('--chunksize', type=int, default=250_000,
                    help="Rows per streaming chunk (lower this if RAM is tight).")
    ap.add_argument('--inner-name', default='off_surviving.tsv',
                    help="Name of the .tsv inside the zip (must end .tsv/.csv).")
    ap.add_argument('--seed', type=int, default=42, help="Shuffle seed.")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        return 1

    header = get_header(args.input)
    usecols = [c for c in header if c.lower() in _READ_LOWER]
    if not usecols:
        print("ERROR: no recognized OFF columns in the header.", file=sys.stderr)
        return 1
    print(f"[preprocess] Recognized {len(usecols)} source columns.")
    print(f"[preprocess] Streaming '{args.input}' in {args.chunksize:,}-row chunks "
          f"(scaling to canonical units) …")

    survivors: list[pd.DataFrame] = []
    total_read = 0
    for i, chunk in enumerate(iter_chunks(args.input, usecols, args.chunksize)):
        total_read += len(chunk)
        can = scale_raw_off(chunk)                       # -> canonical units
        e, p, f, c = (can['energy_kcal'], can['protein_g'], can['fat_g'], can['carbs_g'])
        mask = e.notna() & p.notna() & f.notna() & c.notna()
        mask &= e.between(1, 900) & p.between(0, 100) & f.between(0, 100) & c.between(0, 100)
        if mask.any():
            survivors.append(can.loc[mask])
        kept = sum(len(s) for s in survivors)
        print(f"  chunk {i + 1:>3}: read {total_read:>10,} | survivors {kept:>9,}", end='\r')

    print()
    if not survivors:
        print("ERROR: 0 rows survived filtering — check the input file.", file=sys.stderr)
        return 1

    df = pd.concat(survivors, ignore_index=True)
    del survivors

    out_cols = [n for n in NUTRIENTS if n in df.columns]
    if 'product_name' in df.columns:
        out_cols.append('product_name')
    df = df[out_cols].sample(frac=1, random_state=args.seed).reset_index(drop=True)

    if args.format == 'zip':
        out = args.output if args.output.lower().endswith('.zip') else args.output + '.zip'
        df.to_csv(out, sep='\t', index=False,
                  compression={'method': 'zip', 'archive_name': args.inner_name})
    else:
        out = args.output if args.output.lower().endswith(('.tsv', '.csv')) else args.output + '.tsv'
        df.to_csv(out, sep='\t', index=False)

    size_mb = os.path.getsize(out) / 1e6
    survival = 100.0 * len(df) / max(total_read, 1)
    print("-" * 64)
    print("[preprocess] DONE")
    print(f"  rows scanned : {total_read:,}")
    print(f"  rows kept    : {len(df):,}  ({survival:.1f}% survival)")
    print(f"  columns      : {len(out_cols)} (canonical units: energy kcal, sodium mg, ...)")
    print(f"  output       : {out}  ({size_mb:.1f} MB)")
    print("-" * 64)
    return 0


if __name__ == '__main__':
    sys.exit(main())