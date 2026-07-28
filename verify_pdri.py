#!/usr/bin/env python3
"""
verify_pdri.py  (v2)  —  Reproducible audit: does the code's assembled PDRI
rulebook (pdri_reference.PDRI_PERSONAS) match the published FNRI-DOST PDRI 2015
(rev. Sept 2018) summary tables, cell by cell?

This is the "rulebook" proof. The CANON_* tables below are transcribed *directly*
from the official PDF and are independent of the code. The script imports the
assembled PDRI_PERSONAS (what the Teacher actually consumes — target + UL per
nutrient) and asserts every cell against CANON.

Coverage and provenance (each value's home in the PDF):
  energy ............. p.1  Recommended Energy Intakes
  protein RNI ........ p.2  Recommended Nutrient Intakes (Macronutrients)
  vit A / D / C RNI .. p.3  Recommended Nutrient Intakes (Vitamins)
  iron / zinc / Ca /
    Mg / P RNI ....... p.4  Recommended Nutrient Intakes (Minerals)
  Tolerable ULs ...... p.6  Tolerable Upper Intake Levels
                            (where a code band spans two PDF sub-rows, the
                             LOWER / more-restrictive UL is the expected value)

NOT asserted as PDF cells (printed for review, with their real source):
  - Group B (energy-derived from PDRI/WHO): carbs & fat (AMDR x E, p.1),
    sugars (<10%E, p.7), sodium (<2000 mg, p.7), potassium (3510 mg, p.7).
    Children scale by the energy ratio. These are rules, not cells.
  - Group C (NOT PDRI): saturated fat (WHO/AHA 10%E), trans fat (WHO 2018 1%E),
    cholesterol (300 mg general guideline). Labelled as external on purpose.
"""
from pdri_reference import PDRI_PERSONAS

# Code bands, in published order.
BANDS = ['1-2', '3-5', '6-9', '10-12', '13-15', '16-18',
         '19-29', '30-49', '50-59', '60-69', '70+']

# ── CANON: energy (p.1) + protein RNI (p.2), (M, F) per band ─────────────────
CANON_ENERGY = {
    '1-2': (1000, 920), '3-5': (1350, 1260), '6-9': (1600, 1470),
    '10-12': (2060, 1980), '13-15': (2700, 2170), '16-18': (3010, 2280),
    '19-29': (2530, 1930), '30-49': (2420, 1870), '50-59': (2420, 1870),
    '60-69': (2140, 1610), '70+': (1960, 1540),
}
CANON_PROTEIN = {
    '1-2': (18, 17), '3-5': (22, 21), '6-9': (30, 29), '10-12': (43, 46),
    '13-15': (62, 57), '16-18': (72, 61), '19-29': (71, 62), '30-49': (71, 62),
    '50-59': (71, 62), '60-69': (71, 62), '70+': (71, 62),
}

# ── CANON: vitamin RNI (p.3) + mineral RNI (p.4), (M, F) per band ────────────
CANON_RNI = {
    # vitamins — p.3
    'vitamin_a_ug': {  # µgRE
        '1-2': (400, 400), '3-5': (400, 400), '6-9': (400, 400), '10-12': (500, 500),
        '13-15': (700, 500), '16-18': (800, 600), '19-29': (700, 600), '30-49': (700, 600),
        '50-59': (700, 600), '60-69': (700, 600), '70+': (700, 600)},
    'vitamin_d_ug': {  # µg — rises 5→10→15 with age
        '1-2': (5, 5), '3-5': (5, 5), '6-9': (5, 5), '10-12': (5, 5), '13-15': (5, 5),
        '16-18': (5, 5), '19-29': (5, 5), '30-49': (5, 5), '50-59': (10, 10),
        '60-69': (15, 15), '70+': (15, 15)},
    'vitamin_c_mg': {  # mg
        '1-2': (45, 45), '3-5': (45, 45), '6-9': (45, 45), '10-12': (45, 45),
        '13-15': (60, 55), '16-18': (70, 60), '19-29': (70, 60), '30-49': (70, 60),
        '50-59': (70, 60), '60-69': (70, 60), '70+': (70, 60)},
    # minerals — p.4
    'iron_mg': {  # F 13-49 = 28 (bracketed in PDF: diet alone insufficient)
        '1-2': (8, 8), '3-5': (9, 9), '6-9': (10, 9), '10-12': (12, 20),
        '13-15': (19, 28), '16-18': (14, 28), '19-29': (12, 28), '30-49': (12, 28),
        '50-59': (12, 10), '60-69': (12, 10), '70+': (12, 10)},
    'zinc_mg': {
        '1-2': (4.1, 4.0), '3-5': (5.0, 4.8), '6-9': (5.1, 5.0), '10-12': (6.6, 6.1),
        '13-15': (9.2, 7.4), '16-18': (9.0, 7.2), '19-29': (6.5, 4.6), '30-49': (6.5, 4.6),
        '50-59': (6.5, 4.6), '60-69': (6.5, 4.6), '70+': (6.5, 4.6)},
    'calcium_mg': {  # M/F split at 50-59 (750 / 800)
        '1-2': (500, 500), '3-5': (550, 550), '6-9': (700, 700), '10-12': (1000, 1000),
        '13-15': (1000, 1000), '16-18': (1000, 1000), '19-29': (750, 750), '30-49': (750, 750),
        '50-59': (750, 800), '60-69': (800, 800), '70+': (800, 800)},
    'magnesium_mg': {
        '1-2': (60, 60), '3-5': (70, 70), '6-9': (90, 90), '10-12': (150, 160),
        '13-15': (220, 210), '16-18': (265, 230), '19-29': (240, 210), '30-49': (240, 210),
        '50-59': (240, 210), '60-69': (240, 210), '70+': (240, 210)},
    'phosphorus_mg': {
        '1-2': (460, 460), '3-5': (500, 500), '6-9': (500, 500), '10-12': (1250, 1250),
        '13-15': (1250, 1250), '16-18': (1250, 1250), '19-29': (700, 700), '30-49': (700, 700),
        '50-59': (700, 700), '60-69': (700, 700), '70+': (700, 700)},
}

# ── CANON: Tolerable Upper Intake Levels (p.6), per band ─────────────────────
#   Single value per code band. Where the band spans two PDF sub-rows the LOWER
#   (more restrictive) value is expected; the spanned raw rows are noted inline.
CANON_UL = {
    'vitamin_a_ug': {  # p6: 1-2 600 |3 600,4-5 900 |6-8 900,9 1700 |10-12 1700 |13 1700,14-15 2800 |16-18 2800 |adult 3000
        '1-2': 600, '3-5': 600, '6-9': 900, '10-12': 1700, '13-15': 1700, '16-18': 2800,
        '19-29': 3000, '30-49': 3000, '50-59': 3000, '60-69': 3000, '70+': 3000},
    'vitamin_d_ug': {b: 50 for b in BANDS},   # p6: 50 for all bands >= 1y
    'vitamin_c_mg': {  # p6: adult UL DROPS to 1000
        '1-2': 400, '3-5': 400, '6-9': 650, '10-12': 1200, '13-15': 1200, '16-18': 1800,
        '19-29': 1000, '30-49': 1000, '50-59': 1000, '60-69': 1000, '70+': 1000},
    'iron_mg': {
        '1-2': 40, '3-5': 40, '6-9': 40, '10-12': 40, '13-15': 40, '16-18': 45,
        '19-29': 45, '30-49': 45, '50-59': 45, '60-69': 45, '70+': 45},
    'zinc_mg': {
        '1-2': 7, '3-5': 7, '6-9': 12, '10-12': 23, '13-15': 23, '16-18': 34,
        '19-29': 45, '30-49': 45, '50-59': 45, '60-69': 45, '70+': 45},
    'calcium_mg': {  # p6: >70 DROPS to 2000
        '1-2': 2500, '3-5': 2500, '6-9': 2500, '10-12': 3000, '13-15': 3000, '16-18': 3000,
        '19-29': 3000, '30-49': 3000, '50-59': 3000, '60-69': 3000, '70+': 2000},
    'magnesium_mg': {  # supplemental forms (p6 fn b)
        '1-2': 65, '3-5': 65, '6-9': 110, '10-12': 350, '13-15': 350, '16-18': 350,
        '19-29': 350, '30-49': 350, '50-59': 350, '60-69': 350, '70+': 350},
    'phosphorus_mg': {  # p6: >70 DROPS to 3000
        '1-2': 3000, '3-5': 3000, '6-9': 3000, '10-12': 4000, '13-15': 4000, '16-18': 4000,
        '19-29': 4000, '30-49': 4000, '50-59': 4000, '60-69': 4000, '70+': 3000},
}

RNI_NUTRIENTS = list(CANON_RNI.keys())
TOL = 0.05   # exact transcription → tolerance is just float noise


def _close(a, b):
    return abs(float(a) - float(b)) < TOL


def main():
    checks = fails = maternal = 0
    fail_rows: list[str] = []

    # ── 1. energy + protein (p.1 / p.2): keep the detailed per-cell table ────
    print("=" * 64)
    print("BACKBONE — energy (p.1) + protein RNI (p.2)")
    print("-" * 64)
    print(f"{'persona':16}{'field':9}{'sex':4}{'code':>8}{'PDRI':>8}  verdict")
    for key, v in PDRI_PERSONAS.items():
        if key.startswith(('pregnant', 'lactating')):
            maternal += 1
            continue
        band, sex = key.rsplit('_', 1)
        si = 0 if sex == 'm' else 1
        if band not in CANON_ENERGY:
            print(f"{key:16}{'-':9}{sex:4}{'':>8}{'':>8}  UNMAPPED band ({band})")
            continue
        for field, code_field, canon in (
            ('energy', 'energy_kcal', CANON_ENERGY),
            ('protein', 'protein_g', CANON_PROTEIN),
        ):
            checks += 1
            code_val = v[code_field][0]
            pdri_val = canon[band][si]
            ok = _close(code_val, pdri_val)
            fails += not ok
            verdict = 'PASS' if ok else f'FAIL  d={code_val - pdri_val:+g}'
            line = f"{key:16}{field:9}{sex:4}{code_val:>8.0f}{pdri_val:>8}  {verdict}"
            if not ok:
                fail_rows.append(line)
            print(line)

    # ── 2. vitamin + mineral RNI (p.3 / p.4): per-nutrient summary ───────────
    print("\n" + "=" * 64)
    print("MICRONUTRIENT RNI — vitamins (p.3) + minerals (p.4), target = [0]")
    print("-" * 64)
    print(f"{'nutrient':16}{'cells':>8}{'pass':>7}{'fail':>6}   verdict")
    for nut in RNI_NUTRIENTS:
        c = p = 0
        for key, v in PDRI_PERSONAS.items():
            if key.startswith(('pregnant', 'lactating')):
                continue
            band, sex = key.rsplit('_', 1)
            si = 0 if sex == 'm' else 1
            if band not in CANON_RNI[nut]:
                continue
            c += 1
            checks += 1
            code_val = v[nut][0]
            pdri_val = CANON_RNI[nut][band][si]
            ok = _close(code_val, pdri_val)
            p += ok
            fails += not ok
            if not ok:
                fail_rows.append(
                    f"  RNI {nut:16}{key:14}{sex} code={code_val} PDRI={pdri_val}")
        print(f"{nut:16}{c:>8}{p:>7}{c - p:>6}   {'PASS' if p == c else 'FAIL'}")

    # ── 3. Tolerable Upper Intake Levels (p.6): per-nutrient summary ─────────
    print("\n" + "=" * 64)
    print("TOLERABLE UPPER LIMITS — p.6, UL = [1] (lower-of-span where merged)")
    print("-" * 64)
    print(f"{'nutrient':16}{'cells':>8}{'pass':>7}{'fail':>6}   verdict")
    for nut in RNI_NUTRIENTS:
        c = p = 0
        for key, v in PDRI_PERSONAS.items():
            if key.startswith(('pregnant', 'lactating')):
                continue
            band, sex = key.rsplit('_', 1)
            if band not in CANON_UL[nut]:
                continue
            c += 1
            checks += 1
            code_val = v[nut][1]
            pdri_val = CANON_UL[nut][band]
            ok = _close(code_val, pdri_val)
            p += ok
            fails += not ok
            if not ok:
                fail_rows.append(
                    f"  UL  {nut:16}{key:14} code={code_val} PDRI={pdri_val}")
        print(f"{nut:16}{c:>8}{p:>7}{c - p:>6}   {'PASS' if p == c else 'FAIL'}")

    # ── 4. derived (Group B) + external (Group C): printed, NOT asserted ─────
    print("\n" + "=" * 64)
    print("DERIVED / EXTERNAL — not PDRI cells (shown for an adult 19-29 M ref)")
    print("-" * 64)
    ref = PDRI_PERSONAS.get('19-29_m', {})

    def _show(nut, src):
        pair = ref.get(nut, (None, None))
        tgt, ul = pair[0], pair[1]
        ts = round(tgt, 1) if tgt is not None else '-'
        us = round(ul, 1) if ul is not None else '-'
        print(f"  {nut:18} target={str(ts):>8}  UL={str(us):>8}   [{src}]")

    print(" Group B — energy-derived from PDRI / WHO:")
    for nut, src in (('carbs_g', 'AMDR %E, p.1'), ('fat_g', 'AMDR %E, p.1'),
                     ('sugars_g', '<10%E, p.7'), ('sodium_mg', '<2000mg, p.7'),
                     ('potassium_mg', '3510mg, p.7')):
        _show(nut, src)
    print(" Group C — NOT PDRI (external guidelines):")
    for nut, src in (('saturated_fat_g', 'WHO/AHA 10%E'),
                     ('trans_fat_g', 'WHO 2018 1%E'),
                     ('cholesterol_mg', '300mg guideline')):
        _show(nut, src)

    # ── verdict ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    if fail_rows:
        print("MISMATCHES:")
        for r in fail_rows:
            print(r)
        print("-" * 64)
    print(f"checks={checks}  fails={fails}  maternal_review={maternal}")
    if fails == 0:
        print("OK: every non-maternal persona reproduces published PDRI energy,")
        print("    protein, vitamin & mineral RNI, and Tolerable Upper Limits exactly.")
    else:
        print("FAILED: see mismatches above.")


if __name__ == '__main__':
    main()
