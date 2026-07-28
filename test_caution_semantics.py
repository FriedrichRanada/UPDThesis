#!/usr/bin/env python3
"""
test_caution_semantics.py — Phase 3: prove the v2 teacher labels for the RIGHT
reason. Hand-built foods whose correct class a nutritionist would not dispute,
asserted against the real scoring chain. Covers all four classes.

Prereq: the v2 warning_teacher.py is in this folder (TEACHER_VERSION = 2).

Run:  python test_caution_semantics.py
"""
import warning_teacher as wt
from pdri_reference import PDRI_PERSONAS

PDRI = PDRI_PERSONAS['30-49_m']        # representative adult


def cls(food):
    consumed = {n: 0.0 for n in wt.NUTRIENTS}   # single food vs an empty day
    return wt._score_food_class(food, consumed, PDRI)


def _ul(n):
    return wt._pdri_pair(PDRI, n)[1]


def main():
    L = wt.CLASS_LABELS
    base = {'energy_kcal': 200, 'protein_g': 6, 'carbs_g': 20, 'fat_g': 5, 'sugars_g': 2}
    cases = [
        ("clean modest food",
         {'energy_kcal': 120, 'protein_g': 8, 'carbs_g': 15, 'fat_g': 3,
          'sodium_mg': 50, 'sugars_g': 2, 'saturated_fat_g': 1}, {0, 1}),
        ("sodium ~60% of UL (mild)",
         {**base, 'sodium_mg': _ul('sodium_mg') * 0.60}, {1}),
        ("sodium ~90% of UL (approaching)",
         {**base, 'sodium_mg': _ul('sodium_mg') * 0.90}, {2}),
        ("single sodium breach",
         {**base, 'sodium_mg': _ul('sodium_mg') * 1.10}, {2}),
        ("sodium+sugar+satfat breach",
         {'energy_kcal': 300, 'protein_g': 5, 'carbs_g': 25, 'fat_g': 10,
          'sodium_mg': _ul('sodium_mg') * 1.3,
          'sugars_g': _ul('sugars_g') * 1.4,
          'saturated_fat_g': _ul('saturated_fat_g') * 1.3}, {3}),
    ]

    print(f"{'case':34}{'class':16}{'expected':>10}")
    print("-" * 60)
    ok = True
    for name, food, expect in cases:
        c = cls(food); good = c in expect; ok &= good
        print(f"{name:34}{L[c]:16}{('ok' if good else 'FAIL'):>10}")

    print("\n" + ("ALL PASS" if ok else "SOME FAILED -- adjust band knobs"))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
