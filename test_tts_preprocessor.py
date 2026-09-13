# -*- coding: utf-8 -*-
"""Script de test pour le module tts_preprocessor."""
import sys
import os

# Forcer UTF-8 pour stdout sur Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tts_preprocessor import (
    apply_phonetic_map,
    normalize_for_tts,
    add_natural_pauses,
    prepare_for_tts,
)

passed = 0
failed = 0


def test(name, func, input_text, expected_substring=None):
    global passed, failed
    try:
        result = func(input_text)
        ok = True
        if expected_substring and expected_substring not in result:
            ok = False
        status = "✓ PASS" if ok else "✗ FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"  {status}: {name}")
        print(f"    Input:    {input_text}")
        print(f"    Output:   {result}")
        if not ok:
            print(f"    Expected: {expected_substring}")
        print()
    except Exception as e:
        failed += 1
        print(f"  ✗ ERROR: {name} -> {e}")
        print()


print("=" * 60)
print("Tests du module tts_preprocessor.py")
print("=" * 60)
print()

# --- Test apply_phonetic_map ---
print("--- apply_phonetic_map ---")
test(
    "Emprunts français: كارت ناسي",
    apply_phonetic_map,
    "بغيت نصاوب كارت ناسي",
    "كارْطْ ناسِي",
)
test(
    "Emprunts français: باسبور",
    apply_phonetic_map,
    "خاصني باسبور",
    "باسْبُورْ",
)
test(
    "Mot Darija: بغيت",
    apply_phonetic_map,
    "بغيت نمشي",
    "بْغِيتْ",
)
test(
    "Expression longue prioritaire: كارت ناسيونال > كارت ناسي",
    apply_phonetic_map,
    "كارت ناسيونال",
    "كارْطْ ناسْيُونالْ",
)
test(
    "Terme admin: البطاقة الوطنية",
    apply_phonetic_map,
    "البطاقة الوطنية",
    "الْبِطاقَة الْوَطَنِيَّة",
)

# --- Test normalize_for_tts ---
print("--- normalize_for_tts ---")
test(
    "Montants: 75 درهم",
    normalize_for_tts,
    "خلص 75 درهم",
    "خَمْسَة وْسَبْعِينْ",
)
test(
    "Abréviations: CNIE",
    normalize_for_tts,
    "خاصك CNIE",
    "كارْطْ ناسِي",
)
test(
    "Slash → أو",
    normalize_for_tts,
    "كارت ناسي/باسبور",
    "أَوْ",
)

# --- Test add_natural_pauses ---
print("--- add_natural_pauses ---")
test(
    "Pause après إيلا",
    add_natural_pauses,
    "إيلا بغيت تجدد كارت ناسي",
    "إيلا،",
)
test(
    "Pause après باش",
    add_natural_pauses,
    "باش تاخد الباسبور خاصك تمشي",
    "باش،",
)

# --- Test prepare_for_tts (pipeline complet) ---
print("--- prepare_for_tts (pipeline complet) ---")
test(
    "Pipeline complet",
    prepare_for_tts,
    "بغيت نجدد كارت ناسي ديالي. خاصني تنبر ديال 75 درهم",
    "كارْطْ ناسِي",
)

print("=" * 60)
print(f"Résultats: {passed} passed, {failed} failed")
print("=" * 60)

sys.exit(1 if failed > 0 else 0)
