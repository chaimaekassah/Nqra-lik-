"""
tts_preprocessor.py – Pipeline de préparation phonétique pour le TTS Darija
============================================================================
Ce module améliore la prononciation de la Darija marocaine par le moteur
edge-tts (ar-MA-MounaNeural) en appliquant :
  1. Un dictionnaire de substitutions phonétiques (mots Darija & emprunts français)
  2. Une normalisation du texte pour le TTS (chiffres, abréviations, ponctuation)
  3. Des pauses naturelles pour une meilleure compréhension
"""

import re

# ---------------------------------------------------------------------------
# 1. Dictionnaire de substitution phonétique Darija
# ---------------------------------------------------------------------------
# Chaque entrée mappe un mot/expression Darija (sans diacritiques) vers sa
# réécriture phonétique optimisée pour ar-MA-MounaNeural.
# Les substitutions les plus longues sont appliquées en premier pour éviter
# les conflits de sous-chaînes.

DARIJA_PHONETIC_MAP = {
    # ── Emprunts français — réécriture phonétique pour TTS ──
    "كارت ناسيونال": "كارْطْ ناسْيُونالْ",
    "كارت ناسي": "كارْطْ ناسِي",
    "كارت غريز": "كارْطْ غْرِيزْ",
    "كارت كريز": "كارْطْ غْرِيزْ",
    "كارت وطني": "كارْطْ وَطَنِي",
    "لاكارت": "لاكارْطْ",
    "باسبور بيوميتريك": "باسْبُورْ بْيُومِيتْرِيكْ",
    "باسبور": "باسْبُورْ",
    "بيرمي": "بِيرْمِي",
    "طوموبيل": "طُومُوبِيلْ",
    "فوتوكوبي": "فُوطُوكُوبِي",
    "كوميسارية": "كُومِيسارِيَّة",
    "كوميسير": "كُومِيسِيرْ",
    "لابوليس": "لابُولِيسْ",
    "لافوطو": "لافُوطُو",
    "ديجيتال": "دِيجِيتالْ",
    "أونلاين": "أُونْلايْنْ",
    "سيرتيفيكا": "سِيرْتِيفِيكا",
    "فيش": "فِيشْ",
    "تنبر": "تَانْبْرْ",
    "تانبر": "تَانْبْرْ",
    "دوسي": "دُوسِيي",
    "فورميلير": "فُورْمِيلِيرْ",
    "كوبي": "كُوبِي",
    "أونتروبوميتريك": "أُونْتْرُوبُومِيتْرِيكْ",
    "أنتروبومترية": "أُونْتْرُوبُومِيتْرِيَّة",

    # ── Mots Darija courants ──
    "بغيت": "بْغِيتْ",
    "خاصك": "خاصَّكْ",
    "خاصني": "خاصَّنِي",
    "ديال": "دْيالْ",
    "ديالي": "دْيالِي",
    "ديالك": "دْيالَكْ",
    "فاش": "فاشْ",
    "كيفاش": "كِيفاشْ",
    "علاش": "عْلاشْ",
    "واش": "واشْ",
    "شحال": "شْحالْ",
    "فلوس": "فْلُوسْ",
    "مزيان": "مْزْيانْ",
    "معاك": "مْعاكْ",
    "عندك": "عَنْدَكْ",
    "عندي": "عَنْدِي",
    "كاين": "كايْنْ",
    "كاينة": "كايْنَة",
    "ماكاينش": "ماكايْنْشْ",
    "خدام": "خَدَّامْ",
    "نمشي": "نَمْشِي",
    "تمشي": "تَمْشِي",
    "يمشي": "يَمْشِي",
    "نصاوب": "نْصاوَبْ",
    "تصاوب": "تْصاوَبْ",
    "نجدد": "نْجَدَّدْ",
    "تجديد": "تَجْدِيدْ",
    "غادي": "غادِي",
    "ماشي": "ماشِي",
    "بزاف": "بْزافْ",
    "شوية": "شْوِيَّة",
    "هادشي": "هادْشِي",
    "هادي": "هادِي",

    # ── Termes administratifs ──
    "البطاقة الوطنية": "الْبِطاقَة الْوَطَنِيَّة",
    "بطاقة وطنية": "بِطاقَة وَطَنِيَّة",
    "بطاقة التعريف": "بِطاقَةُ التَّعْرِيفْ",
    "جواز السفر": "جَوازُ السَّفَرْ",
    "رخصة السياقة": "رُخْصَةُ السِّياقَة",
    "عقد الازدياد": "عَقْدُ الاِزْدِيادْ",
    "شهادة السكنى": "شَهادَةُ السُّكْنَى",
    "السجل التجاري": "السِّجِلُّ التِّجارِي",
    "السجل العدلي": "السِّجِلُّ الْعَدْلِي",
    "تصديق الإمضاء": "تَصْدِيقُ الإِمْضاء",
    "مطابقة الأصل": "مُطابَقَةُ الأَصْلْ",
    "شهادة الحياة": "شَهادَةُ الْحَياة",
    "شهادة العزوبة": "شَهادَةُ الْعُزُوبَة",
    "التغطية الصحية": "التَّغْطِيَة الصِّحِّيَّة",
    "الحالة المدنية": "الْحالَة الْمَدَنِيَّة",

    # ── Monnaie ──
    "درهم": "دِرْهَمْ",
    "دراهم": "دَراهِمْ",
}

# Pré-trier les clés par longueur décroissante pour matcher les expressions
# les plus longues en priorité (ex: "كارت ناسيونال" avant "كارت ناسي")
_SORTED_PHONETIC_KEYS = sorted(DARIJA_PHONETIC_MAP.keys(), key=len, reverse=True)

# ---------------------------------------------------------------------------
# 2. Mapping chiffres → mots arabes (pour lecture vocale naturelle)
# ---------------------------------------------------------------------------

_DIGIT_WORDS = {
    "0": "صِفْرْ",
    "1": "واحَدْ",
    "2": "جُوجْ",
    "3": "تْلاتَة",
    "4": "رَبْعَة",
    "5": "خَمْسَة",
    "6": "سِتَّة",
    "7": "سَبْعَة",
    "8": "تْمَنْيَة",
    "9": "تِسْعَة",
    "10": "عَشْرَة",
}

# Mapping des abréviations fréquentes
_ABBREVIATION_MAP = {
    "CNIE": "كارْطْ ناسِي",
    "CIN": "كارْطْ ناسِي",
    "cnie": "كارْطْ ناسِي",
    "cin": "كارْطْ ناسِي",
}

# ---------------------------------------------------------------------------
# 3. Fonctions publiques
# ---------------------------------------------------------------------------


def apply_phonetic_map(text: str) -> str:
    """Applique les substitutions phonétiques du dictionnaire Darija.

    Les expressions les plus longues sont substituées en priorité pour
    éviter les collisions de sous-chaînes.
    """
    for key in _SORTED_PHONETIC_KEYS:
        if key in text:
            text = text.replace(key, DARIJA_PHONETIC_MAP[key])
    return text


def _number_to_darija(match: re.Match) -> str:
    """Convertit un nombre simple en mots Darija."""
    num_str = match.group(0)
    # Pour les nombres connus (0-10), utiliser les mots Darija
    if num_str in _DIGIT_WORDS:
        return _DIGIT_WORDS[num_str]
    # Pour les nombres plus grands, les lire chiffre par chiffre
    # sauf les montants courants
    try:
        num = int(num_str)
        if num == 75:
            return "خَمْسَة وْسَبْعِينْ"
        if num == 100:
            return "مِيَة"
        if num == 150:
            return "مِيَة وْخَمْسِينْ"
        if num == 200:
            return "مِيَتِينْ"
        if num == 300:
            return "تْلاتْ مِيَة"
        if num == 500:
            return "خَمْسْ مِيَة"
    except ValueError:
        pass
    return num_str


def normalize_for_tts(text: str) -> str:
    """Normalise le texte pour une lecture TTS optimale.

    - Remplace les abréviations latines par leur équivalent Darija
    - Convertit les chiffres isolés en mots
    - Transforme les listes numérotées en connecteurs naturels
    - Ajoute des pauses aux phrases longues
    """
    # Remplacer les abréviations latines
    for abbrev, replacement in _ABBREVIATION_MAP.items():
        # Word-boundary aware replacement
        text = re.sub(r'\b' + re.escape(abbrev) + r'\b', replacement, text)

    # Convertir les listes numérotées "1)" "2)" etc. en connecteurs naturels
    ordinals = {
        "1": "أَوَّلْ حاجَة،",
        "2": "تانِي حاجَة،",
        "3": "تالِتْ حاجَة،",
        "4": "رابِعْ حاجَة،",
        "5": "خامِسْ حاجَة،",
        "6": "سادِسْ حاجَة،",
        "7": "سابِعْ حاجَة،",
        "8": "تامِنْ حاجَة،",
        "9": "تاسِعْ حاجَة،",
        "10": "عاشِرْ حاجَة،",
    }
    for digit, ordinal in sorted(ordinals.items(), key=lambda x: -len(x[0])):
        text = re.sub(rf'(?:^|\n)\s*{re.escape(digit)}\)\s*', f'\n{ordinal} ', text)

    # Convertir les montants courants: "75 درهم" → "خمسة وسبعين درهم"
    text = re.sub(r'(\d+)\s*(درهم|دراهم|دراهيم)', lambda m: _number_to_darija(re.match(r'\d+', m.group(1))) + ' ' + m.group(2), text)

    # Convertir les chiffres isolés restants (pas dans un numéro de téléphone etc.)
    text = re.sub(r'(?<!\d)\b(\d{1,3})\b(?!\d)', _number_to_darija, text)

    # Supprimer les slashes et barres verticales qui perturbent le TTS
    text = text.replace("|", "، ")
    text = text.replace("/", " أَوْ ")

    # Nettoyer les espaces multiples
    text = re.sub(r' {2,}', ' ', text)

    return text.strip()


def add_natural_pauses(text: str) -> str:
    """Insère des micro-pauses pour améliorer le rythme naturel.

    Ajoute des virgules après les connecteurs Darija courants pour
    que le TTS marque une pause naturelle.
    """
    # Connecteurs suivis directement d'un mot (sans virgule)
    pause_after = [
        "إيلا",
        "ملي",
        "منين",
        "فاش",
        "حيت",
        "باش",
        "بحال",
        "يعني",
        "إوا",
        "دابا",
        "من بعد",
        "قبل ما",
        "بعد ما",
    ]
    for connector in pause_after:
        # Ajouter une virgule après le connecteur s'il n'y en a pas déjà
        pattern = rf'({re.escape(connector)})\s+(?!،)'
        text = re.sub(pattern, rf'\1، ', text)

    return text


def prepare_for_tts(text: str) -> str:
    """Pipeline complet de préparation du texte pour le TTS.

    Enchaîne toutes les étapes de traitement dans l'ordre optimal :
      1. Substitutions phonétiques (dictionnaire Darija)
      2. Normalisation (chiffres, abréviations, ponctuation)
      3. Pauses naturelles (connecteurs Darija)
    """
    text = apply_phonetic_map(text)
    text = normalize_for_tts(text)
    text = add_natural_pauses(text)
    return text
