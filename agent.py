import numpy as np
import asyncio
import os
import re
import tempfile
import threading
import warnings

warnings.filterwarnings("ignore")

import requests
from dotenv import load_dotenv
from groq import Groq

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

from ddgs import DDGS
from idarati import fetch_live_context
from tts_preprocessor import prepare_for_tts
import torch
import soundfile as sf
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv(
    "ELEVENLABS_VOICE_ID",
    "pNInz6obbfIdGcgqEtbY"
)

VECTOR_DB_DIR = "vector_db"
DATA_DIR = "data"

EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

LLM_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"

RAG_DISTANCE_THRESHOLD = 12.0

TTS_BACKEND = os.getenv("TTS_BACKEND", "xtts")
# Valeurs possibles :
#   "xtts"      → modèle local fine-tuné (models/xtts_darija/model.pth)
#   "zeroshot"  → XTTS v2 officiel Coqui téléchargé automatiquement (voice cloning)
#   "elevenlabs"→ API ElevenLabs
#   "gtts"      → Google TTS (fallback simple, pas de voix personnalisée)

# Chemin absolu vers le dossier du modèle — fonctionne quel que soit le cwd
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XTTS_MODEL_DIR = os.path.join(_BASE_DIR, "models", "xtts_darija")
XTTS_SPEAKER_WAV = os.path.join(XTTS_MODEL_DIR, "speaker_reference.wav")

# Fichiers obligatoires pour charger le modèle XTTS (fine-tuné)
_REQUIRED_XTTS_FILES = [
    "config.json",
    "model.pth",
    "vocab.json",
    "speaker_reference.wav",
]


# ============================================================
# PROCEDURE ALIASES
# ============================================================

PROCEDURE_ALIASES = {

    "cnie": [
        "carte nationale",
        "carte d identite",
        "carte d'identité",
        "cnie",
        "cin",
        "بطاقة وطنية",
        "البطاقة الوطنية",
        "كارت ناسي",
        "كارت نسي",
        "كارت وطني",
        "كارت ناسيونال",
        "بطاقة التعريف",
        "بطاقة الهوية",
        "تجديد البطاقة",
        "هوية",
    ],

    "carte_grise": [
        "carte grise",
        "كارت غريز",
        "كارت كريز",
        "الرخصة الرمادية",
        "ورقة السيارة",
        "تسجيل السيارة",
        "immatriculation",
        "voiture",
        "سيارة",
        "طوموبيل",
    ],

    "passeport_biometrique": [
        "passeport",
        "باسبور",
        "الباسبور",
        "جواز",
        "جواز السفر",
        "باسبور بيوميتريك",
    ],

    "permis_conduire": [
        "permis",
        "بيرمي",
        "رخصة السياقة",
        "permis de conduire",
    ],

    "acte_naissance": [
        "acte de naissance",
        "عقد الازدياد",
        "extrait de naissance",
        "ازدياد",
    ],

    "acte_mariage": [
        "mariage",
        "زواج",
        "عقد الزواج",
        "عقد النكاح",
    ],

    "casier_judiciaire": [
        "casier",
        "سجل عدلي",
        "casié",
        "casier judiciaire",
    ],

    "fiche_anthropometrique": [
        "fiche anthropometrique",
        "فيش",
        "أنتروبومترية",
        "fiche",
    ],

    "certificat_residence": [
        "certificat de residence",
        "شهادة السكنى",
        "سكنى",
        "residence",
    ],

    "legalisation_signature": [
        "legalisation",
        "توقيع",
        "تصديق الإمضاء",
        "إمضاء",
    ],

    "copie_conforme": [
        "copie conforme",
        "مطابقة الأصل",
        "copie",
    ],

    "certificat_vie": [
        "certificat de vie",
        "شهادة الحياة",
    ],

    "certificat_celibat": [
        "celibat",
        "عزوبة",
        "شهادة العزوبة",
    ],

    "registre_commerce": [
        "registre de commerce",
        "السجل التجاري",
        "شركة",
        "rc",
    ],

    "amo_tadhamoun": [
        "amo",
        "تأمين",
        "ramed",
        "تضامن",
        "تغطية صحية",
    ],
}


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
نتا "نقرأ ليك"، بنت مغربية كاتهدر بالدارجة بوضوح،
   كتعاون الناس فالوثائق والإجراءات.

جاوب غير بالدارجة المغربية، بالحروف العربية.

زيدي التشكيل (الحركات: فتحة، ضمة، كسرة، سكون، شدة)
على الكلمات المهمة باش يتقراو مزيان من طرف النظام الصوتي.

مثلا:
خَاصَّكْ
بْغِيتْ
دْيَالْ
مَاشِي
خُصُوصاً

الكلمات اللي جاية من الفرنسية بحال:
كارت ناسي
باسبور
بيرمي

كتبيهم بالطريقة اللي كاينطقو بها فالمغرب،
وما تستعمليش الفصحى إلا للضرورة.

المطلوب منك:
تشرحي غير الإجراء اللي سول عليه المستخدم.

ما تخلطيش بين الوثائق.

إيلا سول على البطاقة الوطنية / كارت ناسي / CNIE:
هضر غير عليها.

ممنوع تتكلمي على كارت غريز ولا طوموبيل.

إيلا سول على الكارت غريز:
هضر غير على ورقة السيارة.

ممنوع تستعملي:
*
**
Markdown
Emoji
عناوين بـ #

كتبي فقرات قصيرة.

يمكن تستعملي نقط بسيطة:
1)
2)
3)

ما تختارعيش حتى قاعدة أو معلومة.

خدمي غير بالمعلومات الموجودة فالسياق الرسمي
من البوابة الوطنية إدارتي.ma.

السياق الرسمي:
{context}

سؤال المواطن:
{query}

الجواب بالدارجة، بلا نجوم.
"""


# ============================================================
# GLOBAL OBJECTS
# ============================================================

_groq_client = None
_llm = None
_vectorstore = None
_xtts_model = None
_xtts_zeroshot_model = None   # modèle XTTS v2 officiel (zero-shot voice cloning)
_xtts_lock = threading.Lock()


# ============================================================
# XTTS VALIDATION
# ============================================================

def validate_xtts_setup() -> None:
    """Vérifie que tous les fichiers du modèle XTTS sont présents.

    Lève une RuntimeError claire si un fichier est manquant,
    plutôt que de planter en silence lors du chargement.
    """
    missing = []
    for filename in _REQUIRED_XTTS_FILES:
        path = os.path.join(XTTS_MODEL_DIR, filename)
        if not os.path.exists(path):
            missing.append(path)
        else:
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"[XTTS] ✓ {filename}  ({size_mb:.1f} MB)")

    if missing:
        raise RuntimeError(
            f"[XTTS] Fichiers manquants dans {XTTS_MODEL_DIR} :\n"
            + "\n".join(f"  ✗ {p}" for p in missing)
        )

    print(f"[XTTS] Tous les fichiers sont présents dans : {XTTS_MODEL_DIR}")


# ============================================================
# WINDOWS ASYNCIO
# ============================================================

def _ensure_event_loop_policy():
    if (
        os.name == "nt"
        and asyncio.get_event_loop_policy().__class__.__name__
        != "WindowsSelectorEventLoopPolicy"
    ):
        asyncio.set_event_loop_policy(
            asyncio.WindowsSelectorEventLoopPolicy()
        )


# ============================================================
# GROQ
# ============================================================

def get_groq_client():
    global _groq_client

    if _groq_client is None:

        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY manquante dans le fichier .env"
            )

        _groq_client = Groq(
            api_key=GROQ_API_KEY
        )

    return _groq_client


def get_llm():
    global _llm

    if _llm is None:

        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY manquante dans le fichier .env"
            )

        _llm = ChatGroq(
            model=LLM_MODEL,
            temperature=0.2,
            groq_api_key=GROQ_API_KEY,
        )

    return _llm


# ============================================================
# CHROMADB
# ============================================================

def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={
                "device": "cpu"
            },
        )

        _vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings,
        )

    return _vectorstore


# ============================================================
# AUDIO TRANSCRIPTION
# ============================================================

def transcribe_audio(
    file_path: str,
    filename: str | None = None
) -> str:

    display_name = (
        filename
        or os.path.basename(file_path)
    )

    with open(file_path, "rb") as file:

        transcription_response = (
            get_groq_client()
            .audio
            .transcriptions
            .create(
                file=(
                    display_name,
                    file.read()
                ),
                model=WHISPER_MODEL,
                language="ar",
                prompt=(
                    "بغيت نبدل الكارت ناسي، "
                    "البطاقة الوطنية، الباسبور، البيرمي. "
                    "ماشي كارت غريز."
                ),
            )
        )

    return (
        transcription_response.text
        or ""
    ).strip()


# ============================================================
# NORMALIZATION
# ============================================================

def _normalize(text: str) -> str:

    text = text.lower()

    replacements = {
        "é": "e",
        "è": "e",
        "ê": "e",
        "à": "a",
        "â": "a",
        "î": "i",
        "ô": "o",
        "ù": "u",
        "’": "'",
        "كارت": "كارت",
        "لاكارت": "الكارت",
    }

    for src, dst in replacements.items():
        text = text.replace(src, dst)

    return text


# ============================================================
# PROCEDURE DETECTION
# ============================================================

def detect_procedure(
    query: str
) -> str | None:

    q = _normalize(query)

    has_vehicle = any(
        token in q
        for token in (
            "grise",
            "غريز",
            "كريز",
            "voiture",
            "سيارة",
            "طوموبيل",
        )
    )

    has_id = any(
        token in q
        for token in (
            "nationale",
            "national",
            "identite",
            "identité",
            "cnie",
            "بطاقة",
            "هوية",
            "ناسي",
            "وطني",
            "تعريف",
        )
    )

    if has_id and not has_vehicle:
        return "cnie"

    if has_vehicle and not has_id:
        return "carte_grise"

    best_name = None
    best_score = 0

    for name, aliases in PROCEDURE_ALIASES.items():

        score = 0

        for alias in aliases:

            alias_n = _normalize(alias)

            if alias_n and alias_n in q:

                score += (
                    2
                    + min(
                        len(alias_n),
                        24
                    ) / 8
                )

        if score > best_score:
            best_score = score
            best_name = name

    return (
        best_name
        if best_score >= 2.4
        else None
    )


# ============================================================
# LOCAL PROCEDURE FILE
# ============================================================

def _load_procedure_file(
    name: str
) -> str | None:

    path = os.path.join(
        DATA_DIR,
        f"{name}.txt"
    )

    if not os.path.exists(path):
        return None

    with open(
        path,
        encoding="utf-8"
    ) as handle:

        return handle.read()


# ============================================================
# RETRIEVE CONTEXT
# ============================================================

def retrieve_context(
    query: str
) -> tuple[str, str, float | None]:

    matched = detect_procedure(query)

    # --------------------------------------------------------
    # 1. LIVE IDARATI
    # --------------------------------------------------------

    try:

        live = fetch_live_context(
            query,
            matched
        )

        if live:

            return (
                live["text"],
                f"idarati:{live['title']}",
                0.0,
            )

    except Exception:
        pass

    # --------------------------------------------------------
    # 2. LOCAL PROCEDURE FILE
    # --------------------------------------------------------

    if matched:

        content = _load_procedure_file(
            matched
        )

        if content:

            return (
                content,
                f"local:{matched}",
                0.0,
            )

    # --------------------------------------------------------
    # 3. CHROMADB RAG
    # --------------------------------------------------------

    try:

        docs_and_scores = (
            get_vectorstore()
            .similarity_search_with_score(
                query,
                k=4
            )
        )

    except Exception:

        docs_and_scores = []

    if docs_and_scores:

        ranked = []

        for doc, score in docs_and_scores:

            source = os.path.basename(
                str(
                    doc.metadata.get(
                        "source",
                        ""
                    )
                )
            )

            name = os.path.splitext(
                source
            )[0]

            bonus = 0

            if name == matched:
                bonus = -4

            ranked.append(
                (
                    score + bonus,
                    doc,
                    score,
                    name,
                )
            )

        ranked.sort(
            key=lambda item: item[0]
        )

        _, doc, score, name = ranked[0]

        if score < RAG_DISTANCE_THRESHOLD:

            return (
                doc.page_content,
                f"local:{name or 'rag'}",
                float(score),
            )

    # --------------------------------------------------------
    # 4. WEB FALLBACK
    # --------------------------------------------------------

    try:

        with DDGS() as ddgs:

            results = [
                r["body"]
                for r in ddgs.text(
                    query + " maroc",
                    region="ma-fr",
                    max_results=2,
                )
            ]

            context = (
                "\n".join(results)
                if results
                else "Aucune info."
            )

        return (
            context,
            "web",
            None,
        )

    except Exception:

        return (
            "Aucune information disponible pour le moment.",
            "none",
            None,
        )


# ============================================================
# CLEAN LLM RESPONSE
# ============================================================

def clean_reply(
    text: str
) -> str:

    if not text:
        return ""

    # Supprimer <think>...</think>
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.S | re.I,
    )

    # Supprimer markdown gras / italique
    text = re.sub(
        r"[*_]{1,3}([^*_]+)[*_]{1,3}",
        r"\1",
        text,
    )

    text = text.replace(
        "**",
        ""
    )

    text = text.replace(
        "*",
        ""
    )

    text = text.replace(
        "__",
        ""
    )

    # Supprimer certains symboles
    for symbol in (
        "★",
        "☆",
        "✦",
        "＊",
        "#",
    ):
        text = text.replace(
            symbol,
            ""
        )

    # Nettoyer les espaces
    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    # Nettoyer les lignes vides
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


# ============================================================
# GENERATE REPLY
# ============================================================

def generate_reply(
    query: str,
    context: str
) -> str:

    prompt = SYSTEM_PROMPT.format(
        query=query,
        context=context,
    )

    response = get_llm().invoke(
        prompt
    )

    return clean_reply(
        response.content or ""
    )



# ============================================================
# LOCAL XTTS TTS  (modèle entraîné — backend principal)
# ============================================================

def load_xtts() -> "Xtts":
    """Charge le modèle XTTS une seule fois, de façon thread-safe.

    Utilise un verrou pour éviter les chargements parallèles quand le
    serveur FastAPI reçoit plusieurs requêtes simultanées.
    """
    global _xtts_model

    # Vérification rapide sans verrou (double-checked locking)
    if _xtts_model is not None:
        return _xtts_model

    with _xtts_lock:
        # Deuxième vérification à l'intérieur du verrou
        if _xtts_model is not None:
            return _xtts_model

        # Valider les fichiers avant de tenter le chargement
        validate_xtts_setup()

        print("[XTTS] Chargement du modèle local en mémoire...")
        config = XttsConfig()
        config.load_json(os.path.join(XTTS_MODEL_DIR, "config.json"))

        model = Xtts.init_from_config(config)
        model.load_checkpoint(
            config,
            checkpoint_dir=XTTS_MODEL_DIR,
            vocab_path=os.path.join(XTTS_MODEL_DIR, "vocab.json"),
            use_deepspeed=False,
        )

        if torch.cuda.is_available():
            model.cuda()
            print("[XTTS] GPU détecté — modèle chargé sur CUDA.")
        else:
            print("[XTTS] Pas de GPU — modèle chargé sur CPU.")

        print("[XTTS] Modèle prêt.")
        _xtts_model = model

    return _xtts_model


def _split_tts_text(text: str, max_chars: int = 140) -> list[str]:
    """
    Découpe un texte long en morceaux compatibles avec XTTS.

    XTTS possède une limite de tokens pour le texte arabe.
    On utilise 140 caractères pour garder une marge de sécurité.

    Priorité de découpage :
    1. phrases
    2. espaces entre les mots
    3. découpage brut si un mot est trop long
    """

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    # Découpage prioritaire sur les fins de phrases
    sentences = re.split(
        r"(?<=[.!؟!?؛:])\s+",
        text
    )

    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        # On essaie d'ajouter la phrase au morceau courant
        candidate = (
            sentence
            if not current
            else current + " " + sentence
        )

        if len(candidate) <= max_chars:
            current = candidate
            continue

        # Sauvegarde du morceau courant
        if current:
            chunks.append(current)
            current = ""

        # Si la phrase elle-même est trop longue,
        # on la découpe mot par mot.
        words = sentence.split()
        part = ""

        for word in words:
            candidate = (
                word
                if not part
                else part + " " + word
            )

            if len(candidate) <= max_chars:
                part = candidate

            else:
                if part:
                    chunks.append(part)

                # Cas exceptionnel : mot très long
                if len(word) > max_chars:
                    for i in range(0, len(word), max_chars):
                        chunks.append(
                            word[i:i + max_chars]
                        )
                    part = ""
                else:
                    part = word

        if part:
            current = part

    if current:
        chunks.append(current)

    return chunks


def _synthesize_xtts(text: str, out_path: str) -> None:
    """
    Synthèse XTTS pour un texte court ou long.

    Les textes longs sont automatiquement découpés
    en plusieurs morceaux puis fusionnés dans un seul WAV.
    """

    model = load_xtts()

    # ---------------------------------------------------------
    # 1. Nettoyage et découpage
    # ---------------------------------------------------------

    chunks = _split_tts_text(
        text,
        max_chars=140
    )

    if not chunks:
        raise ValueError(
            "Aucun texte à synthétiser."
        )

    print(
        f"[XTTS] Texte total : {len(text)} caractères"
    )

    print(
        f"[XTTS] Texte découpé en "
        f"{len(chunks)} morceau(x)."
    )

    for i, chunk in enumerate(
        chunks,
        start=1
    ):
        print(
            f"[XTTS] "
            f"Morceau {i}/{len(chunks)} "
            f"→ {len(chunk)} caractères"
        )

    # ---------------------------------------------------------
    # 2. Préparation de la voix
    # ---------------------------------------------------------

    print("[XTTS] Préparation de la voix...")

    gpt_cond_latent, speaker_embedding = (
        model.get_conditioning_latents(
            audio_path=[
                XTTS_SPEAKER_WAV
            ]
        )
    )

    # ---------------------------------------------------------
    # 3. Synthèse de chaque morceau
    # ---------------------------------------------------------

    audio_parts = []

    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        print(
            f"[XTTS] Synthèse "
            f"du morceau {index}/{len(chunks)}..."
        )

        out = model.inference(
            text=chunk,
            language="ar",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=0.7,
        )

        wav_data = out["wav"]

        # Conversion Tensor → NumPy
        if isinstance(
            wav_data,
            torch.Tensor
        ):
            wav_np = (
                wav_data
                .squeeze()
                .cpu()
                .numpy()
            )
        else:
            wav_np = np.asarray(
                wav_data,
                dtype=np.float32
            )

        # Sécurité : tableau 1D
        wav_np = np.asarray(
            wav_np,
            dtype=np.float32
        ).squeeze()

        audio_parts.append(wav_np)

        print(
            f"[XTTS] ✓ Morceau "
            f"{index}/{len(chunks)} terminé."
        )

    # ---------------------------------------------------------
    # 4. Ajout de petites pauses entre les morceaux
    # ---------------------------------------------------------

    sample_rate = 24000

    # 150 ms de silence
    silence_duration = 0.15

    silence = np.zeros(
        int(
            sample_rate *
            silence_duration
        ),
        dtype=np.float32
    )

    final_audio_parts = []

    for index, audio in enumerate(
        audio_parts
    ):

        final_audio_parts.append(audio)

        if index < len(audio_parts) - 1:
            final_audio_parts.append(
                silence
            )

    # ---------------------------------------------------------
    # 5. Fusion de tous les morceaux
    # ---------------------------------------------------------

    final_audio = np.concatenate(
        final_audio_parts
    )

    # ---------------------------------------------------------
    # 6. Sauvegarde WAV
    # ---------------------------------------------------------

    sf.write(
        out_path,
        final_audio,
        sample_rate
    )

    print(
        f"[XTTS] ✓ Audio final sauvegardé : "
        f"{out_path}"
    )

    print(
        f"[XTTS] ✓ Durée approximative : "
        f"{len(final_audio) / sample_rate:.2f} secondes"
    )



# ============================================================
# XTTS v2 ZERO-SHOT  (voice cloning sans entraînement)
# ============================================================

def load_xtts_zeroshot():
    """
    Charge le modèle XTTS v2 OFFICIEL de Coqui (téléchargement auto
    la première fois via TTS.api.TTS).

    Aucun entraînement requis : le modèle clone la voix en temps réel
    à partir de speaker_reference.wav (6-30 secondes d'audio).
    """
    global _xtts_zeroshot_model

    if _xtts_zeroshot_model is not None:
        return _xtts_zeroshot_model

    with _xtts_lock:
        if _xtts_zeroshot_model is not None:
            return _xtts_zeroshot_model

        try:
            from TTS.api import TTS as CoquiTTS
        except ImportError:
            raise RuntimeError(
                "[ZeroShot] Coqui TTS non installé. "
                "Lancez : pip install TTS"
            )

        print("[ZeroShot] Téléchargement/chargement du modèle XTTS v2 officiel…")
        print("[ZeroShot] (La première fois, cela peut prendre quelques minutes)")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ZeroShot] Dispositif : {device.upper()}")

        model = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

        _xtts_zeroshot_model = model
        print("[ZeroShot] ✓ Modèle XTTS v2 officiel prêt.")

    return _xtts_zeroshot_model


def _synthesize_zeroshot(text: str, out_path: str) -> None:
    """
    Synthèse vocale zero-shot avec XTTS v2 officiel.

    Clone la voix de speaker_reference.wav sans aucun fine-tuning.
    Les textes longs sont automatiquement découpés en morceaux et
    fusionnés dans un seul WAV final.
    """
    model = load_xtts_zeroshot()

    if not os.path.isfile(XTTS_SPEAKER_WAV):
        raise FileNotFoundError(
            f"[ZeroShot] speaker_reference.wav introuvable : {XTTS_SPEAKER_WAV}"
        )

    chunks = _split_tts_text(text, max_chars=140)

    if not chunks:
        raise ValueError("[ZeroShot] Aucun texte à synthétiser.")

    print(f"[ZeroShot] {len(chunks)} morceau(x) à synthétiser.")

    audio_parts = []

    for idx, chunk in enumerate(chunks, start=1):
        print(f"[ZeroShot] Morceau {idx}/{len(chunks)} → {len(chunk)} caractères")

        # Fichier temporaire pour ce morceau
        tmp_path = out_path.replace(".wav", f"_part{idx:03d}.wav")

        model.tts_to_file(
            text=chunk,
            speaker_wav=XTTS_SPEAKER_WAV,
            language="ar",
            file_path=tmp_path,
        )

        # Lire l'audio produit et l'accumuler
        import soundfile as sf_local
        data, sr = sf_local.read(tmp_path)
        audio_parts.append((data, sr))

        # Supprimer le fichier temporaire
        try:
            os.remove(tmp_path)
        except OSError:
            pass

        print(f"[ZeroShot] ✓ Morceau {idx}/{len(chunks)} terminé.")

    if not audio_parts:
        raise RuntimeError("[ZeroShot] Aucun audio généré.")

    # Fusion des morceaux avec 150ms de silence entre eux
    sample_rate = audio_parts[0][1]
    silence = np.zeros(int(sample_rate * 0.15), dtype=np.float32)

    merged = []
    for i, (data, _) in enumerate(audio_parts):
        merged.append(np.asarray(data, dtype=np.float32).squeeze())
        if i < len(audio_parts) - 1:
            merged.append(silence)

    final_audio = np.concatenate(merged)
    sf.write(out_path, final_audio, sample_rate)

    print(f"[ZeroShot] ✓ Audio final : {out_path}")
    print(f"[ZeroShot] ✓ Durée : {len(final_audio) / sample_rate:.2f}s")


# ============================================================
# ELEVENLABS TTS  (opt-in uniquement si TTS_BACKEND=elevenlabs)
# ============================================================

def _fetch_elevenlabs(text_to_speak: str, path: str) -> None:
    """Appelle l'API ElevenLabs pour la synthèse vocale.

    N'est utilisé que si TTS_BACKEND est explicitement mis à 'elevenlabs'
    dans le fichier .env.
    """
    if not ELEVENLABS_API_KEY or ELEVENLABS_API_KEY == "votre_cle_api_elevenlabs_ici":
        raise RuntimeError(
            "ELEVENLABS_API_KEY manquante ou invalide dans .env. "
            "Mettez TTS_BACKEND=xtts pour utiliser le modèle local."
        )

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": ELEVENLABS_API_KEY,
    }
    data = {
        "text": text_to_speak,
        "model_id": "eleven_flash_v2_5",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.8},
    }
    resp = requests.post(url, json=data, headers=headers, timeout=60)
    resp.raise_for_status()
    with open(path, "wb") as f:
        f.write(resp.content)


# ============================================================
# SYNTHESIZE SPEECH — point d'entrée public
# ============================================================

async def synthesize_speech(text: str) -> str:
    """
    Synthétise la réponse textuelle en audio.

    Backend défini par TTS_BACKEND dans .env :
      - xtts       → modèle XTTS local fine-tuné (models/xtts_darija/model.pth)
      - zeroshot   → XTTS v2 officiel Coqui, voice cloning sans entraînement
      - elevenlabs → API ElevenLabs
    """

    _ensure_event_loop_policy()

    # ---------------------------------------------------------
    # 1. Nettoyage
    # ---------------------------------------------------------

    spoken = clean_reply(text)

    if not spoken:
        raise ValueError(
            "Le texte à synthétiser est vide."
        )

    # Préparation phonétique / Darija
    spoken = prepare_for_tts(spoken)

    if not spoken:
        raise ValueError(
            "Le texte préparé pour le TTS est vide."
        )

    # ---------------------------------------------------------
    # 2. Choix du backend
    # ---------------------------------------------------------

    backend = TTS_BACKEND.lower().strip()

    # Backends WAV (local) vs MP3 (API)
    ext = ".mp3" if backend == "elevenlabs" else ".wav"

    # ---------------------------------------------------------
    # 3. Fichier temporaire
    # ---------------------------------------------------------

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=ext
    ) as fp:

        temp_audio_path = fp.name

    # ---------------------------------------------------------
    # 4. Synthèse
    # ---------------------------------------------------------

    try:

        if backend == "xtts":
            print(
                f"[TTS] Backend : XTTS local fine-tuné | "
                f"{len(spoken)} caractères"
            )
            await asyncio.to_thread(
                _synthesize_xtts,
                spoken,
                temp_audio_path
            )

        elif backend == "zeroshot":
            print(
                f"[TTS] Backend : XTTS v2 zero-shot (voice cloning) | "
                f"{len(spoken)} caractères"
            )
            await asyncio.to_thread(
                _synthesize_zeroshot,
                spoken,
                temp_audio_path
            )

        else:
            # Fallback elevenlabs (ou tout autre backend inconnu)
            print(
                f"[TTS] Backend : ElevenLabs | "
                f"{len(spoken)} caractères"
            )
            await asyncio.to_thread(
                _fetch_elevenlabs,
                spoken,
                temp_audio_path
            )

        # Vérification du fichier
        if not os.path.exists(
            temp_audio_path
        ):
            raise RuntimeError(
                "Le fichier audio n'a pas été créé."
            )

        file_size = os.path.getsize(
            temp_audio_path
        )

        if file_size == 0:
            raise RuntimeError(
                "Le fichier audio généré est vide."
            )

        print(
            f"[TTS] ✓ Audio prêt : "
            f"{temp_audio_path}"
        )

        print(
            f"[TTS] ✓ Taille : "
            f"{file_size / 1024:.1f} KB"
        )

        return temp_audio_path

    except Exception as e:

        print(
            f"[TTS Erreur] "
            f"{type(e).__name__}: {e}"
        )

        if os.path.exists(
            temp_audio_path
        ):
            try:
                os.remove(
                    temp_audio_path
                )
            except Exception:
                pass

        raise

# ============================================================
# MAIN ASK FUNCTION
# ============================================================

def ask(
    query: str
) -> dict:

    context, source, score = retrieve_context(
        query
    )

    reply = generate_reply(
        query,
        context
    )

    return {

        "query": query,

        "reply": reply,

        "source": source,

        "score": score,
    }