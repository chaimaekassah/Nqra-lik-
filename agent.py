import asyncio
import os
import re
import tempfile
import warnings

warnings.filterwarnings("ignore")

import edge_tts
from dotenv import load_dotenv
from groq import Groq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from ddgs import DDGS

from idarati import fetch_live_context

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
VECTOR_DB_DIR = "vector_db"
DATA_DIR = "data"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"
TTS_VOICE = "ar-MA-MounaNeural"
RAG_DISTANCE_THRESHOLD = 12.0

PROCEDURE_ALIASES = {
    "cnie": [
        "carte nationale",
        "carte d identite",
        "carte d'identité",
        "carte d'identite",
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

SYSTEM_PROMPT = """نتا "نقرأ ليك"، بنت مغربية كاتهدر بالدارجة بوضوح، بحال أخت كبيرة كتعاون ناس فالوثائق.
جاوب غير بالدارجة، بالحروف العربية.
المطلوب منك: تشرحي غير الإجراء اللي سول عليه المستخدم. ما تخلطش الوثائق.
إيلا سول على البطاقة الوطنية / كارت ناسي / CNIE: هضر غير عليها. ممنوع تتكلمي على كارت غريز ولا طوموبيل.
إيلا سول على الكارت غريز: هضر غير على ورقة السيارة.
ممنوع تستعملي النجوم * أو ** أو markdown أو إيموجي. ممنوع تكتبي عناوين بـ #.
كتبي فقرات قصيرة، ونقط بسيطة بحال: 1) 2) 3)
ما تختارعيش حتى قاعدة. خدمي غير بهاد السياق الرسمي من البوابة الوطنية إدارتي.ma، اللي تجاب دابا من الموقع:
{context}

سؤال المواطن: {query}
الجواب بالدارجة، بلا نجوم:"""

_groq_client = None
_llm = None
_vectorstore = None


def _ensure_event_loop_policy():
    if os.name == "nt" and asyncio.get_event_loop_policy().__class__.__name__ != "WindowsSelectorEventLoopPolicy":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def get_groq_client():
    global _groq_client
    if _groq_client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY manquante dans le fichier .env")
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def get_llm():
    global _llm
    if _llm is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY manquante dans le fichier .env")
        _llm = ChatGroq(model=LLM_MODEL, temperature=0.2, groq_api_key=GROQ_API_KEY)
    return _llm


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
        _vectorstore = Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=embeddings)
    return _vectorstore


def transcribe_audio(file_path: str, filename: str | None = None) -> str:
    display_name = filename or os.path.basename(file_path)
    with open(file_path, "rb") as file:
        transcription_response = get_groq_client().audio.transcriptions.create(
            file=(display_name, file.read()),
            model=WHISPER_MODEL,
            language="ar",
            prompt="بغيت نبدل الكارت ناسي، البطاقة الوطنية، الباسبور، البيرمي. ماشي كارت غريز.",
        )
    return (transcription_response.text or "").strip()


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


def detect_procedure(query: str) -> str | None:
    q = _normalize(query)
    has_vehicle = any(token in q for token in ("grise", "غريز", "كريز", "voiture", "سيارة", "طوموبيل", "سيارة"))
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
                score += 2 + min(len(alias_n), 24) / 8
        if score > best_score:
            best_score = score
            best_name = name
    return best_name if best_score >= 2.4 else None


def _load_procedure_file(name: str) -> str | None:
    path = os.path.join(DATA_DIR, f"{name}.txt")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def retrieve_context(query: str) -> tuple[str, str, float | None]:
    matched = detect_procedure(query)
    live = fetch_live_context(query, matched)
    if live:
        return live["text"], f"idarati:{live['title']}", 0.0

    if matched:
        content = _load_procedure_file(matched)
        if content:
            return content, f"local:{matched}", 0.0

    try:
        docs_and_scores = get_vectorstore().similarity_search_with_score(query, k=4)
    except Exception:
        docs_and_scores = []
    if docs_and_scores:
        ranked = []
        for doc, score in docs_and_scores:
            source = os.path.basename(str(doc.metadata.get("source", "")))
            name = os.path.splitext(source)[0]
            bonus = 0
            if name == matched:
                bonus = -4
            ranked.append((score + bonus, doc, score, name))
        ranked.sort(key=lambda item: item[0])
        _, doc, score, name = ranked[0]
        if score < RAG_DISTANCE_THRESHOLD:
            return doc.page_content, f"local:{name or 'rag'}", float(score)

    try:
        with DDGS() as ddgs:
            results = [r["body"] for r in ddgs.text(query + " maroc", region="ma-fr", max_results=2)]
            context = "\n".join(results) if results else "Aucune info."
        return context, "web", None
    except Exception:
        return "Aucune information disponible pour le moment.", "none", None


def clean_reply(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)
    text = text.replace("**", "").replace("*", "").replace("__", "")
    text = text.replace("★", "").replace("☆", "").replace("✦", "").replace("＊", "")
    text = text.replace("#", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def generate_reply(query: str, context: str) -> str:
    prompt = SYSTEM_PROMPT.format(query=query, context=context)
    response = get_llm().invoke(prompt)
    return clean_reply(response.content or "")


async def synthesize_speech(text: str) -> str:
    _ensure_event_loop_policy()
    spoken = clean_reply(text)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        temp_audio_path = fp.name
    communicate = edge_tts.Communicate(spoken, TTS_VOICE)
    await communicate.save(temp_audio_path)
    return temp_audio_path


def ask(query: str) -> dict:
    context, source, score = retrieve_context(query)
    reply = generate_reply(query, context)
    return {
        "query": query,
        "reply": reply,
        "source": source,
        "score": score,
    }
