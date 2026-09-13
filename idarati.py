import time
from collections import defaultdict

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

IDARATI_ORIGIN = "https://idarati.ma"
SEARCH_URL = f"{IDARATI_ORIGIN}/api/informational/procedures/search"
PROCEDURE_URL = f"{IDARATI_ORIGIN}/api/informational/procedures/{{procedure_id}}"
DOCUMENTS_URL = f"{IDARATI_ORIGIN}/api/informational/procedures/{{procedure_id}}/documents"

HEADERS = {
    "User-Agent": "NqraLik/1.0 (assistant administratif citoyen; +https://idarati.ma)",
    "Accept": "application/json",
    "Accept-Language": "ar,fr;q=0.8",
}

SEARCH_TITLES = {
    "cnie": ["البطاقة الوطنية للتعريف الإلكترونية"],
    "passeport_biometrique": ["جواز السفر البيومتري"],
    "permis_conduire": ["الحصول على رخصة السياقة"],
    "carte_grise": [
        "تجديد شهادة التسجيل",
        "تسجيل مركبة ذات محرك جديدة تم اقتناؤها بالمغرب",
        "نظير شهادة التسجيل",
    ],
    "acte_naissance": ["عقد الازدياد", "رسم الولادة"],
    "acte_mariage": ["عقد الزواج"],
    "casier_judiciaire": ["السجل العدلي"],
    "fiche_anthropometrique": ["البطاقة رقم 2"],
    "certificat_residence": ["شهادة السكنى"],
    "legalisation_signature": ["التصديق على الإمضاء"],
    "copie_conforme": ["مطابقة النسخ للأصل"],
    "certificat_vie": ["شهادة الحياة"],
    "certificat_celibat": ["شهادة العزوبة"],
    "registre_commerce": ["السجل التجاري"],
    "amo_tadhamoun": ["التأمين الإجباري عن المرض"],
}

PREFERRED_PHRASES = {
    "cnie": ["البطاقة الوطنية للتعريف الإلكترونية"],
    "passeport_biometrique": ["الراشدين بالمغرب"],
    "permis_conduire": ["الحصول على رخصة السياقة"],
    "carte_grise": ["تجديد شهادة التسجيل", "تم اقتناؤها بالمغرب"],
}

AVOID_PHRASES = (
    "نقل البضائع",
    "فلاحية",
    "الغابوية",
    "دبلوماس",
    "التعاون الدولي",
    "العسكر",
    "وصاية",
)

CACHE_TTL_SECONDS = 15 * 60
_cache: dict[str, tuple[float, dict]] = {}


def _request_json(url: str, params: dict | None = None):
    last_error = None
    for verify in (True, False):
        try:
            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=15,
                verify=verify,
            )
            response.raise_for_status()
            return response.json()
        except Exception as error:
            last_error = error
    raise last_error


def search_procedures(title: str) -> list[dict]:
    payload = _request_json(SEARCH_URL, {"title": title})
    return payload.get("content") or []


def fetch_procedure(procedure_id: str) -> dict:
    return _request_json(PROCEDURE_URL.format(procedure_id=procedure_id))


def fetch_documents(procedure_id: str) -> list[dict]:
    payload = _request_json(DOCUMENTS_URL.format(procedure_id=procedure_id))
    return payload if isinstance(payload, list) else []


def _wants_abroad(query: str) -> bool:
    q = (query or "").lower()
    return any(token in q for token in ("خارج", "mre", "consulat", "مقيم", "الخارج", "étranger", "etranger"))


def _score_hit(hit: dict, title: str, query: str, procedure_name: str | None) -> float:
    hit_title = (hit.get("title") or "").strip()
    score = 0.0
    if title and title in hit_title:
        score += 8
    if hit_title == title:
        score += 6
    abroad = _wants_abroad(query)
    if "الخارج" in hit_title or "مقيمين" in hit_title:
        score += 4 if abroad else -8
    if "القاصر" in hit_title and "قاصر" not in (query or ""):
        score -= 4
    for phrase in PREFERRED_PHRASES.get(procedure_name or "", []):
        if phrase in hit_title:
            score += 10
    for phrase in AVOID_PHRASES:
        if phrase in hit_title:
            score -= 12
    score -= min(len(hit_title), 180) / 80
    return score


def pick_hit(hits: list[dict], title: str, query: str, procedure_name: str | None = None) -> dict | None:
    if not hits:
        return None
    ranked = sorted(hits, key=lambda hit: _score_hit(hit, title, query, procedure_name), reverse=True)
    return ranked[0]


def format_procedure(procedure: dict, documents: list[dict], page_url: str) -> str:
    lines = [
        f"المصدر الرسمي: البوابة الوطنية إدارتي — {page_url}",
        f"المسطرة: {procedure.get('title') or ''}".strip(),
    ]
    admin = (procedure.get("administrationInCharge") or {}).get("title")
    if admin:
        lines.append(f"الإدارة المسؤولة: {admin}")
    description = (procedure.get("description") or "").strip()
    if description:
        lines.append(f"الغاية: {description}")
    price = (procedure.get("price") or "").strip()
    if price:
        lines.append(f"التكلفة: {price}")
    delay = (procedure.get("delay") or "").strip()
    if delay:
        lines.append(f"الأجل: {delay}")
    receivers = [
        item.get("title")
        for item in (procedure.get("receivingAdministrations") or [])
        if item.get("title")
    ]
    if receivers:
        lines.append("أين تودع الطلب: " + "، ".join(receivers))
    website = (procedure.get("webSiteUrl") or "").strip()
    if website:
        lines.append(f"الموقع الإلكتروني المرتبط: {website}")

    grouped: dict[str, list[str]] = defaultdict(list)
    for doc in sorted(documents, key=lambda item: (item.get("section", {}).get("sort", 0), item.get("sort", 0))):
        section = (doc.get("section") or {}).get("title") or "الوثائق المطلوبة"
        title = (doc.get("title") or "").strip()
        if title:
            grouped[section].append(title)
    for section, items in grouped.items():
        lines.append(f"\n{section}:")
        lines.extend(f"- {item}" for item in items)

    return "\n".join(line for line in lines if line).strip()


def fetch_live_context(query: str, procedure_name: str | None = None) -> dict | None:
    cleaned = (query or "").strip()
    titles: list[str] = []
    if procedure_name and procedure_name in SEARCH_TITLES:
        titles.extend(SEARCH_TITLES[procedure_name])
    elif cleaned:
        titles.append(cleaned)
    if not titles:
        return None

    cache_key = f"{procedure_name or 'free'}::{titles[0] if titles else cleaned}"
    cached = _cache.get(cache_key)
    if cached and (time.time() - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1]

    last_error = None
    for title in titles:
        try:
            hits = search_procedures(title)
            hit = pick_hit(hits, title, query, procedure_name)
            if not hit:
                continue
            procedure_id = hit["id"]
            procedure = fetch_procedure(procedure_id)
            documents = fetch_documents(procedure_id)
            page_url = (
                f"{IDARATI_ORIGIN}/informationnel/ar/thematique/"
                f"{hit.get('thematicId') or procedure.get('thematicId')}/{procedure_id}"
            )
            text = format_procedure(procedure, documents, page_url)
            if len(text) < 80:
                continue
            result = {
                "text": text,
                "title": procedure.get("title") or hit.get("title") or title,
                "url": page_url,
                "procedure_id": procedure_id,
            }
            _cache[cache_key] = (time.time(), result)
            return result
        except Exception as error:
            last_error = error
            continue
    if last_error:
        print(f"Idarati live scrape failed: {last_error}")
    return None
