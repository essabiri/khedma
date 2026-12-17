"""Khedma — agent d'alertes emploi autonome (exécution GitHub Actions).

Cherche des offres d'emploi d'ingénieur agronome à moins d'une heure de Trappes
(78190) et envoie un digest Telegram + e-mail (+ WhatsApp si configuré).
L'agent NE POSTULE JAMAIS : information seule.

Secrets/environnement requis :
  MISTRAL_API_KEY      clé API Mistral (recherche + scoring)
  TELEGRAM_BOT_TOKEN   clé du bot Telegram
  TELEGRAM_CHAT_ID     chat ID du destinataire
  GMAIL_APP_PASSWORD   mot de passe d'application Gmail (compte expéditeur)
Optionnels :
  ALERT_EMAIL_FROM     expéditeur (défaut: achraf.essabiri@gmail.com)
  ALERT_EMAIL_TO       destinataire (défaut: achraf.essabiri.ae@gmail.com)
  WHATSAPP_API_KEY     clé CallMeBot (WhatsApp, activé plus tard)
  WHATSAPP_PHONE       numéro WhatsApp (défaut: +33753742666)

L'état (offres déjà envoyées) est stocké dans state/sent-urls.json, commité
dans le dépôt par le workflow GitHub Actions après chaque exécution.
"""

from __future__ import annotations

import asyncio
import html
import json
import math
import os
import re
import smtplib
import sys
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

# --- Profil & configuration -------------------------------------------------

HOME_ADDRESS = "6 Square George Sand, 78190 Trappes, France"
HOME_LAT, HOME_LON = 48.7809, 2.0003
MAX_TRAVEL_MINUTES = 60
MIN_FIT_SCORE = 6
MAX_OFFERS = 12
DAYS_BACK = 4
TIMEZONE = "Europe/Paris"

SEARCH_MODEL = "mistral-medium-latest"
SCORE_MODEL = "mistral-small-latest"

SEARCH_KEYWORDS = (
    "chef de culture",
    "ingénieur agronome",
    "responsable de production végétale",
    "chef d'équipe horticulture",
    "responsable arboriculture",
)

SOURCES = (
    "APECITA (apecita.com)",
    "La France Agricole Recrute (lagriculture-recrute.org)",
    "Jobijoba (jobijoba.com)",
    "HelloWork (hellowork.com)",
    "Indeed France (fr.indeed.com)",
    "Welcome to the Jungle (welcometothejungle.com)",
    "Meteojob (meteojob.com)",
    "Apec (apec.fr)",
)

TELEGRAM_API_BASE = "https://api.telegram.org"
CALLMEBOT_API_URL = "https://api.callmebot.com/whatsapp.php"
OSRM_BASE_URL = "https://router.project-osrm.org"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "khedma-job-alerts/1.0 (contact: achraf.essabiri.ae@gmail.com)"

STATE_PATH = Path(__file__).resolve().parent.parent / "state" / "sent-urls.json"

# --- Modèles ----------------------------------------------------------------


class RawOffer(BaseModel):
    title: str = ""
    company: str = ""
    location: str = ""
    url: str
    source: str = ""
    summary: str = ""


class OfferFit(BaseModel):
    fit_score: int = Field(ge=0, le=10, default=0)
    fit_reason: str = ""
    title: str = ""
    company: str = ""
    location: str = ""
    summary: str = ""


class AlertOffer(BaseModel):
    title: str
    company: str = ""
    location: str = ""
    url: str
    source: str = ""
    summary: str = ""
    fit_score: int = 0
    fit_reason: str = ""
    distance_km: float | None = None
    drive_minutes: float | None = None
    transit_minutes: float | None = None
    travel_known: bool = False
    note: str = ""


# --- Aides purs --------------------------------------------------------------


def extract_json_array(text: str) -> list[dict]:
    if not text:
        return []
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            return []
        candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    return [e for e in parsed if isinstance(e, dict)] if isinstance(parsed, list) else []


def strip_html(raw: str) -> str:
    if not raw:
        return ""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi, d_lambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def conversation_text(response: object) -> str:
    chunks: list[str] = []
    for output in getattr(response, "outputs", None) or []:
        content = getattr(output, "content", None)
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(getattr(part, "text", None), str):
                    chunks.append(part.text)
    return "\n".join(chunks)


# --- État (dédoublonnage) ----------------------------------------------------


def load_sent_urls() -> set[str]:
    try:
        return {str(u) for u in json.loads(STATE_PATH.read_text("utf-8"))}
    except (OSError, json.JSONDecodeError):
        return set()


def save_sent_urls(urls: set[str]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(sorted(urls), indent=2) + "\n", "utf-8")


# --- Recherche / scoring / trajet --------------------------------------------


async def search_one(client, source: str) -> list[RawOffer]:
    prompt = (
        f"Tu es un moteur de recherche d'offres d'emploi. Trouve des offres d'emploi publiées sur {source} "
        f"correspondant au profil d'ingénieur agronome, pour un poste basé en Île-de-France ou à moins "
        f"d'1h de Trappes (78190). Mots-clés utiles : {', '.join(SEARCH_KEYWORDS)}. "
        f"Concentre-toi sur les offres publiées au cours des {DAYS_BACK} derniers jours. "
        "Réponds UNIQUEMENT par un tableau JSON (sans texte autour) dont chaque élément a ces clés : "
        '"title", "company", "location", "url", "summary". '
        "La clé 'url' doit être le lien direct de l'offre. 'summary' : 2 phrases maximum en français. "
        "Si tu ne trouves aucune offre, réponds []."
    )
    from mistralai.client.models import WebSearchTool

    response = await client.beta.conversations.start_async(
        inputs=prompt,
        model=SEARCH_MODEL,
        tools=[WebSearchTool(type="web_search")],
        store=False,
        completion_args={"temperature": 0.1},
    )
    offers: list[RawOffer] = []
    for entry in extract_json_array(conversation_text(response)):
        url = str(entry.get("url") or "").strip()
        if not url.startswith("http"):
            continue
        offers.append(
            RawOffer(
                title=str(entry.get("title") or "Offre d'emploi").strip()[:200],
                company=str(entry.get("company") or "").strip()[:150],
                location=str(entry.get("location") or "").strip()[:150],
                url=url,
                source=source,
                summary=strip_html(str(entry.get("summary") or ""))[:600],
            )
        )
    return offers


async def score_one(client, offer: RawOffer) -> tuple[RawOffer, OfferFit | None]:
    profile = (
        "CV de référence — Achraf Essabiri, ingénieur agronome (spécialisé en production végétale / "
        "cultures / horticulture / arboriculture). Postes visés : chef de culture, ingénieur agronome, "
        "responsable de production végétale, chef d'équipe horticulture, responsable arboriculture. "
        "Zone : ≤ 1 h de Trappes (78190)."
    )
    offer_block = (
        f"Titre: {offer.title}\nEntreprise: {offer.company}\nLieu: {offer.location}\n"
        f"Source: {offer.source}\nRésumé: {offer.summary}\nURL: {offer.url}"
    )
    verdict = await client.chat.parse_async(
        response_format=OfferFit,
        model=SCORE_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu évalues la correspondance entre une offre d'emploi et un CV. "
                    "Réponds avec le schéma OfferFit: fit_score (0-10), fit_reason (1 phrase), "
                    "title, company, location, summary (2 phrases max). "
                    "Un score >= 6 signifie que le poste correspond réellement au profil et au lieu. "
                    "Mets un score < 6 pour tout ce qui est hors sujet (postes non agronomes, "
                    "trop éloigné, stage sans rapport, vente, etc.)."
                ),
            },
            {"role": "user", "content": f"{profile}\n\nOffre:\n{offer_block}"},
        ],
        temperature=0.1,
    )
    choices = getattr(verdict, "choices", None)
    parsed = choices[0].message.parsed if choices else None
    if parsed is None:
        return offer, None
    if not isinstance(parsed, OfferFit):
        parsed = OfferFit.model_validate(parsed)
    return offer, parsed


async def travel(http: httpx.AsyncClient, offer: RawOffer, fit: OfferFit) -> AlertOffer:
    enriched = AlertOffer(
        title=fit.title or offer.title,
        company=fit.company or offer.company,
        location=fit.location or offer.location,
        url=offer.url,
        source=offer.source,
        summary=fit.summary or offer.summary,
        fit_score=fit.fit_score,
        fit_reason=fit.fit_reason,
    )
    query = enriched.location.strip()
    if not query:
        enriched.note = "lieu non renseigné dans l'offre"
        return enriched
    try:
        geocode = await http.get(
            NOMINATIM_SEARCH_URL,
            params={"q": query, "format": "json", "limit": 1, "countrycodes": "fr"},
        )
        places = geocode.json() if geocode.status_code == 200 else []
        if not places:
            enriched.note = "lieu introuvable"
            return enriched
        lat, lon = float(places[0]["lat"]), float(places[0]["lon"])
        enriched.distance_km = round(haversine_km(HOME_LAT, HOME_LON, lat, lon), 1)
        route = await http.get(
            f"{OSRM_BASE_URL}/route/v1/driving/{HOME_LON},{HOME_LAT};{lon},{lat}",
            params={"overview": "false", "alternatives": "false"},
        )
        seconds = None
        if route.status_code == 200:
            routes = (route.json() or {}).get("routes") or []
            durations = [r.get("duration") for r in routes if isinstance(r, dict)]
            seconds = min((d for d in durations if isinstance(d, (int, float))), default=None)
        if seconds is not None:
            enriched.drive_minutes = round(seconds / 60.0, 1)
            # Estimation transports en commun (attente + marche, trajets suburbains).
            enriched.transit_minutes = round(seconds / 60.0 * 1.8 + 12, 1)
            enriched.travel_known = True
        else:
            enriched.note = "itinéraire routier introuvable"
    except Exception as error:  # noqa: BLE001
        enriched.note = f"calcul de trajet impossible: {type(error).__name__}"
    return enriched


# --- Notifications -----------------------------------------------------------


def _telegram_settings() -> tuple[str, str] | None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    return (token, chat_id) if token and chat_id else None


def _gmail_settings() -> dict[str, str] | None:
    password = (os.environ.get("GMAIL_APP_PASSWORD") or "").strip()
    if not password:
        return None
    sender = (os.environ.get("ALERT_EMAIL_FROM") or "achraf.essabiri@gmail.com").strip()
    recipient = (os.environ.get("ALERT_EMAIL_TO") or "achraf.essabiri.ae@gmail.com").strip()
    return {"password": password, "from": sender, "to": recipient}


def _whatsapp_settings() -> tuple[str, str] | None:
    key = (os.environ.get("WHATSAPP_API_KEY") or "").strip()
    phone = (os.environ.get("WHATSAPP_PHONE") or "+33753742666").strip()
    return (key, phone) if key and phone else None


def format_alert(offer: AlertOffer) -> str:
    if offer.travel_known and offer.distance_km is not None:
        drive = f"{offer.drive_minutes:.0f} min voiture" if offer.drive_minutes is not None else "voiture: n/d"
        transit = f"{offer.transit_minutes:.0f} min transport (estimation)" if offer.transit_minutes is not None else "transport: n/d"
        where = f"📍 {offer.distance_km:.0f} km · {drive} · {transit}"
    else:
        where = "📍 distance inconnue (lieu trop vague)"
    head = f"**{offer.title}**" + (f" — {offer.company}" if offer.company else "")
    lines = [head, where, f"Source: {offer.source} · fit {offer.fit_score}/10"]
    summary = strip_html(offer.summary)
    if summary:
        wrapped = " ".join(summary.split())
        lines.append("\n".join(wrapped[i : i + 110] for i in range(0, min(len(wrapped), 330), 110))[:3 * 110])
    lines.append(offer.url)
    return "\n".join(lines)


def alerts_digest(alerts: list[AlertOffer]) -> str:
    if not alerts:
        return "Khedma — aucune nouvelle offre correspondant à ton CV aujourd'hui."
    header = f"Khedma — {len(alerts)} nouvelle(s) offre(s) d'emploi (ingénieur agronome, ≤1h de Trappes)"
    return header + "\n\n" + "\n\n---\n\n".join(format_alert(o) for o in alerts)


def _esc(value: str) -> str:
    return html.escape(value or "", quote=False)


def alerts_html(alerts: list[AlertOffer]) -> str:
    if not alerts:
        return "<p>Khedma — aucune nouvelle offre correspondant à ton CV aujourd'hui.</p>"
    parts = [f"<h2>Khedma — {len(alerts)} nouvelle(s) offre(s) d'emploi</h2>"]
    parts.append("<p>Ingénieur agronome · ≤ 1 h de Trappes (78190) · information seule, jamais de candidature.</p>")
    for offer in alerts:
        parts.append("<hr>")
        title = _esc(offer.title) + (f" — {_esc(offer.company)}" if offer.company else "")
        parts.append(f"<h3><a href='{_esc(offer.url)}'>{title}</a></h3>")
        if offer.travel_known and offer.distance_km is not None:
            drive = f"{offer.drive_minutes:.0f} min en voiture" if offer.drive_minutes is not None else "voiture: n/d"
            transit = (
                f"{offer.transit_minutes:.0f} min en transport (estimation)"
                if offer.transit_minutes is not None
                else "transport: n/d"
            )
            parts.append(f"<p><b>📍 {offer.distance_km:.0f} km</b> · {drive} · {transit}</p>")
        else:
            parts.append("<p><i>Distance inconnue (lieu trop vague pour le calcul).</i></p>")
        parts.append(f"<p>Source : {_esc(offer.source)} · fit {offer.fit_score}/10 — {_esc(offer.fit_reason)}</p>")
        summary = strip_html(offer.summary)
        if summary:
            parts.append(f"<p>{_esc(summary[:330])}</p>")
    parts.append("<p style='color:#666'>E-mail automatique ; l'agent ne postule jamais à ta place.</p>")
    return "\n".join(parts)


async def send_telegram(http: httpx.AsyncClient, text: str) -> str:
    settings = _telegram_settings()
    if settings is None:
        return "TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID manquant"
    token, chat_id = settings
    response = await http.post(
        f"{TELEGRAM_API_BASE}/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "disable_web_page_preview": True},
    )
    return "ok" if response.status_code == 200 else f"HTTP {response.status_code}: {response.text[:120]}"


def _send_email_sync(text: str, html_body: str) -> str:
    settings = _gmail_settings()
    if settings is None:
        return "GMAIL_APP_PASSWORD manquant"
    message = MIMEMultipart("alternative")
    message["Subject"] = "Khedma — nouvelles offres d'emploi (ingénieur agronome)"
    message["From"] = settings["from"]
    message["To"] = settings["to"]
    message.attach(MIMEText(text, "plain", "utf-8"))
    message.attach(MIMEText(html_body, "html", "utf-8"))
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(settings["from"], settings["password"])
        server.sendmail(settings["from"], [settings["to"]], message.as_string())
    return "ok"


async def send_email(text: str, html_body: str) -> str:
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(None, _send_email_sync, text, html_body)
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}"


async def send_whatsapp(http: httpx.AsyncClient, text: str) -> str:
    settings = _whatsapp_settings()
    if settings is None:
        return "WHATSAPP_API_KEY manquant (CallMeBot)"
    key, phone = settings
    response = await http.get(CALLMEBOT_API_URL, params={"phone": phone, "apikey": key, "text": text[:1000]})
    ok = response.status_code == 200 and "MESSAGE SENT" in response.text.upper()
    return "ok" if ok else f"HTTP {response.status_code}: {response.text[:120]}"


# --- Programme principal ------------------------------------------------------


async def main() -> int:
    started = datetime.now(timezone.utc)
    print(f"Khedma job alerts — démarrage {started.isoformat()}")

    api_key = (os.environ.get("MISTRAL_API_KEY") or "").strip()
    if not api_key:
        print("ERREUR: MISTRAL_API_KEY manquant", file=sys.stderr)
        return 1
    from mistralai.client import Mistral

    client = Mistral(api_key=api_key)

    # 1. Recherche sur chaque source.
    raw: list[RawOffer] = []
    for source in SOURCES:
        try:
            offers = await search_one(client, source)
            print(f"  [{source}] {len(offers)} offre(s)")
            raw.extend(offers)
        except Exception as error:  # noqa: BLE001 — une source en panne n'arrête pas les autres
            print(f"  [{source}] ERREUR: {type(error).__name__}: {error}", file=sys.stderr)

    # 2. Dédoublonnage.
    unique: dict[str, RawOffer] = {}
    for offer in raw:
        unique.setdefault(offer.url, offer)
    sent = load_sent_urls()
    fresh = [u for u in unique.values() if u.url not in sent]
    print(f"Total brut: {len(raw)} · uniques: {len(unique)} · nouvelles: {len(fresh)}")

    # 3. Scoring contre le CV.
    scored: list[RawOffer] = []
    fits: dict[str, OfferFit] = {}
    for offer in fresh[: MAX_OFFERS * 3]:
        try:
            offer, fit = await score_one(client, offer)
            if fit is not None and fit.fit_score >= MIN_FIT_SCORE:
                scored.append(offer)
                fits[offer.url] = fit
        except Exception as error:  # noqa: BLE001
            print(f"  scoring échoué pour {offer.url}: {type(error).__name__}", file=sys.stderr)
    scored = scored[:MAX_OFFERS]
    print(f"Gardées après scoring (fit ≥ {MIN_FIT_SCORE}): {len(scored)}")

    # 4. Trajet + filtre strict ≤ 60 min.
    alerts: list[AlertOffer] = []
    async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": USER_AGENT}) as http:
        for offer in scored:
            enriched = await travel(http, offer, fits[offer.url])
            if not enriched.travel_known or (enriched.transit_minutes or MAX_TRAVEL_MINUTES + 1) <= MAX_TRAVEL_MINUTES:
                alerts.append(enriched)
            else:
                print(f"  écartée (trop loin): {enriched.title} — {enriched.transit_minutes} min")

    # 5. Notifications.
    text = alerts_digest(alerts)
    html_body = alerts_html(alerts)
    channels = {"telegram": "non configuré", "email": "non configuré", "whatsapp": "non configuré"}
    async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": USER_AGENT}) as http:
        channels["telegram"] = await send_telegram(http, text)
        channels["whatsapp"] = await send_whatsapp(http, text)
    channels["email"] = await send_email(text, html_body)
    for name, status in channels.items():
        print(f"  canal {name}: {status}")

    # 6. Sauvegarde de l'état.
    if alerts:
        save_sent_urls(sent | {a.url for a in alerts})
        print(f"État sauvegardé: {len(sent) + len(alerts)} URL(s) au total")

    print(f"Terminé en {(datetime.now(timezone.utc) - started).total_seconds():.0f}s — {len(alerts)} alerte(s) envoyée(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
