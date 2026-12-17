"""Scheduled job-alerts workflow for Achraf Essabiri (ingénieur agronome, Trappes, France).

Every scheduled run (Monday and Thursday 08:00 Europe/Paris) the workflow:

1. Searches 8 job boards (APECITA, La France Agricole Recrute, Jobijoba, HelloWork, Indeed,
   Welcome to the Jungle, Meteojob, Apec) through the Conversations API with the web_search tool.
2. Deduplicates results against offers already sent (persisted in a Mistral library document).
3. Scores each offer against the CV profile with a structured-output model (fit 0-10, keep >= 6).
4. Enriches surviving offers with travel information from the home address (geocoding + OSRM
   driving route; public-transport time is an estimate derived from the driving time).
5. Keeps only offers within 60 minutes of travel (offers with unknown travel data are kept and
   flagged, never silently dropped).
6. Sends a digest by Telegram, e-mail (SMTP with a Gmail app password) and WhatsApp (CallMeBot)
   when the corresponding secrets are configured. It NEVER applies to any offer.

The workflow is strictly informational: no application, no contact form, no profile update.
"""

import asyncio
import html
import json
import math
import os
import re
from datetime import UTC, datetime
from typing import Annotated

import mistralai.workflows as workflows
from mistralai.workflows import Depends
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Profile and search configuration
# ---------------------------------------------------------------------------

HOME_ADDRESS = "6 Square George Sand, 78190 Trappes, France"
HOME_LAT = 48.7809
HOME_LON = 2.0003
MAX_TRAVEL_MINUTES = 60
MIN_FIT_SCORE = 6
MAX_SUMMARY_LINES = 3
USER_AGENT = "khedma-job-alerts/1.0 (contact: achraf.essabiri.ae@gmail.com)"

SEARCH_MODEL = "mistral-medium-latest"
SCORE_MODEL = "mistral-small-latest"

SEARCH_KEYWORDS = (
    "chef de culture",
    "ingénieur agronome",
    "responsable de production végétale",
    "chef d'équipe horticulture",
    "responsable arboriculture",
)

SOURCES: tuple[str, ...] = (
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

DedupeStoreLibraryName = "khedma-job-alerts"
DedupeStoreDocumentName = "sent-urls.json"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class RawOffer(BaseModel):
    """One job offer as found by the search step."""

    title: str = ""
    company: str = ""
    location: str = ""
    url: str
    source: str = ""
    summary: str = ""


class ScoredOffer(RawOffer):
    """A raw offer with a fit score against the CV profile."""

    fit_score: int = 0
    fit_reason: str = ""


class OfferFit(BaseModel):
    """Structured verdict of the scoring model."""

    fit_score: Annotated[int, Field(ge=0, le=10)] = 0
    fit_reason: str = ""
    title: str = ""
    company: str = ""
    location: str = ""
    summary: str = ""


class JobAlertsInput(BaseModel):
    """Inputs accepted by the workflow entrypoint."""

    dry_run: bool = True
    days_back: int = 4
    max_offers: int = 12
    min_fit: int = MIN_FIT_SCORE


class OfferTravel(BaseModel):
    """Travel information from the home in Trappes to the offer location."""

    distance_km: float | None = None
    drive_minutes: float | None = None
    transit_minutes: float | None = None
    travel_known: bool = False
    note: str = ""


class AlertOffer(OfferTravel):
    """A scored offer enriched with travel data, ready for notification."""

    title: str
    company: str = ""
    location: str = ""
    url: str
    source: str = ""
    summary: str = ""
    fit_score: int = 0
    fit_reason: str = ""


class ChannelStatus(BaseModel):
    channel: str
    sent: bool = False
    detail: str = ""


class JobAlertsReport(BaseModel):
    """What the run did, surfaced in the workflow execution output."""

    offers_found: int = 0
    offers_scored: int = 0
    offers_kept: int = 0
    new_urls_saved: int = 0
    alerts: list[AlertOffer] = Field(default_factory=list)
    channels: list[ChannelStatus] = Field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def extract_json_array(text: str) -> list[dict]:
    """Pull the first JSON array out of a model answer, tolerating fences and prose."""
    if not text:
        return []
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end <= start:
            return []
        candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    return [entry for entry in parsed if isinstance(entry, dict)] if isinstance(parsed, list) else []


def strip_html(raw: str) -> str:
    """Remove tags and collapse whitespace from a model snippet."""
    if not raw:
        return ""
    without_tags = re.sub(r"<[^>]+>", " ", raw)
    unescaped = html.unescape(without_tags)
    collapsed = re.sub(r"\s+", " ", unescaped).strip()
    return collapsed


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def parse_osrm_duration_seconds(payload: dict) -> float | None:
    """Read the fastest route duration (seconds) from an OSRM route response."""
    routes = payload.get("routes") if isinstance(payload, dict) else None
    if not routes:
        return None
    durations = [route.get("duration") for route in routes if isinstance(route, dict)]
    numbers = [float(d) for d in durations if isinstance(d, (int, float))]
    return min(numbers) if numbers else None


def extract_conversation_text(response: object) -> str:
    """Flatten the outputs of a Conversations API response into plain text."""
    outputs = getattr(response, "outputs", None)
    chunks: list[str] = []
    for output in outputs or []:
        content = getattr(output, "content", None)
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    chunks.append(text)
                elif isinstance(part, str):
                    chunks.append(part)
    return "\n".join(chunks)


def format_alert(offer: AlertOffer) -> str:
    """One offer as compact text: title, distance/travel, 3-line summary, link."""
    if offer.travel_known and offer.distance_km is not None:
        drive = f"{offer.drive_minutes:.0f} min voiture" if offer.drive_minutes is not None else "voiture: n/d"
        transit = f"{offer.transit_minutes:.0f} min transport" if offer.transit_minutes is not None else "transport: n/d"
        where = f"📍 {offer.distance_km:.0f} km · {drive} · {transit}"
    else:
        where = "📍 distance inconnue (lieu trop vague)"
    lines = [f"**{offer.title}**"]
    if offer.company:
        lines[0] += f" — {offer.company}"
    lines.append(where)
    lines.append(f"Source: {offer.source} · fit {offer.fit_score}/10")
    summary = strip_html(offer.summary)
    if summary:
        wrapped = " ".join(summary.split())
        wrapped_lines = [wrapped[i : i + 110] for i in range(0, min(len(wrapped), 330), 110)][:MAX_SUMMARY_LINES]
        lines.append("\n".join(wrapped_lines))
    lines.append(offer.url)
    return "\n".join(lines)


def alerts_digest(alerts: list[AlertOffer]) -> str:
    """Plain-text digest for Telegram and WhatsApp."""
    if not alerts:
        return "Khedma — aucune nouvelle offre correspondant à ton CV aujourd'hui."
    header = f"Khedma — {len(alerts)} nouvelle(s) offre(s) d'emploi (ingénieur agronome, ≤1h de Trappes)"
    return header + "\n\n" + "\n\n---\n\n".join(format_alert(offer) for offer in alerts)


def _esc(value: str) -> str:
    return html.escape(value or "", quote=False)


def alerts_html(alerts: list[AlertOffer]) -> str:
    """HTML digest for the e-mail channel."""
    if not alerts:
        return (
            "<p>Khedma — aucune nouvelle offre correspondant à ton CV aujourd'hui.</p>"
            "<p style='color:#666'>Prochaine vérification : lundi ou jeudi 8h00.</p>"
        )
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
            parts.append(f"<p><b>📍 {_esc(f'{offer.distance_km:.0f} km')}</b> · {drive} · {transit}</p>")
        else:
            parts.append("<p><i>Distance inconnue (lieu trop vague pour le calcul).</i></p>")
        parts.append(f"<p>Source : {_esc(offer.source)} · fit {offer.fit_score}/10 — {_esc(offer.fit_reason)}</p>")
        summary = strip_html(offer.summary)
        if summary:
            parts.append(f"<p>{_esc(summary[:330])}</p>")
    parts.append("<p style='color:#666'>Cet e-mail est envoyé automatiquement ; l'agent ne postule jamais à ta place.</p>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Dependency providers (overridden with fakes in the tests)
# ---------------------------------------------------------------------------


def get_mistral_client() -> object:
    """A Mistral SDK client acting as the app (service account or API key)."""
    from utils.mistral import mistral_client  # noqa: PLC0415

    return mistral_client()


def get_http_client() -> object:
    """An httpx.AsyncClient used for the plain-HTTP side channels and geocoding."""
    import httpx  # noqa: PLC0415

    return httpx.AsyncClient(timeout=20.0, headers={"User-Agent": USER_AGENT})


# ---------------------------------------------------------------------------
# Activities (all network / non-deterministic work happens here)
# ---------------------------------------------------------------------------


@workflows.activity(retry_policy_max_attempts=2)
async def search_source(
    item: str,
    days_back: int = 4,
    client: object = Depends(get_mistral_client),
) -> list[RawOffer]:
    """Search one job board through the Conversations API with the web_search tool."""
    from mistralai.client.models import WebSearchTool  # noqa: PLC0415
    prompt = (
        f"Tu es un moteur de recherche d'offres d'emploi. Trouve des offres d'emploi publiées sur {item} "
        f"correspondant au profil d'ingénieur agronome, pour un poste basé en Île-de-France ou à moins "
        f"d'1h de Trappes (78190). Mots-clés utiles : {', '.join(SEARCH_KEYWORDS)}. "
        f"Concentre-toi sur les offres publiées au cours des {days_back} derniers jours. "
        "Réponds UNIQUEMENT par un tableau JSON (sans texte autour) dont chaque élément a ces clés : "
        '"title", "company", "location", "url", "summary". '
        "La clé 'url' doit être le lien direct de l'offre. 'summary' : 2 phrases maximum en français. "
        "Si tu ne trouves aucune offre, réponds []."
    )
    response = await client.beta.conversations.start_async(
        inputs=prompt,
        model=SEARCH_MODEL,
        tools=[WebSearchTool(type="web_search")],
        store=False,
        completion_args={"temperature": 0.1},
    )
    text = extract_conversation_text(response)
    offers: list[RawOffer] = []
    for entry in extract_json_array(text):
        url = str(entry.get("url") or "").strip()
        if not url.startswith("http"):
            continue
        offers.append(
            RawOffer(
                title=str(entry.get("title") or "Offre d'emploi").strip()[:200],
                company=str(entry.get("company") or "").strip()[:150],
                location=str(entry.get("location") or "").strip()[:150],
                url=url,
                source=item,
                summary=strip_html(str(entry.get("summary") or ""))[:600],
            )
        )
    return offers


@workflows.activity(retry_policy_max_attempts=2)
async def score_offer(
    item: ScoredOffer,
    client: object = Depends(get_mistral_client),
) -> ScoredOffer | None:
    """Score one offer against the CV profile; return None when it does not fit."""
    profile = (
        "CV de référence — Achraf Essabiri, ingénieur agronome (diplômé d'ingénieur agronome, "
        "spécialisé en production végétale / cultures / horticulture / arboriculture). "
        "Postes visés : chef de culture, ingénieur agronome, responsable de production végétale, "
        "chef d'équipe horticulture, responsable arboriculture. Zone : ≤ 1 h de Trappes (78190)."
    )
    offer_block = (
        f"Titre: {item.title}\nEntreprise: {item.company}\nLieu: {item.location}\n"
        f"Source: {item.source}\nRésumé: {item.summary}\nURL: {item.url}"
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
    fit = getattr(verdict, "choices", None)
    parsed = fit[0].message.parsed if fit else None
    if parsed is None:
        return None
    if not isinstance(parsed, OfferFit):
        parsed = OfferFit.model_validate(parsed)
    return item.model_copy(
        update={
            "fit_score": int(parsed.fit_score),
            "fit_reason": parsed.fit_reason or "",
            "title": parsed.title or item.title,
            "company": parsed.company or item.company,
            "location": parsed.location or item.location,
            "summary": parsed.summary or item.summary,
        }
    )


@workflows.activity(retry_policy_max_attempts=1)
async def travel_info(
    item: ScoredOffer,
    http: object = Depends(get_http_client),
) -> AlertOffer:
    """Geocode the offer location and compute car/transit travel from Trappes.

    Driving time comes from the public OSRM demo server. Public-transport time is a deliberate
    estimate (Île-de-France transit doors-to-door rarely beats the car, and is slower on
    suburban routes); it is labelled as an estimate in every notification.
    """
    enriched = AlertOffer(
        title=item.title,
        company=item.company,
        location=item.location,
        url=item.url,
        source=item.source,
        summary=item.summary,
        fit_score=item.fit_score,
        fit_reason=item.fit_reason,
    )
    query = (item.location or "").strip()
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
        enriched.distance_km = round(
            haversine_km(HOME_LAT, HOME_LON, lat, lon),
            1,
        )
        route = await http.get(
            f"{OSRM_BASE_URL}/route/v1/driving/{HOME_LON},{HOME_LAT};{lon},{lat}",
            params={"overview": "false", "alternatives": "false"},
        )
        seconds = parse_osrm_duration_seconds(route.json()) if route.status_code == 200 else None
        if seconds is not None:
            enriched.drive_minutes = round(seconds / 60.0, 1)
            # Transit estimate: suburban RATP/transilien legs add waiting and walking.
            enriched.transit_minutes = round(seconds / 60.0 * 1.8 + 12, 1)
            enriched.travel_known = True
        else:
            enriched.note = "itinéraire routier introuvable"
    except Exception as error:  # noqa: BLE001 - never fail the run over one bad location
        enriched.note = f"calcul de trajet impossible: {type(error).__name__}"
    return enriched


@workflows.activity(retry_policy_max_attempts=2)
async def load_sent_urls(client: object = Depends(get_mistral_client)) -> set[str]:
    """Load already-notified offer URLs from the library-backed store."""
    try:
        libraries = (await client.beta.libraries.list_async()).data
        library = next((lib for lib in libraries if getattr(lib, "name", "") == DedupeStoreLibraryName), None)
        if library is None:
            return set()
        documents = (await client.beta.libraries.documents.list_async(library_id=library.id, page_size=100)).data
        document = next((doc for doc in documents if getattr(doc, "name", "") == DedupeStoreDocumentName), None)
        if document is None:
            return set()
        fetched = await client.beta.libraries.documents.text_content_async(
            library_id=library.id, document_id=document.id
        )
        payload = json.loads((getattr(fetched, "text", "") or "{}"))
        return {str(url) for url in payload} if isinstance(payload, list) else set()
    except Exception:  # noqa: BLE001 - the store is an optimisation, never a hard dependency
        return set()


@workflows.activity(retry_policy_max_attempts=2)
async def save_sent_urls(
    urls: list[str],
    client: object = Depends(get_mistral_client),
) -> int:
    """Persist the full set of notified URLs (delete + re-upload, library store)."""
    libraries = (await client.beta.libraries.list_async()).data
    library = next((lib for lib in libraries if getattr(lib, "name", "") == DedupeStoreLibraryName), None)
    if library is None:
        library = await client.beta.libraries.create_async(
            name=DedupeStoreLibraryName,
            description="Khedma job alerts - offres déjà notifiées",
            owner_type="Workspace",
        )
    documents = (await client.beta.libraries.documents.list_async(library_id=library.id, page_size=100)).data
    document = next((doc for doc in documents if getattr(doc, "name", "") == DedupeStoreDocumentName), None)
    if document is not None:
        await client.beta.libraries.documents.delete_async(library_id=library.id, document_id=document.id)
    from mistralai.client.models import File  # noqa: PLC0415

    payload = json.dumps(sorted(set(urls))).encode("utf-8")
    await client.beta.libraries.documents.upload_async(
        library_id=library.id,
        file=File(
            file_name=DedupeStoreDocumentName,
            content=payload,
            content_type="application/json",
        ),
    )
    return len(set(urls))


def _telegram_settings() -> tuple[str, str] | None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    return (token, chat_id) if token and chat_id else None


def _gmail_settings() -> dict[str, str] | None:
    password = (os.environ.get("GMAIL_APP_PASSWORD") or "").strip()
    if not password:
        return None
    # The app password lives on achraf.essabiri@gmail.com, which therefore sends; the alerts
    # land in the achraf.essabiri.ae@gmail.com inbox either way.
    sender = (os.environ.get("ALERT_EMAIL_FROM") or "achraf.essabiri@gmail.com").strip()
    recipient = (os.environ.get("ALERT_EMAIL_TO") or "achraf.essabiri.ae@gmail.com").strip()
    return {"password": password, "from": sender, "to": recipient}


def _whatsapp_settings() -> tuple[str, str] | None:
    key = (os.environ.get("WHATSAPP_API_KEY") or "").strip()
    phone = (os.environ.get("WHATSAPP_PHONE") or "+33753742666").strip()
    return (key, phone) if key and phone else None


async def _send_telegram(text: str, http: object) -> ChannelStatus:
    settings = _telegram_settings()
    if settings is None:
        return ChannelStatus(channel="telegram", sent=False, detail="TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID manquant")
    token, chat_id = settings
    response = await http.post(
        f"{TELEGRAM_API_BASE}/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "disable_web_page_preview": True},
    )
    if response.status_code == 200:
        return ChannelStatus(channel="telegram", sent=True, detail="ok")
    return ChannelStatus(channel="telegram", sent=False, detail=f"HTTP {response.status_code}: {response.text[:120]}")


def _send_email_sync(text: str, html_body: str) -> str:
    import smtplib  # noqa: PLC0415
    from email.mime.multipart import MIMEMultipart  # noqa: PLC0415
    from email.mime.text import MIMEText  # noqa: PLC0415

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


async def _send_email(text: str, html_body: str) -> ChannelStatus:
    loop = asyncio.get_running_loop()
    try:
        detail = await loop.run_in_executor(None, _send_email_sync, text, html_body)
    except Exception as error:  # noqa: BLE001
        return ChannelStatus(channel="email", sent=False, detail=f"{type(error).__name__}: {error}")
    return ChannelStatus(channel="email", sent=detail == "ok", detail=detail)


async def _send_whatsapp(text: str, http: object) -> ChannelStatus:
    settings = _whatsapp_settings()
    if settings is None:
        return ChannelStatus(channel="whatsapp", sent=False, detail="WHATSAPP_API_KEY manquant (CallMeBot)")
    key, phone = settings
    response = await http.get(
        CALLMEBOT_API_URL,
        params={"phone": phone, "apikey": key, "text": text[:1000]},
    )
    if response.status_code == 200 and "MESSAGE SENT" in response.text.upper():
        return ChannelStatus(channel="whatsapp", sent=True, detail="ok")
    return ChannelStatus(channel="whatsapp", sent=False, detail=f"HTTP {response.status_code}: {response.text[:120]}")


@workflows.activity(retry_policy_max_attempts=1)
async def send_notifications(
    alerts: list[AlertOffer],
    dry_run: bool = True,
    http: object = Depends(get_http_client),
) -> list[ChannelStatus]:
    """Send the digest on every configured channel (Telegram, e-mail, WhatsApp)."""
    text = alerts_digest(alerts)
    html_body = alerts_html(alerts)
    if dry_run:
        return [
            ChannelStatus(channel="telegram", sent=False, detail="dry-run: rien envoyé"),
            ChannelStatus(channel="email", sent=False, detail="dry-run: rien envoyé"),
            ChannelStatus(channel="whatsapp", sent=False, detail="dry-run: rien envoyé"),
        ]
    async with asyncio.TaskGroup() as group:
        telegram_task = group.create_task(_send_telegram(text, http))
        email_task = group.create_task(_send_email(text, html_body))
        whatsapp_task = group.create_task(_send_whatsapp(text, http))
    return [telegram_task.result(), email_task.result(), whatsapp_task.result()]


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


@workflows.workflow.define(
    name="job_alerts",
    workflow_description=(
        "Cherche des offres d'emploi d'ingénieur agronome à moins d'une heure de Trappes et envoie "
        "un digest Telegram + e-mail (+ WhatsApp si configuré). Ne postule jamais."
    ),
)
class JobAlerts:
    """Weekly Monday/Thursday job-alert run for Achraf (khedma)."""

    @workflows.workflow.entrypoint
    async def run(self, data: JobAlertsInput) -> JobAlertsReport:
        started_at = datetime.now(UTC).isoformat()
        # 1. Search every source in parallel.
        found = await workflows.execute_activities_in_parallel(
            activity=search_source,
            items=[{"item": source, "days_back": data.days_back} for source in SOURCES],
            max_concurrent_scheduled_tasks=4,
        )
        raw: list[RawOffer] = [offer for batch in found or [] for offer in (batch or [])]

        # 2. Deduplicate inside the batch and against already-notified URLs.
        unique: dict[str, RawOffer] = {}
        for offer in raw:
            unique.setdefault(offer.url, offer)
        previously_sent = await load_sent_urls()
        fresh = [unique[url] for url in unique if url not in previously_sent]

        # 3. Score against the CV profile.
        scored: list[ScoredOffer] = []
        for raw_offer in fresh[: data.max_offers * 3]:
            candidate = ScoredOffer(**raw_offer.model_dump())
            verdict = await score_offer(candidate)
            if verdict is not None and verdict.fit_score >= data.min_fit:
                scored.append(verdict)
        scored = scored[: data.max_offers]

        # 4. Travel enrichment.
        enriched: list[AlertOffer] = []
        for offer in scored:
            enriched.append(await travel_info(offer))

        # 5. Strict travel filter: <= 60 min transit; unknown travel kept and flagged.
        kept = [
            offer
            for offer in enriched
            if not offer.travel_known or (offer.transit_minutes or MAX_TRAVEL_MINUTES + 1) <= MAX_TRAVEL_MINUTES
        ]

        # 6. Notify, then persist the sent URLs.
        channels = await send_notifications(kept, data.dry_run)
        saved = 0
        if not data.dry_run and kept:
            saved = await save_sent_urls(sorted(previously_sent | {offer.url for offer in kept}))

        return JobAlertsReport(
            offers_found=len(raw),
            offers_scored=len(scored),
            offers_kept=len(kept),
            new_urls_saved=saved,
            alerts=kept,
            channels=channels,
            started_at=started_at,
            finished_at=datetime.now(UTC).isoformat(),
        )
