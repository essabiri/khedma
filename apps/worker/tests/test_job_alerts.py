"""Tests for the khedma job-alerts workflow.

The real activities run in-process during the test; their Mistral-client and HTTP
dependencies are swapped for fakes through the SDK's DependencyInjector.
"""

from dataclasses import dataclass, field

import pytest
from mistralai.workflows import DependencyInjector, execute_workflow

from worker.workflows.job_alerts import (
    AlertOffer,
    JobAlerts,
    JobAlertsInput,
    OfferFit,
    alerts_digest,
    extract_json_array,
    format_alert,
    get_http_client,
    get_mistral_client,
    haversine_km,
    parse_osrm_duration_seconds,
    strip_html,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_extract_json_array_handles_fences_and_prose() -> None:
    fenced = 'Voici les offres :\n```json\n[{"title": "Chef de culture", "url": "https://apecita.com/x"}]\n```'
    assert extract_json_array(fenced)[0]["title"] == "Chef de culture"
    prose = 'blah [{"title": "A", "url": "https://x.fr"}] trailing'
    assert extract_json_array(prose)[0]["title"] == "A"
    assert extract_json_array("no json here") == []
    assert extract_json_array("") == []


def test_strip_html() -> None:
    assert strip_html("<p>Bonjour&nbsp; le <b>monde</b>.</p> ") == "Bonjour le monde ."
    assert strip_html("") == ""


def test_haversine_and_osrm_parsing() -> None:
    # Paris <-> Trappes is roughly 25 km.
    assert 20 < haversine_km(48.8566, 2.3522, 48.7809, 2.0003) < 30
    assert haversine_km(48.7809, 2.0003, 48.7809, 2.0003) == 0.0
    assert parse_osrm_duration_seconds({"routes": [{"duration": 1800.0}, {"duration": 1200.0}]}) == 1200.0
    assert parse_osrm_duration_seconds({"routes": []}) is None
    assert parse_osrm_duration_seconds("garbage") is None


def test_format_alert_contains_title_distance_and_summary() -> None:
    offer = AlertOffer(
        title="Chef de culture",
        company="Ferme du Val",
        location="Rambouillet (78)",
        url="https://apecita.com/offre/1",
        source="APECITA (apecita.com)",
        summary="Pilotage d'une exploitation maraîchère. Encadrement d'une équipe de 5 personnes. Conduite des cultures.",
        fit_score=8,
        fit_reason="Correspond au profil",
        distance_km=28.4,
        drive_minutes=32.0,
        transit_minutes=69.6,
        travel_known=True,
    )
    text = format_alert(offer)
    assert "Chef de culture" in text
    assert "28 km" in text
    assert "32 min voiture" in text
    assert "70 min transport" in text
    assert "https://apecita.com/offre/1" in text
    digest = alerts_digest([offer])
    assert "Chef de culture" in digest


# ---------------------------------------------------------------------------
# Fakes for the Mistral client and HTTP
# ---------------------------------------------------------------------------


@dataclass
class FakeResponse:
    status_code: int = 200
    _payload: object = None
    text: str = ""

    def json(self) -> object:
        return self._payload


@dataclass
class FakeMessage:
    parsed: object = None


@dataclass
class FakeChoice:
    message: FakeMessage = field(default_factory=FakeMessage)


@dataclass
class FakeParseVerdict:
    choices: list = field(default_factory=list)


@dataclass
class FakeOutput:
    content: str = ""
    text: str = ""


@dataclass
class FakeConversationResponse:
    outputs: list = field(default_factory=list)


@dataclass
class FakeDocument:
    id: str
    name: str
    content: str = ""


@dataclass
class FakeList:
    data: list


class FakeMistral:
    """Just enough of the Mistral SDK surface for the workflow's calls."""

    def __init__(self) -> None:
        self.search_calls = 0
        self.score_calls = 0
        self.saved_docs: dict[str, str] = {}
        self.keep_scoring = True
        self.beta = self  # attribute path used: client.beta.*

        class _Conversations:
            @staticmethod
            async def start_async(**kwargs):
                prompt = str(kwargs.get("inputs", ""))
                FakeMistral_instance.search_calls += 1
                source = prompt.split("publiées sur ")[1].split(" correspondant")[0]
                payload = [
                    {
                        "title": f"Chef de culture — {source}",
                        "company": "Ferme du Val",
                        "location": "Rambouillet (78)",
                        "url": f"https://offres.example.com/{abs(hash(source))}",
                        "summary": "Pilotage d'une exploitation maraîchère en Île-de-France.",
                    }
                ]
                import json

                return FakeConversationResponse(outputs=[FakeOutput(content=f"```json\n{json.dumps(payload)}\n```")])

        class _Chat:
            @staticmethod
            async def parse_async(**kwargs):
                FakeMistral_instance.score_calls += 1
                verdict = OfferFit(
                    fit_score=8 if FakeMistral_instance.keep_scoring else 2,
                    fit_reason="Profil agronome et lieu compatible",
                    title="Chef de culture",
                    company="Ferme du Val",
                    location="Rambouillet (78)",
                    summary="Pilotage d'une exploitation maraîchère en Île-de-France.",
                )
                return FakeParseVerdict(choices=[FakeChoice(message=FakeMessage(parsed=verdict))])

        class _Documents:
            @staticmethod
            def _docs():
                return list(FakeMistral_instance.saved_docs.items())

            @staticmethod
            async def list_async(**kwargs):
                return FakeList(
                    data=[
                        FakeDocument(id=f"doc-{index}", name=name)
                        for index, (name, _) in enumerate(FakeMistral_instance.saved_docs.items())
                    ]
                )

            @staticmethod
            async def delete_async(**kwargs):
                docs = list(FakeMistral_instance.saved_docs.items())
                index = int(str(kwargs.get("document_id", "")).split("-")[-1])
                if 0 <= index < len(docs):
                    FakeMistral_instance.saved_docs.pop(docs[index][0], None)

            @staticmethod
            async def upload_async(**kwargs):
                file = kwargs.get("file")
                FakeMistral_instance.saved_docs[file.file_name] = file.content.decode("utf-8")

            @staticmethod
            async def text_content_async(**kwargs):
                docs = list(FakeMistral_instance.saved_docs.items())
                index = int(str(kwargs.get("document_id", "doc-0")).split("-")[-1])
                content = docs[index][1] if 0 <= index < len(docs) else ""
                return FakeOutput(content=content, text=content)

        class _Libraries:
            documents = _Documents()

            @staticmethod
            async def list_async(**kwargs):
                return FakeList(data=[FakeDocument(id="lib-1", name="khedma-job-alerts")])

            @staticmethod
            async def create_async(**kwargs):
                return FakeDocument(id="lib-1", name=kwargs.get("name", ""))

        self.conversations = _Conversations()
        self.chat = _Chat()
        self.libraries = _Libraries()


FakeMistral_instance = FakeMistral()


class FakeHttp:
    """Fake httpx.AsyncClient: canned geocode + OSRM responses, records posts."""

    def __init__(self, transit_seconds: float = 1500.0, place_found: bool = True) -> None:
        self.transit_seconds = transit_seconds
        self.place_found = place_found
        self.posts: list = []
        self.gets: list = []

    async def get(self, url: str, params: dict | None = None):
        if "callmebot" in url:
            self.gets.append((url, params))
        if "nominatim" in url:
            payload = [{"lat": "48.8100", "lon": "1.9800"}] if self.place_found else []
            return FakeResponse(status_code=200 if self.place_found else 404, _payload=payload)
        if "osrm" in url:
            return FakeResponse(status_code=200, _payload={"routes": [{"duration": self.transit_seconds}]})
        if "callmebot" in url:
            return FakeResponse(status_code=200, text="Message sent to +33753742666")
        return FakeResponse(status_code=404, _payload={})

    async def post(self, url: str, json: dict | None = None):
        self.posts.append((url, json))
        return FakeResponse(status_code=200, text="MESSAGE SENT")


# ---------------------------------------------------------------------------
# Injector override fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def injected_fakes():
    # One shared FakeMistral: its method closures read the module-level instance.
    mistral_fake = FakeMistral_instance
    mistral_fake.search_calls = 0
    mistral_fake.score_calls = 0
    mistral_fake.saved_docs = {}
    mistral_fake.keep_scoring = True
    http_fake = FakeHttp()
    injector = DependencyInjector.get_singleton_instance()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mistral_ctx():
        yield mistral_fake

    @asynccontextmanager
    async def http_ctx():
        yield http_fake

    injector._dependencies_ctx[get_mistral_client] = lambda: mistral_ctx()
    injector._dependencies_ctx[get_http_client] = lambda: http_ctx()
    try:
        yield mistral_fake, http_fake
    finally:
        injector._dependencies_ctx.pop(get_mistral_client, None)
        injector._dependencies_ctx.pop(get_http_client, None)


# ---------------------------------------------------------------------------
# End-to-end runs
# ---------------------------------------------------------------------------


async def test_dry_run_finds_scores_and_kept_offers(injected_fakes) -> None:
    mistral_fake, http_fake = injected_fakes
    report = await execute_workflow(JobAlerts, JobAlertsInput(dry_run=True))
    assert report.offers_found == 8  # one offer per source
    assert report.offers_scored == 8  # one unique URL per source
    assert report.offers_kept == 8  # 25 min driving -> ~57 min transit estimate -> kept
    assert report.alerts[0].transit_minutes is not None
    assert report.channels  # dry-run statuses present
    assert http_fake.posts == []  # dry-run sends nothing
    assert mistral_fake.search_calls == 8


async def test_far_offer_filtered_by_transit_time(injected_fakes) -> None:
    _, http_fake = injected_fakes
    http_fake.transit_seconds = 95 * 60.0  # 95 minutes of driving -> far beyond 60
    report = await execute_workflow(JobAlerts, JobAlertsInput(dry_run=True))
    assert report.offers_kept == 0
    assert report.alerts == []


async def test_low_fit_offer_not_notified(injected_fakes) -> None:
    mistral_fake, _ = injected_fakes
    mistral_fake.keep_scoring = False
    report = await execute_workflow(JobAlerts, JobAlertsInput(dry_run=True))
    assert report.offers_scored == 0
    assert report.offers_kept == 0


async def test_previously_sent_urls_are_not_notified_again(injected_fakes) -> None:
    mistral_fake, _ = injected_fakes
    # First run: sends and saves.
    report = await execute_workflow(JobAlerts, JobAlertsInput(dry_run=False))
    assert report.offers_kept == 8
    assert report.new_urls_saved == 8
    first_saved_url = report.alerts[0].url
    # Second run with the same store: nothing new.
    report2 = await execute_workflow(JobAlerts, JobAlertsInput(dry_run=False))
    assert report2.offers_kept == 0
    assert first_saved_url in mistral_fake.saved_docs.get("sent-urls.json", "")


async def test_notifications_reach_every_configured_channel(injected_fakes, monkeypatch) -> None:
    _, http_fake = injected_fakes
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "7638619175")
    monkeypatch.setenv("WHATSAPP_API_KEY", "key")
    monkeypatch.setenv("WHATSAPP_PHONE", "+33753742666")
    monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
    report = await execute_workflow(JobAlerts, JobAlertsInput(dry_run=False))
    by_channel = {status.channel: status for status in report.channels}
    assert by_channel["telegram"].sent is True
    assert by_channel["whatsapp"].sent is True
    assert by_channel["email"].sent is False  # no app password configured in tests
    assert len(http_fake.posts) == 1  # Telegram
    assert len(http_fake.gets) == 1  # WhatsApp (CallMeBot is a GET endpoint)