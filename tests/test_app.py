"""Tests for app.py — the Streamlit brief viewer.

The data/state helpers are tested directly. The rendered page is tested with
Streamlit's AppTest, which runs app.py in-process against the committed
fixture; no server, Qdrant, models, or API calls are involved.
"""

from pathlib import Path

import anthropic
import httpx
import pytest
from streamlit.testing.v1 import AppTest

import app
import src.agents.graph as graph

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
SENTINEL_KEY = "sk-ant-api-SENTINEL"


def _payload():
    """Return a minimal valid {brief, eval_scores} payload.

    Why: the validation tests remove one key at a time from a known-good
    payload, so each test isolates exactly one missing field.
    """
    return {
        "brief": {key: [] for key in app.REQUIRED_BRIEF_KEYS},
        "eval_scores": {},
    }


def _api_error(error_cls, status, message):
    """Build an anthropic API error of error_cls carrying the given message.

    Why: SDK errors need an httpx response to construct; this mirrors what
    the real API returns (e.g. 401, 400) without making a network call.
    """
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    return error_cls(message, response=response, body=None)


def _patch_pipeline_to_raise(monkeypatch, error):
    """Make run_pipeline raise error when run_live calls it.

    Why: run_live imports run_pipeline lazily from src.agents.graph, so the
    patch goes on that module.
    """

    def fake_run_pipeline(ticker, filing_date, collection_name):
        raise error

    monkeypatch.setattr(graph, "run_pipeline", fake_run_pipeline)


@pytest.fixture
def app_test(monkeypatch):
    """Run app.py with ANTHROPIC_API_KEY set to "" and return the AppTest.

    Why: the key is set to empty rather than deleted, because load_dotenv()
    does not override a variable that is already set. Deleting it would let
    the real key from .env load and enable live mode.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


# --- Data and state helpers -------------------------------------------------


def test_committed_fixture_passes_validate_payload():
    """examples/aapl_brief.json has every key the app requires.

    Why: fixture mode is the app's default view, so a fixture missing a field
    would break the app on first load.
    """
    data = app.load_fixture(app.FIXTURE_PATH)

    assert app.validate_payload(data) == []


def test_validate_payload_reports_missing_top_level_key():
    """A payload without eval_scores is reported as missing it.

    Why: the app must say which field is missing instead of raising KeyError.
    """
    payload = _payload()
    del payload["eval_scores"]

    assert app.validate_payload(payload) == ["eval_scores"]


def test_validate_payload_reports_missing_brief_key_with_prefix():
    """A missing brief field is reported as "brief.<key>".

    Why: the prefix tells the user which object the missing field belongs to.
    """
    payload = _payload()
    del payload["brief"]["citation_warnings"]

    assert app.validate_payload(payload) == ["brief.citation_warnings"]


def test_format_score_none_is_na_and_floats_round():
    """None becomes "n/a"; floats show two decimals, and 0.0 stays "0.00".

    Why: a score that wasn't computed must never look like a zero, and a real
    zero must never look like "not computed".
    """
    assert app.format_score(None) == "n/a"
    assert app.format_score(0.0) == "0.00"
    assert app.format_score(0.92857) == "0.93"


def test_sources_by_id_maps_citation_id_to_source():
    """sources_by_id keys each source by its citation id.

    Why: picking citation [n] in the UI looks the chunk up by n.
    """
    brief = {"sources": [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]}

    lookup = app.sources_by_id(brief)

    assert set(lookup) == {1, 2}
    assert lookup[2]["text"] == "b"


def test_run_live_maps_auth_error_without_leaking_key(monkeypatch):
    """An AuthenticationError becomes AUTH_ERROR_MESSAGE, with no key or str(e).

    The raised error's message contains a sentinel key, as a worst case;
    neither the sentinel nor the error text may appear in the UI message.

    Why: the live-mode error is shown on the page, so it must be a fixed
    message that can't carry anything from the request.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    error = _api_error(
        anthropic.AuthenticationError, 401, f"invalid x-api-key: {SENTINEL_KEY}"
    )
    assert SENTINEL_KEY in str(error)  # precondition: the error does leak it
    _patch_pipeline_to_raise(monkeypatch, error)

    payload, message = app.run_live("AAPL", "2026-04-30", "earnings")

    assert payload is None
    assert message == app.AUTH_ERROR_MESSAGE
    assert SENTINEL_KEY not in message
    assert str(error) not in message


def test_run_live_maps_credit_balance_error_to_fixed_message(monkeypatch):
    """A BadRequestError about credit balance becomes CREDIT_ERROR_MESSAGE.

    The error text also carries a sentinel key; neither it nor str(e) may
    appear in the returned message.

    Why: low credits come back as a 400 and should tell the user to add
    credits, without echoing anything from the API response.
    """
    error = _api_error(
        anthropic.BadRequestError,
        400,
        "Your credit balance is too low to access the Anthropic API. "
        f"request key={SENTINEL_KEY}",
    )
    _patch_pipeline_to_raise(monkeypatch, error)

    payload, message = app.run_live("AAPL", "2026-04-30", "earnings")

    assert payload is None
    assert message == app.CREDIT_ERROR_MESSAGE
    assert str(error) not in message
    assert SENTINEL_KEY not in message


def test_run_live_other_bad_request_gets_generic_message(monkeypatch):
    """A BadRequestError not about credits gets the generic message.

    Why: only the credit case has a specific message; any other 400 must
    still show nothing from the error text.
    """
    error = _api_error(anthropic.BadRequestError, 400, "max_tokens: too large")
    _patch_pipeline_to_raise(monkeypatch, error)

    payload, message = app.run_live("AAPL", "2026-04-30", "earnings")

    assert payload is None
    assert message == app.GENERIC_ERROR_MESSAGE.format(kind="BadRequestError")
    assert "max_tokens" not in message


# --- Rendered page (AppTest, fixture mode) ----------------------------------


def test_app_runs_without_exceptions(app_test):
    """The app renders the fixture with no uncaught exception.

    Why: a smoke check so the element tests below can't pass on a broken page.
    """
    assert not app_test.exception


def test_live_toggle_disabled_when_api_key_empty(app_test):
    """The live-mode toggle is disabled when ANTHROPIC_API_KEY is "".

    Why: live mode can't work without a key, so the user must not be able to
    turn it on.
    """
    toggle = app_test.sidebar.toggle[0]

    assert toggle.label == "Live mode"
    assert toggle.disabled is True


def test_unsupported_badge_renders(app_test):
    """The fixture's unsupported claim shows an "Unsupported" badge.

    Why: claims with no valid citation must be visibly marked as ungrounded.
    """
    badges = [m.value for m in app_test.markdown if "badge[" in m.value]

    assert any("Unsupported" in badge for badge in badges)


def test_none_scores_render_as_na(app_test):
    """faithfulness/relevance (None in the fixture) render as "n/a".

    Why: an uncomputed score must not display as 0.
    """
    values = {metric.label: metric.value for metric in app_test.metric}

    assert values["Faithfulness"] == "n/a"
    assert values["Relevance"] == "n/a"
    assert values["Citation resolution rate"] == "0.93"
