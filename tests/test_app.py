"""Tests for app.py — the Streamlit brief viewer.

The data/state helpers are tested directly. The rendered page is tested with
Streamlit's AppTest, which runs app.py in-process against the committed
fixture; no server, Qdrant, models, or API calls are involved.
"""

import json
from pathlib import Path

import anthropic
import httpx
import pytest
from streamlit.testing.v1 import AppTest

import app
import src.agents.graph as graph

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
SENTINEL_KEY = "sk-ant-api-SENTINEL"
SAMPLE_FIXTURE_PATH = Path(APP_PATH).parent / "examples" / "sample_with_warnings.json"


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


def _caption_values(at):
    """Return the text of every caption on the page.

    Why: the provenance tests look for one caption among several.
    """
    return [caption.value for caption in at.caption]


def test_reviewed_live_fixture_shows_generated_by_caption(app_test):
    """The default fixture (real model output) shows the reviewed caption.

    Why: a reviewed live brief must name the model that generated it and
    must not be labelled as sample data.
    """
    model = _fixture_brief()["model"]
    captions = _caption_values(app_test)

    assert any(
        f"Generated by {model}; reviewed manually (see README)." in c for c in captions
    )
    assert not any(app.SAMPLE_CAPTION in c for c in captions)


def test_sample_fixture_shows_sample_caption(monkeypatch):
    """examples/sample_with_warnings.json (model "sample-fixture") is labelled
    as sample data.

    AppTest runs in this process, so a two-line script that imports app and
    calls main() uses the same module object; FIXTURE_PATH is patched with
    monkeypatch so it is restored for the tests that follow.

    Why: hand-written sample data must never be mistaken for model output.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(app, "FIXTURE_PATH", SAMPLE_FIXTURE_PATH)
    at = AppTest.from_string("import app\napp.main()\n", default_timeout=30).run()

    captions = _caption_values(at)

    assert not at.exception
    assert any(app.SAMPLE_CAPTION in c for c in captions)
    assert not any("reviewed manually" in c for c in captions)


def test_provenance_caption_is_none_for_live_results():
    """A live result gets no provenance caption, whatever its model.

    Why: a fresh live run hasn't been reviewed, so it must not say it was.
    """
    assert app.provenance_caption({"model": "claude-sonnet-4-6"}, False) is None


def _run_with_fixture(monkeypatch, path):
    """Run the app against the fixture at path, with the API key set to "".

    FIXTURE_PATH is patched with monkeypatch, so it is restored afterwards.

    Why: AppTest runs in this process, so a two-line script that imports app
    and calls main() uses the patched module.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(app, "FIXTURE_PATH", path)
    return AppTest.from_string("import app\napp.main()\n", default_timeout=30).run()


def _expander_lines(at):
    """Return the markdown text inside the first expander.

    Why: the warnings tests check what the expander lists.
    """
    return [markdown.value for markdown in at.expander[0].markdown]


def test_sample_fixture_without_style_or_field_keys_still_renders(monkeypatch):
    """sample_with_warnings.json has no style_warnings/field_warnings keys.

    It must still render, with its 3 citation warnings in the expander.

    Why: older payloads predate those lists; .get with an empty default
    keeps them working.
    """
    at = _run_with_fixture(monkeypatch, SAMPLE_FIXTURE_PATH)

    assert not at.exception
    assert at.expander[0].label == "Warnings (3)"
    assert len(_expander_lines(at)) == 3


def test_warnings_expander_lists_style_and_field_warnings(monkeypatch, tmp_path):
    """Style and field warnings appear in the expander with field, index and
    phrase.

    Uses a copy of sample_with_warnings.json with one style warning on a
    claim, one on a free-text field (index None), and one field warning.

    Why: the reader must be able to see every warning validation recorded,
    not just citation warnings.
    """
    data = json.loads(SAMPLE_FIXTURE_PATH.read_text())
    data["brief"]["style_warnings"] = [
        {"field": "key_findings", "index": 2, "phrase": "driven by"},
        {"field": "summary", "index": None, "phrase": "rebounded"},
    ]
    data["brief"]["field_warnings"] = [
        {"field": "headline", "stripped_markers": [99]},
    ]
    path = tmp_path / "with_style.json"
    path.write_text(json.dumps(data))

    at = _run_with_fixture(monkeypatch, path)
    lines = _expander_lines(at)

    assert not at.exception
    assert at.expander[0].label == "Warnings (6)"
    assert '- **key_findings[2]**: style phrase "driven by"' in lines
    assert '- **summary**: style phrase "rebounded"' in lines
    assert "- **headline**: stripped markers [99]" in lines


def _fixture_brief():
    """Return the brief from the committed fixture.

    Why: rendering checks compare against the fixture's own text, so they
    don't need updating when the fixture's wording changes.
    """
    return app.load_fixture(app.FIXTURE_PATH)["brief"]


def test_headline_renders_as_title(app_test):
    """The fixture headline is the page title.

    Why: the headline is the brief's main takeaway and must be shown first.
    """
    assert [title.value for title in app_test.title] == [_fixture_brief()["headline"]]


def test_all_20_claims_render(app_test):
    """All 14 key findings and 6 risks render, each with its exact text.

    Why: a dropped claim would hide part of the brief from the reader.
    """
    brief = _fixture_brief()
    claims = [claim["text"] for s in ("key_findings", "risks") for claim in brief[s]]
    rendered = {markdown.value for markdown in app_test.markdown}

    assert len(claims) == 20
    assert all(text in rendered for text in claims)


def test_citation_pills_render_for_every_claim(app_test):
    """Each claim gets a citation picker keyed by section and index.

    Why: the pills are how a reader opens the source chunk behind a claim;
    every claim in this fixture has citations, so every claim needs one.
    """
    brief = _fixture_brief()
    expected = {
        f"cite-{section}-{index}"
        for section in ("key_findings", "risks")
        for index in range(len(brief[section]))
    }

    keys = {pills.key for pills in app_test.get("button_group")}

    assert keys == expected


def test_clean_fixture_shows_no_badge_or_warnings_expander(app_test):
    """The clean fixture shows no Unsupported badge and no warnings expander.

    Why: the fixture has no unsupported claims and empty citation_warnings,
    so either element appearing would be a false alarm.
    """
    badges = [m.value for m in app_test.markdown if "badge[" in m.value]

    assert badges == []
    assert len(app_test.expander) == 0


def test_none_scores_render_as_na(app_test):
    """faithfulness/relevance (None in the fixture) render as "n/a".

    The two offline citation scores (1.0 in the fixture) render as "1.00".

    Why: an uncomputed score must not display as 0.
    """
    values = {metric.label: metric.value for metric in app_test.metric}

    assert values["Faithfulness"] == "n/a"
    assert values["Relevance"] == "n/a"
    assert values["Citation resolution rate"] == "1.00"
    assert values["Citation coverage"] == "1.00"
