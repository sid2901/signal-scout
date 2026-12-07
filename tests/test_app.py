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


def test_format_score_none_is_not_computed_and_floats_round():
    """None becomes "Not computed"; floats show two decimals, 0.0 is "0.00".

    Why: a score that wasn't computed must never look like a zero, and a real
    zero must never look like "not computed".
    """
    assert app.format_score(None) == "Not computed"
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


def test_reviewed_live_fixture_shows_generated_by_banner(app_test):
    """The default fixture (real model output) shows the reviewed info banner.

    Why: a reviewed live brief must name the model that generated it and
    must not be labelled as sample data.
    """
    model = _fixture_brief()["model"]

    assert [info.value for info in app_test.info] == [
        f"Generated by {model}; reviewed manually (see README)."
    ]
    assert not any(app.SAMPLE_CAPTION in w.value for w in app_test.warning)


def test_sample_fixture_shows_sample_banner(monkeypatch):
    """examples/sample_with_warnings.json (model "sample-fixture") gets the
    sample-data warning banner.

    Why: hand-written sample data must never be mistaken for model output.
    """
    at = _run_with_fixture(monkeypatch, SAMPLE_FIXTURE_PATH)

    assert not at.exception
    assert [w.value for w in at.warning] == [app.SAMPLE_CAPTION]
    assert not any("reviewed manually" in info.value for info in at.info)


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


def _warnings_tab(at):
    """Return the Warnings tab (always the last tab).

    Why: the warnings tests check its label and what it lists.
    """
    return at.tabs[-1]


def _warning_tab_lines(at):
    """Return the markdown lines listed in the Warnings tab.

    Why: each warning is one markdown line there.
    """
    return [markdown.value for markdown in _warnings_tab(at).markdown]


def test_sample_fixture_without_style_or_field_keys_still_renders(monkeypatch):
    """sample_with_warnings.json has no style_warnings/field_warnings keys.

    It must still render, with its 3 citation warnings in the Warnings tab.

    Why: older payloads predate those lists; .get with an empty default
    keeps them working.
    """
    at = _run_with_fixture(monkeypatch, SAMPLE_FIXTURE_PATH)

    assert not at.exception
    assert _warnings_tab(at).label == "Warnings (3)"
    assert len(_warning_tab_lines(at)) == 3


def test_warnings_tab_lists_style_and_field_warnings(monkeypatch, tmp_path):
    """Style and field warnings appear in the Warnings tab with field, index
    and phrase.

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
    lines = _warning_tab_lines(at)

    assert not at.exception
    assert _warnings_tab(at).label == "Warnings (6)"
    assert '- **key_findings[2]**: style phrase "driven by"' in lines
    assert '- **summary**: style phrase "rebounded"' in lines
    assert "- **headline**: stripped markers [99]" in lines


def _fixture_brief():
    """Return the brief from the committed fixture.

    Why: rendering checks compare against the fixture's own text, so they
    don't need updating when the fixture's wording changes.
    """
    return app.load_fixture(app.FIXTURE_PATH)["brief"]


def test_headline_renders_as_subheader(app_test):
    """The fixture headline is the first subheader (there is no page title).

    Why: the headline is the brief's main takeaway and must be shown first,
    at a size that leaves room for the rest of the page.
    """
    assert len(app_test.title) == 0
    assert app_test.subheader[0].value == _fixture_brief()["headline"]


def test_filing_badges_render(app_test):
    """Ticker, filing date, and model render as one row of badges.

    Why: they identify which filing and model the brief is for.
    """
    brief = _fixture_brief()
    expected = (
        f":blue-badge[{brief['ticker']}] :gray-badge[{brief['filing_date']}] "
        f":violet-badge[{brief['model']}]"
    )

    assert expected in [markdown.value for markdown in app_test.markdown]


def test_tabs_render_in_order(app_test):
    """The five tabs appear in order, with Warnings always present.

    Why: the clean fixture has no warnings, and the tab must still be there
    (showing 0) so the tab list is the same for every brief.
    """
    assert [tab.label for tab in app_test.tabs] == [
        "Overview", "Key findings", "Risks", "Sentiment", "Warnings (0)",
    ]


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


def test_clean_fixture_shows_no_unsupported_badge_and_no_warnings(app_test):
    """The clean fixture shows no Unsupported badge, and its Warnings tab
    says "No warnings."

    Why: the fixture has no unsupported claims and empty warning lists, so
    either appearing would be a false alarm. (The filing badges are expected,
    so only "Unsupported" is checked.)
    """
    markdown = [m.value for m in app_test.markdown]

    assert not any("Unsupported" in value for value in markdown)
    assert _warning_tab_lines(app_test) == []
    assert [c.value for c in _warnings_tab(app_test).caption] == ["No warnings."]


def test_none_scores_render_as_not_computed_with_help(app_test):
    """faithfulness/relevance (None in the fixture) render as "Not computed".

    The two offline citation scores (1.0 in the fixture) render as "1.00",
    and every tile has its tooltip.

    Why: an uncomputed score must not display as 0, and the tooltip says what
    each score does and doesn't measure.
    """
    values = {metric.label: metric.value for metric in app_test.metric}
    helps = {metric.label: metric.proto.help for metric in app_test.metric}

    assert values["Faithfulness"] == "Not computed"
    assert values["Relevance"] == "Not computed"
    assert values["Citation resolution rate"] == "1.00"
    assert values["Citation coverage"] == "1.00"
    assert helps == {
        app.SCORE_LABELS[field]: text for field, text in app.SCORE_HELP.items()
    }


def test_score_groups_are_labelled(app_test):
    """The two score group titles appear on the Overview tab.

    Why: the citation checks and the unbuilt RAGAS scores mean different
    things and must not read as one set.
    """
    overview = [m.value for m in app_test.tabs[0].markdown]

    assert "**Citation checks**" in overview
    assert "**Automated faithfulness (not built yet)**" in overview


# --- Source panel -----------------------------------------------------------


SOURCES = {5: {"id": 5, "text": "chunk five"}, 8: {"id": 8, "text": "chunk eight"}}
CLAIMS = [
    {"text": "First risk [5].", "citations": [5]},
    {"text": "Second risk [8].", "citations": [8]},
]


def test_select_source_clears_other_pills_and_panel_shows_chunk():
    """Picking a pill clears the others in its section; the panel shows the
    picked chunk and the claim it came from.

    Calls the callback directly with a plain dict as session state: claim 0
    has [5] picked, then claim 1 picks [8].

    Why: one panel serves the whole section, so two selected pills would make
    it unclear which chunk is shown, and the panel must label the right claim.
    """
    keys = [app.pill_key("risks", 0), app.pill_key("risks", 1)]
    state = {keys[0]: 5, "cite-key_findings-0": 1}
    app.select_source("risks", keys[0], keys, 0, state)
    assert app.picked_claim("risks", CLAIMS, state) is CLAIMS[0]
    state[keys[1]] = 8

    app.select_source("risks", keys[1], keys, 1, state)

    assert state[keys[0]] is None
    assert state[keys[1]] == 8
    assert state["cite-key_findings-0"] == 1  # other section untouched
    assert state[app.picked_claim_key("risks")] == 1
    assert app.picked_source("risks", SOURCES, state) == (8, SOURCES[8])
    assert app.picked_claim("risks", CLAIMS, state) is CLAIMS[1]


def test_unpicking_a_pill_empties_the_panel():
    """Unpicking the selected pill leaves no citation and no claim picked.

    Why: the panel must go back to its prompt, not keep showing a chunk or a
    "Supporting:" line that no pill points at.
    """
    key = app.pill_key("risks", 0)
    state = {app.picked_key("risks"): 5, app.picked_claim_key("risks"): 0, key: None}

    app.select_source("risks", key, [key], 0, state)

    assert app.picked_source("risks", SOURCES, state) == (None, None)
    assert app.picked_claim("risks", CLAIMS, state) is None


def test_picked_claim_ignores_out_of_range_index():
    """A stored claim index past the end of the claims list returns None.

    Why: a pick can survive in session state when a live run loads a brief
    with fewer claims; the panel must not raise IndexError.
    """
    state = {app.picked_claim_key("risks"): 7}

    assert app.picked_claim("risks", CLAIMS, state) is None


def test_picked_source_reports_unknown_id():
    """A picked id not in the sources returns (id, None).

    Why: the panel shows a "not in this brief's sources" warning for it
    instead of raising KeyError.
    """
    state = {app.picked_key("risks"): 99}

    assert app.picked_source("risks", SOURCES, state) == (99, None)


def _panel_captions(at, tab_index):
    """Return the caption text inside a tab (the panel's prompt or header).

    Why: the panel's prompt and the source header are both captions.
    """
    return [caption.value for caption in at.tabs[tab_index].caption]


def test_source_panel_follows_pill_selection_in_app(app_test):
    """In the running app, the panel starts with a prompt, shows the picked
    chunk, and switches when another claim's pill is picked.

    Why: checks the callback is wired to the pills, not just correct alone.
    """
    brief = _fixture_brief()
    first = brief["key_findings"][0]["citations"][-1]
    second = brief["key_findings"][1]["citations"][-1]
    assert first != second  # precondition: the two picks are distinguishable
    assert _panel_captions(app_test, 1) == ["Pick a source to see the excerpt."]

    app_test.get("button_group")[0].select(first).run()
    assert _panel_captions(app_test, 1)[0].startswith(f"Source [{first}]")

    app_test.get("button_group")[1].select(second).run()
    pills = app_test.get("button_group")

    assert pills[0].value is None
    assert pills[1].value == second
    assert _panel_captions(app_test, 1)[0].startswith(f"Source [{second}]")
    assert not app_test.exception


def test_source_panel_shows_supporting_claim_text_after_pick(app_test):
    """After a pick, the panel shows "Supporting: <claim text>" for the claim
    whose pill was picked, and only that line.

    Picks a pill on the third risk, so the test also checks the claim index
    reaches the panel for a section other than key findings.

    Why: the reader must see which claim the excerpt is meant to support
    without hunting for the selected pill.
    """
    claim = _fixture_brief()["risks"][2]
    key = app.pill_key("risks", 2)
    risks_tab = app_test.tabs[2]
    assert not any(m.value.startswith("**Supporting:**") for m in risks_tab.markdown)

    [pills] = [p for p in app_test.get("button_group") if p.key == key]
    pills.select(claim["citations"][0]).run()
    supporting = [
        m.value for m in app_test.tabs[2].markdown
        if m.value.startswith("**Supporting:**")
    ]

    assert supporting == [f"**Supporting:** {claim['text']}"]
    assert not app_test.exception
