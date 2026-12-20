"""Tests for the Streamlit demo: the data layer against the official evaluation, and every tab without an exception."""
import json

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app import data as D  # noqa: E402

APP = str(D.ROOT / "app" / "streamlit_app.py")
requires_scores = pytest.mark.skipif("causal_rarity" not in D.scored_methods(), reason="needs data/ and baseline scores")


def test_app_without_data_shows_results_only(monkeypatch):
    monkeypatch.setattr(D, "scored_methods", lambda: [])
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("needs the prepared data" in i.value for i in at.info)


@requires_scores
def test_hourly_summary_matches_evaluation():
    """The app's alert and detection counts must equal those of src/eval/evaluate.py."""
    edges = D.period_edges("test_T1")
    scores = D.period_scores("causal_rarity", "test_T1", len(edges["hour"]))
    official = json.loads((D.P.RESULTS / "causal_rarity.json").read_text())["parts"]["test_T1"]["all"]["edge_hour"]
    hourly = D.hourly_summary(edges, scores, D.thresholds("causal_rarity")[200])
    assert len(scores) == official["n"]
    assert hourly["redteam_edges"].sum() == official["positives"]
    assert hourly["alerts"].sum() == pytest.approx(official["at_budget"]["200"]["alerts"])
    assert hourly["redteam_detected"].sum() == pytest.approx(official["at_budget"]["200"]["tp"])

    top = D.top_connections(edges, scores, D.computer_names(), 30)
    assert top.height == 30 and np.isclose(top["score"][0], scores.max())
    assert (np.diff(top["score"].to_numpy()) <= 0).all()


@requires_scores
def test_app_runs_on_real_data():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    assert {t.label for t in at.tabs} == {"Results", "Experiments", "Missed attacks", "Suspicious connections", "Explore a computer"}
    assert [m.label for m in at.metric].count("Connections scored") == 1
    at.text_input[0].set_value("c17693").run()
    assert not at.exception and not at.error
    at.text_input[0].set_value("nope").run()
    assert "No computer" in at.error[0].value
