"""The end-to-end pipeline and the report built from it."""

import json
import re

import pytest

from mm.pipeline import full_run
from mm.report import render_html


@pytest.fixture(scope="module")
def rep():
    return full_run(n_seeds=1, n_random=1, tour_seeds=1, steps=600, workers=1, log=lambda *_: None)


def test_story_covers_every_market(rep):
    story = rep["story"]
    assert set(story) == set(rep["meta"]["scenarios"])
    for s in story.values():
        assert abs(sum(s["share"].values()) - 1) < 1e-9
        assert 0 <= s["max_abs_position"] <= s["limit"]
    fc = story["flash_crash"]
    assert len(fc["frames"]) == fc["window"][1] - fc["window"][0] == 300


def test_report_is_about_our_agent_only(rep):
    page = render_html(rep)
    for section in ("How it makes a decision", "Step by step: a flash crash",
                    "What it does in each kind of market", "Safety checks", "mm demo"):
        assert section in page
    visible = re.sub(r"<script.*?</script>", "", page, flags=re.S)
    for baseline in ("Plain A-S", "Fixed spread", "naive_as", "Tournament"):
        assert baseline not in visible
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))
    assert set(data["order"]) == set(rep["story"])


def test_report_shows_a_failed_check(rep):
    bad = {**rep, "invariants": {**rep["invariants"], "violations": ["x"]}}
    assert "✗" in render_html(bad)
