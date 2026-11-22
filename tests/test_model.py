"""The trained model: tiers, explanations, and the published Weeks 7-10 results."""

import json

import pytest

from pickwick_triage.evaluate import evaluate
from pickwick_triage.model import MODELS, Triage


@pytest.fixture(scope="module")
def triage():
    return Triage(mode="light")


def test_models_are_trained_with_published_settings(triage):
    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    assert card["thresholds"]["full"] == pytest.approx(0.34)
    assert card["target_validation_recall"] == 0.95


def test_rule_hazard_is_an_emergency(triage):
    assert triage.classify("I smell gas in the kitchen").tier == "EMERGENCY"


def test_model_catches_a_wording_the_rule_misses(triage):
    v = triage.classify("The whole hallway reeks like a gas station")
    assert v.hazard is None
    assert v.tier == "CHECK"


def test_routine_request_stays_routine(triage):
    v = triage.classify("Can someone come next Tuesday for a maintenance visit?")
    assert v.tier == "ROUTINE"
    assert 0.0 <= v.probability < v.threshold


def test_explanation_lists_signed_words(triage):
    words = triage.explain("it reeks of gas in the basement")
    assert words and all(isinstance(w, str) and isinstance(s, float) for w, s in words)


def test_published_results_are_reproduced():
    """Weeks 7-10 report: challenge set, rule alone 60.5% recall; rule OR model 95.3% recall, 63.1% precision."""
    chal = evaluate()["challenge_set"]
    assert chal["production rule"]["recall"] == pytest.approx(0.605, abs=0.001)
    hybrid = chal["hybrid: production rule OR model"]
    assert hybrid["recall"] == pytest.approx(0.953, abs=0.001)
    assert hybrid["precision"] == pytest.approx(0.631, abs=0.001)
    assert hybrid["missed"] == 2
