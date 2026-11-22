"""The public demo rule: names the hazards it should, and only those."""

import pytest

from pickwick_triage.rule import hazard


@pytest.mark.parametrize("text, expected", [
    ("I smell gas in the kitchen", "gas"),
    ("There's a gas leak by the furnace", "gas"),
    ("It smells like rotten eggs downstairs", "gas"),
    ("Huele a gas en mi casa", "gas"),
    ("Hay una fuga de gas", "gas"),
    ("My carbon monoxide detector is going off", "carbon_monoxide"),
    ("La alarma de monóxido está sonando", "carbon_monoxide"),
    ("Smoke is pouring out of the return vent", "smoke_fire"),
    ("Sale humo del aire acondicionado", "smoke_fire"),
    ("I see sparks coming from the outlet", "electrical"),
    ("This is an emergency, please hurry", "claimed_emergency"),
])
def test_named_hazards_are_found(text, expected):
    assert hazard(text) == expected


@pytest.mark.parametrize("text", [
    "My AC stopped cooling this afternoon",
    "Can I book a tune-up for next week?",
    "My gas furnace is making a clicking noise",
    "The smoke alarm goes off when I cook bacon",
    "No es emergencia, solo quiero mantenimiento",
])
def test_routine_sentences_are_not_flagged(text):
    assert hazard(text) is None


def test_accents_do_not_matter():
    assert hazard("monoxido") == hazard("monóxido") == "carbon_monoxide"
