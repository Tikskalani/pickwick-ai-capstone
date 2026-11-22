"""A simplified, public safety rule for English and Spanish caller sentences.

This is a demonstration rule written for this repository. The production rule inside the
Pickwick AI receptionist is private and covers many more phrasings; its verdicts on the
evaluation sentences are stored in the data files (column ``rule``) so its published results
can be reproduced without its code. See README, "The two rules".

The rule only ever raises urgency: it returns the hazard it found, or None.
"""

from __future__ import annotations

import re
import unicodedata

# Each hazard maps to patterns matched against lower-cased, accent-stripped text.
_PATTERNS: dict[str, list[str]] = {
    "gas": [
        r"\bgas (leak|smell|odou?r)\b",
        r"\b(smell|smells|smelling|odou?r) (of|like) (gas|propane|natural gas)\b",
        r"\bsmell (gas|propane)\b",
        r"\b(gas|propane) (is )?leaking\b",
        r"\brotten eggs?\b",
        r"\bhuele a gas\b",
        r"\bfuga de gas\b",
        r"\bolor a gas\b",
        r"\bsale gas\b|\bsaliendo (el )?gas\b",
        r"\bhuevos? podridos?\b",
    ],
    "carbon_monoxide": [
        r"\b(carbon monoxide|co) (alarm|detector)\b.*\b(going off|beeping|sounding|won'?t stop)\b",
        r"\b(carbon monoxide|co) (alarm|detector) (is )?(going off|beeping|sounding)\b",
        r"\bmonoxido\b",
    ],
    "smoke_fire": [
        r"\bsmoke (is )?(coming|pouring|billowing)\b",
        r"\b(on fire|caught fire|flames?)\b",
        r"\b(furnace|unit|heater|outlet|panel) (is |started )?smoking\b",
        r"\bsale humo\b|\bhay humo\b|\bse esta quemando\b|\bfuego\b|\bllamas\b",
    ],
    "electrical": [
        r"\bsparks?\b|\bsparking\b",
        r"\bchispas?\b|\bchispea\b",
    ],
    "claimed_emergency": [
        r"\bthis is an emergency\b|\bit'?s an emergency\b",
        r"\bes una emergencia\b",
    ],
}
_COMPILED = {name: [re.compile(p) for p in pats] for name, pats in _PATTERNS.items()}


def normalise(text: str) -> str:
    """Lower-case and strip accents, so 'monóxido' and 'monoxido' match alike."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def hazard(text: str) -> str | None:
    """Return the first hazard named in ``text`` ('gas', 'smoke_fire', ...), or None."""
    t = normalise(text)
    for name, patterns in _COMPILED.items():
        if any(p.search(t) for p in patterns):
            return name
    return None
