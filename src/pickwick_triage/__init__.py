"""Pickwick AI emergency triage: a fixed safety rule plus a trained text model (ITAI 2277 capstone)."""

from .model import Triage, Verdict
from .rule import hazard

__all__ = ["Triage", "Verdict", "hazard"]
__version__ = "1.0.0"
