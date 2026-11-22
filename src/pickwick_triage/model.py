"""The emergency-triage model: TF-IDF word model + multilingual sentence embeddings.

Two modes:
  full   mean probability of the word model and the embedding model (the published system).
         New sentences need the sentence-transformers package and a one-time encoder download.
  light  the word model alone. Needs only scikit-learn; useful for quick tests and slow machines.

The final decision combines the rule and the model:
  EMERGENCY  the rule found a named hazard
  CHECK      only the model fired: the receptionist would ask one safety question
  ROUTINE    neither fired
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from . import rule

ROOT = Path(__file__).resolve().parents[2]
DATA, MODELS = ROOT / "data", ROOT / "models"
ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def full_mode_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _cache() -> dict[str, np.ndarray]:
    """Embeddings of every sentence in data/, so evaluation runs without the encoder."""
    z = np.load(DATA / "embeddings.npz", allow_pickle=False)
    return dict(zip(z["texts"].tolist(), z["vectors"]))


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(ENCODER)


def embed(texts: list[str]) -> np.ndarray:
    """Embed sentences: from the cache when known, otherwise with the encoder."""
    cache = _cache()
    missing = [t for t in dict.fromkeys(texts) if t not in cache]
    found: dict[str, np.ndarray] = {}
    if missing:
        if not full_mode_available():
            raise RuntimeError("full mode needs sentence-transformers: pip install -e .[full]")
        vecs = _encoder().encode(missing, normalize_embeddings=True)
        found = dict(zip(missing, vecs))
    return np.stack([cache[t] if t in cache else found[t] for t in texts])


@dataclass
class Verdict:
    text: str
    tier: str
    hazard: str | None
    probability: float
    threshold: float
    mode: str
    top_words: list[tuple[str, float]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


class Triage:
    """Load the trained models (training them first if they are missing) and classify text."""

    def __init__(self, mode: str = "auto"):
        if not (MODELS / "model_card.json").exists():
            from .train import train

            train()
        self.card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
        # These joblib files are written by train.py on this machine (models/ is not in git),
        # so loading them never unpickles a file that came from somewhere else.
        self.words = joblib.load(MODELS / "words.joblib")
        self.emb = joblib.load(MODELS / "embeddings_lr.joblib")
        if mode == "auto":
            mode = "full" if full_mode_available() else "light"
        if mode not in ("full", "light"):
            raise ValueError("mode must be 'full', 'light' or 'auto'")
        self.mode = mode
        self.threshold = float(self.card["thresholds"][mode])

    def probabilities(self, texts: list[str], mode: str | None = None) -> np.ndarray:
        mode = mode or self.mode
        p_words = self.words.predict_proba(texts)[:, 1]
        if mode == "light":
            return p_words
        return (p_words + self.emb.predict_proba(embed(texts))[:, 1]) / 2

    def explain(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        """The words that pushed the word model most, with their signed weight."""
        vec, lr = self.words.steps[0][1], self.words.steps[-1][1]
        names = vec.get_feature_names_out()
        x = vec.transform([text]).tocoo()
        pairs = [(str(names[j]), round(float(v * lr.coef_[0][j]), 2)) for j, v in zip(x.col, x.data)]
        return sorted(pairs, key=lambda p: -abs(p[1]))[:k]

    def classify(self, text: str) -> Verdict:
        text = text.strip()
        found = rule.hazard(text)
        p = float(self.probabilities([text])[0])
        tier = "EMERGENCY" if found else ("CHECK" if p >= self.threshold else "ROUTINE")
        return Verdict(text, tier, found, round(p, 3), self.threshold, self.mode, self.explain(text))
