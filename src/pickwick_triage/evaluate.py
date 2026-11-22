"""Evaluate every system on the held-out test split and the 92-sentence challenge set.

Systems:
  production rule   the private Pickwick rule, from its stored verdicts (column `rule`)
  demo rule         rule.py in this repo
  model (light)     word model alone
  model (full)      word model + embedding model (embeddings from data/embeddings.npz)
  hybrid            production rule OR full model  <- the published Weeks 7-10 system
  hybrid (demo)     demo rule OR full model
Writes results/evaluation.json and prints a table.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from . import rule
from .model import DATA, ROOT, Triage
from .train import load_dev


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=int)
    return {
        "recall": round(float(recall_score(y, pred, zero_division=0)), 3),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "missed": int(((y == 1) & (pred == 0)).sum()),
        "false_alarms": int(((y == 0) & (pred == 1)).sum()),
        "n": int(len(y)),
    }


def systems(df: pd.DataFrame, t: Triage) -> dict[str, dict]:
    y = df.emergency.to_numpy()
    texts = df.text.tolist()
    prod = df.rule.to_numpy().astype(int)
    demo = np.array([rule.hazard(s) is not None for s in texts], dtype=int)
    light = (t.probabilities(texts, "light") >= t.card["thresholds"]["light"]).astype(int)
    full = (t.probabilities(texts, "full") >= t.card["thresholds"]["full"]).astype(int)
    return {
        "production rule": metrics(y, prod),
        "demo rule": metrics(y, demo),
        "model (light)": metrics(y, light),
        "model (full)": metrics(y, full),
        "hybrid: production rule OR model": metrics(y, prod | full),
        "hybrid: demo rule OR model": metrics(y, demo | full),
    }


def evaluate() -> dict:
    t = Triage(mode="light")  # loads (or trains) the models; both modes are scored below
    dev = load_dev()
    chal = pd.read_csv(DATA / "challenge_set.csv", encoding="utf-8")
    out = {
        "thresholds": t.card["thresholds"],
        "test_split": systems(dev[dev.split == "test"], t),
        "challenge_set": systems(chal, t),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def table(out: dict) -> str:
    lines = []
    for part in ("test_split", "challenge_set"):
        lines.append(f"\n{part.replace('_', ' ').upper()}")
        lines.append(f"  {'system':<34}{'recall':>8}{'precision':>11}{'missed':>8}{'false alarms':>14}")
        for name, m in out[part].items():
            lines.append(f"  {name:<34}{m['recall']:>8.1%}{m['precision']:>11.1%}{m['missed']:>8}{m['false_alarms']:>14}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(evaluate()))
