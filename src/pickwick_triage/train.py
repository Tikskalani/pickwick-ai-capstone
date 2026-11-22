"""Set thresholds on the validation split, then train the final models on train + validation.

Settings are the ones selected in the Weeks 7-10 study (results/selection.json and
results/refinement.json): word 1-2 grams with function words removed, C=16; embeddings with
logistic regression, C=16; thresholds = highest value that keeps validation recall >= 95%.
Takes a few seconds and needs no internet: the embeddings come from data/embeddings.npz.
"""

from __future__ import annotations

import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.pipeline import make_pipeline

from .model import DATA, MODELS, embed

FUNCTION_WORDS = sorted(set("""
the a an in on at of to and or there is are was were it its this that these my our we i you as by
for from with be been has have had just so then into up out me us your their they he she his her
la el los las de del en y un una unos unas que mi mis se es por con al lo le su sus este esta
""".split()))
TARGET_RECALL = 0.95


def word_model(c: float = 16.0):
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, stop_words=FUNCTION_WORDS)
    return make_pipeline(vec, LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def threshold_for_recall(y: np.ndarray, prob: np.ndarray, target: float = TARGET_RECALL) -> float:
    """Highest threshold that still keeps recall >= target."""
    for t in np.round(np.arange(0.95, 0.04, -0.01), 2):
        if recall_score(y, prob >= t) >= target:
            return float(t)
    return 0.05


def load_dev() -> pd.DataFrame:
    return pd.read_csv(DATA / "dev_sentences.csv", encoding="utf-8")


def train() -> dict:
    dev = load_dev()
    tr, val = dev[dev.split == "train"], dev[dev.split == "val"]
    y_tr, y_val = tr.emergency.to_numpy(), val.emergency.to_numpy()

    words = word_model().fit(tr.text, y_tr)
    emb = LogisticRegression(C=16.0, class_weight="balanced", max_iter=3000).fit(embed(tr.text.tolist()), y_tr)

    p_light = words.predict_proba(val.text)[:, 1]
    p_full = (p_light + emb.predict_proba(embed(val.text.tolist()))[:, 1]) / 2
    thresholds = {"full": threshold_for_recall(y_val, p_full), "light": threshold_for_recall(y_val, p_light)}

    # With the thresholds fixed, refit both models on train + validation for the final test,
    # exactly as in the Weeks 7-10 study. The test split and the challenge set are never seen.
    tv = dev[dev.split != "test"]
    words = word_model().fit(tv.text, tv.emergency)
    emb = LogisticRegression(C=16.0, class_weight="balanced", max_iter=3000).fit(embed(tv.text.tolist()), tv.emergency)
    card = {
        "thresholds": thresholds,
        "target_validation_recall": TARGET_RECALL,
        "training_sentences": int(len(tv)),
        "threshold_set_on": "validation split, models trained on the training split only",
        "validation_sentences": int(len(val)),
        "word_model": {"ngrams": "1-2 words", "function_words_removed": True, "C": 16.0},
        "embedding_model": {"encoder": "paraphrase-multilingual-MiniLM-L12-v2", "classifier": "logistic regression", "C": 16.0},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    MODELS.mkdir(exist_ok=True)
    joblib.dump(words, MODELS / "words.joblib")
    joblib.dump(emb, MODELS / "embeddings_lr.joblib")
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
