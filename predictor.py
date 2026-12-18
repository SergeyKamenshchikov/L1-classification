import re
from functools import lru_cache

import joblib
import pandas as pd
import pymorphy3

OTHERS = "Others"
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")

@lru_cache(maxsize=1)
def morph():
    return pymorphy3.MorphAnalyzer()

@lru_cache(maxsize=100_000)
def lemma(token):
    return morph().parse(token)[0].normal_form

def make_features(texts):

    raw = pd.Series(texts, dtype="string").fillna("").astype(str)
    lemmatized = raw.map(lambda text: " ".join(lemma(t) for t in TOKEN_RE.findall(text.lower())))

    return pd.DataFrame({"text_lemma": lemmatized, "text": raw})

class Predictor:
    def __init__(self, path="model.joblib"):
        bundle = joblib.load(path)
        self.model = bundle["pipeline"]
        self.threshold = bundle["threshold"]

    def predict(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not TOKEN_RE.search(text.lower()):
            return OTHERS

        scores = self.model.predict_proba(make_features([text]))[0]

        i = int(scores.argmax())

        if scores[i] < self.threshold:
            return OTHERS
        return str(self.model.classes_[i])
