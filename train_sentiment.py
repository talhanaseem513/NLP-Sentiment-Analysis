"""
Train a lightweight sentiment classifier on Amazon Fine Food Reviews (Kaggle).

Improvements vs baseline:
- Negation handling: adds `_NEG` to tokens following negators (e.g., "not good" -> "good_NEG")
- Same artifacts for the app: artifacts/vectorizer.pkl, artifacts/logreg_model.pkl

Pipeline:
- Maps Score 1–2 -> negative, 3 -> neutral, 4–5 -> positive
- Cleans text + negation scope
- Trains TF-IDF (1–2 grams) + Logistic Regression
- Evaluates with classification report + macro F1
"""

import os
import re
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

# --------- Paths ---------
DATA_PATH = Path("data/Reviews.csv")  # put Reviews.csv here (or change path)
ART_DIR = Path("artifacts")
ART_DIR.mkdir(exist_ok=True, parents=True)

# --------- Helpers ---------
def map_sentiment(score: int) -> str:
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

_URL_RE = re.compile(r"http\S+|www\S+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9' ]+")
_WS_RE = re.compile(r"\s+")
# If you choose to add sentence boundary reset, keep punctuation during pass then strip; here we already removed it,
# so we reset scope after a max window length instead (simple & robust).
NEGATORS = {"not", "never", "no", "n't"}

def clean_text_with_negation(t: str, max_scope: int = 6) -> str:
    """
    Basic normalization + negation handling.
    - Lowercase, strip URLs & non-alphanum (keep apostrophes)
    - When a negator appears (not/never/no/n’t), suffix the next 'max_scope' tokens with '_NEG'.
    """
    t = str(t).lower()
    t = _URL_RE.sub(" ", t)
    t = _NON_ALNUM_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()

    toks = t.split()
    new = []
    scope = 0  # how many tokens remain in negation scope
    for tok in toks:
        if tok in NEGATORS:
            new.append(tok)       # keep the negator itself for TF-IDF
            scope = max_scope     # start/refresh scope
            continue
        if scope > 0:
            new.append(tok + "_NEG")
            scope -= 1
        else:
            new.append(tok)
    return " ".join(new)

def load_data(path: Path) -> pd.DataFrame:
    assert path.exists(), f"Missing dataset at: {path}. Place Reviews.csv in data/."
    df = pd.read_csv(path)
    if not {"Text", "Score"}.issubset(df.columns):
        raise ValueError("CSV must contain 'Text' and 'Score' columns.")
    df = df[["Text", "Score"]].dropna()
    df["sentiment"] = df["Score"].astype(int).apply(map_sentiment)
    # Clean + negation
    df["text"] = df["Text"].apply(clean_text_with_negation)
    return df[["text", "sentiment"]]

def main():
    print(f"Loading data from: {DATA_PATH}")
    df = load_data(DATA_PATH)
    print("Sample after cleaning/negation:")
    for s in df["text"].head(3).tolist():
        print("  ", s[:120])

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sentiment"],
        test_size=0.20, random_state=42, stratify=df["sentiment"]
    )

    # TF-IDF with up to bigrams so that patterns like "good_NEG" and "not good_NEG" can be learned
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    # Logistic Regression baseline (balanced classes help with neutral scarcity)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, y_train)

    y_pred = clf.predict(Xte)
    print("\n=== Evaluation (negation-aware) ===")
    print(classification_report(y_test, y_pred, digits=3))
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print("Macro F1:", round(macro_f1, 4))

    # Save artifacts for the Streamlit app
    joblib.dump(tfidf, ART_DIR / "vectorizer.pkl")
    joblib.dump(clf, ART_DIR / "logreg_model.pkl")
    # Optional: save small metadata for reproducibility
    (ART_DIR / "meta.json").write_text(
        json.dumps({
            "vectorizer": {"max_features": 20000, "ngram_range": [1, 2], "min_df": 2},
            "model": "LogisticRegression(class_weight='balanced', max_iter=2000)",
            "negation": {"enabled": True, "negators": sorted(list(NEGATORS)), "max_scope": 6},
            "macro_f1": round(macro_f1, 4)
        }, indent=2),
        encoding="utf-8"
    )

    print("Saved artifacts to ./artifacts")
    print("  - artifacts/vectorizer.pkl")
    print("  - artifacts/logreg_model.pkl")
    print("  - artifacts/meta.json")

if __name__ == "__main__":
    main()
