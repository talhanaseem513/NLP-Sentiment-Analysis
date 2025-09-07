"""
Train a lightweight sentiment classifier on Amazon Fine Food Reviews (Kaggle).
- Maps Score 1–2 -> negative, 3 -> neutral, 4–5 -> positive
- Trains TF-IDF (1–2 grams) + Logistic Regression
- Evaluates with classification report + macro F1
- Saves artifacts: artifacts/vectorizer.pkl, artifacts/logreg_model.pkl
"""

import os
import re
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

DATA_PATH = Path("data/Reviews.csv")
ART_DIR = Path("artifacts")
ART_DIR.mkdir(exist_ok=True)

def map_sentiment(score: int) -> str:
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\\S+|www\\S+", " ", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"\\s+", " ", t).strip()
    return t

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Use 'Text' and 'Score' columns
    if not {"Text", "Score"}.issubset(df.columns):
        raise ValueError("CSV must contain 'Text' and 'Score' columns.")
    df = df[["Text", "Score"]].dropna()
    df["sentiment"] = df["Score"].astype(int).apply(map_sentiment)
    df["text_clean"] = df["Text"].apply(clean_text)
    return df[["text_clean", "sentiment"]].rename(columns={"text_clean": "text"})

def main():
    print(f"Loading data from: {DATA_PATH}")
    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2), min_df=2)
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    clf = LogisticRegression(max_iter=2000, n_jobs=-1 if hasattr(LogisticRegression, "n_jobs") else None)
    clf.fit(Xtr, y_train)

    y_pred = clf.predict(Xte)
    print(classification_report(y_test, y_pred, digits=3))
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print("Macro F1:", round(macro_f1, 4))

    joblib.dump(tfidf, ART_DIR / "vectorizer.pkl")
    joblib.dump(clf, ART_DIR / "logreg_model.pkl")
    print("Saved artifacts to ./artifacts")

if __name__ == "__main__":
    main()
