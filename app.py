import io
import time
import joblib
import pandas as pd
import streamlit as st

# Try to import transformers only when needed (faster cold start)
_DEF_NEUTRAL_BAND = 0.60  # if confidence < 0.60 -> Neutral

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="wide")
st.title("💬 Sentiment Analysis – Reviews")
st.caption("Type a review or upload a CSV to predict sentiment (Positive / Neutral / Negative).")

st.sidebar.header("Model")
model_choice = st.sidebar.radio(
    "Choose model",
    ["Pretrained BERT (no training needed)", "TF-IDF + Logistic (requires local artifacts)"],
)

st.sidebar.header("Batch Settings")
neutral_band = st.sidebar.slider(
    "Neutral threshold (BERT only): mark Neutral when confidence below…",
    min_value=0.50, max_value=0.90, value=_DEF_NEUTRAL_BAND, step=0.01
)

st.sidebar.markdown("---")
st.sidebar.caption("Artifacts directory (for TF-IDF + Logistic): `./artifacts/`")
st.sidebar.caption("• `vectorizer.pkl` • `logreg_model.pkl`")

# ---------- UTILS ----------

@st.cache_resource(show_spinner=False)
def load_bert_pipeline():
    from transformers import pipeline
    # DistilBERT SST-2 is small and fast; labels: POSITIVE / NEGATIVE
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

@st.cache_resource(show_spinner=False)
def load_tfidf_logreg():
    vec = joblib.load("artifacts/vectorizer.pkl")
    clf = joblib.load("artifacts/logreg_model.pkl")
    return vec, clf

def predict_one_bert(text: str, pipe, neutral_threshold: float = _DEF_NEUTRAL_BAND):
    if not text or not text.strip():
        return {"label": "neutral", "score": 0.0}
    out = pipe(text)[0]  # {'label': 'POSITIVE'|'NEGATIVE', 'score': float}
    lbl = out["label"].lower()
    score = float(out["score"])
    if score < neutral_threshold:
        label = "neutral"
    else:
        label = "positive" if "pos" in lbl else "negative"
    return {"label": label, "score": score}

def predict_many_bert(texts, pipe, neutral_threshold: float = _DEF_NEUTRAL_BAND):
    results = pipe(list(texts))
    processed = []
    for t, o in zip(texts, results):
        lbl = o["label"].lower()
        score = float(o["score"])
        if score < neutral_threshold:
            label = "neutral"
        else:
            label = "positive" if "pos" in lbl else "negative"
        processed.append({"text": t, "label": label, "confidence": score})
    return pd.DataFrame(processed)

def predict_one_tfidf(text: str, vec, clf):
    if not text or not text.strip():
        return {"label": "neutral", "score": 0.0}
    X = vec.transform([text])
    proba = None
    try:
        proba = clf.predict_proba(X)[0]
        classes = list(clf.classes_)
        best = proba.max()
        pred = classes[proba.argmax()]
        return {"label": pred, "score": float(best)}
    except Exception:
        pred = clf.predict(X)[0]
        return {"label": str(pred), "score": None}

def predict_many_tfidf(texts, vec, clf):
    X = vec.transform(texts)
    df = pd.DataFrame({"text": texts})
    # Try probability if available
    try:
        proba = clf.predict_proba(X)
        classes = list(clf.classes_)
        df["label"] = [classes[i] for i in proba.argmax(axis=1)]
        df["confidence"] = proba.max(axis=1)
    except Exception:
        df["label"] = clf.predict(X)
        df["confidence"] = None
    return df

# ---------- UI: SINGLE INPUT ----------
st.subheader("Single Review")
review = st.text_area("Enter a review", placeholder="e.g., The packaging was terrible but the food tasted great.", height=120)
col_a, col_b, col_c = st.columns([1,1,2])
with col_a:
    btn_predict = st.button("Analyze Sentiment")
with col_b:
    btn_clear = st.button("Clear")

if btn_clear:
    st.experimental_rerun()

if btn_predict:
    with st.spinner("Analyzing…"):
        t0 = time.time()
        if model_choice.startswith("Pretrained BERT"):
            pipe = load_bert_pipeline()
            res = predict_one_bert(review, pipe, neutral_threshold=neutral_band)
        else:
            try:
                vec, clf = load_tfidf_logreg()
            except Exception as e:
                st.error("Could not load TF-IDF/LogReg artifacts from ./artifacts/. Train first or use BERT mode.")
                st.stop()
            res = predict_one_tfidf(review, vec, clf)
        dt = (time.time() - t0) * 1000
    st.markdown(f"**Prediction:** {res['label'].capitalize()}  •  **Confidence:** {res['score'] if res['score'] is not None else '—'}")
    st.caption(f"Latency: {dt:.0f} ms")

# ---------- UI: BATCH INPUT ----------
st.markdown("---")
st.subheader("Batch (CSV)")

st.write("Upload a CSV with a `text` column, or paste multiple lines below (one review per line).")
up = st.file_uploader("Upload CSV", type=["csv"], key="csv")
multi_text = st.text_area("Or paste multiple reviews…", height=160, key="multi")

batch_go = st.button("Run Batch Inference")

if batch_go:
    # Ingest
    if up is not None:
        try:
            df_in = pd.read_csv(up)
            if "text" not in df_in.columns:
                st.error("CSV must have a 'text' column.")
                st.stop()
            texts = df_in["text"].astype(str).tolist()
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            st.stop()
    else:
        texts = [t.strip() for t in multi_text.splitlines() if t.strip()]
        if not texts:
            st.error("Provide some text lines or upload a CSV.")
            st.stop()

    # Predict
    with st.spinner("Scoring…"):
        if model_choice.startswith("Pretrained BERT"):
            pipe = load_bert_pipeline()
            out = predict_many_bert(texts, pipe, neutral_threshold=neutral_band)
        else:
            try:
                vec, clf = load_tfidf_logreg()
            except Exception as e:
                st.error("Could not load TF-IDF/LogReg artifacts from ./artifacts/. Train first or use BERT mode.")
                st.stop()
            out = predict_many_tfidf(texts, vec, clf)

    st.success(f"Done. {len(out)} rows.")
    st.dataframe(out.head(50), use_container_width=True)

    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions CSV",
        data=csv_bytes,
        file_name="sentiment_predictions.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Models: DistilBERT (SST-2) or TF-IDF Logistic (custom). Neutral band is applied only to BERT.")
