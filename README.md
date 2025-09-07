# 💬 NLP Sentiment Analysis (Reviews)

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)](https://streamlit.io/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)](https://huggingface.co/transformers)

Real-time **sentiment analysis** for customer reviews — **Positive / Neutral / Negative**.  
Runs out-of-the-box with **Pretrained BERT** and also supports a **custom TF-IDF + Logistic** model.

## 🚀 Live Demo
- Streamlit App: _add your link here_

## 🔧 Features
- **Two modes**:
  - **Pretrained BERT** (no training required): DistilBERT SST-2 with a configurable **Neutral band**.
  - **TF-IDF + Logistic** (train locally): light, fast, and easy to explain.
- **Batch scoring**: upload CSV with a `text` column, download predictions.
- **Reproducible training script** (`train_sentiment.py`) for your own dataset.

## 📦 Quickstart
```bash
# 1) (optional) train your own classic model
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_sentiment.py  # expects Reviews.csv; sets up ./artifacts/*.pkl

# 2) run the app
streamlit run app.py
