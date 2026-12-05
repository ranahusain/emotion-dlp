import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
import matplotlib.pyplot as plt
import streamlit as st
from transformers import AutoTokenizer, AutoModel

st.title("Urdu Podcast Emotion Detector")


class MLP(nn.Module):
    def __init__(self, d, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, n_out))

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def load():
    ck = torch.load("emotion_mlp.pt", map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ck["encoder"])
    enc = AutoModel.from_pretrained(ck["encoder"]).eval()
    clf = MLP(len(ck["mu"]), len(ck["labels"]))
    clf.load_state_dict(ck["state"])
    clf.eval()
    audio = None
    if ck["audio"]:
        audio = joblib.load("audio_features.joblib")
    return tok, enc, clf, ck, audio


def context(E):
    #average of the previous and next clip (rows are sorted by start_s)
    out = np.zeros_like(E)
    n = len(E)
    for i in range(n):
        if i > 0 and i < n - 1:
            out[i] = (E[i - 1] + E[i + 1]) / 2
        elif i > 0:
            out[i] = E[i - 1]
        elif i < n - 1:
            out[i] = E[i + 1]
    return out


file = st.file_uploader("Upload a podcast episode CSV (needs start_s and transcript)", type="csv")
if file is not None:
    df = pd.read_csv(file)
    missing = [c for c in ["start_s", "transcript"] if c not in df.columns]
    if len(missing) > 0:
        st.error(f"Missing column(s): {', '.join(missing)}. The CSV must have start_s and transcript.")
        st.stop()
    df = df.sort_values("start_s").reset_index(drop=True)

    tok, enc, clf, ck, audio = load()
    texts = df["transcript"].fillna("").astype(str).tolist()
    bar = st.progress(0.0, text="Predicting emotions...")
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = tok(texts[i:i + 32], padding=True, truncation=True, max_length=ck["max_length"], return_tensors="pt")
            hidden = enc(**b).last_hidden_state
            mask = b["attention_mask"].unsqueeze(-1).float()
            embs.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
            bar.progress(min(1.0, (i + 32) / len(texts)))
    E = np.vstack(embs).astype(np.float32)

    parts = [E]
    if ck["audio"]:
        if "audio_features" in df.columns:
            a = df["audio_features"].fillna("").astype(str)
            parts.append(audio["svd"].transform(audio["tfidf"].transform(a)).astype(np.float32))
        else:
            st.warning("No audio_features column: the audio part is set to zero, predictions will be less accurate.")
            parts.append(np.zeros((len(E), audio["svd"].n_components), dtype=np.float32))
    if ck["context"]:
        parts.append(context(E))
    X = (np.hstack(parts) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        logp = F.log_softmax(clf(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()
    logp = logp + ck["bias"]
    df["predicted_emotion"] = np.array(ck["labels"])[logp.argmax(1)]
    df["minute"] = df["start_s"] / 60
    df["bin_5min"] = (df["minute"] // 5) * 5

    st.subheader("Emotion per clip")
    st.dataframe(df[["start_s", "transcript", "predicted_emotion"]])
    st.download_button("Download predictions (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "predictions.csv", "text/csv")

    st.subheader("Emotion trend (share of each emotion per 5-minute bin)")
    st.line_chart(pd.crosstab(df["bin_5min"], df["predicted_emotion"], normalize="index"))

    st.subheader("Clip timeline")
    codes = {}
    for i, e in enumerate(ck["labels"]):
        codes[e] = i
    y = df["predicted_emotion"].map(codes)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(df["minute"], y, c=y, cmap="tab20", s=18)
    ax.set_yticks(range(len(ck["labels"])))
    ax.set_yticklabels(ck["labels"])
    ax.set_xlabel("minute")
    st.pyplot(fig)
