import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"


@st.cache_resource
def train_model():
    df = pd.read_csv(URL, sep="\t", header=None, names=["label", "message"])
    y = (df["label"] == "spam").astype(int)
    model = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(df["message"], y)
    return model, len(df)


model, n_messages = train_model()

st.title("Spam Message Detector v2")
st.caption(f"Trained on {n_messages:,} real text messages")

text = st.text_area("Type or paste a message")

if st.button("Check message"):
    if text.strip() == "":
        st.warning("Please type a message first")
    else:
        spam_prob = model.predict_proba([text])[0][1]
        if spam_prob > 0.5:
            st.error(f"Spam ({spam_prob * 100:.0f}% sure)")
        else:
            st.success(f"Not spam ({(1 - spam_prob) * 100:.0f}% sure)")
