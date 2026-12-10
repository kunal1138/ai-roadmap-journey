import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"

df = pd.read_csv(URL, sep="\t", header=None, names=["label", "message"])
y = (df["label"] == "spam").astype(int)
model = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit(df["message"], y)

app = FastAPI(title="Spam Detector API")


class Message(BaseModel):
    text: str


@app.get("/")
def home():
    return {"status": "ok", "info": "Spam Detector API is running"}


@app.post("/predict")
def predict(msg: Message):
    spam_prob = float(model.predict_proba([msg.text])[0][1])
    return {
        "text": msg.text,
        "is_spam": spam_prob > 0.5,
        "spam_probability": round(spam_prob, 3),
    }
