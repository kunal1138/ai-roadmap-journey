import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

spam = [
    "Congratulations! You won a free iPhone, click now",
    "URGENT: your account is blocked, verify here",
    "Win cash prize now, reply YES",
    "Free entry in weekly lottery, call now",
    "Get a loan approved instantly, no documents",
    "Claim your reward voucher today",
    "You have been selected for a free gift",
    "Limited offer! Buy one get one free, hurry",
    "Earn money from home, guaranteed income",
    "Your parcel is held, pay fee to release",
    "Exclusive deal, 90% off today only",
    "Click this link to claim your prize",
    "Hot singles in your area, join free",
    "Final notice: pay now to avoid penalty",
    "Lowest price on pills, order now",
]
ham = [
    "Are we meeting for lunch tomorrow?",
    "Please send me the notes from class",
    "Happy birthday! Have a great day",
    "I will call you in the evening",
    "Can you share the assignment deadline?",
    "Let's study together at the library",
    "Mom said dinner is ready",
    "The match starts at 7, don't be late",
    "Thanks for helping me with the project",
    "See you at college tomorrow morning",
    "Did you push the code to GitHub?",
    "Reminder: team meeting at 4 pm",
    "I reached home safely",
    "Can you lend me your notebook?",
    "Good luck for your exam tomorrow",
]


@st.cache_resource
def train_model():
    texts = spam + ham
    labels = [1] * len(spam) + [0] * len(ham)
    model = make_pipeline(TfidfVectorizer(), LogisticRegression())
    model.fit(texts, labels)
    return model


model = train_model()

st.title("Spam Message Detector")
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
