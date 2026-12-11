import requests
import streamlit as st

st.title("Spam Detector (Streamlit + FastAPI)")
st.caption("This page has no model inside. It sends your text to an API.")

with st.sidebar:
    api_url = st.text_input("API address", "http://localhost:7860")
    if st.button("Check API"):
        try:
            r = requests.get(api_url + "/", timeout=5)
            st.success(r.json()["info"])
        except requests.exceptions.RequestException:
            st.error("Cannot reach the API. Is the container running?")

text = st.text_area("Type or paste messages (one per line)")

if st.button("Check messages"):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        st.warning("Please type a message first")
    else:
        for line in lines:
            try:
                r = requests.post(api_url + "/predict", json={"text": line}, timeout=10)
                r.raise_for_status()
                data = r.json()
            except requests.exceptions.RequestException:
                st.error("Could not reach the API. Is it running?")
                break
            p = data["spam_probability"]
            if data["is_spam"]:
                st.error(f"Spam ({p * 100:.0f}% sure): {line}")
            else:
                st.success(f"Not spam ({(1 - p) * 100:.0f}% sure): {line}")
