import streamlit as st

st.title("Cricket Player Rating Predictor")

with st.sidebar:
    st.header("Player Stats")
    runs = st.slider("Runs scored", 0, 200, 50)
    balls = st.slider("Balls faced", 1, 150, 40)

strike_rate = runs / balls * 100
st.metric("Strike Rate", f"{strike_rate:.1f}")

if "clicks" not in st.session_state:
    st.session_state.clicks = 0

if st.button("Rate this innings"):
    st.session_state.clicks += 1
    if strike_rate > 130:
        st.success("Great knock!")
    elif strike_rate > 90:
        st.info("Solid innings")
    else:
        st.warning("Needs work")

st.caption(f"Innings rated so far: {st.session_state.clicks}")
 
