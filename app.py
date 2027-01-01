import streamlit as st

from src.predict import load_model, predict_batch, predict_email
import pandas as pd

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")
st.title("📧 Spam Email Detector")


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

threshold = st.sidebar.slider("Spam threshold", 0.10, 0.90, 0.50, 0.05)
st.sidebar.caption("Higher = fewer real emails flagged, but more spam may slip through.")

subject = st.text_input("Subject")
body = st.text_area("Email body (plain text or HTML)", height=250)

if st.button("Check email", type="primary"):
    try:
        result = predict_email(model, subject, body, threshold)
    except ValueError as error:
        st.warning(str(error))
    else:
        if result["label"] == "Spam":
            st.error("🚨 Spam")
        else:
            st.success("✅ Legitimate (Ham)")

        st.metric("Spam probability", f"{result['spam_probability']:.1%}")

        if result["keywords"] and result["label"] == "Spam":
            names = {"urltoken": "a link", "moneytoken": "money symbol",
                     "numtoken": "number"}
            words = []
            for term in result["keywords"]:
                for token, name in names.items():
                    term = term.replace(token, name)
                words.append(term)
            st.write("**Terms pushing towards spam:** " + ", ".join(words))

st.divider()
st.subheader("Batch classification")
file = st.file_uploader("Upload a CSV", type="csv")

if file:
    try:
        data = pd.read_csv(file)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.error("Could not read this file. Save it as a UTF-8 CSV.")
        st.stop()

    options = ["(none)"] + list(data.columns)
    subject_col = st.selectbox("Subject column", options)
    body_col = st.selectbox("Body column", options)

    if (subject_col, body_col) == ("(none)", "(none)"):
        st.info("Choose at least one text column.")
    else:
        results = predict_batch(
            model, data,
            None if subject_col == "(none)" else subject_col,
            None if body_col == "(none)" else body_col,
            threshold)
        st.dataframe(results)

        # Stop spreadsheet apps running email text as formulas
        safe = results.map(
            lambda v: "'" + v if isinstance(v, str)
            and v.startswith(("=", "+", "-", "@")) else v)
        st.download_button("Download results", safe.to_csv(index=False),
                           "predictions.csv", "text/csv")
        