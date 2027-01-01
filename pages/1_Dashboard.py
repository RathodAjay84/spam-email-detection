import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

path = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"
st.title("📊 Model Dashboard")

if not path.exists():
    st.error("reports/metrics.json not found. Run the export cell first.")
    st.stop()

report = json.loads(path.read_text())

st.subheader("Dataset distribution")
st.bar_chart(pd.Series(report["classes"], name="emails"))

st.subheader("Model comparison (5-fold CV, default settings)")
cv = pd.DataFrame(report["cv"]).T
st.bar_chart(cv, stack=False)
st.dataframe(cv.round(4))

st.subheader("Final model on the test set (threshold 0.5)")
st.dataframe(pd.DataFrame([report["test"]]).round(4), hide_index=True)

fig, ax = plt.subplots(figsize=(4, 3))
sns.heatmap(report["confusion"], annot=True, fmt="d", cmap="Blues",
            xticklabels=["ham", "spam"], yticklabels=["ham", "spam"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)