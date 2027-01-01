from pathlib import Path

import joblib

from src.preprocessing import clean_text

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "spam_model.joblib"


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run the notebook first.")
    return joblib.load(path)


def predict_email(model, subject: str = "", body: str = "", threshold: float = 0.5) -> dict:
    text = clean_text(f"{subject} {body}".strip())
    if not text:
        raise ValueError("The email has no readable text.")

    vector = model.named_steps["tfidf"].transform([text])
    classifier = model.named_steps["model"]
    probability = float(classifier.predict_proba(vector)[0, 1])

    # Each word's push towards spam = its TF-IDF value x its learned weight
    names = model.named_steps["tfidf"].get_feature_names_out()
    scores = vector.multiply(classifier.coef_[0]).tocsr()
    pairs = sorted(zip(scores.indices, scores.data), key=lambda p: p[1], reverse=True)
    keywords = [str(names[i]) for i, score in pairs if score > 0][:8]

    return {
        "label": "Spam" if probability >= threshold else "Ham",
        "spam_probability": probability,
        "keywords": keywords,
    }

def predict_batch(model, df, subject_col=None, body_col=None, threshold=0.5):
    texts = []
    for _, row in df.fillna("").iterrows():
        parts = [str(row[c]) for c in (subject_col, body_col) if c]
        texts.append(clean_text(" ".join(parts)))

    out = df.copy()
    out["spam_probability"] = float("nan")
    out["prediction"] = "No readable text"

    valid = [bool(t) for t in texts]
    if any(valid):
        proba = model.predict_proba([t for t in texts if t])[:, 1]
        out.loc[valid, "spam_probability"] = proba
        out.loc[valid, "prediction"] = [
            "Spam" if p >= threshold else "Ham" for p in proba]
    return out