import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.predict import predict_batch, predict_email


@pytest.fixture
def model():
    # Tiny throwaway model, so tests don't need the saved file
    pipe = Pipeline([("tfidf", TfidfVectorizer()),
                     ("model", LogisticRegression())])
    pipe.fit(["win free prize now", "claim free money now",
              "meeting review tomorrow", "project report attached"],
             [1, 1, 0, 0])
    return pipe


def test_spam_example(model):
    result = predict_email(model, "Free prize", "claim now")
    assert result["label"] == "Spam"
    assert "free" in result["keywords"]


def test_empty_email_raises(model):
    with pytest.raises(ValueError):
        predict_email(model, "", "")


def test_batch_handles_missing_text(model):
    df = pd.DataFrame({"body": ["claim free prize", None]})
    out = predict_batch(model, df, body_col="body")
    assert out["prediction"].tolist() == ["Spam", "No readable text"]
    