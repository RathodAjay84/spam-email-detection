# Spam Email Detection using NLP and Machine Learning

Classifies an email as **spam** or **ham** (legitimate) with TF-IDF features and Logistic Regression, served through a Streamlit app.

## Features

- Single email check (subject and body, plain text or HTML)
- Spam probability, adjustable threshold and the terms pushing towards spam
- CSV batch classification with downloadable results
- Dashboard: class distribution, model comparison and confusion matrix
- Pytest tests for preprocessing and prediction

Emails are entered or uploaded manually. **Live inbox monitoring is not implemented.**

## Dataset

[Enron-Spam, single-CSV version](https://huggingface.co/datasets/SetFit/enron_spam), based on the corpus by Metsis, Androutsopoulos and Paliouras. The data is not included in this repository.

| Stage | Emails |
|---|---|
| Raw | 33,716 |
| After removing empty and duplicate emails | 30,462 |
| After text cleaning and deduplication | 28,999 |
| Train / test (80/20, stratified) | 23,199 / 5,800 |

## Method

1. Combine subject and body.
2. Extract HTML text and links, lowercase, and replace URLs, currency symbols and numbers with tokens.
3. TF-IDF (English stop words removed, `min_df=3`, up to 30,000 features).
4. Compare models with 5-fold cross-validation on the training set.
5. Tune, then evaluate the chosen model on the test set.

## Results

Cross-validation with default model settings (single words):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Naive Bayes | 0.9865 | 0.9844 | 0.9855 |
| Logistic Regression | 0.9735 | 0.9937 | 0.9835 |
| Linear SVM | 0.9845 | 0.9929 | 0.9887 |

After tuning, Logistic Regression (F1 0.9890) and Linear SVM (F1 0.9891) were effectively tied. Logistic Regression (`C=64`, unigrams and bigrams) was chosen because it gives probabilities directly.

Test set, threshold 0.5:

| Accuracy | Spam precision | Spam recall | Spam F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.9871 | 0.9790 | 0.9955 | 0.9872 | 0.9990 | 0.9988 |

About 62 legitimate emails were flagged as spam and 13 spam emails were missed.

## Setup (Windows PowerShell, Python 3.11)

```powershell
git clone https://github.com/<your-username>/spam-email-detection.git
cd spam-email-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The trained `models/spam_model.joblib` is included in the repository so the app can load it on Streamlit Community Cloud. To retrain it, download `enron_spam_data.csv` from the dataset page into `data/raw/`, then run all cells in `notebooks/01_spam_detection_eda.ipynb` (grid search takes several minutes).

1. Start the app: `streamlit run app.py`
2. Run tests: `python -m pytest -v`

## Project structure

```
app.py                  Streamlit app
pages/1_Dashboard.py    Results dashboard
src/preprocessing.py    Text cleaning
src/predict.py          Single and batch prediction
notebooks/              EDA, training and evaluation
reports/metrics.json    Saved results for the dashboard
data/sample/            Example CSV
tests/                  Pytest tests
```

## Limitations

- The training emails are old, so performance on modern email and phishing is untested and likely lower.
- The test scores apply to Enron-style data only.
- Highlighted terms show what influenced the model, not proof that an email is malicious.
- Attachments, sender details and headers are not analysed.
- Only load model files you created or trust.

## Future work

- Test on newer email data
- Near-real-time inbox monitoring through IMAP or the Gmail API
- Deployment
