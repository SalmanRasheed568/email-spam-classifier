# Email Spam Classifier


A GitHub-ready project that trains a spam classifier (TF-IDF + Logistic Regression) and serves a Streamlit app for inference.


## Contents
- `train.py` — train model from `data/emails.csv`, saves model and vectorizer to `models/`.
- `app.py` — Streamlit web app for interactive predictions.
- `utils.py` — preprocessing helper functions.
- `requirements.txt` — Python dependencies.


## How to run


### 📥 Optional: Direct Dataset Download via KaggleHub


If you want to automatically download the Enron dataset, add this snippet before loading the CSV in `train.py`:


```python
import kagglehub


# Download latest version of Enron dataset
enron_path = kagglehub.dataset_download("wcukierski/enron-email-dataset")
print("Path to dataset files:", enron_path)