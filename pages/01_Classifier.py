# pages/01_Classifier.py
import streamlit as st
from pathlib import Path
import joblib
from utils import preprocess

st.title('Classifier — Page (Alternative)')
MODEL_FILE = Path('models/spam_classifier.joblib')
VECT_FILE = Path('models/tfidf_vectorizer.joblib')
if not MODEL_FILE.exists() or not VECT_FILE.exists():
    st.warning('Model not found — run train.py first.')
else:
    model = joblib.load(MODEL_FILE)
    tfidf = joblib.load(VECT_FILE)
    text = st.text_area('Message')
    if st.button('Predict'):
        clean = preprocess(text)
        vec = tfidf.transform([clean])
        p = model.predict(vec)[0]
        st.write('SPAM' if p == 1 else 'NOT SPAM')
