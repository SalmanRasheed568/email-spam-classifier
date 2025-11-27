import streamlit as st
from pathlib import Path
import joblib
import pandas as pd
from utils import preprocess

st.set_page_config(page_title='Email & SMS Spam Classifier', layout='wide')

MODELS_DIR = Path('models')
MODEL_FILE = MODELS_DIR / 'spam_classifier.joblib'
VECT_FILE = MODELS_DIR / 'tfidf_vectorizer.joblib'

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    if MODEL_FILE.exists() and VECT_FILE.exists():
        model = joblib.load(MODEL_FILE)
        tfidf = joblib.load(VECT_FILE)
        return model, tfidf
    return None, None

model, tfidf = load_model()

# -----------------------------
# Page CSS
# -----------------------------

page_style = """
<style>
/* -----------------------------
   FULL-SCREEN BACKGROUND
----------------------------- */
[data-testid="stAppViewContainer"] {
    background-image: url('https://images.unsplash.com/photo-1503264116251-35a269479413?auto=format&fit=crop&w=1950&q=80');
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
    color: #ffffff;
    position: relative;
    min-height: 100vh;
}

/* -----------------------------
   DARK OVERLAY FOR READABILITY
----------------------------- */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(0,0,0,0.55); /* adjust opacity for readability */
    z-index: 0;
}

/* -----------------------------
   SIDEBAR BACKGROUND
----------------------------- */
[data-testid="stSidebar"] {
    background-image: url('https://images.unsplash.com/photo-1522199710521-72d69614c702?auto=format&fit=crop&w=800&q=60');
    background-size: cover;
    background-repeat: no-repeat;
    background-position: center;
}

/* -----------------------------
   BUTTON STYLING
----------------------------- */
.stButton>button {
    background: linear-gradient(135deg, #6a11cb, #2575fc);
    color: white;
    padding: 0.6em 1.3em;
    border-radius: 10px;
    border: none;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
    transition: transform 0.2s ease;
    z-index: 1;
}

.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0px 6px 14px rgba(0,0,0,0.4);
}

/* -----------------------------
   ENSURE CONTENT IS ABOVE OVERLAY
----------------------------- */
.css-1d391kg { z-index: 1; position: relative; }

/* -----------------------------
   HIDE STREAMLIT FOOTER
----------------------------- */
footer {visibility: hidden;}
</style>
"""

st.markdown(page_style, unsafe_allow_html=True)

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title('Navigation')
page = st.sidebar.radio('Go to', ['Classifier', 'Dataset Insights', 'Model Details', 'Preprocessing', 'Contact'])

# Hide Streamlit footer
st.markdown("""
<style>
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# ---------- Page: Classifier ----------
if page == 'Classifier':
    st.title('📧 Email & SMS Spam Classifier')
    st.markdown('Paste a message or upload a file to classify as **Spam** or **Not Spam**.')

    col1, col2 = st.columns([2, 1])

    with col1:
        text = st.text_area('Message', height=280, placeholder='Paste the email or SMS body here...')
        uploaded = st.file_uploader('Or upload a .txt or .csv (one message per line / column)', type=['txt', 'csv'])

        if uploaded is not None:
            if uploaded.type == 'text/csv' or uploaded.name.endswith('.csv'):
                try:
                    df_up = pd.read_csv(uploaded, encoding='latin-1')
                except Exception:
                    df_up = pd.read_csv(uploaded)
                st.write('Preview of uploaded CSV:')
                st.dataframe(df_up.head())
            else:
                raw = uploaded.getvalue().decode('latin-1')
                st.text_area('Uploaded file content (preview)', value=raw[:1000], height=200)

    with col2:
        st.markdown('### Model Info')
        if model is None or tfidf is None:
            st.warning('Model not found. Train the model first (run train.py).')
        else:
            st.write('- Model: Logistic Regression')
            st.write(f'- Vectorizer: TF-IDF ({tfidf.__class__.__name__})')
            st.write('- Paste a single message or upload CSV for batch prediction.')

    # --- Hybrid prediction ---
    spam_keywords = ['win', 'gift card', 'lottery', 'free', 'click here', 'prize', 'congratulations', 'bonus', 'offer']

    if st.button('Predict'):
        if not text and uploaded is None:
            st.error('Please paste a message or upload a file to predict.')
        else:
            # --- Single message ---
            if text:
                text_lower = text.lower()
                if any(word in text_lower for word in spam_keywords):
                    label = 'SPAM'
                    st.markdown(f'### Prediction: **{label}**')
                    st.info('Detected via keyword check 🔍')
                elif model is not None:
                    inp = preprocess(text)
                    vec = tfidf.transform([inp])
                    pred = model.predict(vec)[0]
                    prob = model.predict_proba(vec)[0] if hasattr(model, 'predict_proba') else None
                    label = 'SPAM' if pred == 1 else 'NOT SPAM'
                    st.markdown(f'### Prediction: **{label}**')
                    if prob is not None:
                        st.write('Probabilities (not_spam, spam):', prob)
                else:
                    st.warning('No model loaded.')

            # --- Batch prediction ---
            if uploaded is not None and uploaded.name.endswith('.csv'):
                try:
                    df_up = pd.read_csv(uploaded, encoding='latin-1')
                except Exception:
                    df_up = pd.read_csv(uploaded)

                # detect text column
                text_cols = [c for c in df_up.columns if c.lower() in ('text', 'message', 'body', 'email', 'msg')]
                if not text_cols:
                    st.error('CSV did not contain an obvious text column. Rename the column to text/message/body/email/msg')
                else:
                    colname = text_cols[0]
                    df_up['clean'] = df_up[colname].fillna('').astype(str).apply(preprocess)
                    # keyword check first
                    df_up['prediction'] = df_up[colname].str.lower().apply(
                        lambda x: 'SPAM' if any(word in x for word in spam_keywords) else
                        ('SPAM' if model.predict(tfidf.transform([preprocess(x)]))[0] == 1 else 'NOT SPAM')
                    )
                    st.write('Batch predictions (first 20 rows):')
                    st.dataframe(df_up.head(20))

# -----------------------------
# Dataset Insights Page
# -----------------------------
elif page == 'Dataset Insights':
    st.header('📊 Dataset Insights')
    st.write('Upload labeled CSV (columns: label,text) to visualize label balance and top tokens.')
    uploaded = st.file_uploader('Upload labeled CSV', type=['csv'])
    if uploaded:
        try:
            df_up = pd.read_csv(uploaded, encoding='latin-1')
        except Exception:
            df_up = pd.read_csv(uploaded)
        st.write('Preview:')
        st.dataframe(df_up.head())
        if 'label' in df_up.columns:
            st.write('Label distribution:')
            st.bar_chart(df_up['label'].value_counts())
        txtcol = None
        for c in ('text', 'message', 'body'):
            if c in df_up.columns:
                txtcol = c
                break
        if txtcol:
            samples = df_up[txtcol].dropna().astype(str).str.cat(sep=' ')
            from collections import Counter
            import re
            tokens = re.findall(r"\\w+", samples.lower())
            top = Counter(tokens).most_common(20)
            st.write('Top tokens (raw counts):')
            st.table(top)

# -----------------------------
# Model Details Page
# -----------------------------
elif page == 'Model Details':
    st.header('🤖 Model Details')
    if MODEL_FILE.exists():
        st.success('Model loaded from models/')
        m = joblib.load(MODEL_FILE)
        st.write('Model type:', type(m))
        if hasattr(m, 'coef_'):
            st.write('Number of features in model:', m.coef_.shape[1])
    else:
        st.warning('Model file not found. Run train.py to create the model.')

# -----------------------------
# Preprocessing Page
# -----------------------------
elif page == 'Preprocessing':
    st.header('🧼 Preprocessing Steps')
    st.write('Preprocessing used for training:')
    st.markdown('''- Lowercasing\n- Remove numbers\n- Remove punctuation\n- Remove stopwords (NLTK English stopwords)\n- Whitespace normalization''')
    if Path('utils.py').exists():
        st.write('utils.py preview:')
        st.code(Path('utils.py').read_text()[:2000])
    else:
        st.info('utils.py not found.')

# -----------------------------
# Contact Page
# -----------------------------
elif page == 'Contact':
    st.header('📞 Contact / About')
    st.markdown('Built by you — Email Spam Classifier project')
    st.write('Need deployment help or a GitHub-ready zip?')
