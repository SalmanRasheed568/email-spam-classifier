# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
from utils import preprocess
import os
import kagglehub

# ---------------------------
# Create folders
# ---------------------------
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# ---------------------------
# Download Labeled SPAM Dataset
# ---------------------------
print("Downloading SMS Spam Collection dataset...")
dataset_path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
print("Downloaded to:", dataset_path)

# File location:
csv_path = os.path.join(dataset_path, "spam.csv")

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv(csv_path, encoding='latin-1')

# Keep only required columns
df = df[['v1', 'v2']]
df.columns = ['label', 'email_text']

print("Dataset loaded successfully! Total rows:", len(df))

# ---------------------------
# Preprocess text
# ---------------------------
df['clean_text'] = df['email_text'].fillna('').apply(preprocess)

# Encode label
label_map = {'spam':1, 'ham':0}
df['label_num'] = df['label'].map(label_map)

# ---------------------------
# Train-test split
# ---------------------------
X = df['clean_text']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# TF-IDF vectorization
# ---------------------------
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ---------------------------
# Train model
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# ---------------------------
# Evaluate
# ---------------------------
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------------------------
# Save model + vectorizer
# ---------------------------
joblib.dump(model, "models/spam_classifier.joblib")
joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")

print("Model and vectorizer saved to models/")
