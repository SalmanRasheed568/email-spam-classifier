# prepare_enron_csv.py
import os
import pandas as pd

DATA_DIR = r"C:\Users\Dubai Computers\.cache\kagglehub\datasets\wcukierski\enron-email-dataset\versions\2"
  # folder where KaggleHub extracted Enron

emails = []
labels = []

for root, dirs, files in os.walk(DATA_DIR):
    for file in files:
        if file.endswith(".txt"):
            file_path = os.path.join(root, file)
            label = 'spam' if 'spam' in root.lower() else 'ham'
            try:
                with open(file_path, 'r', encoding='latin1') as f:
                    content = ' '.join(f.read().split())
            except:
                continue
            emails.append(content)
            labels.append(label)

df = pd.DataFrame({'label': labels, 'email_text': emails})
df.to_csv("data/emails.csv", index=False)
print("CSV created at data/emails.csv, total emails:", len(df))
