import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

CSV_PATH = "survey lung cancer.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Dataset '{CSV_PATH}' tidak ditemukan.")

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()

df['GENDER'] = df['GENDER'].map({'M': 1, 'F': 0})
df['LUNG_CANCER'] = df['LUNG_CANCER'].map({'YES': 1, 'NO': 0})

binary_cols = [
    'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE', 
    'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 
    'ALCOHOL CONSUMING', 'COUGHING', 'SHORTNESS OF BREATH', 
    'SWALLOWING DIFFICULTY', 'CHEST PAIN'
]

for col in binary_cols:
    df[col] = df[col].map({1: 0, 2: 1})

X = df.drop(columns=['LUNG_CANCER'])
y = df['LUNG_CANCER']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Melatih model Random Forest...")
model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Akurasi Model: {acc * 100:.2f}%")
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred, target_names=['Negatif', 'Positif']))

print("\nMelatih kembali model pada seluruh dataset...")
final_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
final_model.fit(X, y)

MODEL_PATH = "model.pkl"
with open(MODEL_PATH, "wb") as f:
    pickle.dump(final_model, f)

print(f"Model berhasil disimpan ke: {MODEL_PATH}")
