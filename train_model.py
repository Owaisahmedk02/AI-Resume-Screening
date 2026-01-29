import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from sentence_transformers import SentenceTransformer
from xgboost import XGBClassifier


print("\n==============================")
print("👨‍💼 ATS Resume Screening Training Started")
print("==============================\n")

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
print("✅ Loading dataset...")

df = pd.read_csv("data/AI_Resume_Screening.csv")  

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# -----------------------------
# Step 2: Prepare Text Feature
# -----------------------------
print("\n✅ Preparing Resume Text Feature...")

df["text"] = df["Skills"] + " " + df["Job Role"]

# -----------------------------
# Step 3: Prepare Numeric Features
# -----------------------------
print("\n✅ Preparing Numeric Features...")

numeric_cols = ["Experience (Years)", "Projects Count", "AI Score (0-100)"]

X_numeric = df[numeric_cols].values

# -----------------------------
# Step 4: Target Column
# -----------------------------
print("\n✅ Preparing Target Labels...")

y = df["Recruiter Decision"].map({"Hire": 1, "Reject": 0})

print("Target Distribution:")
print(y.value_counts())

# -----------------------------
# Step 5: Transformer Embeddings
# -----------------------------
print("\n✅ Loading Transformer Embedder (MPNet)...")

embedder = SentenceTransformer("all-mpnet-base-v2")

print("Generating Resume Embeddings...")
X_text = embedder.encode(df["text"].tolist(), show_progress_bar=True)

print("Embeddings Shape:", X_text.shape)

# -----------------------------
# Step 6: Scale Numeric Features
# -----------------------------
print("\n✅ Scaling Numeric Features...")

scaler = StandardScaler()
X_numeric_scaled = scaler.fit_transform(X_numeric)

# -----------------------------
# Step 7: Combine Text + Numeric Features
# -----------------------------
print("\n✅ Combining Text Embeddings + Numeric Features...")

X_final = np.hstack((X_text, X_numeric_scaled))

print("Final Feature Shape:", X_final.shape)

# -----------------------------
# Step 8: Train/Test Split
# -----------------------------
print("\n✅ Splitting Dataset into Train/Test...")

X_train, X_test, y_train, y_test = train_test_split(
    X_final,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# -----------------------------
# Step 9: Train ATS-Level Model (XGBoost)
# -----------------------------
print("\n🚀 Training ATS-Level XGBoost Model...")

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Step 10: Evaluate Model
# -----------------------------
print("\n📊 Evaluating Model Performance...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("🎯 FINAL MODEL ACCURACY:", accuracy)
print("==============================\n")

print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# Step 11: Save Model + Tools
# -----------------------------
print("\n✅ Saving Model + Embedder + Scaler...")

joblib.dump(model, "resume_model.pkl")
joblib.dump(embedder, "embedder.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(numeric_cols, "numeric_cols.pkl")

print("\n==============================")
print("🎉 Training Complete!")
print("Saved Files:")
print(" - resume_model.pkl")
print(" - embedder.pkl")
print(" - scaler.pkl")
print(" - numeric_cols.pkl")
print("==============================\n")
