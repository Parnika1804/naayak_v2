import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 1. Load dataset ───────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(BASE_DIR, "synthetic_complaints.csv"))
print(f"Total complaints loaded : {len(df)}")
print(f"Departments             : {df['department'].nunique()}")
print()

# ── 2. Features and labels ────────────────────────────────────────────────────
X = df["complaint_text"]
y = df["department"]

# ── 3. Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")
print()

# ── 4. TF-IDF vectorizer ──────────────────────────────────────────────────────
vectorizer    = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

# ── 5. Logistic Regression ────────────────────────────────────────────────────
print("Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)
lr_preds = lr_model.predict(X_test_tfidf)
lr_acc   = accuracy_score(y_test, lr_preds)
print("Logistic Regression Results:")
print(classification_report(y_test, lr_preds))

# ── 6. Random Forest ──────────────────────────────────────────────────────────
print("Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_tfidf, y_train)
rf_preds = rf_model.predict(X_test_tfidf)
rf_acc   = accuracy_score(y_test, rf_preds)
print("Random Forest Results:")
print(classification_report(y_test, rf_preds))

# ── 7. Pick best model ────────────────────────────────────────────────────────
print(f"Logistic Regression Accuracy : {lr_acc:.2f}")
print(f"Random Forest Accuracy       : {rf_acc:.2f}")

best_model = lr_model if lr_acc >= rf_acc else rf_model
best_name  = "Logistic Regression" if lr_acc >= rf_acc else "Random Forest"
print(f"\nBest model: {best_name}")

# ── 8. Save model and vectorizer ──────────────────────────────────────────────
joblib.dump(best_model,  os.path.join(BASE_DIR, "department_model.pkl"))
joblib.dump(vectorizer,  os.path.join(BASE_DIR, "vectorizer.pkl"))
print("\nSaved: department_model.pkl")
print("Saved: vectorizer.pkl")
print("\nDone. Run main.py to start the server.")
