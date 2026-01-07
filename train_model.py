import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =========================
# Load dataset
# =========================
df = pd.read_csv("hand_landmarks.csv")
print("CSV loaded successfully")

# =========================
# Split features & labels
# =========================
X = df.drop("label", axis=1)
y = df["label"]

# =========================
# Clean data
# =========================
X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna()
y = y.loc[X.index]

print("Data cleaned")
print("Samples:", len(X))
print("Features:", X.shape[1])

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# =========================
# Train model
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# =========================
# Evaluate
# =========================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# Save model
# =========================
joblib.dump(model, "gesture_model.pkl")
print("\nModel saved as gesture_model.pkl")
