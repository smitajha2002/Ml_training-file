import joblib
import pandas as pd

# Load model
model = joblib.load("gesture_model.pkl")
print("Model loaded")

# Load dataset
df = pd.read_csv("hand_landmarks.csv")

# Take first 5 samples
X = df.drop("label", axis=1).iloc[:5]
print(X)
y = df["label"].iloc[:5]
print(y)

# Predict
predictions = model.predict(X)

print("\nActual labels:   ", list(y))
print("Predicted labels:", list(predictions))
