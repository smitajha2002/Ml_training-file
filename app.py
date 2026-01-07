from flask import Flask, request, jsonify
import joblib
import numpy as np

# -----------------------------
# Initialize Flask App
# -----------------------------
app = Flask(__name__)

# -----------------------------
# Load Trained Model
# -----------------------------
MODEL_PATH = "gesture_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    model = None

# -----------------------------
# Home Route (Test Server)
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "AI Server Running",
        "message": "Women Safety AI Backend is live"
    })

# -----------------------------
# Prediction Route (Android uses this)
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()

    if not data or "landmarks" not in data:
        return jsonify({"error": "Invalid input"}), 400

    landmarks = data["landmarks"]

    # Expecting exactly 63 features (21 landmarks × x,y,z)
    if len(landmarks) != 63:
        return jsonify({
            "error": "Invalid landmark length",
            "expected": 63,
            "received": len(landmarks)
        }), 400

    try:
        features = np.array(landmarks).reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features).max()

        return jsonify({
            "threat": int(prediction),   # 0 = Normal, 1 = Threat
            "confidence": round(float(probability), 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -----------------------------
# Run Flask Server
# -----------------------------
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",   # Required for Android connection
        port=5000,
        debug=True
    )
