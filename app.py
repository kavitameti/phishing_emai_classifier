from flask import Flask, request, jsonify, send_from_directory
import joblib
from pathlib import Path
from preprocess import clean_text

# Project folder paths
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "model" / "phishing_model.pkl"

# Create Flask application
app = Flask(__name__, static_folder=None)

# Load trained ML model
saved_model = joblib.load(MODEL_PATH)

vectorizer = saved_model["vectorizer"]
classifier = saved_model["classifier"]


# Open frontend website
@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


# Receive and classify user email
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    email = data.get("email", "")

    if not isinstance(email, str) or not email.strip():
        return jsonify({"error": "Please enter an email message."}), 400

    cleaned_email = clean_text(email)
    email_vector = vectorizer.transform([cleaned_email])

    prediction = classifier.predict(email_vector)[0]

    return jsonify({
        "prediction": prediction
    })


if __name__ == "__main__":
    app.run(debug=True)