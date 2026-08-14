"""
app.py
Flask REST API that serves the trained sentiment analysis model.

Run with: python app.py
Then POST to http://localhost:5000/predict with JSON: {"text": "your text here"}
"""

from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "sentiment_pipeline.joblib")
pipeline = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Sentiment Analysis API is running",
        "endpoints": {
            "/predict": "POST { 'text': 'your text' } -> sentiment prediction",
            "/predict_batch": "POST { 'texts': ['text1', 'text2', ...] } -> batch predictions",
            "/health": "GET -> health check"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Request body must include a 'text' field"}), 400

    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "'text' must be a non-empty string"}), 400

    prediction = pipeline.predict([text])[0]
    probabilities = pipeline.predict_proba([text])[0]
    classes = pipeline.classes_

    confidence_scores = {cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities)}

    return jsonify({
        "text": text,
        "sentiment": prediction,
        "confidence": confidence_scores
    })


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json(silent=True)
    if not data or "texts" not in data or not isinstance(data["texts"], list):
        return jsonify({"error": "Request body must include a 'texts' field with a list of strings"}), 400

    texts = data["texts"]
    predictions = pipeline.predict(texts)
    probabilities = pipeline.predict_proba(texts)
    classes = pipeline.classes_

    results = []
    for text, pred, probs in zip(texts, predictions, probabilities):
        confidence_scores = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        results.append({"text": text, "sentiment": pred, "confidence": confidence_scores})

    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
