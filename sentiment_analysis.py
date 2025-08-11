from flask import Flask, render_template, request, jsonify
import joblib  # If your model is saved as a .pkl file
import os

app = Flask(__name__)

# Load your trained model
model_path = "sentiment_model.pkl"  # Update with your model filename
vectorizer_path = "vectorizer.pkl"  # If you used TF-IDF or CountVectorizer

if os.path.exists(model_path) and os.path.exists(vectorizer_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
else:
    model = None
    vectorizer = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not model or not vectorizer:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Transform text using vectorizer
    transformed_text = vectorizer.transform([text])
    
    # Predict sentiment
    prediction = model.predict(transformed_text)[0]

    return jsonify({"sentiment": prediction})

if __name__ == "__main__":
    app.run(debug=True)
