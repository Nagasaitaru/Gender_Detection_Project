from flask import Flask, render_template, request
import joblib
import logging
import os

# Hide Flask logs
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("gender_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    name = request.form["name"]

    data = vectorizer.transform([name])

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "Male"
    else:
        result = "Female"

    return render_template(
        "index.html",
        prediction_text=f"Prediction: {result}"
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
    