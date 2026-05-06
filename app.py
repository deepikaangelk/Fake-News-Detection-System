from flask import Flask, request, jsonify, render_template
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import send_from_directory
from flask_cors import CORS

# Initialize Flask app FIRST
app = Flask(__name__, template_folder='templates')
CORS(app)

@app.route('/favicon.ico')
def favicon():
    return send_from_directory('.', 'favicon.ico')

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    user_text = data.get("text")

    cleaned = clean_text(user_text)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    confidence = max(model.predict_proba(vectorized)[0]) * 100

    result = "REAL" if prediction == 1 else "FAKE"

    return jsonify({
        "prediction": result,
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)