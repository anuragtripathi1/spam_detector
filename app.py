from flask import Flask, request, render_template_string
import pandas as pd
import string
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ------------------ APP INIT ------------------
app = Flask(__name__)

# ------------------ LOAD & TRAIN MODEL ------------------
# Load dataset
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[["v1", "v2"]]
data.columns = ["label", "text"]

# Encode labels
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    return text

data["text"] = data["text"].apply(clean_text)

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(data["text"])
y = data["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# ------------------ HTML UI ------------------
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Email Spam Detection</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f4f6f8;
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
        }
        .card {
            background: white;
            padding: 30px;
            width: 450px;
            border-radius: 10px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
            text-align: center;
        }
        textarea {
            width: 100%;
            height: 120px;
            padding: 10px;
            font-size: 14px;
            border-radius: 5px;
            border: 1px solid #ccc;
        }
        button {
            margin-top: 15px;
            padding: 10px 20px;
            background: #007bff;
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 15px;
        }
        button:hover {
            background: #0056b3;
        }
        .result {
            margin-top: 20px;
            font-size: 20px;
            font-weight: bold;
        }
        .spam {
            color: red;
        }
        .ham {
            color: green;
        }
    </style>
</head>
<body>
    <div class="card">
        <h2>📧 Email Spam Detection</h2>
        <form method="post">
            <textarea name="message" placeholder="Paste email or message here..." required></textarea><br>
            <button type="submit">Check Spam</button>
        </form>

        {% if result %}
            <div class="result {{ color }}">
                {{ result }}
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

# ------------------ ROUTE ------------------
@app.route("/", methods=["GET", "POST"])
def predict():
    result = ""
    color = ""

    if request.method == "POST":
        msg = clean_text(request.form["message"])
        msg_vec = vectorizer.transform([msg])
        pred = model.predict(msg_vec)

        if pred[0] == 1:
            result = "🚨 SPAM MESSAGE"
            color = "spam"
        else:
            result = "✅ NOT SPAM"
            color = "ham"

    return render_template_string(HTML, result=result, color=color)

# ------------------ RUN APP (DEPLOY READY) ------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
