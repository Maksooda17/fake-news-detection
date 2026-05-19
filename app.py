from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        news = request.form["news"]

        # Convert text into numbers
        news_vector = vectorizer.transform([news])

        # Predict
        result = model.predict(news_vector)

        if result[0] == 0:
            prediction = "Fake News"
        else:
            prediction = "Real News"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)