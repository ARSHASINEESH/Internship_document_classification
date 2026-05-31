from flask import Flask, render_template_string, request
import pickle

app = Flask(__name__)

with open("classifier.pkl", "rb") as f:
    model = pickle.load(f)

with open("labels.pkl", "rb") as f:
    labels = pickle.load(f)

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Document Classifier</title>
</head>
<body>
<h2>Document Classifier</h2>

<form method="post">
<textarea name="text" rows="10" cols="50"></textarea>
<br><br>
<button type="submit">Predict</button>
</form>

{% if result %}
<h3>Category: {{ result }}</h3>
{% endif %}

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        text = request.form["text"]
        pred = model.predict([text])[0]
        result = labels[pred]

    return render_template_string(HTML, result=result)

if __name__ == "__main__":
    app.run(debug=True)