from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("models/floods.save")
scaler = joblib.load("models/scaler.save")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/result", methods=["POST"])
def result():

    annual = float(request.form["annual"])
    cloud = float(request.form["cloud"])
    seasonal = float(request.form["seasonal"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])

    data = np.array([[annual, cloud, seasonal, temperature, humidity]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        message = "⚠️ Flood is Likely"
    else:
        message = "✅ No Flood Expected"

    return render_template("result.html", prediction=message)


if __name__ == "__main__":
    app.run(debug=True)