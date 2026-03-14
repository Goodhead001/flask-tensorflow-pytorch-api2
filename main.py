from flask import Flask, request, jsonify
from PIL import Image
import numpy as np

from model_tf import predict_tf
from model_torch import predict_torch

app = Flask(__name__)

@app.route("/")
def home():
    return "AI Image Classifier API Running"

@app.route("/predict/tensorflow", methods=["POST"])
def predict_tensorflow():
    file = request.files["image"]
    img = Image.open(file)

    prediction = predict_tf(img)

    return jsonify({"prediction": prediction})


@app.route("/predict/pytorch", methods=["POST"])
def predict_pytorch():
    file = request.files["image"]
    img = Image.open(file)

    prediction = predict_torch(img)

    return jsonify({"prediction": prediction})


if __name__ == "__main__":
    app.run(debug=True)