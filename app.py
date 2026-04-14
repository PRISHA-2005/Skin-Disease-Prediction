from flask import Flask, render_template, request
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model
model = load_model("model/skin_model.h5")


# Class labels
classes = [
    "Melanocytic Nevi",
    "Melanoma",
    "Benign Keratosis",
    "Basal Cell Carcinoma",
    "Actinic Keratoses",
    "Vascular Lesions",
    "Dermatofibroma"
]

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['file']

    # Save file
    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    # Read image
    img = cv2.imread(filepath)

    if img is None:
        return "Image not loaded"

    # Resize
    img = cv2.resize(img, (224,224))

    # Normalize
    img = img / 255.0

    # Reshape
    img = np.reshape(img, (1,224,224,3))

    # Predict
    prediction = model.predict(img)

    result = classes[np.argmax(prediction)]

    return render_template('index.html', prediction=result, img_path=filepath)


if __name__ == "__main__":
    app.run(debug=True)