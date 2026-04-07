from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import base64
import cv2


app = Flask(__name__)
CORS(app)


model = tf.keras.models.load_model("model/sign_model.h5")


labels = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E',
    5: 'F', 6: 'G', 7: 'H', 8: 'I',
    9: 'K', 10: 'L', 11: 'M', 12: 'N',
    13: 'O', 14: 'P', 15: 'Q', 16: 'R',
    17: 'S', 18: 'T', 19: 'U',
    20: 'V', 21: 'W', 22: 'X',
    23: 'Y' 24: "HI" 25: "HLO"
    24: 'PEACE' 25: 'POINT' 26: 'GUN' 27:'THREE' 28: 'THUMPS UP'}


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["image"]

    # Decode base64 image
    image_bytes = base64.b64decode(data.split(",")[1])
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)

    # Preprocess
    img = cv2.resize(img, (28, 28))
    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)

    # Prediction
    preds = model.predict(img)[0]
    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))

    return jsonify({
        "sign": labels[class_id],
        "confidence": round(confidence, 3)
    })



if __name__ == "__main__":
    app.run(debug=True)
