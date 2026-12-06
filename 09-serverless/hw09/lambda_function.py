"""
ML Zoomcamp 2026 — Homework 9
Lambda handler for hair classifier (ONNX)
"""

import json
from io import BytesIO
from urllib import request

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = "hair_classifier_v1.onnx"

# Load model once at cold start
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
             np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]


def predict(image_url):
    image = download_image(image_url)
    tensor = prepare_image(image)
    output = session.run(["output"], {"input": tensor})[0]
    prob = float(output.flat[0])
    return {
        "straight_probability": round(prob, 3),
        "straight": prob >= 0.5,
    }


def handler(event, context):
    # Support both direct event and API Gateway-style event
    if "body" in event:
        body = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
    else:
        body = event

    image_url = body["image_url"]
    result = predict(image_url)

    return {
        "statusCode": 200,
        "body": json.dumps(result),
    }
