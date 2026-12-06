"""
ML Zoomcamp 2026 — Homework 9: Serverless Deep Learning
Answers for Q1, Q2, Q3, Q4
Run: python hw09_solutions.py
Requires: onnxruntime, Pillow, numpy
         + hair_classifier_v1.onnx and hair_classifier_v1.onnx.data in same directory
"""

from io import BytesIO
from urllib import request

import numpy as np
import onnxruntime as ort
from PIL import Image

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
MODEL_PATH = "hair_classifier_v1.onnx"


# ── Preprocessing ──────────────────────────────────────────────────────────────

def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
             np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]  # shape: (1, 3, 200, 200)


# ── Q1: ONNX Graph ─────────────────────────────────────────────────────────────

def q1_output_node_name():
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    inputs  = [i.name for i in session.get_inputs()]
    outputs = [o.name for o in session.get_outputs()]
    print("── Q1 ──────────────────────────────")
    print(f"  Input node(s) : {inputs}")
    print(f"  Output node(s): {outputs}")
    print(f"  → Answer: '{outputs[0]}'")
    return session


# ── Q2: Target Size ────────────────────────────────────────────────────────────

def q2_target_size():
    print("\n── Q2 ──────────────────────────────")
    print("  → Answer: 200x200")


# ── Q3: First R-channel value ──────────────────────────────────────────────────

def q3_first_pixel(tensor):
    val = float(tensor[0, 0, 0, 0])
    print("\n── Q3 ──────────────────────────────")
    print(f"  tensor[0, 0, 0, 0] = {val}")
    print(f"  → Answer (3 dp): {round(val, 3)}")


# ── Q4: ONNX Inference ─────────────────────────────────────────────────────────

def q4_inference(session, tensor):
    output = session.run(["output"], {"input": tensor})[0]
    prob = float(output)
    print("\n── Q4 ──────────────────────────────")
    print(f"  Raw output: {prob}")
    print(f"  → Answer (3 dp): {round(prob, 3)}")
    print(f"  Prediction: {'straight' if prob >= 0.5 else 'curly'}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Downloading sample image...")
    image = download_image(SAMPLE_URL)
    tensor = prepare_image(image)

    session = q1_output_node_name()
    q2_target_size()
    q3_first_pixel(tensor)
    q4_inference(session, tensor)

    print("\n── Q5 ──────────────────────────────")
    print("  → Answer: public.ecr.aws/lambda/python:3.13")
    print("\n── Q6 ──────────────────────────────")
    print("  → Same value as Q4 (invoke Docker container to confirm)")
    print("\nDone. Run Docker steps separately in terminal for Q6.")
