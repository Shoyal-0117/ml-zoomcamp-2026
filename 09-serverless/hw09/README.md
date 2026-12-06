# Homework 9: Serverless Deep Learning — ML Zoomcamp 2026

## Overview

This homework packages a hair classifier (ONNX) behind an AWS Lambda-compatible handler and runs it locally in a Lambda container.

**Task:** Classify whether a person's hair is `straight` or `curly` using a pre-trained ONNX model served via AWS Lambda + Docker.

---

## Project Structure

```
hw09/
├── hair_classifier_v1.onnx         # ONNX model (external weights)
├── hair_classifier_v1.onnx.data    # ONNX external data file
├── sample.jpeg                     # Reference test image (1024x1024 RGB)
├── lambda_function.py              # Lambda handler
├── Dockerfile                      # Lambda-compatible container
├── requirements-lambda.txt         # Container dependencies
├── smoke_test.py                   # Local handler test (no Docker)
└── hw09_solutions.py               # Q1–Q4 inference script
```

---

## Setup

### Download Assets

```powershell
$PREFIX = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"
curl.exe -fL -o hair_classifier_v1.onnx.data "$PREFIX/hair_classifier_v1.onnx.data"
curl.exe -fL -o hair_classifier_v1.onnx "$PREFIX/hair_classifier_v1.onnx"
curl.exe -fL -o sample.jpeg "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
```

### Install Local Dependencies

```bash
pip install onnxruntime Pillow numpy
```

---

## Image Preprocessing

```python
def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
             np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]
```

- Resize: `200x200` with **bilinear** interpolation
- Normalize: ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- Output shape: `(1, 3, 200, 200)` float32

---

## Run Inference Locally

```bash
python hw09_solutions.py
```

---

## Lambda Handler

The handler accepts both direct and API Gateway-style events:

```json
{ "image_url": "https://..." }
```

Returns:

```json
{ "straight_probability": 0.728, "straight": true }
```

### Local Smoke Test (no Docker)

```bash
python smoke_test.py
```

---

## Docker

### Build

```bash
docker build -t mlzoomcamp-2026-serverless .
```

### Run

```bash
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```

### Invoke (PowerShell)

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -ContentType "application/json" `
  -Body '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

### Invoke (curl)

```bash
curl -s -X POST "http://localhost:9000/2015-03-31/functions/function/invocations" \
  -H "Content-Type: application/json" \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

---

## Homework Answers

| Question | Answer |
|----------|--------|
| Q1 — ONNX output node name | `output` |
| Q2 — Target image size | `200x200` |
| Q3 — `tensor[0,0,0,0]` (first R-channel value) | `-1.056` |
| Q4 — ONNX inference output probability | `0.728` |
| Q5 — Lambda base image | `public.ecr.aws/lambda/python:3.13` |
| Q6 — Container inference probability | `0.728` |

---

## Dependencies

| Package | Version |
|---------|---------|
| onnxruntime | 1.20.1 |
| Pillow | 10.4.0 |
| numpy | 2.1.0 |

> Note: `numpy==2.1.0` is used in the container (instead of 1.26.4) because NumPy 1.26.x has no pre-built wheel for Python 3.13.
