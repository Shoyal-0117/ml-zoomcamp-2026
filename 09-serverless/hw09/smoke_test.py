"""
Local smoke test for lambda_function.handler
Run: python smoke_test.py
"""

import json
from lambda_function import handler

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"

# Test 1: direct event
print("── Test 1: direct event ─────────────────")
event = {"image_url": SAMPLE_URL}
response = handler(event, None)
print(f"  Status : {response['statusCode']}")
print(f"  Body   : {response['body']}")

# Test 2: API Gateway-style event
print("\n── Test 2: API Gateway event ────────────")
event_apigw = {"body": json.dumps({"image_url": SAMPLE_URL})}
response2 = handler(event_apigw, None)
print(f"  Status : {response2['statusCode']}")
print(f"  Body   : {response2['body']}")
