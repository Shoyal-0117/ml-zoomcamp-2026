FROM public.ecr.aws/lambda/python:3.13

# Copy dependencies file and install
COPY requirements-lambda.txt .
RUN pip install -r requirements-lambda.txt

# Copy model files (must stay together)
COPY hair_classifier_v1.onnx .
COPY hair_classifier_v1.onnx.data .

# Copy handler
COPY lambda_function.py .

CMD ["lambda_function.handler"]
