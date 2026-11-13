FROM python:3.11-slim

WORKDIR /app

RUN pip install pipenv

COPY Pipfile Pipfile.lock ./
RUN pipenv install --system --deploy

COPY model.bin .
COPY predict.py .

EXPOSE 9696

CMD ["python", "predict.py"]