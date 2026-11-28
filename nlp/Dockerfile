FROM python:3.11.11-slim

WORKDIR /workspace

COPY nlp/requirements.txt ./nlp/requirements.txt
RUN pip install --no-cache-dir -r nlp/requirements.txt

COPY app ./app
COPY nlp ./nlp

ENV PYTHONUNBUFFERED=1
CMD ["python", "nlp/train_and_eval.py"]
