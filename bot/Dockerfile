FROM python:3.11.11-slim

WORKDIR /bot

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

ENV TELEGRAM_BOT_TOKEN=
ENV API_URL=http://app:8000

CMD ["python", "main.py"]
