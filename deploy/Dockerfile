# The API and the checker (one image, two commands). Build from the repository root:
#   docker build -f deploy/Dockerfile -t source-only-qa:0.1.1 .
# The model is not in this image. It runs on the host's graphics card (serve/model_server.py).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY deploy/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY qa.py .
COPY serve/__init__.py serve/answer.py serve/gateway.py serve/canary.py serve/canary.jsonl serve/

# Run as an ordinary user. Nothing is written to disk.
RUN useradd --uid 10001 --no-create-home qa
USER 10001
EXPOSE 8080
CMD ["uvicorn", "serve.gateway:from_env", "--factory", "--host", "0.0.0.0", "--port", "8080", "--log-level", "warning"]
