# ChurnGuard scoring API -- runtime image (training happens outside Docker).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY config ./config
COPY models ./models
COPY pyproject.toml ./

# Install the package (src layout) so `churnguard.api:app` resolves anywhere.
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["sh", "-c", "uvicorn churnguard.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
