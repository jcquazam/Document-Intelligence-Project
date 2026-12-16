# Cloud Run runs linux/amd64. When building on an ARM Mac, pass
# --platform linux/amd64.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# .dockerignore is an allowlist: only application code, the Streamlit config and
# the synthetic samples reach the image.
COPY . ./

# Code stays owned by root, so the runtime user can read but not change it.
RUN chmod -R a+rX /app \
    && useradd --create-home --uid 10001 appuser
USER 10001

ENV PORT=8080
EXPOSE 8080

# Flags override .streamlit/config.toml, which keeps local runs on localhost.
# exec makes Streamlit PID 1 so it receives Cloud Run's SIGTERM.
CMD ["sh", "-c", "exec streamlit run app.py --server.port=\"${PORT:-8080}\" --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
