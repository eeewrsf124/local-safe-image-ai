FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TOKENIZERS_PARALLELISM=false \
    TRANSFORMERS_NO_ADVISORY_WARNINGS=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libglib2.0-0 libgomp1 \
       fonts-noto-cjk fonts-nanum \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY app.py /app/app.py

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/outputs /home/appuser/.cache/huggingface /home/appuser/.claude-code-image \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

EXPOSE 7860

CMD ["python", "app.py"]
