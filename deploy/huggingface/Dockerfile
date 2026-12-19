FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch first to keep image lean
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 \
    torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 -r requirements-api.txt \
    && python -m spacy download en_core_web_sm

# Pre-download SBERT all-MiniLM-L6-v2 into user cache
RUN mkdir -p /home/user/.cache/huggingface /app/monitoring/reports \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2', device='cpu')"

COPY src/ ./src/
COPY data/jobs_synthetic.json ./data/jobs_synthetic.json
COPY models/ ./models/

RUN chown -R user:user /app /home/user/.cache

USER user

EXPOSE 7860

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
