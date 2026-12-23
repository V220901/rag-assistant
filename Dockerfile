FROM python:3.12-slim

# system libraries needed by the OCR package
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV FASTEMBED_CACHE_PATH=/app/.cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# fetch the public documents and build the search index into the image
RUN python scripts/download_data.py && python src/rag/ingest.py

RUN useradd -m -u 1000 app && chown -R app /app
USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api:app --app-dir src/rag --host 0.0.0.0 --port ${PORT:-7860}"]
