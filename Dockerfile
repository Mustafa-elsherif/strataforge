FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 app
COPY strataforge ./strataforge
COPY scripts ./scripts
RUN python -m scripts.acquire_data
USER app
EXPOSE 8000
CMD ["sh","-c","exec uvicorn strataforge.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
