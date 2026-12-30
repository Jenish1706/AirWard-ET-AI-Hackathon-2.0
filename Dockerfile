FROM python:3.12-slim

WORKDIR /app

# LightGBM needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend /app/backend
COPY data /app/data

# The case log is the only thing the server writes.  It goes to /tmp, which is
# emptied with the container: mount a volume and point AIRWARD_CASES_DB at it to
# keep cases.
RUN useradd --create-home app
USER app

ENV PYTHONPATH=/app/backend PORT=8000 OMP_NUM_THREADS=1 AIRWARD_CASES_DB=/tmp/airward-cases.db
EXPOSE 8000

WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
