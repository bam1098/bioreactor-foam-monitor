FROM python:3.11-slim AS base

WORKDIR /app

# System deps for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bioreactor_foam_monitor/ bioreactor_foam_monitor/
COPY run_pipeline.py .

# Pre-train the model at image build time so the container is self-contained
RUN python -m bioreactor_foam_monitor.ml.train

CMD ["python", "run_pipeline.py", "--skip-train", "--frames", "200"]
