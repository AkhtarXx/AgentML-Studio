FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir \
    "fastapi>=0.110.0" \
    "uvicorn>=0.27.0" \
    "pydantic>=2.6.0" \
    "httpx>=0.27.0" \
    "numpy>=1.26"

COPY libs /app/libs
COPY services/__init__.py /app/services/__init__.py
COPY services/healthcare_harness /app/services/healthcare_harness

EXPOSE 8005

CMD ["uvicorn", "services.healthcare_harness.app:app", "--host", "0.0.0.0", "--port", "8005"]
