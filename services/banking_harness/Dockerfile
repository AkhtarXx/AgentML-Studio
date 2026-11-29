FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY pyproject.toml /app/
RUN pip install --no-cache-dir fastapi uvicorn pydantic httpx

COPY libs /app/libs
COPY services/__init__.py /app/services/__init__.py
COPY services/banking_harness /app/services/banking_harness

EXPOSE 8001

CMD ["uvicorn", "services.banking_harness.app:app", "--host", "0.0.0.0", "--port", "8001"]
