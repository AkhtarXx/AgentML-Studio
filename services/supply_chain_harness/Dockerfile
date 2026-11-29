FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY pyproject.toml /app/pyproject.toml
COPY libs /app/libs
COPY services/__init__.py /app/services/__init__.py
COPY services/supply_chain_harness /app/services/supply_chain_harness

RUN pip install --no-cache-dir fastapi uvicorn pydantic httpx

EXPOSE 8006

CMD ["uvicorn", "services.supply_chain_harness.app:app", "--host", "0.0.0.0", "--port", "8006"]
