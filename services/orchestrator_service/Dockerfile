FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY libs/ ./libs/
COPY services/ ./services/

RUN pip install --no-cache-dir -e .

EXPOSE 8080

CMD ["uvicorn", "services.orchestrator_service.app:app", "--host", "0.0.0.0", "--port", "8080"]
