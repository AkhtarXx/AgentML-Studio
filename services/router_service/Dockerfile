FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY libs/ ./libs/
COPY services/ ./services/

RUN pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["uvicorn", "services.router_service.app:app", "--host", "0.0.0.0", "--port", "8000"]
