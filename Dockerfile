# DeeNexus Playbook Assistant API.
# Build after creating index/ (python -m playbook_assistant.cli build-index --out index).
FROM python:3.11-slim

RUN useradd -m -u 1000 app
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[gemini,claude,serve]"

COPY index ./index

ENV INDEX_DIR=/app/index \
    PORT=7860 \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 7860

CMD ["sh", "-c", "uvicorn --factory playbook_assistant.api:create_app_from_env --host 0.0.0.0 --port ${PORT}"]
