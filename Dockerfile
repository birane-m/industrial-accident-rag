# Image de l'API. Les données et les index ne sont pas copiés dans l'image (plusieurs Go) :
# ils sont montés au lancement (voir docker-compose.yml). Ollama tourne en dehors du conteneur.
FROM python:3.12-slim

# uv, le gestionnaire de dépendances du projet, copié depuis son image officielle.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# 1. Dépendances seules : cette couche reste en cache tant que uv.lock ne change pas.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Code du projet et configuration.
COPY README.md config.yaml ./
COPY src ./src
RUN uv sync --locked --no-dev

EXPOSE 8000
CMD ["uvicorn", "accident_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
