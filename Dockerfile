# Sahayatri: your multi-agent travel companion.
FROM python:3.11-slim

LABEL org.opencontainers.image.title="Sahayatri" \
      org.opencontainers.image.description="Your multi-agent travel companion"

# uv/uvx: installs Python deps and launches the aviationstack MCP server (stdio).
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_TOOL_DIR=/opt/uv/tools \
    UV_TOOL_BIN_DIR=/usr/local/bin

WORKDIR /app

COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

# aviationstack-mcp requires Python >= 3.13. Install it at build time so uvx
# doesn't download an interpreter and the package on first request.
RUN uv tool install --python 3.13 aviationstack-mcp==1.8.1

COPY app ./app
COPY templates ./templates
COPY static ./static

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
