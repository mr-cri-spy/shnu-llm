# CPU inference image for SHNU-LLM (research model, not an assistant).
# Contains NO weights: mount a hash-verified run bundle at /bundle (read-only).
#   docker build -t shnu-llm:cpu .
#   docker run --rm -p 8000:8000 -v /path/to/bundle:/bundle:ro shnu-llm:cpu \
#       --label "v0.2.0 (owner bundle)"
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1" \
 && pip install . \
 && useradd --create-home --uid 10001 shnu

USER shnu
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"

ENTRYPOINT ["shnu", "serve", "--bundle", "/bundle", "--config", "/app/configs/v0.2.json", "--host", "0.0.0.0"]
