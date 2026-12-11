FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ATU_LOG_FORMAT=json
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 app
USER app

# Pass credentials at run time, e.g. `docker run -e ANTHROPIC_API_KEY ... demo budget`
ENTRYPOINT ["atu"]
CMD ["--help"]
