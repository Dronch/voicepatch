FROM ghcr.io/astral-sh/uv:0.13.14-python3.12-trixie-slim@sha256:ec365a157f39e482cbff2db6d2c1959e05ae253afcf06ee75fe9f18028b6dfc8

ENV PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --extra server --no-editable

COPY examples ./examples

RUN useradd --create-home --uid 10001 voicepatch
USER voicepatch

EXPOSE 8080

CMD ["python", "examples/local/server.py"]
