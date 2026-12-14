FROM ghcr.io/astral-sh/uv:0.13.14-python3.12-trixie-slim@sha256:ec365a157f39e482cbff2db6d2c1959e05ae253afcf06ee75fe9f18028b6dfc8

ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /site
COPY examples/browser ./

RUN useradd --create-home --uid 10001 browser
USER browser

EXPOSE 8000

CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0", "--directory", "/site"]
