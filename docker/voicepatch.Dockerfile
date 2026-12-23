FROM ghcr.io/astral-sh/uv:0.13.14-python3.12-trixie-slim@sha256:ec365a157f39e482cbff2db6d2c1959e05ae253afcf06ee75fe9f18028b6dfc8 AS source

ENV PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

FROM source AS fake-dependencies

ARG VOICEPATCH_OPERATIONAL
RUN uv sync --locked --extra server ${VOICEPATCH_OPERATIONAL:+--extra postgres --extra otlp} --no-editable

FROM source AS real-dependencies

ARG VOICEPATCH_OPERATIONAL
RUN uv sync --locked --extra server --extra vad-silero --extra stt-sherpa --extra tts-sherpa ${VOICEPATCH_OPERATIONAL:+--extra postgres --extra otlp} --no-editable

FROM source AS llm-backend-dependencies

RUN uv sync --locked --group llm-example --no-editable

FROM llm-backend-dependencies AS llm-backend

COPY examples ./examples

RUN useradd --create-home --uid 10001 voicepatch
USER voicepatch

CMD ["python", "-m", "examples.backends.external.llm.backend", "ws://voicepatch:8080/v1/sessions", "--forever"]

FROM real-dependencies AS real-speech

COPY examples ./examples

RUN useradd --create-home --uid 10001 voicepatch
USER voicepatch

EXPOSE 8080

CMD ["python", "-m", "examples.local.server"]

FROM fake-dependencies AS runtime

COPY examples ./examples

RUN useradd --create-home --uid 10001 voicepatch
USER voicepatch

EXPOSE 8080

CMD ["python", "-m", "examples.local.server"]
