import argparse
import asyncio
import json
import statistics
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass
from typing import cast

import httpx
from examples.backends.external.llm.inference import DEFAULT_SYSTEM_PROMPT, SpeechTextSegmenter


@dataclass(frozen=True, slots=True)
class InferenceMeasurement:
    time_to_first_token_ms: float
    time_to_first_text_segment_ms: float
    duration_ms: float
    completion_tokens: int
    output_tokens_per_second: float


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure the local llama-server example")
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8081/v1/chat/completions",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    return parser.parse_args(argv)


async def _measure(client: httpx.AsyncClient, endpoint: str) -> InferenceMeasurement:
    started_ns = time.monotonic_ns()
    first_token_ns: int | None = None
    first_segment_ns: int | None = None
    completion_tokens: int | None = None
    output_tokens_per_second: float | None = None
    segmenter = SpeechTextSegmenter()
    async with client.stream(
        "POST",
        endpoint,
        json=_request(max_tokens=128),
    ) as response:
        response.raise_for_status()
        async for event in _events(response):
            content = _content(event)
            if content:
                if first_token_ns is None:
                    first_token_ns = time.monotonic_ns()
                if first_segment_ns is None and segmenter.push(content):
                    first_segment_ns = time.monotonic_ns()
            usage = event.get("usage")
            timings = event.get("timings")
            if isinstance(usage, dict):
                completion_tokens = _integer(usage.get("completion_tokens"))
            if isinstance(timings, dict):
                output_tokens_per_second = _number(timings.get("predicted_per_second"))
    finished_ns = time.monotonic_ns()
    if first_segment_ns is None and segmenter.flush():
        first_segment_ns = finished_ns
    if (
        first_token_ns is None
        or first_segment_ns is None
        or completion_tokens is None
        or output_tokens_per_second is None
    ):
        raise RuntimeError("llama-server stream did not include required timing data")
    return InferenceMeasurement(
        time_to_first_token_ms=(first_token_ns - started_ns) / 1_000_000,
        time_to_first_text_segment_ms=(first_segment_ns - started_ns) / 1_000_000,
        duration_ms=(finished_ns - started_ns) / 1_000_000,
        completion_tokens=completion_tokens,
        output_tokens_per_second=output_tokens_per_second,
    )


async def _measure_cancellation(client: httpx.AsyncClient, endpoint: str) -> float:
    request = client.build_request("POST", endpoint, json=_request(max_tokens=512))
    response = await client.send(request, stream=True)
    response.raise_for_status()
    async for event in _events(response):
        if not _content(event):
            continue
        started_ns = time.monotonic_ns()
        await response.aclose()
        return (time.monotonic_ns() - started_ns) / 1_000_000
    await response.aclose()
    raise RuntimeError("llama-server closed before producing a token")


async def _events(response: httpx.Response) -> AsyncIterator[dict[str, object]]:
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return
        value: object = json.loads(data)
        if not isinstance(value, dict):
            raise RuntimeError("llama-server returned a non-object event")
        yield cast(dict[str, object], value)


def _request(*, max_tokens: int) -> dict[str, object]:
    return {
        "model": "local",
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "In two short sentences, explain why the sky appears blue.",
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def _content(event: dict[str, object]) -> str | None:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return None
    content = delta.get("content")
    return content if isinstance(content, str) and content else None


def _integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RuntimeError("llama-server returned an invalid token count")
    return value


def _number(value: object) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise RuntimeError("llama-server returned an invalid timing value")
    return float(value)


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


async def _run(arguments: argparse.Namespace) -> None:
    if arguments.iterations <= 0 or arguments.warmups < 0:
        raise ValueError("iterations must be positive and warmups cannot be negative")
    async with httpx.AsyncClient(timeout=60.0) as client:
        for _ in range(arguments.warmups):
            await _measure(client, arguments.endpoint)
        measurements = [
            await _measure(client, arguments.endpoint) for _ in range(arguments.iterations)
        ]
        cancellation_ms = await _measure_cancellation(client, arguments.endpoint)
    first_token = [measurement.time_to_first_token_ms for measurement in measurements]
    first_segment = [measurement.time_to_first_text_segment_ms for measurement in measurements]
    report = {
        "iterations": arguments.iterations,
        "time_to_first_token_ms": {
            "median": statistics.median(first_token),
            "p95": _percentile(first_token, 0.95),
        },
        "time_to_first_text_segment_ms": {
            "median": statistics.median(first_segment),
            "p95": _percentile(first_segment, 0.95),
        },
        "output_tokens_per_second": statistics.median(
            measurement.output_tokens_per_second for measurement in measurements
        ),
        "cancellation_ms": cancellation_ms,
        "measurements": [asdict(measurement) for measurement in measurements],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> None:
    asyncio.run(_run(_arguments(argv)))


if __name__ == "__main__":
    main()
