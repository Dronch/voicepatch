import asyncio

import pytest

from voicepatch.runtime.control_queue import (
    BoundedControlQueue,
    ControlQueueClosed,
    ControlQueueEmpty,
    ControlQueueFull,
)


def test_control_queue_reports_overflow_without_dropping_existing_item() -> None:
    queue = BoundedControlQueue[str](capacity=1)
    queue.put_nowait("first")

    with pytest.raises(ControlQueueFull):
        queue.put_nowait("second")

    assert queue.get_nowait() == "first"
    with pytest.raises(ControlQueueEmpty):
        queue.get_nowait()


@pytest.mark.asyncio
async def test_control_queue_close_wakes_blocked_producer() -> None:
    producer_queue = BoundedControlQueue[str](capacity=1)
    producer_queue.put_nowait("existing")
    producer = asyncio.create_task(producer_queue.put("blocked"))
    await asyncio.sleep(0)

    producer_queue.close()
    retained = await producer_queue.get()
    with pytest.raises(ControlQueueClosed):
        await producer
    with pytest.raises(ControlQueueClosed):
        await producer_queue.get()

    assert retained == "existing"


@pytest.mark.asyncio
async def test_control_queue_close_wakes_blocked_consumer() -> None:
    consumer_queue = BoundedControlQueue[str](capacity=1)
    consumer = asyncio.create_task(consumer_queue.get())
    await asyncio.sleep(0)

    consumer_queue.close()
    with pytest.raises(ControlQueueClosed):
        await consumer


@pytest.mark.asyncio
async def test_cancelled_awakened_producer_hands_capacity_to_next_producer() -> None:
    queue = BoundedControlQueue[str](capacity=1)
    queue.put_nowait("existing")
    first = asyncio.create_task(queue.put("cancelled"))
    second = asyncio.create_task(queue.put("retained"))
    await asyncio.sleep(0)

    existing = queue.get_nowait()
    first.cancel()
    await second
    retained = queue.get_nowait()

    with pytest.raises(asyncio.CancelledError):
        await first

    assert existing == "existing"
    assert retained == "retained"
