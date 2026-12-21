from benchmarks.llm.conversation_eval import _playout_stalls
from examples.backends.external.wire import JsonObject


def test_eval_distinguishes_mid_reply_stall_from_new_reply_and_break() -> None:
    timeline: list[JsonObject] = [
        {"type": "playback.underrun", "at_ms": 180},
        {"type": "audio.arrived", "at_ms": 340, "previous_frame_ms": 120, "gap_ms": 220},
        {"type": "generation.outcome", "at_ms": 580},
        {"type": "playback.underrun", "at_ms": 640},
        {"type": "fixture.started", "at_ms": 800},
        {"type": "audio.arrived", "at_ms": 1300, "previous_frame_ms": 575, "gap_ms": 725},
        {"type": "playback.underrun", "at_ms": 1600},
        {"type": "playback.break", "at_ms": 1610},
        {"type": "audio.arrived", "at_ms": 2400, "previous_frame_ms": 1550, "gap_ms": 850},
    ]

    stalls = _playout_stalls(timeline)

    assert stalls == [{"underrun_at_ms": 180, "resumed_at_ms": 340, "frame_gap_ms": 220}]
