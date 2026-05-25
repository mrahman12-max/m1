"""Unit tests for timer core logic."""

from __future__ import annotations

import pytest

from timer_app.core import Mode, State, Timer, format_time, parse_time


class FakeClock:
    """Deterministic clock for testing time-based behavior."""

    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# ---- Timer state ----

def test_initial_state():
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60)
    assert t.state == State.IDLE
    assert t.elapsed == 0.0
    assert t.remaining == 60.0
    assert t.display_seconds == 60.0


def test_start_transitions_to_running():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    assert t.state == State.RUNNING
    c.advance(10)
    assert t.elapsed == 10.0
    assert t.remaining == 50.0


def test_pause_preserves_elapsed_time():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    c.advance(10)
    t.pause()
    assert t.state == State.PAUSED
    c.advance(100)  # idle time should not count
    assert t.elapsed == 10.0
    t.start()
    c.advance(5)
    assert t.elapsed == 15.0


def test_pause_when_not_running_is_noop():
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60)
    t.pause()  # was idle
    assert t.state == State.IDLE


def test_reset_clears_everything():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    c.advance(30)
    t.reset()
    assert t.state == State.IDLE
    assert t.elapsed == 0.0
    assert t.remaining == 60.0


def test_reset_works_from_any_state():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    # from running
    t.start()
    c.advance(3)
    t.reset()
    assert t.state == State.IDLE
    # from paused
    t.start()
    c.advance(2)
    t.pause()
    t.reset()
    assert t.state == State.IDLE
    # from finished
    t.start()
    c.advance(20)
    t.tick()
    assert t.state == State.FINISHED
    t.reset()
    assert t.state == State.IDLE


# ---- Countdown finish ----

def test_tick_finishes_countdown_at_zero():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    t.start()
    c.advance(5)
    assert t.tick() is False
    assert t.state == State.RUNNING
    c.advance(6)
    assert t.tick() is True
    assert t.state == State.FINISHED
    assert t.remaining == 0.0


def test_finish_clamps_elapsed_to_duration():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    t.start()
    c.advance(100)
    t.tick()
    assert t.elapsed == 10.0
    assert t.remaining == 0.0


def test_tick_only_finishes_once():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    t.start()
    c.advance(20)
    assert t.tick() is True
    assert t.tick() is False  # already finished, no edge


def test_finished_cannot_be_started_again_directly():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    t.start()
    c.advance(20)
    t.tick()
    t.start()  # should not restart from finished
    assert t.state == State.FINISHED


def test_elapsed_is_clamped_to_duration_while_running():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    t.start()
    c.advance(50)
    # tick hasn't been called yet, but display should not exceed duration
    assert t.elapsed == 10.0
    assert t.remaining == 0.0
    assert t.display_seconds == 0.0


# ---- Stopwatch ----

def test_stopwatch_counts_up():
    c = FakeClock()
    t = Timer(mode=Mode.STOPWATCH, clock=c)
    t.start()
    c.advance(42.5)
    assert t.elapsed == 42.5
    assert t.display_seconds == 42.5


def test_stopwatch_never_finishes():
    c = FakeClock()
    t = Timer(mode=Mode.STOPWATCH, clock=c)
    t.start()
    c.advance(1_000_000)
    assert t.tick() is False
    assert t.state == State.RUNNING


def test_stopwatch_pause_resume():
    c = FakeClock()
    t = Timer(mode=Mode.STOPWATCH, clock=c)
    t.start()
    c.advance(10)
    t.pause()
    c.advance(50)
    t.start()
    c.advance(5)
    assert t.elapsed == 15.0


# ---- Guards ----

def test_cannot_start_zero_countdown():
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=0)
    t.start()
    assert t.state == State.IDLE


def test_set_duration_while_running_ignored():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    t.set_duration(120)
    assert t.duration == 60


def test_set_duration_from_finished_resets():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=10, clock=c)
    t.start()
    c.advance(20)
    t.tick()
    assert t.state == State.FINISHED
    t.set_duration(30)
    assert t.state == State.IDLE
    assert t.duration == 30


def test_double_start_is_idempotent():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    c.advance(5)
    t.start()  # should not reset progress
    assert t.elapsed == 5.0


def test_set_mode_while_running_ignored():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    t.set_mode(Mode.STOPWATCH)
    assert t.mode == Mode.COUNTDOWN


def test_set_mode_resets_progress():
    c = FakeClock()
    t = Timer(mode=Mode.COUNTDOWN, duration_seconds=60, clock=c)
    t.start()
    c.advance(20)
    t.pause()
    t.set_mode(Mode.STOPWATCH)
    assert t.mode == Mode.STOPWATCH
    assert t.elapsed == 0.0


# ---- Formatting ----

def test_format_time_basic():
    assert format_time(0) == "00:00:00.0"
    assert format_time(5) == "00:00:05.0"
    assert format_time(59.5) == "00:00:59.5"
    assert format_time(60) == "00:01:00.0"
    assert format_time(3661.7) == "01:01:01.7"


def test_format_time_negative_clamped():
    assert format_time(-5) == "00:00:00.0"


def test_format_time_large_values():
    assert format_time(36000) == "10:00:00.0"
    assert format_time(99 * 3600 + 59 * 60 + 59) == "99:59:59.0"


# ---- Parsing ----

def test_parse_time_seconds_only():
    assert parse_time("30") == 30.0
    assert parse_time("  10  ") == 10.0
    assert parse_time("0") == 0.0


def test_parse_time_mm_ss():
    assert parse_time("1:30") == 90.0
    assert parse_time("05:00") == 300.0
    assert parse_time("10:00") == 600.0


def test_parse_time_hh_mm_ss():
    assert parse_time("1:01:30") == 3690.0
    assert parse_time("00:00:00") == 0.0
    assert parse_time("99:59:59") == 99 * 3600 + 59 * 60 + 59


@pytest.mark.parametrize(
    "bad", ["", "   ", "abc", "1:2:3:4", "1.5", "-5", "1:60", "1:00:60", ":30", "10:"]
)
def test_parse_time_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_time(bad)
