"""Timer logic, decoupled from any GUI framework so it can be unit-tested."""

from __future__ import annotations

import time
from enum import Enum
from typing import Callable


class State(Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"


class Mode(Enum):
    COUNTDOWN = "countdown"
    STOPWATCH = "stopwatch"


class Timer:
    def __init__(
        self,
        mode: Mode = Mode.COUNTDOWN,
        duration_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._clock = clock
        self.mode = mode
        self.duration = max(0.0, float(duration_seconds))
        self.state = State.IDLE
        self._start_time: float | None = None
        self._accumulated = 0.0

    @property
    def elapsed(self) -> float:
        if self.state == State.RUNNING and self._start_time is not None:
            live = self._clock() - self._start_time
            total = self._accumulated + live
            if self.mode == Mode.COUNTDOWN:
                return min(total, self.duration)
            return total
        return self._accumulated

    @property
    def remaining(self) -> float:
        if self.mode != Mode.COUNTDOWN:
            return 0.0
        return max(0.0, self.duration - self.elapsed)

    @property
    def display_seconds(self) -> float:
        return self.remaining if self.mode == Mode.COUNTDOWN else self.elapsed

    def start(self) -> None:
        if self.state in (State.RUNNING, State.FINISHED):
            return
        if self.mode == Mode.COUNTDOWN and self.duration <= 0:
            return
        self._start_time = self._clock()
        self.state = State.RUNNING

    def pause(self) -> None:
        if self.state != State.RUNNING or self._start_time is None:
            return
        self._accumulated += self._clock() - self._start_time
        self._start_time = None
        self.state = State.PAUSED

    def reset(self) -> None:
        self._start_time = None
        self._accumulated = 0.0
        self.state = State.IDLE

    def set_duration(self, seconds: float) -> None:
        if self.state == State.RUNNING:
            return
        self.duration = max(0.0, float(seconds))
        if self.state == State.FINISHED:
            self.reset()

    def set_mode(self, mode: Mode) -> None:
        if self.state == State.RUNNING:
            return
        if mode == self.mode:
            return
        self.mode = mode
        self.reset()

    def tick(self) -> bool:
        """Advance the state machine. Returns True iff a countdown just finished."""
        if self.state != State.RUNNING or self.mode != Mode.COUNTDOWN:
            return False
        if self._start_time is None:
            return False
        live = self._clock() - self._start_time
        if self._accumulated + live >= self.duration:
            self._accumulated = self.duration
            self._start_time = None
            self.state = State.FINISHED
            return True
        return False


def format_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS.t (always two-digit fields, one tenth)."""
    total = max(0.0, float(seconds))
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    secs = int(total % 60)
    tenths = int((total * 10) % 10)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{tenths}"


def parse_time(text: str) -> float:
    """Parse 'SS', 'MM:SS', or 'HH:MM:SS' into seconds."""
    s = text.strip()
    if not s:
        raise ValueError("empty time string")
    parts = s.split(":")
    if len(parts) > 3:
        raise ValueError(f"too many fields in {text!r}")
    nums: list[int] = []
    for p in parts:
        p = p.strip()
        if not p.isdigit():
            raise ValueError(f"non-digit field in {text!r}")
        nums.append(int(p))
    if len(nums) == 1:
        return float(nums[0])
    if len(nums) == 2:
        if nums[1] >= 60:
            raise ValueError(f"seconds field out of range in {text!r}")
        return float(nums[0] * 60 + nums[1])
    if nums[1] >= 60 or nums[2] >= 60:
        raise ValueError(f"minutes/seconds field out of range in {text!r}")
    return float(nums[0] * 3600 + nums[1] * 60 + nums[2])
