"""Deterministic elapsed-time source; tests never wait in real time."""

from datetime import datetime, timedelta


class ManualClock:
    def __init__(self):
        self.wall = datetime.fromisoformat("2026-11-11T08:00:00+08:00")
        self.ticks = 0.0

    def now(self):
        return self.wall

    def monotonic(self):
        return self.ticks

    def advance(self, seconds):
        self.wall += timedelta(seconds=seconds)
        self.ticks += seconds
