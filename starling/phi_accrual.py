"""phi-accrual failure detector (Hayashibara, Defago, Yared & Katayama, SRDS
2004) - the adaptive upgrade path the fixed heartbeat timeout names as its
honest baseline. Instead of a single timeout, each unit's own heartbeat
inter-arrival history is fit to a distribution; the suspicion level phi(t)
rises continuously with how surprising the current silence is given that
unit's normal jitter, so a chronically jittery unit isn't flagged on noise
and a metronomic one is caught fast. Same detector used by Cassandra/Akka.
"""
from __future__ import annotations

import math
from collections import deque


class PhiAccrualDetector:
    def __init__(self, threshold: float = 8.0, max_sample_size: int = 200,
                 min_std_deviation: float = 0.2, acceptable_pause: float = 0.0,
                 first_interval_estimate: float = 0.4):
        self.threshold = threshold
        self.min_std_deviation = min_std_deviation
        self.acceptable_pause = acceptable_pause
        self._intervals = deque([first_interval_estimate], maxlen=max_sample_size)
        self._last_ts = None

    def heartbeat(self, now: float) -> None:
        if self._last_ts is not None:
            self._intervals.append(max(1e-6, now - self._last_ts))
        self._last_ts = now

    def _mean_std(self) -> tuple[float, float]:
        n = len(self._intervals)
        mean = sum(self._intervals) / n
        if n < 2:
            return mean, self.min_std_deviation
        variance = sum((x - mean) ** 2 for x in self._intervals) / n
        return mean, max(math.sqrt(variance), self.min_std_deviation)

    def phi(self, now: float) -> float:
        """Suspicion level: 0 when silence is unremarkable, climbing without
        bound the longer the unit stays quiet past what its own history predicts."""
        if self._last_ts is None:
            return 0.0
        elapsed = max(0.0, now - self._last_ts - self.acceptable_pause)
        mean, std = self._mean_std()
        y = (elapsed - mean) / std
        p_later = 0.5 * math.erfc(y / math.sqrt(2))  # P(next heartbeat still later than now)
        return -math.log10(max(p_later, 1e-15))

    def is_suspect(self, now: float) -> bool:
        return self.phi(now) >= self.threshold
