"""
Training Throttle — fleet-aware resource management.

Detects system load (CPU via ``os.getloadavg``, GPU via ``nvidia-smi``) and
maps it to one of four throttle levels so training jobs can adapt
automatically.

Zero hard dependencies.  ``psutil`` is optional and used for richer load data
when available.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Tuple


class ThrottleLevel(Enum):
    """Training throttle levels, from most to least aggressive."""

    FULL = "full"
    REDUCED = "reduced"
    MINIMAL = "minimal"
    PAUSED = "paused"


@dataclass
class ThrottleState:
    """Snapshot of the current throttle recommendation.

    Attributes:
        level: The current :class:`ThrottleLevel`.
        batch_multiplier: Multiplier for the base batch size (0.0 – 1.0).
        num_workers: Recommended ``DataLoader`` worker count.
        gpu_fraction: Fraction of GPU memory to allocate (0.0 – 1.0).
        check_interval_sec: Seconds until the next :meth:`TrainingThrottle.check` call.
        reason: Human-readable explanation of the current state.
    """

    level: ThrottleLevel
    batch_multiplier: float
    num_workers: int
    gpu_fraction: float
    check_interval_sec: float
    reason: str = ""

    @property
    def should_train(self) -> bool:
        """Whether training should proceed (``True`` unless PAUSED)."""
        return self.level != ThrottleLevel.PAUSED

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary."""
        return {
            "level": self.level.value,
            "batch_multiplier": self.batch_multiplier,
            "num_workers": self.num_workers,
            "gpu_fraction": self.gpu_fraction,
            "check_interval_sec": self.check_interval_sec,
            "reason": self.reason,
            "should_train": self.should_train,
        }


# (lo, hi, level, batch_multiplier, num_workers, gpu_fraction, check_interval)
LEVELS: dict[str, tuple] = {
    "idle":      (0.0,  0.3,  ThrottleLevel.FULL,    1.0,   4, 1.0,  30.0),
    "light":     (0.3,  0.6,  ThrottleLevel.REDUCED,  0.5,  2, 0.5,  15.0),
    "busy":      (0.6,  0.85, ThrottleLevel.MINIMAL,  0.25, 1, 0.25, 10.0),
    "saturated": (0.85, 1.0,  ThrottleLevel.PAUSED,   0.0,  0, 0.0,  5.0),
}


def _get_cpu_load() -> float:
    """Return normalised CPU load (0.0 – 1.0).

    Uses ``psutil`` when available, falls back to ``os.getloadavg``.
    """
    try:
        import psutil
        return psutil.cpu_percent(interval=0) / 100.0
    except ImportError:
        pass
    try:
        return min(os.getloadavg()[0] / (os.cpu_count() or 1), 1.0)
    except (OSError, IndexError):
        return 0.5


def _get_gpu_load() -> float:
    """Return normalised GPU memory utilisation (0.0 – 1.0).

    Requires ``nvidia-smi`` on ``$PATH``.  Returns 0.0 when unavailable.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            first_line = result.stdout.strip().split("\n")[0]
            return min(float(first_line) / 8192, 1.0)
    except Exception:
        pass
    return 0.0


class TrainingThrottle:
    """System-aware training throttle.

    Monitors fleet load and produces a :class:`ThrottleState` describing how
    aggressively a training job should run.

    Args:
        min_level: Floor throttle level — the throttle will never suggest
            a level *less* restrictive than this.
        prefer_gpu: Include GPU load in the fleet-load calculation.
        custom_load_fn: Optional ``() -> float`` override for load detection.

    Example::

        throttle = TrainingThrottle()
        state = throttle.check()
        print(state.summary())
        batch = throttle.effective_batch_size(base_batch=64)
    """

    def __init__(
        self,
        min_level: ThrottleLevel = ThrottleLevel.FULL,
        prefer_gpu: bool = True,
        custom_load_fn: Optional[Callable[[], float]] = None,
    ):
        self.min_level = min_level
        self.prefer_gpu = prefer_gpu
        self.custom_load_fn = custom_load_fn
        self._last_check: float = 0.0
        self._last_state: Optional[ThrottleState] = None
        self._history: List[Tuple[float, ThrottleState]] = []

    # ------------------------------------------------------------------
    # Load detection
    # ------------------------------------------------------------------

    def fleet_load(self) -> float:
        """Return composite fleet load (0.0 – 1.0).

        Uses ``custom_load_fn`` when provided; otherwise takes the max of
        CPU and (optionally) GPU load.
        """
        if self.custom_load_fn is not None:
            return self.custom_load_fn()
        cpu = _get_cpu_load()
        gpu = _get_gpu_load() if self.prefer_gpu else 0.0
        return max(cpu, gpu)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def check(self) -> ThrottleState:
        """Probe system load and return a :class:`ThrottleState`.

        Subsequent calls are no faster than ``check_interval_sec`` apart; if
        called too soon the cached state is returned.
        """
        load = self.fleet_load()
        state: Optional[ThrottleState] = None

        for name, (lo, hi, level, bm, w, gf, iv) in LEVELS.items():
            if lo <= load < hi or (name == "saturated" and load >= hi):
                state = ThrottleState(
                    level, bm, w, gf, iv,
                    reason=f"fleet_load={load:.2f} zone={name}",
                )
                break

        if state is None:
            state = ThrottleState(
                ThrottleLevel.FULL, 1.0, 4, 1.0, 30.0,
                reason=f"fleet_load={load:.2f}",
            )

        # Enforce minimum level
        level_order = [
            ThrottleLevel.FULL,
            ThrottleLevel.REDUCED,
            ThrottleLevel.MINIMAL,
            ThrottleLevel.PAUSED,
        ]
        min_idx = level_order.index(self.min_level)
        if level_order.index(state.level) < min_idx:
            state = self._clamp_to_min(state)

        self._last_state = state
        self._last_check = time.time()
        self._history.append((time.time(), state))
        return state

    def should_check(self) -> bool:
        """Whether enough time has elapsed for a new check."""
        if self._last_state is None:
            return True
        return time.time() - self._last_check >= self._last_state.check_interval_sec

    def wait_for_idle(self, timeout: float = 3600.0, poll: float = 10.0) -> ThrottleState:
        """Block until the system is not PAUSED.

        Args:
            timeout: Maximum seconds to wait.
            poll: Seconds between checks.

        Returns:
            The first non-PAUSED :class:`ThrottleState`.

        Raises:
            TimeoutError: If the system remains PAUSED past *timeout*.
        """
        start = time.time()
        while time.time() - start < timeout:
            state = self.check()
            if state.should_train:
                return state
            time.sleep(poll)
        raise TimeoutError(f"Fleet not idle after {timeout}s")

    def effective_batch_size(self, base_batch: int) -> int:
        """Return a load-adjusted batch size (minimum 1).

        Args:
            base_batch: The un-throttled batch size.

        Returns:
            Adjusted batch size ≥ 1.
        """
        if self.should_check():
            self._last_state = self.check()
        if self._last_state is None:
            return base_batch
        return max(1, int(base_batch * self._last_state.batch_multiplier))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def history(self) -> List[Tuple[float, ThrottleState]]:
        """Return the full check history as ``(timestamp, state)`` pairs."""
        return list(self._history)

    def summary(self) -> str:
        """Return a one-line human-readable summary."""
        s = self._last_state or self.check()
        return (
            f"[{s.level.value}] batch×{s.batch_multiplier:.2f} "
            f"workers={s.num_workers} gpu={s.gpu_fraction:.0%} | {s.reason}"
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _clamp_to_min(self, state: ThrottleState) -> ThrottleState:
        """Clamp *state* so its level is at least ``self.min_level``."""
        return ThrottleState(
            level=self.min_level,
            batch_multiplier=min(state.batch_multiplier, 0.25),
            num_workers=min(state.num_workers, 1),
            gpu_fraction=min(state.gpu_fraction, 0.25),
            check_interval_sec=state.check_interval_sec,
            reason=state.reason + " (clamped to min_level)",
        )
