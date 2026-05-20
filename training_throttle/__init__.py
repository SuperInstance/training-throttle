"""
training-throttle — system-aware training throttle with 4 load levels.
"""

from .throttle import ThrottleLevel, ThrottleState, TrainingThrottle, LEVELS

__all__ = [
    "ThrottleLevel",
    "ThrottleState",
    "TrainingThrottle",
    "LEVELS",
]
__version__ = "0.1.0"
