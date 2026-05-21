"""Tests for training_throttle.mesh and extended throttle tests."""

import pytest
from training_throttle.throttle import ThrottleLevel, ThrottleState, TrainingThrottle
from training_throttle.mesh import register_throttle


class TestThrottleStateExtended:
    def test_should_train_full(self):
        state = ThrottleState(
            level=ThrottleLevel.FULL,
            batch_multiplier=1.0,
            num_workers=4,
            gpu_fraction=1.0,
            check_interval_sec=30,
        )
        assert state.should_train is True

    def test_should_train_paused(self):
        state = ThrottleState(
            level=ThrottleLevel.PAUSED,
            batch_multiplier=0.0,
            num_workers=0,
            gpu_fraction=0.0,
            check_interval_sec=10,
        )
        assert state.should_train is False

    def test_to_dict(self):
        state = ThrottleState(
            level=ThrottleLevel.REDUCED,
            batch_multiplier=0.5,
            num_workers=2,
            gpu_fraction=0.5,
            check_interval_sec=15,
            reason="High CPU load",
        )
        d = state.to_dict()
        assert d["level"] == "reduced"
        assert d["batch_multiplier"] == 0.5
        assert d["reason"] == "High CPU load"


class TestTrainingThrottleExtended:
    def test_creation(self):
        throttle = TrainingThrottle()
        assert throttle is not None

    def test_check_returns_state(self):
        throttle = TrainingThrottle()
        state = throttle.check()
        assert isinstance(state, ThrottleState)
        assert isinstance(state.level, ThrottleLevel)


class TestMesh:
    def test_register_throttle(self):
        result = register_throttle()
        assert result["name"] == "training-throttle"
        assert "version" in result
        assert "factory" in result
