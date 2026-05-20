"""Tests for training-throttle."""

import time
import pytest
from training_throttle import ThrottleLevel, ThrottleState, TrainingThrottle, LEVELS


# ---------------------------------------------------------------------------
# ThrottleLevel
# ---------------------------------------------------------------------------

class TestThrottleLevel:
    def test_all_levels_exist(self):
        assert set(ThrottleLevel) == {
            ThrottleLevel.FULL, ThrottleLevel.REDUCED,
            ThrottleLevel.MINIMAL, ThrottleLevel.PAUSED,
        }

    def test_level_values(self):
        assert ThrottleLevel.FULL.value == "full"
        assert ThrottleLevel.PAUSED.value == "paused"

    def test_level_ordering(self):
        levels = list(ThrottleLevel)
        assert levels[0] == ThrottleLevel.FULL
        assert levels[-1] == ThrottleLevel.PAUSED


# ---------------------------------------------------------------------------
# ThrottleState
# ---------------------------------------------------------------------------

class TestThrottleState:
    def test_should_train_true_for_full(self):
        s = ThrottleState(ThrottleLevel.FULL, 1.0, 4, 1.0, 30.0)
        assert s.should_train is True

    def test_should_train_false_for_paused(self):
        s = ThrottleState(ThrottleLevel.PAUSED, 0.0, 0, 0.0, 5.0)
        assert s.should_train is False

    def test_should_train_true_for_reduced(self):
        s = ThrottleState(ThrottleLevel.REDUCED, 0.5, 2, 0.5, 15.0)
        assert s.should_train is True

    def test_to_dict_keys(self):
        s = ThrottleState(ThrottleLevel.FULL, 1.0, 4, 1.0, 30.0, "test")
        d = s.to_dict()
        assert set(d) == {"level", "batch_multiplier", "num_workers", "gpu_fraction",
                          "check_interval_sec", "reason", "should_train"}

    def test_to_dict_values(self):
        s = ThrottleState(ThrottleLevel.REDUCED, 0.5, 2, 0.5, 15.0, "hello")
        d = s.to_dict()
        assert d["level"] == "reduced"
        assert d["batch_multiplier"] == 0.5
        assert d["should_train"] is True


# ---------------------------------------------------------------------------
# TrainingThrottle — zone mapping
# ---------------------------------------------------------------------------

class TestZoneMapping:
    def test_idle_zone(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.1)
        s = t.check()
        assert s.level == ThrottleLevel.FULL
        assert s.batch_multiplier == 1.0

    def test_light_zone(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.4)
        s = t.check()
        assert s.level == ThrottleLevel.REDUCED
        assert s.batch_multiplier == 0.5

    def test_busy_zone(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.7)
        s = t.check()
        assert s.level == ThrottleLevel.MINIMAL
        assert s.num_workers == 1

    def test_saturated_zone(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.9)
        s = t.check()
        assert s.level == ThrottleLevel.PAUSED
        assert s.batch_multiplier == 0.0

    def test_exact_boundary_idle_light(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.3)
        s = t.check()
        assert s.level == ThrottleLevel.REDUCED

    def test_exact_boundary_light_busy(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.6)
        s = t.check()
        assert s.level == ThrottleLevel.MINIMAL

    def test_load_at_100(self):
        t = TrainingThrottle(custom_load_fn=lambda: 1.0)
        s = t.check()
        assert s.level == ThrottleLevel.PAUSED

    def test_load_at_zero(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.0)
        s = t.check()
        assert s.level == ThrottleLevel.FULL


# ---------------------------------------------------------------------------
# min_level clamping
# ---------------------------------------------------------------------------

class TestMinLevel:
    def test_clamp_reduced(self):
        t = TrainingThrottle(min_level=ThrottleLevel.REDUCED, custom_load_fn=lambda: 0.1)
        s = t.check()
        assert s.level == ThrottleLevel.REDUCED
        assert s.batch_multiplier <= 0.25

    def test_clamp_minimal(self):
        t = TrainingThrottle(min_level=ThrottleLevel.MINIMAL, custom_load_fn=lambda: 0.1)
        s = t.check()
        assert s.level == ThrottleLevel.MINIMAL

    def test_clamp_paused_stays_paused(self):
        t = TrainingThrottle(min_level=ThrottleLevel.PAUSED, custom_load_fn=lambda: 0.95)
        s = t.check()
        assert s.level == ThrottleLevel.PAUSED

    def test_no_clamp_when_saturated_above_min(self):
        t = TrainingThrottle(min_level=ThrottleLevel.REDUCED, custom_load_fn=lambda: 0.9)
        s = t.check()
        assert s.level == ThrottleLevel.PAUSED


# ---------------------------------------------------------------------------
# effective_batch_size
# ---------------------------------------------------------------------------

class TestEffectiveBatchSize:
    def test_full_load(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.1)
        assert t.effective_batch_size(64) == 64

    def test_reduced_load(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.4)
        assert t.effective_batch_size(64) == 32

    def test_paused_returns_one(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.95)
        assert t.effective_batch_size(64) == 1

    def test_minimum_is_one(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.95)
        assert t.effective_batch_size(0) == 1


# ---------------------------------------------------------------------------
# should_check / history / summary
# ---------------------------------------------------------------------------

class TestIntrospection:
    def test_should_check_initially_true(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.5)
        assert t.should_check() is True

    def test_history_records(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.5)
        t.check()
        t.check()
        assert len(t.history()) == 2

    def test_history_tuples(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.5)
        t.check()
        ts, state = t.history()[0]
        assert isinstance(ts, float)
        assert isinstance(state, ThrottleState)

    def test_summary_format(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.1)
        s = t.summary()
        assert "full" in s
        assert "batch" in s

    def test_summary_without_prior_check(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.1)
        s = t.summary()  # auto-checks
        assert "full" in s


# ---------------------------------------------------------------------------
# wait_for_idle
# ---------------------------------------------------------------------------

class TestWaitForIdle:
    def test_immediate_idle(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.1)
        s = t.wait_for_idle(timeout=1.0, poll=0.01)
        assert s.should_train is True

    def test_timeout_raises(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.95)
        with pytest.raises(TimeoutError):
            t.wait_for_idle(timeout=0.05, poll=0.01)


# ---------------------------------------------------------------------------
# prefer_gpu flag
# ---------------------------------------------------------------------------

class TestPreferGpu:
    def test_gpu_skipped(self):
        t = TrainingThrottle(prefer_gpu=False, custom_load_fn=lambda: 0.5)
        # Just ensuring no crash — custom_load_fn overrides anyway
        s = t.check()
        assert s.level == ThrottleLevel.REDUCED


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_negative_load_clamped(self):
        # Custom fn returning negative — should fall through to FULL
        t = TrainingThrottle(custom_load_fn=lambda: -0.5)
        s = t.check()
        assert s.level == ThrottleLevel.FULL

    def test_very_high_load(self):
        t = TrainingThrottle(custom_load_fn=lambda: 5.0)
        s = t.check()
        assert s.level == ThrottleLevel.PAUSED

    def test_serialization_roundtrip(self):
        t = TrainingThrottle(custom_load_fn=lambda: 0.5)
        s = t.check()
        d = s.to_dict()
        assert d["level"] == s.level.value
        assert d["batch_multiplier"] == s.batch_multiplier
