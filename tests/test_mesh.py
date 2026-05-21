"""Tests for mesh.py plugin registration."""

from training_throttle.mesh import register_throttle


class TestRegisterThrottle:
    def test_returns_dict(self):
        result = register_throttle()
        assert isinstance(result, dict)

    def test_has_required_keys(self):
        result = register_throttle()
        assert "name" in result
        assert "version" in result
        assert "factory" in result

    def test_name(self):
        result = register_throttle()
        assert result["name"] == "training-throttle"

    def test_factory_is_training_throttle(self):
        from training_throttle import TrainingThrottle
        result = register_throttle()
        assert result["factory"] is TrainingThrottle

    def test_version_is_string(self):
        result = register_throttle()
        assert isinstance(result["version"], str)
        assert len(result["version"]) > 0
