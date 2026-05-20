"""SuperInstance plugin registration for training-throttle."""


def register_throttle() -> dict:
    """Return plugin metadata for the superinstance plugin registry.

    Returns:
        A dict with the plugin name, version, and factory.
    """
    from .throttle import TrainingThrottle
    from . import __version__

    return {
        "name": "training-throttle",
        "version": __version__,
        "factory": TrainingThrottle,
    }
