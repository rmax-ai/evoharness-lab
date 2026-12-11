"""Domain error types shared across application boundaries."""


class ExperimentError(ValueError):
    """Stable experiment setup or execution error."""


class DatasetError(ValueError):
    """Stable, non-library-specific dataset boundary error."""
