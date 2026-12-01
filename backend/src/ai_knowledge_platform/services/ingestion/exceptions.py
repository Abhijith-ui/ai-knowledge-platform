class RetryableStageError(RuntimeError):
    """Raised when a stage fails due to a potentially temporary condition."""


class PermanentStageError(RuntimeError):
    """Raised when retrying a stage without changing its input is pointless."""


class StageOwnershipLostError(RuntimeError):
    """Raised when a worker no longer owns the ingestion run lease."""
