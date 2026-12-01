import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

from ai_knowledge_platform.services.document_extraction import (
    DocumentExtractionError,
)
from ai_knowledge_platform.services.ingestion.exceptions import (
    PermanentStageError,
    RetryableStageError,
    StageOwnershipLostError,
)
from ai_knowledge_platform.storage.base import (
    InvalidStorageKeyError,
    StorageError,
)


class FailureDisposition(str, Enum):
    """Describe how an ingestion stage failure should be handled."""

    RETRY = "retry"
    PERMANENT = "permanent"
    OWNERSHIP_LOST = "ownership_lost"


@dataclass(frozen=True, slots=True)
class RetryDecision:
    """Represent the retry policy's decision for a failed stage."""

    disposition: FailureDisposition
    next_retry_at: datetime | None = None
    delay_seconds: float | None = None


class StageRetryPolicy:
    """Classify stage failures and calculate retry scheduling."""

    def __init__(
        self,
        *,
        max_attempts: int = 3,
        base_delay_seconds: float = 5.0,
        max_delay_seconds: float = 300.0,
        jitter_ratio: float = 0.2,
        random_uniform: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if base_delay_seconds <= 0:
            raise ValueError("base_delay_seconds must be positive.")

        if max_delay_seconds < base_delay_seconds:
            raise ValueError(
                "max_delay_seconds must be greater than or equal "
                "to base_delay_seconds."
            )

        if not 0 <= jitter_ratio <= 1:
            raise ValueError("jitter_ratio must be between 0 and 1.")

        self.max_attempts = max_attempts
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.jitter_ratio = jitter_ratio
        self.random_uniform = random_uniform

    def evaluate(
        self,
        *,
        error: Exception,
        attempt_count: int,
        now: datetime,
    ) -> RetryDecision:
        """Classify a failure and calculate its next retry time."""

        if attempt_count < 1:
            raise ValueError("attempt_count must be at least 1.")

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware.")

        disposition = self._classify(error)

        if disposition == FailureDisposition.OWNERSHIP_LOST:
            return RetryDecision(disposition=disposition)

        if (
            disposition == FailureDisposition.PERMANENT
            or attempt_count >= self.max_attempts
        ):
            return RetryDecision(
                disposition=FailureDisposition.PERMANENT,
            )

        exponential_delay = min(
            self.base_delay_seconds * (2 ** (attempt_count - 1)),
            self.max_delay_seconds,
        )

        jitter_multiplier = self.random_uniform(
            1 - self.jitter_ratio,
            1 + self.jitter_ratio,
        )

        delay_seconds = min(
            exponential_delay * jitter_multiplier,
            self.max_delay_seconds,
        )

        return RetryDecision(
            disposition=FailureDisposition.RETRY,
            next_retry_at=now + timedelta(seconds=delay_seconds),
            delay_seconds=delay_seconds,
        )

    @staticmethod
    def _classify(error: Exception) -> FailureDisposition:
        """Determine the default handling for a stage exception."""

        if isinstance(error, StageOwnershipLostError):
            return FailureDisposition.OWNERSHIP_LOST

        if isinstance(
            error,
            (
                PermanentStageError,
                DocumentExtractionError,
                InvalidStorageKeyError,
            ),
        ):
            return FailureDisposition.PERMANENT

        if isinstance(
            error,
            (
                RetryableStageError,
                StorageError,
                TimeoutError,
                ConnectionError,
            ),
        ):
            return FailureDisposition.RETRY

        return FailureDisposition.PERMANENT
