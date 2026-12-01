from datetime import UTC, datetime, timedelta

import pytest
from ai_knowledge_platform.services.document_extraction import (
    DocumentExtractionError,
)
from ai_knowledge_platform.services.ingestion.exceptions import (
    PermanentStageError,
    RetryableStageError,
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.retry_policy import (
    FailureDisposition,
    StageRetryPolicy,
)
from ai_knowledge_platform.storage.base import (
    InvalidStorageKeyError,
    StorageError,
)


@pytest.fixture
def policy() -> StageRetryPolicy:
    return StageRetryPolicy(
        max_attempts=3,
        base_delay_seconds=5,
        max_delay_seconds=300,
        jitter_ratio=0.2,
        random_uniform=lambda low, high: 1.0,
    )


@pytest.fixture
def now() -> datetime:
    return datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RetryableStageError("temporary"), FailureDisposition.RETRY),
        (StorageError("storage unavailable"), FailureDisposition.RETRY),
        (TimeoutError("timeout"), FailureDisposition.RETRY),
        (ConnectionError("connection failed"), FailureDisposition.RETRY),
        (PermanentStageError("invalid input"), FailureDisposition.PERMANENT),
        (
            DocumentExtractionError("extraction failed"),
            FailureDisposition.PERMANENT,
        ),
        (
            InvalidStorageKeyError("invalid key"),
            FailureDisposition.PERMANENT,
        ),
        (ValueError("unexpected error"), FailureDisposition.PERMANENT),
        (
            StageOwnershipLostError("lease lost"),
            FailureDisposition.OWNERSHIP_LOST,
        ),
    ],
)
def test_exception_classification(
    policy: StageRetryPolicy,
    now: datetime,
    error: Exception,
    expected: FailureDisposition,
) -> None:
    decision = policy.evaluate(
        error=error,
        attempt_count=1,
        now=now,
    )

    assert decision.disposition == expected


@pytest.mark.parametrize(
    ("attempt_count", "expected_delay"),
    [
        (1, 5),
        (2, 10),
        (3, None),
    ],
)
def test_maximum_attempts_and_backoff(
    policy: StageRetryPolicy,
    now: datetime,
    attempt_count: int,
    expected_delay: float | None,
) -> None:
    decision = policy.evaluate(
        error=RetryableStageError("temporary"),
        attempt_count=attempt_count,
        now=now,
    )

    if expected_delay is None:
        assert decision.disposition == FailureDisposition.PERMANENT
        assert decision.next_retry_at is None
    else:
        assert decision.disposition == FailureDisposition.RETRY
        assert decision.delay_seconds == expected_delay
        assert decision.next_retry_at == now + timedelta(seconds=expected_delay)


def test_jitter_is_applied() -> None:
    policy = StageRetryPolicy(
        max_attempts=3,
        base_delay_seconds=10,
        max_delay_seconds=300,
        jitter_ratio=0.2,
        random_uniform=lambda low, high: 1.2,
    )

    decision = policy.evaluate(
        error=RetryableStageError("temporary"),
        attempt_count=1,
        now=datetime(2026, 12, 1, tzinfo=UTC),
    )

    assert decision.delay_seconds == 12


def test_retry_delay_does_not_exceed_maximum() -> None:
    policy = StageRetryPolicy(
        max_attempts=5,
        base_delay_seconds=10,
        max_delay_seconds=15,
        jitter_ratio=0.2,
        random_uniform=lambda low, high: 1.2,
    )

    decision = policy.evaluate(
        error=RetryableStageError("temporary"),
        attempt_count=2,
        now=datetime(2026, 12, 1, tzinfo=UTC),
    )

    assert decision.delay_seconds == 15


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_attempts": 0}, "max_attempts"),
        ({"base_delay_seconds": 0}, "base_delay_seconds"),
        (
            {"base_delay_seconds": 10, "max_delay_seconds": 5},
            "max_delay_seconds",
        ),
        ({"jitter_ratio": 1.5}, "jitter_ratio"),
    ],
)
def test_invalid_configuration(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        StageRetryPolicy(**kwargs)


def test_attempt_count_must_be_positive(
    policy: StageRetryPolicy,
    now: datetime,
) -> None:
    with pytest.raises(ValueError, match="attempt_count"):
        policy.evaluate(
            error=RetryableStageError("temporary"),
            attempt_count=0,
            now=now,
        )


def test_timestamp_must_be_timezone_aware(
    policy: StageRetryPolicy,
) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        policy.evaluate(
            error=RetryableStageError("temporary"),
            attempt_count=1,
            now=datetime(2026, 12, 1),
        )
