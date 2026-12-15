
from datetime import timedelta
from threading import Event

import pytest
from ai_knowledge_platform.services.ingestion.heartbeat import (
    LeaseHeartbeat,
)


def create_heartbeat(**overrides: object) -> LeaseHeartbeat:
    arguments: dict = {
        "run_id": __import__("uuid").uuid4(),
        "lease_token": __import__("uuid").uuid4(),
        "lease_duration": timedelta(seconds=1),
        "heartbeat_interval": 0.02,
        "safety_margin": 0.2,
    }
    arguments.update(overrides)
    return LeaseHeartbeat(**arguments)


def test_heartbeat_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="lease_duration"):
        create_heartbeat(lease_duration=timedelta(seconds=0))

    with pytest.raises(ValueError, match="heartbeat_interval"):
        create_heartbeat(heartbeat_interval=0)

    with pytest.raises(ValueError, match="safety_margin"):
        create_heartbeat(safety_margin=0)


def test_heartbeat_rejects_interval_outside_safety_window() -> None:
    with pytest.raises(ValueError, match="safety window"):
        create_heartbeat(
            heartbeat_interval=0.9,
            lease_duration=timedelta(seconds=1),
            safety_margin=0.2,
        )


def test_heartbeat_detects_confirmed_ownership_loss() -> None:
    heartbeat = create_heartbeat()
    heartbeat._renew_lease = lambda: False

    heartbeat.start()
    heartbeat._thread.join(timeout=1)

    assert heartbeat.ownership_lost
    assert not heartbeat.ownership_uncertain
    assert not heartbeat.ownership_available


def test_heartbeat_retries_transient_errors() -> None:
    heartbeat = create_heartbeat()
    successful_renewal = Event()
    attempts = 0

    def renew() -> bool:
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise ConnectionError("Temporary database failure.")

        successful_renewal.set()
        return True

    heartbeat._renew_lease = renew

    heartbeat.start()

    try:
        assert successful_renewal.wait(timeout=1)
        assert heartbeat.ownership_available
        assert heartbeat.last_error is None
    finally:
        heartbeat.stop(timeout=1)

    assert not heartbeat.is_alive


def test_heartbeat_marks_ownership_uncertain_after_prolonged_failure() -> None:
    heartbeat = create_heartbeat(
        lease_duration=timedelta(seconds=0.3),
        heartbeat_interval=0.02,
        safety_margin=0.1,
    )

    heartbeat._renew_lease = lambda: (
        (_ for _ in ()).throw(ConnectionError("Database unavailable."))
    )

    heartbeat.start()
    heartbeat._thread.join(timeout=1)

    assert heartbeat.ownership_uncertain
    assert not heartbeat.ownership_lost
    assert not heartbeat.ownership_available


def test_heartbeat_can_be_stopped_cleanly() -> None:
    heartbeat = create_heartbeat()
    renewal_completed = Event()

    def renew() -> bool:
        renewal_completed.set()
        return True

    heartbeat._renew_lease = renew

    heartbeat.start()

    assert renewal_completed.wait(timeout=1)

    heartbeat.stop(timeout=1)

    assert not heartbeat.is_alive
    assert heartbeat.ownership_available
