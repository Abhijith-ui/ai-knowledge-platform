
import logging
from datetime import timedelta
from threading import Event, Lock, Thread
from time import monotonic
from typing import Callable
from uuid import UUID

from sqlalchemy.orm import Session

from ai_knowledge_platform.db.session import SessionLocal
from ai_knowledge_platform.repositories.ingestion_run import (
    IngestionRunRepository,
)

logger = logging.getLogger(__name__)

DEFAULT_LEASE_DURATION = timedelta(seconds=60)
DEFAULT_HEARTBEAT_INTERVAL = 15.0
DEFAULT_SAFETY_MARGIN = 10.0


class LeaseHeartbeat:
    """Maintain and monitor ownership of an ingestion run."""

    def __init__(
        self,
        *,
        run_id: UUID,
        lease_token: UUID,
        session_factory: Callable[[], Session] = SessionLocal,
        lease_duration: timedelta = DEFAULT_LEASE_DURATION,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        safety_margin: float = DEFAULT_SAFETY_MARGIN,
    ) -> None:
        if lease_duration.total_seconds() <= 0:
            raise ValueError("lease_duration must be positive.")

        if heartbeat_interval <= 0:
            raise ValueError("heartbeat_interval must be positive.")

        if safety_margin <= 0:
            raise ValueError("safety_margin must be positive.")

        safety_window = lease_duration.total_seconds() - safety_margin

        if safety_window <= 0:
            raise ValueError(
                "safety_margin must be smaller than lease_duration."
            )

        if heartbeat_interval >= safety_window:
            raise ValueError(
                "heartbeat_interval must be smaller than the lease safety window."
            )

        self.run_id = run_id
        self.lease_token = lease_token
        self.session_factory = session_factory
        self.lease_duration = lease_duration
        self.heartbeat_interval = heartbeat_interval
        self.safety_margin = safety_margin

        self._stop_event = Event()
        self._ownership_lost_event = Event()
        self._ownership_uncertain_event = Event()

        self._lock = Lock()
        self._last_error: Exception | None = None
        self._thread: Thread | None = None
        self._last_success_at: float | None = None

    @property
    def ownership_lost(self) -> bool:
        """Return whether the database confirmed ownership loss."""
        return self._ownership_lost_event.is_set()

    @property
    def ownership_uncertain(self) -> bool:
        """Return whether ownership can no longer be safely confirmed."""
        return self._ownership_uncertain_event.is_set()

    @property
    def last_error(self) -> Exception | None:
        """Return the most recent heartbeat infrastructure error."""
        with self._lock:
            return self._last_error

    @property
    def is_alive(self) -> bool:
        """Return whether the heartbeat thread is running."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def ownership_available(self) -> bool:
        """Return whether ownership remains safe to use."""
        return not (
            self.ownership_lost or self.ownership_uncertain
        )

    def start(self) -> None:
        """Start the heartbeat thread."""

        if self._thread is not None:
            raise RuntimeError("Heartbeat has already been started.")

        self._last_success_at = monotonic()

        self._thread = Thread(
            target=self._run,
            name=f"ingestion-heartbeat-{self.run_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Request graceful shutdown and wait for the heartbeat thread."""

        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout)

    def _renew_lease(self) -> bool:
        """Renew the lease using an independent database transaction."""

        session = self.session_factory()

        try:
            renewed = IngestionRunRepository(session).renew_lease(
                run_id=self.run_id,
                lease_token=self.lease_token,
                lease_duration=self.lease_duration,
            )

            session.commit()
            return renewed

        except Exception:
            session.rollback()
            raise

        finally:
            session.close()

    def _run(self) -> None:
        """Execute periodic lease renewal."""

        safety_window = (
            self.lease_duration.total_seconds() - self.safety_margin
        )

        while not self._stop_event.is_set():
            try:
                renewed = self._renew_lease()

                if not renewed:
                    self._ownership_lost_event.set()

                    logger.warning(
                        "Ingestion lease ownership lost for run %s.",
                        self.run_id,
                    )
                    return

                self._last_success_at = monotonic()

                with self._lock:
                    self._last_error = None

            except Exception as exc:
                with self._lock:
                    self._last_error = exc

                logger.warning(
                    "Lease renewal failed for ingestion run %s: %s",
                    self.run_id,
                    exc,
                )

                assert self._last_success_at is not None

                elapsed = monotonic() - self._last_success_at
                remaining = safety_window - elapsed

                if remaining <= 0:
                    self._ownership_uncertain_event.set()

                    logger.error(
                        "Lease ownership became uncertain for run %s.",
                        self.run_id,
                    )
                    return

                wait_time = min(self.heartbeat_interval, remaining)

                if self._stop_event.wait(wait_time):
                    return

                continue

            if self._stop_event.wait(self.heartbeat_interval):
                return
