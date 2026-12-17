"""Database operations for versioned document ingestion runs."""

from collections.abc import Collection
from datetime import datetime, timedelta
from typing import cast
from uuid import UUID, uuid4

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from ai_knowledge_platform.models.document import Document, DocumentStatus
from ai_knowledge_platform.models.ingestion_run import (
    IngestionRun,
    IngestionRunStatus,
    IngestionStage,
)
from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageRun,
    IngestionStageStatus,
)

_RESERVED_TRIGGER_TYPES = {"migration"}
_RESERVED_CONFIG_KEYS = {"migration_revision"}

_TERMINAL_RUN_STATUSES = {
    IngestionRunStatus.SUCCEEDED,
    IngestionRunStatus.PARTIAL,
    IngestionRunStatus.FAILED,
    IngestionRunStatus.CANCELLED,
}


class IngestionRunRepository:
    """Persist ingestion runs and coordinate worker ownership."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def _database_now(self) -> datetime:
        """Return the database clock timestamp."""
        now = self.db.scalar(select(func.clock_timestamp()))

        if now is None:
            raise RuntimeError("Unable to retrieve database timestamp.")

        return cast(datetime, now)

    def create_run(
        self,
        *,
        document_id: UUID,
        pipeline_version: str,
        stages: Collection[IngestionStage],
        trigger_type: str = "upload",
        config_snapshot: dict | None = None,
    ) -> IngestionRun:
        """Create an ingestion run with the stages defined by its pipeline."""

        if not trigger_type.strip():
            raise ValueError("trigger_type must not be empty.")

        if len(trigger_type) > 32:
            raise ValueError("trigger_type must not exceed 32 characters.")

        if trigger_type in _RESERVED_TRIGGER_TYPES:
            raise ValueError(f"trigger_type '{trigger_type}' is reserved.")

        if not pipeline_version.strip():
            raise ValueError("pipeline_version must not be empty.")

        if len(pipeline_version) > 64:
            raise ValueError("pipeline_version must not exceed 64 characters.")

        if not stages:
            raise ValueError("stages must not be empty.")

        stages = tuple(stages)

        if any(not isinstance(stage, IngestionStage) for stage in stages):
            raise ValueError("stages must contain valid IngestionStage values.")

        if len(set(stages)) != len(stages):
            raise ValueError("stages must not contain duplicates.")

        if config_snapshot is not None:
            if _RESERVED_CONFIG_KEYS.intersection(config_snapshot):
                raise ValueError(
                    "The migration_revision configuration key is reserved."
                )

        # Serialize run-number allocation for this document.
        document = self.db.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
        )

        if document is None:
            raise ValueError(f"Document {document_id} does not exist.")

        latest_run_number = self.db.scalar(
            select(func.max(IngestionRun.run_number)).where(
                IngestionRun.document_id == document_id
            )
        )

        run = IngestionRun(
            document_id=document_id,
            run_number=(latest_run_number or 0) + 1,
            status=IngestionRunStatus.QUEUED,
            trigger_type=trigger_type,
            pipeline_version=pipeline_version,
            config_snapshot=dict(config_snapshot or {}),
        )

        self.db.add(run)
        self.db.flush()

        # Initialize only the stages belonging to this pipeline.
        stage_runs = [
            IngestionStageRun(
                ingestion_run_id=run.id,
                stage=stage,
                status=IngestionStageStatus.PENDING,
            )
            for stage in stages
        ]

        self.db.add_all(stage_runs)
        self.db.flush()

        return run

    def claim_next_run(
        self,
        *,
        worker_id: str,
        lease_duration: timedelta,
        supported_pipeline_versions: Collection[str],
    ) -> IngestionRun | None:
        """
        Atomically claim the oldest eligible run supported by this worker.

        A run is eligible when it is queued or its previous worker
        lease has expired. Reclaiming an expired run assigns a new
        fencing token.

        Pipeline versions unsupported by this worker are excluded
        before candidate selection and row locking.
        """

        normalized_worker_id = worker_id.strip()

        if not normalized_worker_id:
            raise ValueError("worker_id must not be empty.")

        if len(normalized_worker_id) > 128:
            raise ValueError("worker_id must not exceed 128 characters.")

        if lease_duration.total_seconds() <= 0:
            raise ValueError("lease_duration must be positive.")

        if (
            isinstance(supported_pipeline_versions, str)
            or not supported_pipeline_versions
        ):
            raise ValueError(
                "supported_pipeline_versions must be a non-empty collection."
            )

        if any(
            not isinstance(version, str)
            or not version.strip()
            or len(version) > 64
            for version in supported_pipeline_versions
        ):
            raise ValueError(
                "supported_pipeline_versions must contain valid pipeline versions."
            )

        supported_versions = tuple(supported_pipeline_versions)

        # Use database time to identify eligible candidates.
        candidate_time = self._database_now()

        eligible_run = or_(
            and_(
                IngestionRun.status == IngestionRunStatus.QUEUED,
                IngestionRun.available_at <= candidate_time,
            ),
            and_(
                IngestionRun.status == IngestionRunStatus.RUNNING,
                IngestionRun.lease_expires_at.is_not(None),
                IngestionRun.lease_expires_at <= candidate_time,
            ),
        )

        statement = (
            select(IngestionRun)
            .where(
                eligible_run,
                IngestionRun.pipeline_version.in_(supported_versions),
            )
            .order_by(IngestionRun.created_at, IngestionRun.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )

        run = self.db.scalar(statement)

        if run is None:
            return None

        # Read the clock again after acquiring the row lock.
        now = self._database_now()

        # Revalidate eligibility using the post-lock timestamp.
        is_queued_and_available = (
            run.status == IngestionRunStatus.QUEUED and run.available_at <= now
        )

        is_running_and_expired = (
            run.status == IngestionRunStatus.RUNNING
            and run.lease_expires_at is not None
            and run.lease_expires_at <= now
        )

        if not (is_queued_and_available or is_running_and_expired):
            return None

        # Assign a fresh fencing token for every claim.
        run.status = IngestionRunStatus.RUNNING
        run.lease_token = uuid4()
        run.lease_expires_at = now + lease_duration
        run.heartbeat_at = now
        run.worker_id = normalized_worker_id

        if run.started_at is None:
            run.started_at = now

        # Synchronize only the document associated with its active run.
        document = self.db.scalar(
            select(Document)
            .where(
                Document.id == run.document_id,
                Document.active_ingestion_run_id == run.id,
            )
            .with_for_update()
        )

        if document is not None:
            document.status = DocumentStatus.PROCESSING

        self.db.flush()

        return run

    def renew_lease(
        self,
        *,
        run_id: UUID,
        lease_token: UUID,
        lease_duration: timedelta,
    ) -> bool:
        """Extend a valid worker lease."""

        if lease_duration.total_seconds() <= 0:
            raise ValueError("lease_duration must be positive.")

        # Acquire the run lock before reading the database clock.
        run = self.db.scalar(
            select(IngestionRun)
            .where(IngestionRun.id == run_id)
            .with_for_update()
        )

        if run is None:
            return False

        # Read database time after acquiring the lock.
        now = self._database_now()

        # Validate current worker ownership and lease validity.
        if (
            run.status != IngestionRunStatus.RUNNING
            or run.lease_token != lease_token
            or run.lease_expires_at is None
            or run.lease_expires_at <= now
        ):
            return False

        # Extend the lease.
        run.lease_expires_at = now + lease_duration
        run.heartbeat_at = now

        self.db.flush()

        return True

    def complete_run(
        self,
        *,
        run_id: UUID,
        lease_token: UUID,
        status: IngestionRunStatus,
        required_stages: Collection[IngestionStage],
    ) -> bool:
        """
        Complete an ingestion run after every required stage succeeds.

        The actual stage records must exactly match the required pipeline
        stages, and every stage must have SUCCEEDED status.

        PARTIAL completion is intentionally unsupported until an explicit
        degraded-ingestion policy is implemented.
        """

        if status != IngestionRunStatus.SUCCEEDED:
            raise ValueError("Only SUCCEEDED completion is currently supported.")

        required_stages = tuple(required_stages)

        if not required_stages:
            raise ValueError("required_stages must not be empty.")

        if any(not isinstance(stage, IngestionStage) for stage in required_stages):
            raise ValueError(
                "required_stages must contain valid IngestionStage values."
            )

        if len(set(required_stages)) != len(required_stages):
            raise ValueError("required_stages must not contain duplicates.")

        # Verify that the caller still owns a valid, unexpired lease.
        run = self._get_owned_run(
            run_id=run_id,
            lease_token=lease_token,
        )

        if run is None:
            return False

        # Retrieve every stage record associated with this ingestion run.
        stage_records = self.db.execute(
            select(
                IngestionStageRun.stage,
                IngestionStageRun.status,
            ).where(
                IngestionStageRun.ingestion_run_id == run_id,
            )
        ).all()

        # Enforce exact equality between actual and expected pipeline stages.
        actual_stages = {
            stage
            for stage, _ in stage_records
        }
        expected_stages = set(required_stages)

        if actual_stages != expected_stages:
            raise ValueError(
                "Cannot complete an ingestion run because its stage set "
                "does not exactly match all required stages."
            )

        # Every stage must have completed successfully.
        if any(
            stage_status != IngestionStageStatus.SUCCEEDED
            for _, stage_status in stage_records
        ):
            raise ValueError(
                "Cannot complete an ingestion run until all required "
                "stages have succeeded."
            )

        # All validations passed. Complete the run.
        now = self._database_now()

        run.status = IngestionRunStatus.SUCCEEDED
        run.completed_at = now
        run.lease_token = None
        run.lease_expires_at = None
        run.heartbeat_at = None
        run.worker_id = None

        # Synchronize the document only if this is its active run.
        self._synchronize_document_status(
            run=run,
            status=DocumentStatus.READY,
        )

        self.db.flush()

        return True

    def fail_run(
        self,
        *,
        run_id: UUID,
        lease_token: UUID,
    ) -> bool:
        """Mark a run failed if the worker still owns a valid lease."""

        run = self._get_owned_run(
            run_id=run_id,
            lease_token=lease_token,
        )

        if run is None:
            return False

        now = self._database_now()

        run.status = IngestionRunStatus.FAILED
        run.completed_at = now
        run.lease_token = None
        run.lease_expires_at = None
        run.heartbeat_at = None
        run.worker_id = None

        self._synchronize_document_status(
            run=run,
            status=DocumentStatus.FAILED,
        )

        self.db.flush()

        return True

    def defer_run(
        self,
        *,
        run_id: UUID,
        lease_token: UUID,
        available_at: datetime,
    ) -> bool:
        """
        Release a valid worker lease and reschedule the ingestion run.

        Only the worker holding the current, unexpired fencing token
        can defer a running ingestion run.
        """

        if available_at.tzinfo is None or available_at.utcoffset() is None:
            raise ValueError("available_at must be timezone-aware.")

        # Acquire the run lock before reading the database clock.
        run = self.db.scalar(
            select(IngestionRun)
            .where(IngestionRun.id == run_id)
            .with_for_update()
        )

        if run is None:
            return False

        # Read the clock after acquiring the lock to avoid using a
        # stale timestamp if this transaction waited for another worker.
        now = self._database_now()

        # Validate current worker ownership and lease validity.
        if (
            run.status != IngestionRunStatus.RUNNING
            or run.lease_token != lease_token
            or run.lease_expires_at is None
            or run.lease_expires_at <= now
        ):
            return False

        # Release worker ownership and schedule the next attempt.
        run.status = IngestionRunStatus.QUEUED
        run.available_at = available_at
        run.lease_token = None
        run.lease_expires_at = None
        run.heartbeat_at = None
        run.worker_id = None

        # Synchronize the document only if this is its active run.
        self._synchronize_document_status(
            run=run,
            status=DocumentStatus.PENDING,
        )

        self.db.flush()

        return True

    def _get_owned_run(
        self,
        *,
        run_id: UUID,
        lease_token: UUID,
    ) -> IngestionRun | None:
        """Lock and retrieve a run only when the lease is still valid."""

        run = self.db.scalar(
            select(IngestionRun)
            .where(IngestionRun.id == run_id)
            .with_for_update()
        )

        if run is None:
            return None

        # Read database time only after acquiring the row lock.
        now = self._database_now()

        if (
            run.status != IngestionRunStatus.RUNNING
            or run.lease_token != lease_token
            or run.lease_expires_at is None
            or run.lease_expires_at <= now
        ):
            return None

        return run

    def _synchronize_document_status(
        self,
        *,
        run: IngestionRun,
        status: DocumentStatus,
    ) -> None:
        """Update the document summary only for its active ingestion run."""

        document = self.db.scalar(
            select(Document)
            .where(
                Document.id == run.document_id,
                Document.active_ingestion_run_id == run.id,
            )
            .with_for_update()
        )

        if document is not None:
            document.status = status