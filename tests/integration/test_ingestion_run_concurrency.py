from datetime import timedelta
from uuid import UUID, uuid4

from ai_knowledge_platform.models.document import Document
from ai_knowledge_platform.models.ingestion_run import (
    IngestionRun,
    IngestionRunStatus,
)
from ai_knowledge_platform.repositories.document import DocumentRepository
from ai_knowledge_platform.repositories.ingestion_run import (
    IngestionRunRepository,
)
from ai_knowledge_platform.repositories.user import UserRepository
from ai_knowledge_platform.services.ingestion.pipeline import (
    DEFAULT_PIPELINE_DEFINITION,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session


def create_document(db: Session) -> Document:
    """Create a document for ingestion concurrency tests."""
    user = UserRepository(db).create("concurrency-owner@example.com")

    return DocumentRepository(db).create(
        user_id=user.id,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        checksum_sha256="a" * 64,
        storage_key=f"users/{user.id}/documents/{uuid4()}",
    )


def create_ingestion_run(
    repository: IngestionRunRepository,
    document_id: UUID,
) -> IngestionRun:
    """Create an ingestion run using the explicit default pipeline."""
    return repository.create_run(
        document_id=document_id,
        pipeline_version=DEFAULT_PIPELINE_DEFINITION.version,
        stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )


def test_claim_next_run_skips_locked_run(db: Session) -> None:
    """A worker skips a run locked by another database transaction."""
    document = create_document(db)

    run = create_ingestion_run(
        IngestionRunRepository(db),
        document.id,
    )

    # Commit setup so the independent session can see the run.
    db.commit()

    # Session A acquires and holds the ingestion-run row lock.
    locked_run = db.scalar(
        select(IngestionRun).where(IngestionRun.id == run.id).with_for_update()
    )

    assert locked_run is not None

    # Session B represents an independent worker.
    with Session(bind=db.get_bind()) as worker_session:
        repository = IngestionRunRepository(worker_session)

        # The locked run must be skipped, not claimed or waited upon.
        claimed_run = repository.claim_next_run(
            worker_id="worker-2",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions=("v1",),
        )

        assert claimed_run is None

        worker_session.rollback()

        # Release Session A's lock.
        db.commit()

        # The same run should now be claimable.
        claimed_run = repository.claim_next_run(
            worker_id="worker-2",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions=("v1",),
        )

        assert claimed_run is not None
        assert claimed_run.id == run.id
        assert claimed_run.status == IngestionRunStatus.RUNNING
        assert claimed_run.worker_id == "worker-2"
        assert claimed_run.lease_token is not None

        worker_session.rollback()


def test_workers_claim_different_runs_concurrently(db: Session) -> None:
    """Independent workers can claim different available ingestion runs."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    first_run = create_ingestion_run(repository, document.id)
    second_run = create_ingestion_run(repository, document.id)

    db.commit()

    with Session(bind=db.get_bind()) as worker_session:
        worker_repository = IngestionRunRepository(worker_session)

        first_claim = repository.claim_next_run(
            worker_id="worker-1",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions=("v1",),
        )

        second_claim = worker_repository.claim_next_run(
            worker_id="worker-2",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions=("v1",),
        )

        assert first_claim is not None
        assert second_claim is not None

        assert first_claim.id == first_run.id
        assert second_claim.id == second_run.id

        assert first_claim.id != second_claim.id

        assert first_claim.lease_token != second_claim.lease_token

        worker_session.rollback()

    db.rollback()


def test_expired_lease_reclaimed_with_new_fencing_token(
    db: Session,
) -> None:
    """Reclaiming an expired lease invalidates the previous worker token."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)
    db.commit()

    # Worker A claims the run.
    first_claim = repository.claim_next_run(
        worker_id="worker-1",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert first_claim is not None
    assert first_claim.lease_token is not None

    old_token = first_claim.lease_token

    # Simulate expiration using the PostgreSQL database clock.
    db_now = db.scalar(select(func.clock_timestamp()))
    assert db_now is not None

    first_claim.lease_expires_at = db_now - timedelta(seconds=1)
    db.flush()

    # Worker B reclaims the expired run.
    second_claim = repository.claim_next_run(
        worker_id="worker-2",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert second_claim is not None
    assert second_claim.id == run.id
    assert second_claim.worker_id == "worker-2"
    assert second_claim.lease_token is not None
    assert second_claim.lease_token != old_token

    # Worker A must no longer be able to renew the lease.
    old_worker_renewal = repository.renew_lease(
        run_id=run.id,
        lease_token=old_token,
        lease_duration=timedelta(minutes=2),
    )

    assert old_worker_renewal is False


def test_stale_worker_cannot_complete_or_fail_reclaimed_run(
    db: Session,
) -> None:
    """A stale worker cannot modify a run after another worker reclaims it."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)
    db.commit()

    # Worker A claims the run.
    first_claim = repository.claim_next_run(
        worker_id="worker-1",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert first_claim is not None
    assert first_claim.lease_token is not None
    old_token = first_claim.lease_token

    # Simulate expiration.
    db_now = db.scalar(select(func.clock_timestamp()))
    assert db_now is not None

    first_claim.lease_expires_at = db_now - timedelta(seconds=1)
    db.flush()

    # Worker B reclaims it.
    second_claim = repository.claim_next_run(
        worker_id="worker-2",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert second_claim is not None
    assert second_claim.lease_token is not None
    assert second_claim.lease_token != old_token

    # The stale worker cannot complete or fail the run.
    stale_completion = repository.complete_run(
        run_id=run.id,
        lease_token=old_token,
        status=IngestionRunStatus.SUCCEEDED,
        required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    stale_failure = repository.fail_run(
        run_id=run.id,
        lease_token=old_token,
    )

    assert stale_completion is False
    assert stale_failure is False

    # The new worker still owns the run.
    assert second_claim.status == IngestionRunStatus.RUNNING
    assert second_claim.worker_id == "worker-2"
    assert second_claim.lease_token != old_token

    db.rollback()