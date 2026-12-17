from datetime import UTC, datetime, timedelta
from typing import cast
from uuid import UUID, uuid4

import pytest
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
from ai_knowledge_platform.repositories.document import DocumentRepository
from ai_knowledge_platform.repositories.ingestion_run import (
    IngestionRunRepository,
)
from ai_knowledge_platform.repositories.user import UserRepository
from ai_knowledge_platform.services.ingestion.pipeline import (
    DEFAULT_PIPELINE_DEFINITION,
    PipelineDefinition,
)
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session

MIGRATION_MARKER_KEY = "migration_revision"


def create_document(db: Session) -> Document:
    """Create a document for ingestion repository tests."""
    user = UserRepository(db).create("ingestion-owner@example.com")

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
    pipeline: PipelineDefinition = DEFAULT_PIPELINE_DEFINITION,
    *,
    trigger_type: str = "upload",
    config_snapshot: dict | None = None,
) -> IngestionRun:
    """Create an ingestion run using an explicit pipeline definition."""

    return repository.create_run(
        document_id=document_id,
        pipeline_version=pipeline.version,
        stages=pipeline.stages,
        trigger_type=trigger_type,
        config_snapshot=config_snapshot,
    )


def test_create_run_initializes_all_stages(db: Session) -> None:
    document = create_document(db)

    run = create_ingestion_run(
        IngestionRunRepository(db),
        document.id,
    )

    assert run.document_id == document.id
    assert run.run_number == 1
    assert run.status == IngestionRunStatus.QUEUED
    assert run.trigger_type == "upload"
    assert run.config_snapshot == {}

    assert len(run.stage_runs) == len(DEFAULT_PIPELINE_DEFINITION.stages)

    stage_statuses = {
        stage_run.stage: stage_run.status for stage_run in run.stage_runs
    }

    assert stage_statuses == {
        stage: IngestionStageStatus.PENDING
        for stage in DEFAULT_PIPELINE_DEFINITION.stages
    }


def test_create_run_assigns_sequential_run_numbers(db: Session) -> None:
    document = create_document(db)
    repository = IngestionRunRepository(db)

    first_run = create_ingestion_run(repository, document.id)
    second_run = create_ingestion_run(repository, document.id)

    assert first_run.run_number == 1
    assert second_run.run_number == 2


def test_create_run_preserves_configuration_snapshot(db: Session) -> None:
    document = create_document(db)

    config_snapshot = {
        "chunking": {
            "strategy": "recursive",
            "chunk_size": 512,
            "chunk_overlap": 64,
        },
        "embedding": {
            "provider": "huggingface",
            "model": "test-model",
        },
    }

    run = create_ingestion_run(
        IngestionRunRepository(db),
        document.id,
        trigger_type="retry",
        config_snapshot=config_snapshot,
    )

    assert run.trigger_type == "retry"
    assert run.config_snapshot == config_snapshot


def test_create_run_rejects_migration_trigger_type(db: Session) -> None:
    document = create_document(db)

    with pytest.raises(ValueError, match="reserved"):
        create_ingestion_run(
            IngestionRunRepository(db),
            document.id,
            trigger_type="migration",
        )


def test_create_run_rejects_reserved_migration_metadata(db: Session) -> None:
    document = create_document(db)

    with pytest.raises(ValueError, match="reserved"):
        create_ingestion_run(
            IngestionRunRepository(db),
            document.id,
            config_snapshot={
                MIGRATION_MARKER_KEY: "400442b8b4c3",
            },
        )


def test_create_run_rejects_nonexistent_document(db: Session) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        create_ingestion_run(
            IngestionRunRepository(db),
            uuid4(),
        )


def test_claim_next_run_does_not_claim_future_scheduled_run(
    db: Session,
) -> None:
    """A queued run must not be claimed before its available_at timestamp."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)

    db.execute(
        update(IngestionRun)
        .where(IngestionRun.id == run.id)
        .values(available_at=func.clock_timestamp() + text("INTERVAL '5 minutes'"))
    )
    db.flush()

    claimed_run = repository.claim_next_run(
        worker_id="worker-1",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert claimed_run is None

def test_claim_next_run_claims_eligible_queued_run(db: Session) -> None:
    """A queued run becomes claimable when its availability time is reached."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)

    claimed_run = repository.claim_next_run(
        worker_id="worker-1",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert claimed_run is not None
    assert claimed_run.id == run.id
    assert claimed_run.status == IngestionRunStatus.RUNNING
    assert claimed_run.worker_id == "worker-1"
    assert claimed_run.lease_token is not None
    assert claimed_run.lease_expires_at is not None


def test_claim_next_run_reclaims_expired_lease_with_new_token(
    db: Session,
) -> None:
    """An expired running lease can be reclaimed with a fresh fencing token."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)
    previous_token = uuid4()

    db_now = db.scalar(select(func.clock_timestamp()))
    assert db_now is not None

    run.status = IngestionRunStatus.RUNNING
    run.lease_token = previous_token
    run.lease_expires_at = db_now - timedelta(seconds=1)
    run.heartbeat_at = db_now - timedelta(minutes=1)
    run.worker_id = "previous-worker"

    db.flush()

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
    assert claimed_run.lease_token != previous_token
    assert claimed_run.lease_expires_at is not None


def test_claim_next_run_rejects_empty_worker_id(db: Session) -> None:
    """Worker identity must not be empty."""
    with pytest.raises(ValueError, match="worker_id must not be empty"):
        IngestionRunRepository(db).claim_next_run(
            worker_id=" ",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions=("v1",),
        )


def test_claim_next_run_rejects_non_positive_lease_duration(
    db: Session,
) -> None:
    """Worker leases must have a positive duration."""
    with pytest.raises(ValueError, match="lease_duration must be positive"):
        IngestionRunRepository(db).claim_next_run(
            worker_id="worker-1",
            lease_duration=timedelta(seconds=0),
            supported_pipeline_versions=("v1",),
        )


def claim_run_for_deferral(
    db: Session,
) -> tuple[Document, IngestionRun, UUID]:
    """Create an active document and claim its ingestion run."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)
    document.active_ingestion_run_id = run.id
    db.flush()

    claimed_run = repository.claim_next_run(
        worker_id="worker-1",
        lease_duration=timedelta(minutes=5),
        supported_pipeline_versions=("v1",),
    )

    assert claimed_run is not None
    assert claimed_run.lease_token is not None

    return document, claimed_run, claimed_run.lease_token


def claim_run_for_completion(
    db: Session,
    pipeline: PipelineDefinition = DEFAULT_PIPELINE_DEFINITION,
) -> tuple[Document, IngestionRun, UUID]:
    """Create an active document and claim its ingestion run."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(
        repository,
        document.id,
        pipeline=pipeline,
    )
    document.active_ingestion_run_id = run.id
    db.flush()

    claimed_run = repository.claim_next_run(
        worker_id="worker-1",
        lease_duration=timedelta(minutes=5),
        supported_pipeline_versions=(pipeline.version,),
    )

    assert claimed_run is not None
    assert claimed_run.lease_token is not None

    return document, claimed_run, claimed_run.lease_token


def test_defer_run_releases_lease_and_schedules_retry(db: Session) -> None:
    """Deferring a run releases ownership and schedules another attempt."""
    _, run, lease_token = claim_run_for_deferral(db)
    repository = IngestionRunRepository(db)

    available_at = datetime.now(UTC) + timedelta(minutes=5)

    result = repository.defer_run(
        run_id=run.id,
        lease_token=lease_token,
        available_at=available_at,
    )

    assert result is True
    assert run.status == IngestionRunStatus.QUEUED
    assert run.available_at == available_at
    assert run.lease_token is None
    assert run.lease_expires_at is None
    assert run.heartbeat_at is None
    assert run.worker_id is None
    assert run.started_at is not None
    assert run.completed_at is None


def test_defer_run_synchronizes_active_document_status(db: Session) -> None:
    """Deferring the active run returns its document to PENDING."""
    document, run, lease_token = claim_run_for_deferral(db)
    repository = IngestionRunRepository(db)

    assert document.status == DocumentStatus.PROCESSING

    result = repository.defer_run(
        run_id=run.id,
        lease_token=lease_token,
        available_at=datetime.now(UTC) + timedelta(minutes=5),
    )

    assert result is True
    assert document.status == DocumentStatus.PENDING


def test_defer_run_rejects_stale_token(db: Session) -> None:
    """A worker with an obsolete fencing token cannot defer a run."""
    _, run, _ = claim_run_for_deferral(db)
    repository = IngestionRunRepository(db)

    original_token = run.lease_token
    assert original_token is not None

    stale_token = uuid4()

    result = repository.defer_run(
        run_id=run.id,
        lease_token=stale_token,
        available_at=datetime.now(UTC) + timedelta(minutes=5),
    )

    assert result is False
    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == original_token
    assert run.worker_id == "worker-1"


def test_defer_run_rejects_expired_lease(db: Session) -> None:
    """An expired worker lease cannot be used to defer a run."""
    _, run, lease_token = claim_run_for_deferral(db)
    repository = IngestionRunRepository(db)

    db.execute(
        update(IngestionRun)
        .where(IngestionRun.id == run.id)
        .values(lease_expires_at=func.clock_timestamp() - text("INTERVAL '1 second'"))
    )
    db.flush()
    db.refresh(run)

    result = repository.defer_run(
        run_id=run.id,
        lease_token=lease_token,
        available_at=datetime.now(UTC) + timedelta(minutes=5),
    )

    assert result is False
    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token
    assert run.worker_id == "worker-1"


def test_defer_run_rejects_non_running_run(db: Session) -> None:
    """Only RUNNING ingestion runs can be deferred."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = create_ingestion_run(repository, document.id)

    result = repository.defer_run(
        run_id=run.id,
        lease_token=uuid4(),
        available_at=datetime.now(UTC) + timedelta(minutes=5),
    )

    assert result is False
    assert run.status == IngestionRunStatus.QUEUED
    assert run.lease_token is None


def test_defer_run_rejects_naive_timestamp(db: Session) -> None:
    """The retry timestamp must be timezone-aware."""
    _, run, lease_token = claim_run_for_deferral(db)
    repository = IngestionRunRepository(db)

    naive_timestamp = datetime(2026, 11, 27, 15, 0, 0)

    with pytest.raises(ValueError, match="timezone-aware"):
        repository.defer_run(
            run_id=run.id,
            lease_token=lease_token,
            available_at=naive_timestamp,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_defer_run_does_not_modify_state_on_invalid_lease(
    db: Session,
) -> None:
    """Invalid ownership must leave run scheduling and lease state unchanged."""
    document, run, _ = claim_run_for_deferral(db)
    repository = IngestionRunRepository(db)

    original_available_at = run.available_at
    original_lease_token = run.lease_token
    original_lease_expires_at = run.lease_expires_at
    original_worker_id = run.worker_id
    original_status = run.status

    result = repository.defer_run(
        run_id=run.id,
        lease_token=uuid4(),
        available_at=datetime.now(UTC) + timedelta(minutes=10),
    )

    assert result is False
    assert run.status == original_status
    assert run.available_at == original_available_at
    assert run.lease_token == original_lease_token
    assert run.lease_expires_at == original_lease_expires_at
    assert run.worker_id == original_worker_id
    assert document.status == DocumentStatus.PROCESSING


def test_complete_run_rejects_empty_required_stages(db: Session) -> None:
    """A pipeline must require at least one stage."""
    _, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    with pytest.raises(ValueError, match="required_stages must not be empty"):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.SUCCEEDED,
            required_stages=(),
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_complete_run_rejects_duplicate_required_stages(db: Session) -> None:
    """A pipeline cannot declare the same required stage twice."""
    _, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    required_stages = (
        IngestionStage.EXTRACTION,
        IngestionStage.EXTRACTION,
    )

    with pytest.raises(ValueError, match="must not contain duplicates"):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.SUCCEEDED,
            required_stages=required_stages,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_complete_run_rejects_invalid_required_stage(db: Session) -> None:
    """A pipeline must use valid IngestionStage enum values."""
    _, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    invalid_stages = (cast(IngestionStage, "invalid_stage"),)

    with pytest.raises(
        ValueError,
        match="must contain valid IngestionStage values",
    ):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.SUCCEEDED,
            required_stages=invalid_stages,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_complete_run_succeeds_with_exact_pipeline_stage_set(
    db: Session,
) -> None:
    """A run completes when every stage in its pipeline succeeds."""
    two_stage_pipeline = PipelineDefinition(
        version="test-two-stage-v1",
        stages=(
            IngestionStage.EXTRACTION,
            IngestionStage.STRUCTURE_ANALYSIS,
        ),
        dependencies={
            IngestionStage.STRUCTURE_ANALYSIS: frozenset(
                {IngestionStage.EXTRACTION}
            ),
        },
    )

    document, run, lease_token = claim_run_for_completion(
        db,
        pipeline=two_stage_pipeline,
    )
    repository = IngestionRunRepository(db)

    required_stages = two_stage_pipeline.stages

    for stage_run in run.stage_runs:
        if stage_run.stage in required_stages:
            stage_run.status = IngestionStageStatus.SUCCEEDED

    db.flush()

    result = repository.complete_run(
        run_id=run.id,
        lease_token=lease_token,
        status=IngestionRunStatus.SUCCEEDED,
        required_stages=required_stages,
    )

    assert result is True
    assert run.status == IngestionRunStatus.SUCCEEDED
    assert run.completed_at is not None
    assert document.status == DocumentStatus.READY

    for stage_run in run.stage_runs:
        assert stage_run.status == IngestionStageStatus.SUCCEEDED


def test_complete_run_rejects_unexpected_stage_record(
    db: Session,
) -> None:
    """A run cannot complete when it contains an unexpected stage."""
    two_stage_pipeline = PipelineDefinition(
        version="test-two-stage-v1",
        stages=(
            IngestionStage.EXTRACTION,
            IngestionStage.STRUCTURE_ANALYSIS,
        ),
        dependencies={
            IngestionStage.STRUCTURE_ANALYSIS: frozenset(
                {IngestionStage.EXTRACTION}
            ),
        },
    )

    _, run, lease_token = claim_run_for_completion(
        db,
        pipeline=two_stage_pipeline,
    )
    repository = IngestionRunRepository(db)

    for stage_run in run.stage_runs:
        stage_run.status = IngestionStageStatus.SUCCEEDED

    # Simulate an unexpected stage record being associated with this run.
    db.add(
        IngestionStageRun(
            ingestion_run_id=run.id,
            stage=IngestionStage.CHUNKING,
            status=IngestionStageStatus.SUCCEEDED,
        )
    )
    db.flush()

    with pytest.raises(ValueError, match="stage set"):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.SUCCEEDED,
            required_stages=two_stage_pipeline.stages,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_complete_run_succeeds_when_all_stages_succeed(db: Session) -> None:
    """A run completes only after every required stage succeeds."""
    document, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    for stage_run in run.stage_runs:
        stage_run.status = IngestionStageStatus.SUCCEEDED

    db.flush()

    result = repository.complete_run(
        run_id=run.id,
        lease_token=lease_token,
        status=IngestionRunStatus.SUCCEEDED,
        required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    assert result is True
    assert run.status == IngestionRunStatus.SUCCEEDED
    assert run.completed_at is not None
    assert run.lease_token is None
    assert run.lease_expires_at is None
    assert run.heartbeat_at is None
    assert run.worker_id is None
    assert document.status == DocumentStatus.READY


@pytest.mark.parametrize(
    "invalid_status",
    [
        IngestionStageStatus.PENDING,
        IngestionStageStatus.SKIPPED,
        IngestionStageStatus.FAILED,
    ],
)
def test_complete_run_rejects_unsuccessful_stages(
    db: Session,
    invalid_status: IngestionStageStatus,
) -> None:
    """A run cannot complete when any mandatory stage is unsuccessful."""
    document, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    for stage_run in run.stage_runs:
        stage_run.status = IngestionStageStatus.SUCCEEDED

    run.stage_runs[0].status = invalid_status
    db.flush()

    with pytest.raises(ValueError, match="all required stages"):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.SUCCEEDED,
            required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token
    assert document.status == DocumentStatus.PROCESSING


def test_complete_run_rejects_missing_stage_record(db: Session) -> None:
    """A run cannot complete if a required stage record is missing."""
    _, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    for stage_run in run.stage_runs:
        stage_run.status = IngestionStageStatus.SUCCEEDED

    db.delete(run.stage_runs[-1])
    db.flush()

    with pytest.raises(ValueError, match="all required stages"):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.SUCCEEDED,
            required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_complete_run_rejects_partial_status(db: Session) -> None:
    """PARTIAL completion is unsupported."""
    _, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    with pytest.raises(ValueError, match="Only SUCCEEDED"):
        repository.complete_run(
            run_id=run.id,
            lease_token=lease_token,
            status=IngestionRunStatus.PARTIAL,
            required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
        )

    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_complete_run_rejects_invalid_lease_token(db: Session) -> None:
    """A worker with an invalid fencing token cannot complete a run."""
    _, run, _ = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    for stage_run in run.stage_runs:
        stage_run.status = IngestionStageStatus.SUCCEEDED

    db.flush()

    result = repository.complete_run(
        run_id=run.id,
        lease_token=uuid4(),
        status=IngestionRunStatus.SUCCEEDED,
        required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    assert result is False
    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token is not None


def test_complete_run_rejects_expired_lease(db: Session) -> None:
    """An expired worker lease cannot be used to complete a run."""
    _, run, lease_token = claim_run_for_completion(db)
    repository = IngestionRunRepository(db)

    for stage_run in run.stage_runs:
        stage_run.status = IngestionStageStatus.SUCCEEDED

    db.execute(
        update(IngestionRun)
        .where(IngestionRun.id == run.id)
        .values(lease_expires_at=func.clock_timestamp() - text("INTERVAL '1 second'"))
    )
    db.flush()
    db.refresh(run)

    result = repository.complete_run(
        run_id=run.id,
        lease_token=lease_token,
        status=IngestionRunStatus.SUCCEEDED,
        required_stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    assert result is False
    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == lease_token


def test_create_run_uses_explicit_default_pipeline_definition(
    db: Session,
) -> None:
    """The repository persists the explicitly selected default pipeline."""
    document = create_document(db)

    run = create_ingestion_run(
        IngestionRunRepository(db),
        document.id,
        pipeline=DEFAULT_PIPELINE_DEFINITION,
    )

    assert run.pipeline_version == DEFAULT_PIPELINE_DEFINITION.version
    assert {stage_run.stage for stage_run in run.stage_runs} == set(
        DEFAULT_PIPELINE_DEFINITION.stages
    )


def test_create_run_stores_custom_pipeline_version(db: Session) -> None:
    """A custom pipeline version and its stages are persisted."""
    document = create_document(db)
    custom_stages = (IngestionStage.EXTRACTION,)

    run = IngestionRunRepository(db).create_run(
        document_id=document.id,
        pipeline_version="v2",
        stages=custom_stages,
    )

    assert run.pipeline_version == "v2"
    assert tuple(stage_run.stage for stage_run in run.stage_runs) == custom_stages


def test_create_run_rejects_empty_pipeline_version(db: Session) -> None:
    """Pipeline version cannot be empty or whitespace."""
    document = create_document(db)

    with pytest.raises(ValueError, match="pipeline_version must not be empty"):
        IngestionRunRepository(db).create_run(
            document_id=document.id,
            pipeline_version="   ",
            stages=DEFAULT_PIPELINE_DEFINITION.stages,
        )


def test_create_run_rejects_oversized_pipeline_version(db: Session) -> None:
    """Pipeline version cannot exceed 64 characters."""
    document = create_document(db)

    with pytest.raises(ValueError, match="pipeline_version must not exceed 64"):
        IngestionRunRepository(db).create_run(
            document_id=document.id,
            pipeline_version="v" * 65,
            stages=DEFAULT_PIPELINE_DEFINITION.stages,
        )


def test_create_run_rejects_empty_stages(db: Session) -> None:
    """A pipeline must contain at least one stage."""
    document = create_document(db)

    with pytest.raises(ValueError, match="stages must not be empty"):
        IngestionRunRepository(db).create_run(
            document_id=document.id,
            pipeline_version="empty-pipeline-v1",
            stages=(),
        )


def test_create_run_rejects_duplicate_stages(db: Session) -> None:
    """A pipeline cannot initialize the same stage more than once."""
    document = create_document(db)

    with pytest.raises(ValueError, match="must not contain duplicates"):
        IngestionRunRepository(db).create_run(
            document_id=document.id,
            pipeline_version="duplicate-stage-v1",
            stages=(
                IngestionStage.EXTRACTION,
                IngestionStage.EXTRACTION,
            ),
        )


def test_create_run_rejects_invalid_stage(db: Session) -> None:
    """A pipeline must contain valid IngestionStage enum values."""
    document = create_document(db)

    with pytest.raises(
        ValueError,
        match="must contain valid IngestionStage values",
    ):
        IngestionRunRepository(db).create_run(
            document_id=document.id,
            pipeline_version="invalid-stage-v1",
            stages=(cast(IngestionStage, "invalid_stage"),),
        )

def test_claim_next_run_does_not_claim_unsupported_queued_run(
    db: Session,
) -> None:
    """A worker must not claim a queued run for an unsupported pipeline."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = repository.create_run(
        document_id=document.id,
        pipeline_version="unsupported-v2",
        stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    claimed_run = repository.claim_next_run(
        worker_id="extraction-worker",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("extraction-v1",),
    )

    assert claimed_run is None
    assert run.status == IngestionRunStatus.QUEUED
    assert run.lease_token is None
    assert run.worker_id is None


def test_claim_next_run_does_not_reclaim_unsupported_expired_run(
    db: Session,
) -> None:
    """A worker must not reclaim an expired run for an unsupported pipeline."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    run = repository.create_run(
        document_id=document.id,
        pipeline_version="unsupported-v2",
        stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    previous_token = uuid4()
    db_now = db.scalar(select(func.clock_timestamp()))
    assert db_now is not None

    run.status = IngestionRunStatus.RUNNING
    run.lease_token = previous_token
    run.lease_expires_at = db_now - timedelta(seconds=1)
    run.heartbeat_at = db_now - timedelta(minutes=1)
    run.worker_id = "previous-worker"
    db.flush()

    claimed_run = repository.claim_next_run(
        worker_id="extraction-worker",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("extraction-v1",),
    )

    assert claimed_run is None
    assert run.status == IngestionRunStatus.RUNNING
    assert run.lease_token == previous_token
    assert run.worker_id == "previous-worker"


def test_claim_next_run_skips_older_unsupported_run(
    db: Session,
) -> None:
    """An unsupported older run must not block a supported queued run."""
    document = create_document(db)
    repository = IngestionRunRepository(db)

    unsupported_run = repository.create_run(
        document_id=document.id,
        pipeline_version="unsupported-v2",
        stages=DEFAULT_PIPELINE_DEFINITION.stages,
    )

    # Ensure the unsupported run is older than the supported candidate.
    db.execute(
        update(IngestionRun)
        .where(IngestionRun.id == unsupported_run.id)
        .values(
            created_at=func.clock_timestamp() - text("INTERVAL '5 minutes'")
        )
    )
    db.flush()

    supported_run = create_ingestion_run(repository, document.id)

    claimed_run = repository.claim_next_run(
        worker_id="default-pipeline-worker",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("v1",),
    )

    assert claimed_run is not None
    assert claimed_run.id == supported_run.id
    assert unsupported_run.status == IngestionRunStatus.QUEUED


@pytest.mark.parametrize(
    "supported_versions",
    [
        (),
        ("",),
        ("   ",),
        ("v1", ""),
        ("v1", " " ),
    ],
)
def test_claim_next_run_rejects_invalid_supported_pipeline_versions(
    db: Session,
    supported_versions: tuple[str, ...],
) -> None:
    """Worker capability declarations must contain valid pipeline versions."""
    with pytest.raises(ValueError, match="supported_pipeline_versions"):
        IngestionRunRepository(db).claim_next_run(
            worker_id="worker-1",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions=supported_versions,
        )


def test_claim_next_run_rejects_string_instead_of_version_collection(
    db: Session,
) -> None:
    """A string must not be accepted as a collection of pipeline versions."""
    with pytest.raises(ValueError, match="non-empty collection"):
        IngestionRunRepository(db).claim_next_run(
            worker_id="worker-1",
            lease_duration=timedelta(minutes=2),
            supported_pipeline_versions="v1",
        )
