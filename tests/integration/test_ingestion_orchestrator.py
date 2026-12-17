from datetime import timedelta
from unittest.mock import MagicMock
from uuid import uuid4

from ai_knowledge_platform.models.document import Document
from ai_knowledge_platform.models.ingestion_run import IngestionStage
from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageStatus,
)
from ai_knowledge_platform.repositories.document import DocumentRepository
from ai_knowledge_platform.repositories.ingestion_run import (
    IngestionRunRepository,
)
from ai_knowledge_platform.repositories.ingestion_stage_run import (
    IngestionStageRunRepository,
)
from ai_knowledge_platform.repositories.user import UserRepository
from ai_knowledge_platform.services.ingestion.claims import RunClaim
from ai_knowledge_platform.services.ingestion.orchestrator import (
    IngestionOrchestrator,
)
from ai_knowledge_platform.services.ingestion.pipeline import (
    EXTRACTION_PIPELINE_DEFINITION,
)
from ai_knowledge_platform.services.ingestion.registry import (
    StageRegistration,
    StageRegistry,
)
from ai_knowledge_platform.services.ingestion.retry_policy import (
    StageRetryPolicy,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session


class FakeHeartbeat:
    """Represent a worker with confirmed lease ownership."""

    ownership_lost = False
    ownership_uncertain = False


def create_document(db: Session) -> Document:
    user = UserRepository(db).create(
        f"orchestrator-{uuid4()}@example.com"
    )

    return DocumentRepository(db).create(
        user_id=user.id,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        checksum_sha256="a" * 64,
        storage_key=f"users/{user.id}/documents/{uuid4()}",
    )


def test_orchestrator_recovers_interrupted_stage_with_postgres(
    db: Session,
) -> None:
    # 1. Create a document and ingestion run using the extraction pipeline.
    document = create_document(db)
    run_repository = IngestionRunRepository(db)
    pipeline = EXTRACTION_PIPELINE_DEFINITION

    run = run_repository.create_run(
        document_id=document.id,
        pipeline_version=pipeline.version,
        stages=pipeline.stages,
    )

    db.commit()

    # 2. Worker A claims the run and starts extraction.
    first_claim = run_repository.claim_next_run(
        worker_id="worker-a",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("extraction-v1",),
    )

    assert first_claim is not None
    assert first_claim.lease_token is not None

    old_token = first_claim.lease_token

    stage_repository = IngestionStageRunRepository(db)

    assert stage_repository.start_stage(
        ingestion_run_id=run.id,
        lease_token=old_token,
        stage=IngestionStage.EXTRACTION,
    )

    # 3. Simulate worker A losing its lease.
    db_now = db.scalar(select(func.clock_timestamp()))
    assert db_now is not None

    first_claim.lease_expires_at = db_now - timedelta(seconds=1)
    db.commit()

    # 4. Worker B reclaims the run with a new fencing token.
    second_claim = run_repository.claim_next_run(
        worker_id="worker-b",
        lease_duration=timedelta(minutes=2),
        supported_pipeline_versions=("extraction-v1",),
    )

    assert second_claim is not None
    assert second_claim.lease_token is not None
    assert second_claim.lease_token != old_token

    db.commit()

    claim = RunClaim(
        run_id=second_claim.id,
        document_id=second_claim.document_id,
        lease_token=second_claim.lease_token,
        worker_id="worker-b",
        pipeline_version=second_claim.pipeline_version,
        config_snapshot={},
    )

    # 5. Build the stage registry for the extraction pipeline.
    registry = StageRegistry({
        IngestionStage.EXTRACTION: StageRegistration(
            executor=MagicMock(),
            persistence_handler=MagicMock(),
        ),
    })

    orchestrator = IngestionOrchestrator(
        session_factory=lambda: Session(bind=db.get_bind()),
        pipelines={pipeline.version: pipeline},
        stage_registry=registry,
        retry_policy=StageRetryPolicy(
            max_attempts=3,
            base_delay_seconds=5,
            jitter_ratio=0,
        ),
        heartbeat_factory=MagicMock(),
    )

    # 6. Recover using an independent PostgreSQL transaction.
    permanent_failure = orchestrator._recover_interrupted_stages(
        claim=claim,
        pipeline=pipeline,
        heartbeat=FakeHeartbeat(),
    )

    # 7. Verify persisted recovery state.
    db.expire_all()

    recovered_stage = stage_repository.get_stage(
        ingestion_run_id=run.id,
        stage=IngestionStage.EXTRACTION,
    )

    assert recovered_stage is not None
    assert permanent_failure.permanent_failure is False
    assert permanent_failure.next_retry_at is not None
    assert recovered_stage.status == IngestionStageStatus.FAILED
    assert recovered_stage.attempt_count == 1
    assert recovered_stage.completed_at is not None
    assert recovered_stage.next_retry_at is not None
    assert recovered_stage.last_error is not None