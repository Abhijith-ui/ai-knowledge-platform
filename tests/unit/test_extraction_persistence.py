from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from ai_knowledge_platform.models.document import Document
from ai_knowledge_platform.models.ingestion_run import (
    IngestionRun,
    IngestionStage,
)
from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageRun,
    IngestionStageStatus,
)
from ai_knowledge_platform.models.user import User
from ai_knowledge_platform.repositories.document import DocumentRepository
from ai_knowledge_platform.repositories.document_content import (
    DocumentContentRepository,
)
from ai_knowledge_platform.repositories.document_page import (
    DocumentPageRepository,
)
from ai_knowledge_platform.repositories.ingestion_run import (
    IngestionRunRepository,
)
from ai_knowledge_platform.repositories.ingestion_stage_run import (
    IngestionStageRunRepository,
)
from ai_knowledge_platform.repositories.user import UserRepository
from ai_knowledge_platform.services.document_extraction import (
    ExtractedPage,
    ExtractionResult,
)
from ai_knowledge_platform.services.ingestion.context import StageContext
from ai_knowledge_platform.services.ingestion.exceptions import (
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.persistence.extraction import (
    ExtractionPersistenceHandler,
)
from ai_knowledge_platform.services.ingestion.pipeline import (
    EXTRACTION_PIPELINE_DEFINITION,
)
from ai_knowledge_platform.services.ingestion.results import StageResult
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker


def create_running_extraction(
    db: Session,
) -> tuple[IngestionRun, UUID]:
    """Create a document, claim its ingestion run, and start extraction."""
    user: User = UserRepository(db).create(f"extraction-{uuid4()}@example.com")

    document: Document = DocumentRepository(db).create(
        user_id=user.id,
        filename="notes.txt",
        content_type="text/plain",
        size_bytes=100,
        checksum_sha256="a" * 64,
        storage_key=f"users/{user.id}/documents/{uuid4()}",
    )

    run_repository = IngestionRunRepository(db)
    pipeline = EXTRACTION_PIPELINE_DEFINITION

    run = run_repository.create_run(
        document_id=document.id,
        pipeline_version=pipeline.version,
        stages=pipeline.stages,
    )

    claimed_run = run_repository.claim_next_run(
        worker_id="extraction-persistence-test",
        lease_duration=timedelta(minutes=5),
        supported_pipeline_versions=("extraction-v1",),
    )

    assert claimed_run is not None
    assert claimed_run.id == run.id
    assert claimed_run.lease_token is not None

    started = IngestionStageRunRepository(db).start_stage(
        ingestion_run_id=claimed_run.id,
        lease_token=claimed_run.lease_token,
        stage=IngestionStage.EXTRACTION,
    )

    assert started is True

    return claimed_run, claimed_run.lease_token


def create_handler(db: Session) -> ExtractionPersistenceHandler:
    """Create a handler using an independent SQLAlchemy session."""
    session_factory: Callable[[], Session] = sessionmaker(
        bind=db.get_bind(),
        expire_on_commit=False,
    )
    return ExtractionPersistenceHandler(session_factory=session_factory)


def create_context(run: IngestionRun, lease_token: UUID) -> StageContext:
    """Build the immutable extraction stage context."""
    return StageContext(
        ingestion_run_id=run.id,
        document_id=run.document_id,
        lease_token=lease_token,
        config_snapshot=dict(run.config_snapshot),
    )


def test_persist_extraction_saves_text_and_completes_stage(
    db: Session,
) -> None:
    run, lease_token = create_running_extraction(db)
    db.commit()

    context = create_context(run, lease_token)
    extraction = ExtractionResult(
        text="This is extracted document text.",
        character_count=len("This is extracted document text."),
    )
    result = StageResult(
        output=extraction,
        metrics={
            "character_count": extraction.character_count,
            "page_count": None,
            "pages_extracted": 0,
        },
    )

    create_handler(db).persist(context, result)

    db.expire_all()

    stage = db.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.ingestion_run_id == run.id,
            IngestionStageRun.stage == IngestionStage.EXTRACTION,
        )
    )

    refreshed_run = db.get(IngestionRun, run.id)

    assert stage is not None
    assert stage.status == IngestionStageStatus.SUCCEEDED
    assert stage.completed_at is not None
    assert stage.metrics["character_count"] == extraction.character_count

    assert refreshed_run is not None
    assert refreshed_run.content is not None
    assert refreshed_run.content.extracted_text == extraction.text
    assert refreshed_run.content.character_count == extraction.character_count
    assert refreshed_run.content.page_count is None
    assert refreshed_run.content.pages == []


def test_persist_pdf_extraction_saves_page_boundaries(
    db: Session,
) -> None:
    run, lease_token = create_running_extraction(db)
    db.commit()

    text = "First page.\nSecond page."
    extraction = ExtractionResult(
        text=text,
        character_count=len(text),
        page_count=2,
        pages=(
            ExtractedPage(
                page_number=1,
                text="First page.",
                start_char=0,
                end_char=11,
            ),
            ExtractedPage(
                page_number=2,
                text="Second page.",
                start_char=12,
                end_char=24,
            ),
        ),
    )

    result = StageResult(
        output=extraction,
        metrics={
            "character_count": extraction.character_count,
            "page_count": extraction.page_count,
            "pages_extracted": len(extraction.pages),
        },
    )

    create_handler(db).persist(
        create_context(run, lease_token),
        result,
    )

    db.expire_all()

    refreshed_run = db.get(IngestionRun, run.id)

    assert refreshed_run is not None
    assert refreshed_run.content is not None

    content = refreshed_run.content

    assert content.extracted_text == text
    assert content.page_count == 2
    assert len(content.pages) == 2

    assert [
        (page.page_number, page.start_char, page.end_char)
        for page in content.pages
    ] == [
        (1, 0, 11),
        (2, 12, 24),
    ]


def test_persist_rejects_invalid_fencing_token(db: Session) -> None:
    run, lease_token = create_running_extraction(db)
    db.commit()

    context = create_context(run, uuid4())
    extraction = ExtractionResult(
        text="Stale worker output.",
        character_count=len("Stale worker output."),
    )
    result = StageResult(output=extraction)

    with pytest.raises(StageOwnershipLostError):
        create_handler(db).persist(context, result)

    db.expire_all()

    refreshed_run = db.get(IngestionRun, run.id)

    assert refreshed_run is not None
    assert refreshed_run.content is None

    stage = db.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.ingestion_run_id == run.id,
            IngestionStageRun.stage == IngestionStage.EXTRACTION,
        )
    )

    assert stage is not None
    assert stage.status == IngestionStageStatus.RUNNING
    assert stage.completed_at is None


def test_persist_rejects_expired_lease(db: Session) -> None:
    run, lease_token = create_running_extraction(db)

    run.lease_expires_at = datetime.now(UTC) - timedelta(minutes=1)
    db.commit()

    context = create_context(run, lease_token)
    extraction = ExtractionResult(
        text="Expired worker output.",
        character_count=len("Expired worker output."),
    )
    result = StageResult(output=extraction)

    with pytest.raises(StageOwnershipLostError):
        create_handler(db).persist(context, result)

    db.expire_all()

    refreshed_run = db.get(IngestionRun, run.id)

    assert refreshed_run is not None
    assert refreshed_run.content is None

    stage = db.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.ingestion_run_id == run.id,
            IngestionStageRun.stage == IngestionStage.EXTRACTION,
        )
    )

    assert stage is not None
    assert stage.status == IngestionStageStatus.RUNNING
    assert stage.completed_at is None


def test_persist_rejects_non_running_stage(db: Session) -> None:
    user = UserRepository(db).create(f"pending-stage-{uuid4()}@example.com")

    document = DocumentRepository(db).create(
        user_id=user.id,
        filename="notes.txt",
        content_type="text/plain",
        size_bytes=100,
        checksum_sha256="a" * 64,
        storage_key=f"users/{user.id}/documents/{uuid4()}",
    )

    pipeline = EXTRACTION_PIPELINE_DEFINITION

    run = IngestionRunRepository(db).create_run(
        document_id=document.id,
        pipeline_version=pipeline.version,
        stages=pipeline.stages,
    )

    claimed_run = IngestionRunRepository(db).claim_next_run(
        worker_id="pending-stage-test",
        lease_duration=timedelta(minutes=5),
        supported_pipeline_versions=("extraction-v1",),
    )

    assert claimed_run is not None
    assert claimed_run.id == run.id
    assert claimed_run.lease_token is not None

    db.commit()

    context = create_context(claimed_run, claimed_run.lease_token)

    extraction = ExtractionResult(
        text="Output from a stage that never started.",
        character_count=len("Output from a stage that never started."),
    )

    with pytest.raises(StageOwnershipLostError):
        create_handler(db).persist(
            context,
            StageResult(output=extraction),
        )

    db.expire_all()

    refreshed_run = db.get(IngestionRun, run.id)

    assert refreshed_run is not None
    assert refreshed_run.content is None

    stage = db.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.ingestion_run_id == run.id,
            IngestionStageRun.stage == IngestionStage.EXTRACTION,
        )
    )

    assert stage is not None
    assert stage.status == IngestionStageStatus.PENDING
    assert stage.completed_at is None


def test_duplicate_content_rolls_back_stage_completion(
    db: Session,
) -> None:
    run, lease_token = create_running_extraction(db)

    existing_text = "Previously persisted extraction."

    DocumentContentRepository(db).create(
        ingestion_run_id=run.id,
        extracted_text=existing_text,
        character_count=len(existing_text),
        page_count=None,
    )

    db.commit()

    extraction = ExtractionResult(
        text="Duplicate extraction output.",
        character_count=len("Duplicate extraction output."),
    )

    with pytest.raises(IntegrityError):
        create_handler(db).persist(
            create_context(run, lease_token),
            StageResult(output=extraction),
        )

    db.expire_all()

    refreshed_run = db.get(IngestionRun, run.id)

    assert refreshed_run is not None
    assert refreshed_run.content is not None
    assert refreshed_run.content.extracted_text == existing_text

    stage = db.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.ingestion_run_id == run.id,
            IngestionStageRun.stage == IngestionStage.EXTRACTION,
        )
    )

    assert stage is not None
    assert stage.status == IngestionStageStatus.RUNNING
    assert stage.completed_at is None


def test_page_persistence_failure_rolls_back_entire_transaction(
    db: Session,
) -> None:
    run, lease_token = create_running_extraction(db)
    db.commit()

    text = "First page.\nSecond page."

    extraction = ExtractionResult(
        text=text,
        character_count=len(text),
        page_count=2,
        pages=(
            ExtractedPage(
                page_number=1,
                text="First page.",
                start_char=0,
                end_char=11,
            ),
            ExtractedPage(
                page_number=2,
                text="Second page.",
                start_char=12,
                end_char=24,
            ),
        ),
    )

    result = StageResult(output=extraction)

    with patch.object(
        DocumentPageRepository,
        "replace_for_content",
        side_effect=RuntimeError("Simulated page persistence failure."),
    ):
        with pytest.raises(
            RuntimeError,
            match="Simulated page persistence failure.",
        ):
            create_handler(db).persist(
                create_context(run, lease_token),
                result,
            )

    db.expire_all()

    refreshed_run = db.get(IngestionRun, run.id)

    assert refreshed_run is not None
    assert refreshed_run.content is None

    stage = db.scalar(
        select(IngestionStageRun).where(
            IngestionStageRun.ingestion_run_id == run.id,
            IngestionStageRun.stage == IngestionStage.EXTRACTION,
        )
    )

    assert stage is not None
    assert stage.status == IngestionStageStatus.RUNNING
    assert stage.completed_at is None