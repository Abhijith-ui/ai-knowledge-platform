from collections.abc import Callable

from ai_knowledge_platform.db.session import SessionLocal
from ai_knowledge_platform.models.ingestion_run import IngestionStage
from ai_knowledge_platform.repositories.document_content import (
    DocumentContentRepository,
)
from ai_knowledge_platform.repositories.document_page import (
    DocumentPageRepository,
    PageBoundary,
)
from ai_knowledge_platform.repositories.ingestion_stage_run import (
    IngestionStageRunRepository,
)
from ai_knowledge_platform.services.document_extraction import ExtractionResult
from ai_knowledge_platform.services.ingestion.context import StageContext
from ai_knowledge_platform.services.ingestion.exceptions import (
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.results import StageResult
from sqlalchemy.orm import Session


class ExtractionPersistenceHandler:
    """Persist extraction output and complete its ingestion stage atomically."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session] = SessionLocal,
    ) -> None:
        self.session_factory = session_factory

    def persist(
        self,
        context: StageContext,
        result: StageResult[ExtractionResult],
    ) -> None:
        """Persist extracted content and complete the extraction stage."""

        if not isinstance(result.output, ExtractionResult):
            raise TypeError("Extraction stage output must be an ExtractionResult.")

        extraction = result.output
        db = self.session_factory()

        try:
            stage_repository = IngestionStageRunRepository(db)

            completed = stage_repository.complete_stage(
                ingestion_run_id=context.ingestion_run_id,
                lease_token=context.lease_token,
                stage=IngestionStage.EXTRACTION,
                metrics=dict(result.metrics),
            )

            if not completed:
                raise StageOwnershipLostError(
                    "Cannot persist extraction output: "
                    "worker ownership was lost or extraction stage "
                    "is not running."
                )

            content = DocumentContentRepository(db).create(
                ingestion_run_id=context.ingestion_run_id,
                extracted_text=extraction.text,
                character_count=extraction.character_count,
                page_count=extraction.page_count,
            )

            page_boundaries: list[PageBoundary] = [
                (
                    page.page_number,
                    page.start_char,
                    page.end_char,
                )
                for page in extraction.pages
            ]

            DocumentPageRepository(db).replace_for_content(
                document_content_id=content.id,
                pages=page_boundaries,
            )

            db.commit()

        except Exception:
            db.rollback()
            raise

        finally:
            db.close()
