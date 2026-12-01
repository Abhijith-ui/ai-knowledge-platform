from collections.abc import Callable

from sqlalchemy.orm import Session

from ai_knowledge_platform.db.session import SessionLocal
from ai_knowledge_platform.repositories.document import DocumentRepository
from ai_knowledge_platform.services.document_extraction import (
    DocumentTextExtractor,
    ExtractionResult,
)
from ai_knowledge_platform.services.ingestion.context import StageContext
from ai_knowledge_platform.services.ingestion.contracts import StageExecutor
from ai_knowledge_platform.services.ingestion.results import StageResult


class DocumentNotFoundError(LookupError):
    """Raised when an ingestion document cannot be found."""


class ExtractionStageExecutor(StageExecutor[ExtractionResult]):
    """Execute document extraction for an ingestion run."""

    def __init__(
        self,
        *,
        extractor: DocumentTextExtractor,
        session_factory: Callable[[], Session] = SessionLocal,
    ) -> None:
        self.extractor = extractor
        self.session_factory = session_factory

    def execute(
        self,
        context: StageContext,
    ) -> StageResult[ExtractionResult]:
        """Retrieve document metadata and extract its contents."""

        db = self.session_factory()

        try:
            repository = DocumentRepository(db)
            document = repository.get_by_id(context.document_id)

            if document is None:
                raise DocumentNotFoundError(
                    f"Document {context.document_id} was not found."
                )

            # Copy scalar values before closing the session.
            storage_key = document.storage_key
            content_type = document.content_type

        finally:
            db.close()

        # Extraction happens outside the database session.
        extraction = self.extractor.extract(
            storage_key=storage_key,
            content_type=content_type,
        )

        return StageResult(
            output=extraction,
            metrics={
                "character_count": extraction.character_count,
                "page_count": extraction.page_count,
                "pages_extracted": len(extraction.pages),
            },
        )
