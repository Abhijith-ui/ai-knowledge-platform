from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
from ai_knowledge_platform.services.document_extraction import (
    DocumentTextExtractor,
    ExtractionResult,
)
from ai_knowledge_platform.services.ingestion.context import StageContext
from ai_knowledge_platform.services.ingestion.executors import (
    extraction as executor_module,
)
from ai_knowledge_platform.services.ingestion.executors.extraction import (
    DocumentNotFoundError,
    ExtractionStageExecutor,
)
from sqlalchemy.orm import Session


@pytest.fixture
def context() -> StageContext:
    return StageContext(
        ingestion_run_id=uuid4(),
        document_id=uuid4(),
        lease_token=uuid4(),
        config_snapshot={},
    )


@pytest.fixture
def extraction_result() -> ExtractionResult:
    return ExtractionResult(
        text="Extracted document text.",
        character_count=24,
        page_count=None,
        pages=(),
    )


@pytest.fixture
def db_session() -> MagicMock:
    return MagicMock(spec=Session)


def test_execute_returns_extraction_result_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
    context: StageContext,
    extraction_result: ExtractionResult,
    db_session: MagicMock,
) -> None:
    document = Mock(
        storage_key="documents/sample.txt",
        content_type="text/plain",
    )

    repository = Mock()
    repository.get_by_id.return_value = document

    monkeypatch.setattr(
        executor_module,
        "DocumentRepository",
        lambda db: repository,
    )

    extractor = Mock(spec=DocumentTextExtractor)
    extractor.extract.return_value = extraction_result

    executor = ExtractionStageExecutor(
        extractor=extractor,
        session_factory=lambda: db_session,
    )

    result = executor.execute(context)

    db_session.close.assert_called_once_with()

    extractor.extract.assert_called_once_with(
        storage_key="documents/sample.txt",
        content_type="text/plain",
    )

    assert result.output is extraction_result
    assert result.metrics == {
        "character_count": 24,
        "page_count": None,
        "pages_extracted": 0,
    }


def test_execute_closes_session_before_extraction(
    monkeypatch: pytest.MonkeyPatch,
    context: StageContext,
    extraction_result: ExtractionResult,
    db_session: MagicMock,
) -> None:
    document = Mock(
        storage_key="documents/sample.txt",
        content_type="text/plain",
    )

    repository = Mock()
    repository.get_by_id.return_value = document

    monkeypatch.setattr(
        executor_module,
        "DocumentRepository",
        lambda db: repository,
    )

    extractor = Mock(spec=DocumentTextExtractor)

    def extract_after_session_close(
        *,
        storage_key: str,
        content_type: str,
    ) -> ExtractionResult:
        db_session.close.assert_called_once_with()
        return extraction_result

    extractor.extract.side_effect = extract_after_session_close

    executor = ExtractionStageExecutor(
        extractor=extractor,
        session_factory=lambda: db_session,
    )

    executor.execute(context)


def test_execute_raises_when_document_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    context: StageContext,
    db_session: MagicMock,
) -> None:
    repository = Mock()
    repository.get_by_id.return_value = None

    monkeypatch.setattr(
        executor_module,
        "DocumentRepository",
        lambda db: repository,
    )

    extractor = Mock(spec=DocumentTextExtractor)

    executor = ExtractionStageExecutor(
        extractor=extractor,
        session_factory=lambda: db_session,
    )

    with pytest.raises(DocumentNotFoundError):
        executor.execute(context)

    db_session.close.assert_called_once_with()
    extractor.extract.assert_not_called()


def test_execute_closes_session_when_repository_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
    context: StageContext,
    db_session: MagicMock,
) -> None:
    repository = Mock()
    repository.get_by_id.side_effect = RuntimeError("Database failure")

    monkeypatch.setattr(
        executor_module,
        "DocumentRepository",
        lambda db: repository,
    )

    extractor = Mock(spec=DocumentTextExtractor)

    executor = ExtractionStageExecutor(
        extractor=extractor,
        session_factory=lambda: db_session,
    )

    with pytest.raises(RuntimeError, match="Database failure"):
        executor.execute(context)

    db_session.close.assert_called_once_with()
    extractor.extract.assert_not_called()


def test_execute_propagates_extraction_errors(
    monkeypatch: pytest.MonkeyPatch,
    context: StageContext,
    db_session: MagicMock,
) -> None:
    document = Mock(
        storage_key="documents/sample.txt",
        content_type="text/plain",
    )

    repository = Mock()
    repository.get_by_id.return_value = document

    monkeypatch.setattr(
        executor_module,
        "DocumentRepository",
        lambda db: repository,
    )

    extractor = Mock(spec=DocumentTextExtractor)
    extractor.extract.side_effect = ValueError("Invalid document")

    executor = ExtractionStageExecutor(
        extractor=extractor,
        session_factory=lambda: db_session,
    )

    with pytest.raises(ValueError, match="Invalid document"):
        executor.execute(context)

    db_session.close.assert_called_once_with()
