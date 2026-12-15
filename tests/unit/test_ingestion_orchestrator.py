
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from ai_knowledge_platform.models.ingestion_run import IngestionStage
from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageStatus,
)
from ai_knowledge_platform.services.ingestion.claims import RunClaim
from ai_knowledge_platform.services.ingestion.exceptions import (
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.orchestrator import (
    IngestionOrchestrator,
)
from ai_knowledge_platform.services.ingestion.pipeline import (
    PipelineDefinition,
)
from ai_knowledge_platform.services.ingestion.registry import (
    StageRegistration,
    StageRegistry,
)
from ai_knowledge_platform.services.ingestion.retry_policy import (
    StageRetryPolicy,
)


class FakeHeartbeat:
    """Represent heartbeat ownership state in orchestrator tests."""

    def __init__(
        self,
        *,
        ownership_lost: bool = False,
        ownership_uncertain: bool = False,
    ) -> None:
        self.ownership_lost = ownership_lost
        self.ownership_uncertain = ownership_uncertain


class FakeExecutor:
    """Provide a minimal stage executor for registry validation."""

    def execute(self, context: object) -> object:
        raise NotImplementedError


class FakePersistenceHandler:
    """Provide a minimal stage persistence handler."""

    def persist(self, context: object, result: object) -> None:
        raise NotImplementedError


def create_pipeline() -> PipelineDefinition:
    return PipelineDefinition(
        version="v1",
        stages=(IngestionStage.EXTRACTION,),
        dependencies={},
    )


def create_registry() -> StageRegistry:
    registration = StageRegistration(
        executor=FakeExecutor(),
        persistence_handler=FakePersistenceHandler(),
    )

    return StageRegistry({
        IngestionStage.EXTRACTION: registration,
    })


def create_orchestrator(
    *,
    pipelines: dict[str, PipelineDefinition] | None = None,
) -> IngestionOrchestrator:
    pipeline = create_pipeline()

    return IngestionOrchestrator(
        session_factory=MagicMock(),
        pipelines=pipelines if pipelines is not None else {
            pipeline.version: pipeline,
        },
        stage_registry=create_registry(),
        retry_policy=StageRetryPolicy(
            max_attempts=3,
            base_delay_seconds=5,
            jitter_ratio=0,
        ),
        heartbeat_factory=MagicMock(),
    )


def create_claim(
    *,
    pipeline_version: str = "v1",
) -> RunClaim:
    return RunClaim(
        run_id=uuid4(),
        document_id=uuid4(),
        lease_token=uuid4(),
        worker_id="test-worker",
        pipeline_version=pipeline_version,
        config_snapshot={},
    )


def test_orchestrator_rejects_empty_pipeline_registry() -> None:
    with pytest.raises(ValueError, match="At least one pipeline"):
        IngestionOrchestrator(
            session_factory=MagicMock(),
            pipelines={},
            stage_registry=create_registry(),
            retry_policy=StageRetryPolicy(),
            heartbeat_factory=MagicMock(),
        )


def test_orchestrator_rejects_pipeline_version_mismatch() -> None:
    pipeline = create_pipeline()

    with pytest.raises(ValueError, match="does not match"):
        IngestionOrchestrator(
            session_factory=MagicMock(),
            pipelines={"v2": pipeline},
            stage_registry=create_registry(),
            retry_policy=StageRetryPolicy(),
            heartbeat_factory=MagicMock(),
        )


def test_orchestrator_rejects_unregistered_pipeline_stage() -> None:
    pipeline = PipelineDefinition(
        version="v1",
        stages=(
            IngestionStage.EXTRACTION,
            IngestionStage.CHUNKING,
        ),
        dependencies={},
    )

    with pytest.raises(ValueError, match="unregistered stages"):
        IngestionOrchestrator(
            session_factory=MagicMock(),
            pipelines={"v1": pipeline},
            stage_registry=create_registry(),
            retry_policy=StageRetryPolicy(),
            heartbeat_factory=MagicMock(),
        )


def test_resolve_pipeline_returns_matching_version() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()

    assert orchestrator._resolve_pipeline(claim).version == "v1"


def test_resolve_pipeline_rejects_unsupported_version() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim(pipeline_version="v2")

    with pytest.raises(ValueError, match="Unsupported pipeline version"):
        orchestrator._resolve_pipeline(claim)


def test_ensure_ownership_rejects_lost_ownership() -> None:
    heartbeat = FakeHeartbeat(ownership_lost=True)

    with pytest.raises(StageOwnershipLostError, match="lost ownership"):
        IngestionOrchestrator._ensure_ownership(heartbeat)


def test_ensure_ownership_rejects_uncertain_ownership() -> None:
    heartbeat = FakeHeartbeat(ownership_uncertain=True)

    with pytest.raises(StageOwnershipLostError, match="cannot confirm"):
        IngestionOrchestrator._ensure_ownership(heartbeat)


def test_ensure_ownership_accepts_confirmed_ownership() -> None:
    heartbeat = FakeHeartbeat()

    IngestionOrchestrator._ensure_ownership(heartbeat)


def test_recovery_schedules_retry_for_interrupted_stage() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()
    pipeline = orchestrator._resolve_pipeline(claim)
    heartbeat = FakeHeartbeat()

    now = datetime.now(UTC)
    stage_run = SimpleNamespace(
        status=IngestionStageStatus.RUNNING,
        attempt_count=1,
    )

    repository = MagicMock()
    repository.get_owned_stage_for_update.return_value = (
        stage_run,
        now,
    )
    repository.recover_interrupted_stage.return_value = True

    session = MagicMock()
    session.begin.return_value.__enter__ = MagicMock()
    session.begin.return_value.__exit__ = MagicMock(return_value=False)

    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        permanent_failure = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=heartbeat,
        )

    assert permanent_failure is False

    repository.recover_interrupted_stage.assert_called_once()

    recovery_kwargs = (
        repository.recover_interrupted_stage.call_args.kwargs
    )

    assert recovery_kwargs["ingestion_run_id"] == claim.run_id
    assert recovery_kwargs["lease_token"] == claim.lease_token
    assert recovery_kwargs["stage"] == IngestionStage.EXTRACTION
    assert recovery_kwargs["next_retry_at"] is not None


def test_recovery_returns_permanent_failure_after_retry_exhaustion() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()
    pipeline = orchestrator._resolve_pipeline(claim)
    heartbeat = FakeHeartbeat()

    stage_run = SimpleNamespace(
        status=IngestionStageStatus.RUNNING,
        attempt_count=3,
    )

    repository = MagicMock()
    repository.get_owned_stage_for_update.return_value = (
        stage_run,
        datetime.now(UTC),
    )
    repository.recover_interrupted_stage.return_value = True

    session = MagicMock()
    session.begin.return_value.__enter__ = MagicMock()
    session.begin.return_value.__exit__ = MagicMock(return_value=False)

    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        permanent_failure = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=heartbeat,
        )

    assert permanent_failure is True

    recovery_kwargs = (
        repository.recover_interrupted_stage.call_args.kwargs
    )

    assert recovery_kwargs["next_retry_at"] is None


def test_recovery_stops_when_database_ownership_is_lost() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()
    pipeline = orchestrator._resolve_pipeline(claim)

    repository = MagicMock()
    repository.get_owned_stage_for_update.return_value = None

    session = MagicMock()
    session.begin.return_value.__enter__ = MagicMock()
    session.begin.return_value.__exit__ = MagicMock(return_value=False)

    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        with pytest.raises(StageOwnershipLostError):
            orchestrator._recover_interrupted_stages(
                claim=claim,
                pipeline=pipeline,
                heartbeat=FakeHeartbeat(),
            )

    repository.recover_interrupted_stage.assert_not_called()


def test_recovery_skips_stages_that_are_not_running() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()
    pipeline = orchestrator._resolve_pipeline(claim)

    stage_run = SimpleNamespace(
        status=IngestionStageStatus.PENDING,
        attempt_count=0,
    )

    repository = MagicMock()
    repository.get_owned_stage_for_update.return_value = (
        stage_run,
        datetime.now(UTC),
    )

    session = MagicMock()
    session.begin.return_value.__enter__ = MagicMock()
    session.begin.return_value.__exit__ = MagicMock(return_value=False)

    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        permanent_failure = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=FakeHeartbeat(),
        )

    assert permanent_failure is False
    repository.recover_interrupted_stage.assert_not_called()
