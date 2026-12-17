from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from ai_knowledge_platform.models.ingestion_run import (
    IngestionRunStatus,
    IngestionStage,
)
from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageStatus,
)
from ai_knowledge_platform.services.ingestion.claims import RunClaim
from ai_knowledge_platform.services.ingestion.context import StageContext
from ai_knowledge_platform.services.ingestion.exceptions import (
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.orchestrator import (
    IngestionOrchestrator,
    ProcessClaimOutcome,
    RecoveryOutcome,
)
from ai_knowledge_platform.services.ingestion.pipeline import (
    EXTRACTION_PIPELINE_DEFINITION,
    PipelineDefinition,
)
from ai_knowledge_platform.services.ingestion.registry import (
    StageRegistration,
    StageRegistry,
)
from ai_knowledge_platform.services.ingestion.results import StageResult
from ai_knowledge_platform.services.ingestion.retry_policy import (
    FailureDisposition,
    RetryDecision,
    StageRetryPolicy,
)


class FakeHeartbeat:
    """Simulate heartbeat lifecycle and ownership state."""

    def __init__(
        self,
        *,
        ownership_lost: bool = False,
        ownership_uncertain: bool = False,
        stop_successful: bool = True,
    ) -> None:
        self.ownership_lost = ownership_lost
        self.ownership_uncertain = ownership_uncertain
        self.stop_successful = stop_successful

        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self, timeout: float | None = None) -> None:
        """Simulate stopping the heartbeat thread."""
        if self.stop_successful:
            self.stopped = True

    @property
    def is_alive(self) -> bool:
        """Return whether the simulated heartbeat is still running."""
        return self.started and not self.stopped

    @property
    def ownership_available(self) -> bool:
        """Return whether ownership is confirmed and available."""
        return (
            not self.ownership_lost
            and not self.ownership_uncertain
        )


class FakeExecutor:
    """Provide a minimal stage executor for orchestrator tests."""

    def execute(self, context: StageContext) -> StageResult[None]:
        raise NotImplementedError


class FakePersistenceHandler:
    """Provide a minimal stage persistence handler."""

    def persist(
        self,
        context: StageContext,
        result: StageResult[None],
    ) -> None:
        raise NotImplementedError


def create_pipeline() -> PipelineDefinition:
    """Return the registered extraction-only pipeline used by these tests."""
    return EXTRACTION_PIPELINE_DEFINITION


def create_multi_stage_pipeline() -> PipelineDefinition:
    return PipelineDefinition(
        version="v2",
        stages=(
            IngestionStage.EXTRACTION,
            IngestionStage.STRUCTURE_ANALYSIS,
        ),
        dependencies={
            IngestionStage.STRUCTURE_ANALYSIS: frozenset({
                IngestionStage.EXTRACTION,
            }),
        },
    )


def create_registry() -> StageRegistry:
    registration: StageRegistration[None] = StageRegistration(
        executor=FakeExecutor(),
        persistence_handler=FakePersistenceHandler(),
    )

    return StageRegistry({
        IngestionStage.EXTRACTION: registration,
    })


def create_multi_stage_registry() -> StageRegistry:
    registration: StageRegistration[None] = StageRegistration(
        executor=FakeExecutor(),
        persistence_handler=FakePersistenceHandler(),
    )

    return StageRegistry({
        IngestionStage.EXTRACTION: registration,
        IngestionStage.STRUCTURE_ANALYSIS: registration,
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
    pipeline_version: str = "extraction-v1",
) -> RunClaim:
    return RunClaim(
        run_id=uuid4(),
        document_id=uuid4(),
        lease_token=uuid4(),
        worker_id="test-worker",
        pipeline_version=pipeline_version,
        config_snapshot={},
    )


def configure_process_claim(
    *,
    heartbeat: FakeHeartbeat | None = None,
) -> tuple[IngestionOrchestrator, RunClaim, FakeHeartbeat]:
    """Create an orchestrator configured for lifecycle tests."""

    orchestrator = create_orchestrator()
    claim = create_claim()
    fake_heartbeat = heartbeat or FakeHeartbeat()

    orchestrator.heartbeat_factory = MagicMock(
        return_value=fake_heartbeat,
    )

    return orchestrator, claim, fake_heartbeat


def create_session() -> MagicMock:
    """Create a mock session with a working transaction context."""

    session = MagicMock()
    session.begin.return_value.__enter__ = MagicMock()
    session.begin.return_value.__exit__ = MagicMock(return_value=False)

    return session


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
        version="extraction-v1",
        stages=(
            IngestionStage.EXTRACTION,
            IngestionStage.CHUNKING,
        ),
        dependencies={},
    )

    with pytest.raises(ValueError, match="unregistered stages"):
        IngestionOrchestrator(
            session_factory=MagicMock(),
            pipelines={"extraction-v1": pipeline},
            stage_registry=create_registry(),
            retry_policy=StageRetryPolicy(),
            heartbeat_factory=MagicMock(),
        )


def test_resolve_pipeline_returns_matching_version() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()

    assert orchestrator._resolve_pipeline(claim).version == "extraction-v1"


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

    session = create_session()
    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        outcome = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=heartbeat,
        )

    recovery_kwargs = repository.recover_interrupted_stage.call_args.kwargs

    assert outcome == RecoveryOutcome(
        permanent_failure=False,
        next_retry_at=recovery_kwargs["next_retry_at"],
    )

    assert outcome.next_retry_at is not None
    assert recovery_kwargs["ingestion_run_id"] == claim.run_id
    assert recovery_kwargs["lease_token"] == claim.lease_token
    assert recovery_kwargs["stage"] == IngestionStage.EXTRACTION
    assert recovery_kwargs["next_retry_at"] is not None

    repository.recover_interrupted_stage.assert_called_once()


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

    session = create_session()
    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        outcome = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=heartbeat,
        )

    assert outcome == RecoveryOutcome(
        permanent_failure=True,
        next_retry_at=None,
    )

    recovery_kwargs = repository.recover_interrupted_stage.call_args.kwargs
    assert recovery_kwargs["next_retry_at"] is None


def test_recovery_stops_when_database_ownership_is_lost() -> None:
    orchestrator = create_orchestrator()
    claim = create_claim()
    pipeline = orchestrator._resolve_pipeline(claim)

    repository = MagicMock()
    repository.get_owned_stage_for_update.return_value = None

    session = create_session()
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

    session = create_session()
    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        outcome = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=FakeHeartbeat(),
        )

    assert outcome == RecoveryOutcome(
        permanent_failure=False,
        next_retry_at=None,
    )

    repository.recover_interrupted_stage.assert_not_called()


def test_recovery_selects_latest_retry_timestamp() -> None:
    orchestrator = IngestionOrchestrator(
        session_factory=MagicMock(),
        pipelines={
            "v2": create_multi_stage_pipeline(),
        },
        stage_registry=create_multi_stage_registry(),
        retry_policy=StageRetryPolicy(
            max_attempts=3,
            base_delay_seconds=5,
            jitter_ratio=0,
        ),
        heartbeat_factory=MagicMock(),
    )

    claim = create_claim(pipeline_version="v2")
    pipeline = orchestrator._resolve_pipeline(claim)

    now = datetime.now(UTC)

    extraction_run = SimpleNamespace(
        status=IngestionStageStatus.RUNNING,
        attempt_count=1,
    )

    structure_run = SimpleNamespace(
        status=IngestionStageStatus.RUNNING,
        attempt_count=2,
    )

    repository = MagicMock()
    repository.get_owned_stage_for_update.side_effect = [
        (extraction_run, now),
        (structure_run, now),
    ]
    repository.recover_interrupted_stage.return_value = True

    session = create_session()
    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        outcome = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=FakeHeartbeat(),
        )

    recovery_calls = repository.recover_interrupted_stage.call_args_list

    assert len(recovery_calls) == 2

    extraction_retry_at = recovery_calls[0].kwargs["next_retry_at"]
    structure_retry_at = recovery_calls[1].kwargs["next_retry_at"]

    assert extraction_retry_at is not None
    assert structure_retry_at is not None
    assert extraction_retry_at < structure_retry_at

    assert outcome == RecoveryOutcome(
        permanent_failure=False,
        next_retry_at=structure_retry_at,
    )


def test_recovery_permanent_failure_takes_precedence_over_retry() -> None:
    orchestrator = IngestionOrchestrator(
        session_factory=MagicMock(),
        pipelines={"v2": create_multi_stage_pipeline()},
        stage_registry=create_multi_stage_registry(),
        retry_policy=StageRetryPolicy(
            max_attempts=3,
            base_delay_seconds=5,
            jitter_ratio=0,
        ),
        heartbeat_factory=MagicMock(),
    )

    claim = create_claim(pipeline_version="v2")
    pipeline = orchestrator._resolve_pipeline(claim)

    now = datetime.now(UTC)

    extraction_run = SimpleNamespace(
        status=IngestionStageStatus.RUNNING,
        attempt_count=3,
    )

    structure_run = SimpleNamespace(
        status=IngestionStageStatus.RUNNING,
        attempt_count=1,
    )

    repository = MagicMock()
    repository.get_owned_stage_for_update.side_effect = [
        (extraction_run, now),
        (structure_run, now),
    ]
    repository.recover_interrupted_stage.return_value = True

    session = create_session()
    orchestrator.session_factory = MagicMock(return_value=session)

    with patch(
        "ai_knowledge_platform.services.ingestion.orchestrator."
        "IngestionStageRunRepository",
        return_value=repository,
    ):
        outcome = orchestrator._recover_interrupted_stages(
            claim=claim,
            pipeline=pipeline,
            heartbeat=FakeHeartbeat(),
        )

    assert repository.recover_interrupted_stage.call_count == 2

    assert outcome == RecoveryOutcome(
        permanent_failure=True,
        next_retry_at=None,
    )

    recovery_calls = repository.recover_interrupted_stage.call_args_list

    assert recovery_calls[0].kwargs["next_retry_at"] is None
    assert recovery_calls[1].kwargs["next_retry_at"] is not None


def test_process_claim_succeeds_when_all_stages_succeed() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=False,
                next_retry_at=None,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
            return_value=None,
        ) as execute_stage,
        patch.object(
            orchestrator,
            "_transition_run",
            return_value=True,
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.SUCCEEDED
    assert heartbeat.started
    assert heartbeat.stopped

    execute_stage.assert_called_once()

    transition_run.assert_called_once_with(
        claim=claim,
        status=IngestionRunStatus.SUCCEEDED,
        required_stages=(IngestionStage.EXTRACTION,),
    )


def test_process_claim_defers_when_recovery_schedules_retry() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()
    retry_at = datetime.now(UTC)

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=False,
                next_retry_at=retry_at,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
        ) as execute_stage,
        patch.object(
            orchestrator,
            "_transition_run",
            return_value=True,
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.DEFERRED
    assert heartbeat.stopped

    execute_stage.assert_not_called()

    transition_run.assert_called_once_with(
        claim=claim,
        status=IngestionRunStatus.QUEUED,
        available_at=retry_at,
    )


def test_process_claim_fails_when_recovery_detects_permanent_failure() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=True,
                next_retry_at=None,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
        ) as execute_stage,
        patch.object(
            orchestrator,
            "_transition_run",
            return_value=True,
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.FAILED
    assert heartbeat.stopped

    execute_stage.assert_not_called()

    transition_run.assert_called_once_with(
        claim=claim,
        status=IngestionRunStatus.FAILED,
    )


def test_process_claim_defers_after_retryable_stage_failure() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()
    retry_at = datetime.now(UTC)

    retry_decision = RetryDecision(
        disposition=FailureDisposition.RETRY,
        next_retry_at=retry_at,
    )

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=False,
                next_retry_at=None,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
            side_effect=RuntimeError("Temporary execution failure"),
        ),
        patch.object(
            orchestrator,
            "_handle_stage_failure",
            return_value=retry_decision,
        ) as handle_failure,
        patch.object(
            orchestrator,
            "_transition_run",
            return_value=True,
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.DEFERRED
    assert heartbeat.stopped

    handle_failure.assert_called_once()

    transition_run.assert_called_once_with(
        claim=claim,
        status=IngestionRunStatus.QUEUED,
        available_at=retry_at,
    )


def test_process_claim_fails_after_permanent_stage_failure() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()

    permanent_decision = RetryDecision(
        disposition=FailureDisposition.PERMANENT,
        next_retry_at=None,
    )

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=False,
                next_retry_at=None,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
            side_effect=ValueError("Invalid document content"),
        ),
        patch.object(
            orchestrator,
            "_handle_stage_failure",
            return_value=permanent_decision,
        ),
        patch.object(
            orchestrator,
            "_transition_run",
            return_value=True,
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.FAILED
    assert heartbeat.stopped

    transition_run.assert_called_once_with(
        claim=claim,
        status=IngestionRunStatus.FAILED,
    )


def test_process_claim_does_not_transition_after_ownership_loss() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=False,
                next_retry_at=None,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
            side_effect=StageOwnershipLostError(
                "Worker ownership lost",
            ),
        ),
        patch.object(
            orchestrator,
            "_transition_run",
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.OWNERSHIP_LOST
    assert heartbeat.stopped

    transition_run.assert_not_called()


def test_process_claim_does_not_transition_if_heartbeat_cannot_stop() -> None:
    orchestrator, claim, heartbeat = configure_process_claim(
        heartbeat=FakeHeartbeat(stop_successful=False),
    )

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            return_value=RecoveryOutcome(
                permanent_failure=False,
                next_retry_at=None,
            ),
        ),
        patch.object(
            orchestrator,
            "_execute_stage",
            return_value=None,
        ),
        patch.object(
            orchestrator,
            "_transition_run",
        ) as transition_run,
    ):
        outcome = orchestrator.process_claim(claim)

    assert outcome == ProcessClaimOutcome.OWNERSHIP_LOST
    assert heartbeat.started
    assert not heartbeat.stopped
    assert heartbeat.is_alive

    transition_run.assert_not_called()


def test_process_claim_stops_heartbeat_when_unexpected_error_occurs() -> None:
    orchestrator, claim, heartbeat = configure_process_claim()

    with (
        patch.object(
            orchestrator,
            "_recover_interrupted_stages",
            side_effect=RuntimeError("Unexpected recovery error"),
        ),
        pytest.raises(RuntimeError, match="Unexpected recovery error"),
    ):
        orchestrator.process_claim(claim)

    assert heartbeat.started
    assert heartbeat.stopped