
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Protocol

from sqlalchemy.orm import Session

from ai_knowledge_platform.models.ingestion_run import (
    IngestionRunStatus,
    IngestionStage,
)
from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageStatus,
)
from ai_knowledge_platform.repositories.ingestion_run import (
    IngestionRunRepository,
)
from ai_knowledge_platform.repositories.ingestion_stage_run import (
    IngestionStageRunRepository,
)
from ai_knowledge_platform.services.ingestion.claims import RunClaim
from ai_knowledge_platform.services.ingestion.context import StageContext
from ai_knowledge_platform.services.ingestion.exceptions import (
    RetryableStageError,
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.heartbeat import LeaseHeartbeat
from ai_knowledge_platform.services.ingestion.pipeline import PipelineDefinition
from ai_knowledge_platform.services.ingestion.registry import StageRegistry
from ai_knowledge_platform.services.ingestion.retry_policy import (
    FailureDisposition,
    RetryDecision,
    StageRetryPolicy,
)


class HeartbeatOwnership(Protocol):
    """Expose heartbeat ownership state required by the orchestrator."""

    @property
    def ownership_lost(self) -> bool: ...

    @property
    def ownership_uncertain(self) -> bool: ...


class ProcessClaimOutcome(str, Enum):
    """Represent the result of processing an ingestion run."""

    SUCCEEDED = "succeeded"
    DEFERRED = "deferred"
    FAILED = "failed"
    OWNERSHIP_LOST = "ownership_lost"


@dataclass(frozen=True, slots=True)
class RecoveryOutcome:
    """Summarize the recovery of interrupted pipeline stages."""

    permanent_failure: bool
    next_retry_at: datetime | None


class IngestionOrchestrator:
    """Coordinate the lifecycle of a versioned ingestion run."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        pipelines: Mapping[str, PipelineDefinition],
        stage_registry: StageRegistry,
        retry_policy: StageRetryPolicy,
        heartbeat_factory: Callable[[RunClaim], LeaseHeartbeat],
    ) -> None:
        """Initialize the orchestrator and validate its dependencies."""

        if not pipelines:
            raise ValueError("At least one pipeline definition is required.")

        self.session_factory = session_factory
        self.pipelines = MappingProxyType(dict(pipelines))
        self.stage_registry = stage_registry
        self.retry_policy = retry_policy
        self.heartbeat_factory = heartbeat_factory

        for version, pipeline in self.pipelines.items():
            if version != pipeline.version:
                raise ValueError(
                    f"Pipeline registry key '{version}' does not match "
                    f"definition version '{pipeline.version}'."
                )

            self.stage_registry.validate_pipeline(pipeline)

    def _resolve_pipeline(
        self,
        claim: RunClaim,
    ) -> PipelineDefinition:
        """Resolve the exact pipeline version assigned to a run."""

        pipeline = self.pipelines.get(claim.pipeline_version)

        if pipeline is None:
            raise ValueError(
                f"Unsupported pipeline version: {claim.pipeline_version}"
            )

        if pipeline.version != claim.pipeline_version:
            raise RuntimeError(
                "Resolved pipeline version does not match the run claim."
            )

        return pipeline

    @staticmethod
    def _ensure_ownership(
        heartbeat: HeartbeatOwnership,
    ) -> None:
        """Prevent processing when worker ownership is not confirmed."""

        if heartbeat.ownership_lost:
            raise StageOwnershipLostError(
                "Worker lost ownership of the ingestion run."
            )

        if heartbeat.ownership_uncertain:
            raise StageOwnershipLostError(
                "Worker cannot confirm ownership of the ingestion run."
            )

    @contextmanager
    def _session_scope(self) -> Iterator[Session]:
        """Provide a short-lived session with an atomic transaction."""

        session = self.session_factory()

        try:
            with session.begin():
                yield session
        finally:
            session.close()

    def _recover_interrupted_stages(
        self,
        *,
        claim: RunClaim,
        pipeline: PipelineDefinition,
        heartbeat: HeartbeatOwnership,
    ) -> RecoveryOutcome:
        """
        Recover stages left running by a worker that lost its lease.

        All interrupted stages are recovered before returning. Permanent
        failure takes precedence over retry scheduling.
        """

        permanent_failure = False
        retry_timestamps: list[datetime] = []

        for stage in pipeline.ordered_stages:
            self._ensure_ownership(heartbeat)

            with self._session_scope() as session:
                stage_repository = IngestionStageRunRepository(session)

                owned_stage = stage_repository.get_owned_stage_for_update(
                    ingestion_run_id=claim.run_id,
                    lease_token=claim.lease_token,
                    stage=stage,
                )

                if owned_stage is None:
                    raise StageOwnershipLostError(
                        "Worker no longer owns the ingestion run."
                    )

                stage_run, now = owned_stage

                if stage_run.status != IngestionStageStatus.RUNNING:
                    continue

                decision = self.retry_policy.evaluate(
                    error=RetryableStageError(
                        "Stage execution was interrupted by worker failure."
                    ),
                    attempt_count=stage_run.attempt_count,
                    now=now,
                )

                if decision.disposition == FailureDisposition.OWNERSHIP_LOST:
                    raise StageOwnershipLostError(
                        "Worker ownership was lost during stage recovery."
                    )

                self._ensure_ownership(heartbeat)

                recovered = stage_repository.recover_interrupted_stage(
                    ingestion_run_id=claim.run_id,
                    lease_token=claim.lease_token,
                    stage=stage,
                    next_retry_at=decision.next_retry_at,
                )

                if not recovered:
                    raise StageOwnershipLostError(
                        f"Unable to recover interrupted stage: {stage.value}"
                    )

                if decision.disposition == FailureDisposition.PERMANENT:
                    permanent_failure = True

                elif decision.next_retry_at is not None:
                    retry_timestamps.append(decision.next_retry_at)

        return RecoveryOutcome(
            permanent_failure=permanent_failure,
            next_retry_at=(
                max(retry_timestamps)
                if retry_timestamps and not permanent_failure
                else None
            ),
        )

    def _execute_stage(
        self,
        *,
        claim: RunClaim,
        stage: IngestionStage,
        heartbeat: HeartbeatOwnership,
    ) -> datetime | None:
        """Execute and persist one eligible ingestion stage."""

        self._ensure_ownership(heartbeat)

        with self._session_scope() as session:
            stage_repository = IngestionStageRunRepository(session)

            started = stage_repository.start_stage(
                ingestion_run_id=claim.run_id,
                lease_token=claim.lease_token,
                stage=stage,
            )

            if not started:
                owned_stage = stage_repository.get_owned_stage_for_update(
                    ingestion_run_id=claim.run_id,
                    lease_token=claim.lease_token,
                    stage=stage,
                )

                if owned_stage is None:
                    raise StageOwnershipLostError(
                        "Worker no longer owns the ingestion run."
                    )

                stage_run, now = owned_stage

                if stage_run.status == IngestionStageStatus.SUCCEEDED:
                    return None

                if (
                    stage_run.status == IngestionStageStatus.FAILED
                    and stage_run.next_retry_at is not None
                    and stage_run.next_retry_at > now
                ):
                    return stage_run.next_retry_at

                raise RuntimeError(
                    f"Stage is not eligible for execution: {stage.value}"
                )

        context = StageContext(
            ingestion_run_id=claim.run_id,
            document_id=claim.document_id,
            lease_token=claim.lease_token,
            config_snapshot=claim.config_snapshot,
        )

        registration = self.stage_registry.get(stage)

        self._ensure_ownership(heartbeat)

        result = registration.executor.execute(context)

        self._ensure_ownership(heartbeat)

        registration.persistence_handler.persist(context, result)

        self._ensure_ownership(heartbeat)

        return None

    def _handle_stage_failure(
        self,
        *,
        claim: RunClaim,
        stage: IngestionStage,
        error: Exception,
        heartbeat: HeartbeatOwnership,
    ) -> RetryDecision:
        """Classify and persist a stage failure."""

        if isinstance(error, StageOwnershipLostError):
            raise error

        self._ensure_ownership(heartbeat)

        with self._session_scope() as session:
            stage_repository = IngestionStageRunRepository(session)

            owned_stage = stage_repository.get_owned_stage_for_update(
                ingestion_run_id=claim.run_id,
                lease_token=claim.lease_token,
                stage=stage,
            )

            if owned_stage is None:
                raise StageOwnershipLostError(
                    "Worker no longer owns the ingestion run."
                ) from error

            stage_run, now = owned_stage

            if stage_run.status != IngestionStageStatus.RUNNING:
                raise RuntimeError(
                    f"Cannot fail stage that is not running: {stage.value}"
                ) from error

            decision = self.retry_policy.evaluate(
                error=error,
                attempt_count=stage_run.attempt_count,
                now=now,
            )

            if decision.disposition == FailureDisposition.OWNERSHIP_LOST:
                raise StageOwnershipLostError(
                    "Worker ownership was lost during failure handling."
                ) from error

            self._ensure_ownership(heartbeat)

            failed = stage_repository.fail_stage(
                ingestion_run_id=claim.run_id,
                lease_token=claim.lease_token,
                stage=stage,
                error_message=f"{type(error).__name__}: {error}"[:4000],
                next_retry_at=decision.next_retry_at,
            )

            if not failed:
                raise StageOwnershipLostError(
                    "Unable to persist stage failure because ownership was lost."
                ) from error

        return decision

    def _stop_heartbeat(
        self,
        heartbeat: LeaseHeartbeat,
    ) -> bool:
        """Stop heartbeat and verify that ownership remains available."""

        heartbeat.stop(timeout=10.0)

        if heartbeat.is_alive:
            return False

        return heartbeat.ownership_available

    def process_claim(self, claim: RunClaim) -> ProcessClaimOutcome:
        """Process one claimed ingestion run through its complete lifecycle."""

        heartbeat = self.heartbeat_factory(claim)
        heartbeat.start()

        try:
            self._ensure_ownership(heartbeat)
            pipeline = self._resolve_pipeline(claim)

            recovery = self._recover_interrupted_stages(
                claim=claim,
                pipeline=pipeline,
                heartbeat=heartbeat,
            )

            if recovery.permanent_failure:
                if not self._stop_heartbeat(heartbeat):
                    return ProcessClaimOutcome.OWNERSHIP_LOST

                transitioned = self._transition_run(
                    claim=claim,
                    status=IngestionRunStatus.FAILED,
                )

                return (
                    ProcessClaimOutcome.FAILED
                    if transitioned
                    else ProcessClaimOutcome.OWNERSHIP_LOST
                )

            if recovery.next_retry_at is not None:
                if not self._stop_heartbeat(heartbeat):
                    return ProcessClaimOutcome.OWNERSHIP_LOST

                transitioned = self._transition_run(
                    claim=claim,
                    status=IngestionRunStatus.QUEUED,
                    available_at=recovery.next_retry_at,
                )

                return (
                    ProcessClaimOutcome.DEFERRED
                    if transitioned
                    else ProcessClaimOutcome.OWNERSHIP_LOST
                )

            for stage in pipeline.ordered_stages:
                try:
                    retry_at = self._execute_stage(
                        claim=claim,
                        stage=stage,
                        heartbeat=heartbeat,
                    )

                except StageOwnershipLostError:
                    self._stop_heartbeat(heartbeat)
                    return ProcessClaimOutcome.OWNERSHIP_LOST

                except Exception as error:
                    decision = self._handle_stage_failure(
                        claim=claim,
                        stage=stage,
                        error=error,
                        heartbeat=heartbeat,
                    )

                    if decision.disposition == FailureDisposition.OWNERSHIP_LOST:
                        self._stop_heartbeat(heartbeat)
                        return ProcessClaimOutcome.OWNERSHIP_LOST

                    if not self._stop_heartbeat(heartbeat):
                        return ProcessClaimOutcome.OWNERSHIP_LOST

                    if decision.disposition == FailureDisposition.RETRY:
                        if decision.next_retry_at is None:
                            raise RuntimeError(
                                "Retry decision is missing next_retry_at."
                            ) from error

                        transitioned = self._transition_run(
                            claim=claim,
                            status=IngestionRunStatus.QUEUED,
                            available_at=decision.next_retry_at,
                        )

                        return (
                            ProcessClaimOutcome.DEFERRED
                            if transitioned
                            else ProcessClaimOutcome.OWNERSHIP_LOST
                        )

                    transitioned = self._transition_run(
                        claim=claim,
                        status=IngestionRunStatus.FAILED,
                    )

                    return (
                        ProcessClaimOutcome.FAILED
                        if transitioned
                        else ProcessClaimOutcome.OWNERSHIP_LOST
                    )

                if retry_at is not None:
                    if not self._stop_heartbeat(heartbeat):
                        return ProcessClaimOutcome.OWNERSHIP_LOST

                    transitioned = self._transition_run(
                        claim=claim,
                        status=IngestionRunStatus.QUEUED,
                        available_at=retry_at,
                    )

                    return (
                        ProcessClaimOutcome.DEFERRED
                        if transitioned
                        else ProcessClaimOutcome.OWNERSHIP_LOST
                    )

            if not self._stop_heartbeat(heartbeat):
                return ProcessClaimOutcome.OWNERSHIP_LOST

            transitioned = self._transition_run(
                claim=claim,
                status=IngestionRunStatus.SUCCEEDED,
                required_stages=pipeline.stages,
            )

            return (
                ProcessClaimOutcome.SUCCEEDED
                if transitioned
                else ProcessClaimOutcome.OWNERSHIP_LOST
            )

        except StageOwnershipLostError:
            if heartbeat.is_alive:
                self._stop_heartbeat(heartbeat)

            return ProcessClaimOutcome.OWNERSHIP_LOST

        except Exception:
            if heartbeat.is_alive:
                self._stop_heartbeat(heartbeat)

            raise

    def _transition_run(
        self,
        *,
        claim: RunClaim,
        status: IngestionRunStatus,
        required_stages: tuple[IngestionStage, ...] | None = None,
        available_at: datetime | None = None,
    ) -> bool:
        """Apply an ownership-validated parent run transition."""

        with self._session_scope() as session:
            repository = IngestionRunRepository(session)

            if status == IngestionRunStatus.SUCCEEDED:
                if required_stages is None:
                    raise ValueError("required_stages are required.")

                return repository.complete_run(
                    run_id=claim.run_id,
                    lease_token=claim.lease_token,
                    status=status,
                    required_stages=required_stages,
                )

            if status == IngestionRunStatus.FAILED:
                return repository.fail_run(
                    run_id=claim.run_id,
                    lease_token=claim.lease_token,
                )

            if status == IngestionRunStatus.QUEUED:
                if available_at is None:
                    raise ValueError("available_at is required.")

                return repository.defer_run(
                    run_id=claim.run_id,
                    lease_token=claim.lease_token,
                    available_at=available_at,
                )

            raise ValueError(f"Unsupported run transition: {status.value}")
