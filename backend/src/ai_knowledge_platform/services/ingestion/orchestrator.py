
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType

from sqlalchemy.orm import Session

from ai_knowledge_platform.models.ingestion_stage_run import (
    IngestionStageStatus,
)
from ai_knowledge_platform.repositories.ingestion_stage_run import (
    IngestionStageRunRepository,
)
from ai_knowledge_platform.services.ingestion.claims import RunClaim
from ai_knowledge_platform.services.ingestion.exceptions import (
    RetryableStageError,
    StageOwnershipLostError,
)
from ai_knowledge_platform.services.ingestion.heartbeat import LeaseHeartbeat
from ai_knowledge_platform.services.ingestion.pipeline import PipelineDefinition
from ai_knowledge_platform.services.ingestion.registry import StageRegistry
from ai_knowledge_platform.services.ingestion.retry_policy import (
    FailureDisposition,
    StageRetryPolicy,
)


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
        heartbeat: LeaseHeartbeat,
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
        heartbeat: LeaseHeartbeat,
    ) -> bool:
        """
        Recover stages left running by a worker that lost its lease.

        Returns True when an interrupted stage has exhausted its retry
        budget and was recovered as a permanent failure.
        """

        permanent_failure = False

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

        return permanent_failure
