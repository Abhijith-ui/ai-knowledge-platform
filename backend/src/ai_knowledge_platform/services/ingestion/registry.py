
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Generic, Mapping, TypeVar

from ai_knowledge_platform.models.ingestion_run import IngestionStage
from ai_knowledge_platform.services.ingestion.contracts import (
    StageExecutor,
    StagePersistenceHandler,
)
from ai_knowledge_platform.services.ingestion.pipeline import (
    PipelineDefinition,
)

OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class StageRegistration(Generic[OutputT]):
    """Associate a stage executor with its persistence handler."""

    executor: StageExecutor[OutputT]
    persistence_handler: StagePersistenceHandler[OutputT]


class StageRegistry:
    """Resolve ingestion stages to their registered components."""

    __slots__ = ("_registrations",)

    def __init__(
        self,
        registrations: Mapping[
            IngestionStage,
            StageRegistration[Any],
        ],
    ) -> None:
        """Create an immutable registry of stage registrations."""

        if not registrations:
            raise ValueError("Stage registry cannot be empty.")

        for stage, registration in registrations.items():
            if not isinstance(stage, IngestionStage):
                raise TypeError(f"Invalid ingestion stage: {stage!r}")

            if not isinstance(registration, StageRegistration):
                raise TypeError(
                    f"Invalid registration for stage {stage.value}."
                )

        self._registrations = MappingProxyType(dict(registrations))

    def get(
        self,
        stage: IngestionStage,
    ) -> StageRegistration[Any]:
        """Return the registration for a stage."""

        try:
            return self._registrations[stage]
        except KeyError:
            raise KeyError(
                f"No registration found for stage: {stage.value}"
            ) from None

    def validate_pipeline(
        self,
        pipeline: PipelineDefinition,
    ) -> None:
        """Ensure every pipeline stage has a registration."""

        missing_stages = set(pipeline.stages) - set(self._registrations)

        if missing_stages:
            missing_names = sorted(stage.value for stage in missing_stages)
            raise ValueError(
                f"Pipeline '{pipeline.version}' has unregistered stages: "
                f"{missing_names}"
            )
