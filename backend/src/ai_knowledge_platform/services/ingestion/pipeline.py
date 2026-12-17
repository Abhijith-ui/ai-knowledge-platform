
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ai_knowledge_platform.models.ingestion_run import IngestionStage


@dataclass(frozen=True, slots=True)
class PipelineDefinition:
    """Define an immutable, versioned ingestion pipeline."""

    version: str
    stages: tuple[IngestionStage, ...]
    dependencies: Mapping[
        IngestionStage,
        frozenset[IngestionStage],
    ]

    def __post_init__(self) -> None:
        """Normalize and validate the pipeline definition."""

        if not self.version.strip():
            raise ValueError("Pipeline version must not be empty.")

        if len(self.version) > 64:
            raise ValueError("Pipeline version must not exceed 64 characters.")

        stages = tuple(self.stages)

        if not stages:
            raise ValueError("A pipeline must contain at least one stage.")

        if any(not isinstance(stage, IngestionStage) for stage in stages):
            raise TypeError("Pipeline stages must be valid IngestionStage values.")

        if len(stages) != len(set(stages)):
            raise ValueError("Pipeline stages must be unique.")

        stage_set = set(stages)

        unknown_sources = set(self.dependencies) - stage_set
        if unknown_sources:
            raise ValueError(
                f"Dependencies contain unknown stages: {unknown_sources}"
            )

        normalized_dependencies = {
            stage: frozenset(self.dependencies.get(stage, frozenset()))
            for stage in stages
        }

        for stage, prerequisites in normalized_dependencies.items():
            unknown_dependencies = prerequisites - stage_set

            if unknown_dependencies:
                raise ValueError(
                    f"Stage {stage.value} depends on unknown stages: "
                    f"{unknown_dependencies}"
                )

            if stage in prerequisites:
                raise ValueError(
                    f"Stage {stage.value} cannot depend on itself."
                )

        object.__setattr__(self, "stages", stages)
        object.__setattr__(
            self,
            "dependencies",
            MappingProxyType(normalized_dependencies),
        )

        # Validate the dependency graph during construction.
        _ = self.ordered_stages

    @property
    def ordered_stages(self) -> tuple[IngestionStage, ...]:
        """Return a deterministic topological execution order."""

        remaining = set(self.stages)
        ordered: list[IngestionStage] = []

        while remaining:
            ready = [
                stage
                for stage in self.stages
                if stage in remaining
                and not (self.dependencies[stage] & remaining)
            ]

            if not ready:
                raise ValueError(
                    "Pipeline dependencies contain a cycle."
                )

            ordered.extend(ready)
            remaining.difference_update(ready)

        return tuple(ordered)


# Full ingestion pipeline.
# Preserve this definition for existing v1 runs.
DEFAULT_PIPELINE_DEFINITION = PipelineDefinition(
    version="v1",
    stages=(
        IngestionStage.EXTRACTION,
        IngestionStage.STRUCTURE_ANALYSIS,
        IngestionStage.CHUNKING,
        IngestionStage.EMBEDDING,
        IngestionStage.VECTOR_INDEXING,
    ),
    dependencies={
        IngestionStage.STRUCTURE_ANALYSIS: frozenset({
            IngestionStage.EXTRACTION,
        }),
        IngestionStage.CHUNKING: frozenset({
            IngestionStage.STRUCTURE_ANALYSIS,
        }),
        IngestionStage.EMBEDDING: frozenset({
            IngestionStage.CHUNKING,
        }),
        IngestionStage.VECTOR_INDEXING: frozenset({
            IngestionStage.EMBEDDING,
        }),
    },
)


# Development pipeline containing only the currently implemented
# extraction stage.
EXTRACTION_PIPELINE_DEFINITION = PipelineDefinition(
    version="extraction-v1",
    stages=(
        IngestionStage.EXTRACTION,
    ),
    dependencies={},
)
