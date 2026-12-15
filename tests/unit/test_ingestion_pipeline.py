import pytest
from ai_knowledge_platform.models.ingestion_run import IngestionStage
from ai_knowledge_platform.services.ingestion.pipeline import (
    DEFAULT_PIPELINE_DEFINITION,
    PipelineDefinition,
)


def test_default_pipeline_has_expected_execution_order() -> None:
    assert DEFAULT_PIPELINE_DEFINITION.version == "v1"
    assert DEFAULT_PIPELINE_DEFINITION.ordered_stages == (
        IngestionStage.EXTRACTION,
        IngestionStage.STRUCTURE_ANALYSIS,
        IngestionStage.CHUNKING,
        IngestionStage.EMBEDDING,
        IngestionStage.VECTOR_INDEXING,
    )


def test_pipeline_dependencies_are_immutable() -> None:
    with pytest.raises(TypeError):
        DEFAULT_PIPELINE_DEFINITION.dependencies[
            IngestionStage.EXTRACTION
        ] = frozenset()


def test_pipeline_rejects_empty_version() -> None:
    with pytest.raises(ValueError, match="version"):
        PipelineDefinition(
            version=" ",
            stages=(IngestionStage.EXTRACTION,),
            dependencies={},
        )


def test_pipeline_rejects_duplicate_stages() -> None:
    with pytest.raises(ValueError, match="unique"):
        PipelineDefinition(
            version="v1",
            stages=(
                IngestionStage.EXTRACTION,
                IngestionStage.EXTRACTION,
            ),
            dependencies={},
        )


def test_pipeline_rejects_self_dependency() -> None:
    with pytest.raises(ValueError, match="itself"):
        PipelineDefinition(
            version="v1",
            stages=(IngestionStage.EXTRACTION,),
            dependencies={
                IngestionStage.EXTRACTION: frozenset({
                    IngestionStage.EXTRACTION,
                }),
            },
        )


def test_pipeline_rejects_circular_dependencies() -> None:
    with pytest.raises(ValueError, match="cycle"):
        PipelineDefinition(
            version="v1",
            stages=(
                IngestionStage.EXTRACTION,
                IngestionStage.CHUNKING,
            ),
            dependencies={
                IngestionStage.EXTRACTION: frozenset({
                    IngestionStage.CHUNKING,
                }),
                IngestionStage.CHUNKING: frozenset({
                    IngestionStage.EXTRACTION,
                }),
            },
        )


def test_pipeline_rejects_unknown_dependency() -> None:
    with pytest.raises(ValueError, match="unknown stages"):
        PipelineDefinition(
            version="v1",
            stages=(IngestionStage.EXTRACTION,),
            dependencies={
                IngestionStage.EXTRACTION: frozenset({
                    IngestionStage.CHUNKING,
                }),
            },
        )


def test_independent_stages_preserve_declaration_order() -> None:
    definition = PipelineDefinition(
        version="v1",
        stages=(
            IngestionStage.EXTRACTION,
            IngestionStage.CHUNKING,
            IngestionStage.EMBEDDING,
        ),
        dependencies={
            IngestionStage.EMBEDDING: frozenset({
                IngestionStage.EXTRACTION,
            }),
        },
    )

    assert definition.ordered_stages == (
        IngestionStage.EXTRACTION,
        IngestionStage.CHUNKING,
        IngestionStage.EMBEDDING,
    )
