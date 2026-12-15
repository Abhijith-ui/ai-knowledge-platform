
import pytest
from ai_knowledge_platform.models.ingestion_run import IngestionStage
from ai_knowledge_platform.services.ingestion.pipeline import (
    DEFAULT_PIPELINE_DEFINITION,
)
from ai_knowledge_platform.services.ingestion.registry import (
    StageRegistration,
    StageRegistry,
)


class DummyExecutor:
    def execute(self, context):
        return None


class DummyPersistenceHandler:
    def persist(self, context, result):
        return None


def create_registration():
    return StageRegistration(
        executor=DummyExecutor(),
        persistence_handler=DummyPersistenceHandler(),
    )


def test_registry_resolves_registered_stage():
    registration = create_registration()

    registry = StageRegistry({
        IngestionStage.EXTRACTION: registration,
    })

    assert registry.get(IngestionStage.EXTRACTION) is registration


def test_registry_rejects_empty_registrations():
    with pytest.raises(ValueError, match="empty"):
        StageRegistry({})


def test_registry_rejects_invalid_registration():
    with pytest.raises(TypeError, match="Invalid registration"):
        StageRegistry({
            IngestionStage.EXTRACTION: object(),
        })


def test_registry_rejects_unregistered_stage():
    registry = StageRegistry({
        IngestionStage.EXTRACTION: create_registration(),
    })

    with pytest.raises(KeyError, match="No registration"):
        registry.get(IngestionStage.CHUNKING)


def test_registry_validates_complete_pipeline():
    registry = StageRegistry({
        stage: create_registration()
        for stage in DEFAULT_PIPELINE_DEFINITION.stages
    })

    registry.validate_pipeline(DEFAULT_PIPELINE_DEFINITION)


def test_registry_rejects_incomplete_pipeline():
    registry = StageRegistry({
        IngestionStage.EXTRACTION: create_registration(),
    })

    with pytest.raises(ValueError, match="unregistered stages"):
        registry.validate_pipeline(DEFAULT_PIPELINE_DEFINITION)


def test_registry_does_not_expose_mutable_registrations():
    registry = StageRegistry({
        IngestionStage.EXTRACTION: create_registration(),
    })

    with pytest.raises(TypeError):
        registry._registrations[IngestionStage.CHUNKING] = create_registration()
