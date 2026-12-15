
from dataclasses import FrozenInstanceError
from uuid import UUID

import pytest
from ai_knowledge_platform.services.ingestion.claims import RunClaim


@pytest.fixture
def claim_data() -> dict:
    return {
        "run_id": UUID("11111111-1111-1111-1111-111111111111"),
        "document_id": UUID("22222222-2222-2222-2222-222222222222"),
        "lease_token": UUID("33333333-3333-3333-3333-333333333333"),
        "worker_id": "worker-01",
        "pipeline_version": "v1",
        "config_snapshot": {"chunk_size": 448, "overlap": 64},
    }


def test_run_claim_stores_claim_information(claim_data: dict) -> None:
    claim = RunClaim(**claim_data)

    assert claim.run_id == claim_data["run_id"]
    assert claim.document_id == claim_data["document_id"]
    assert claim.lease_token == claim_data["lease_token"]
    assert claim.worker_id == "worker-01"
    assert claim.pipeline_version == "v1"
    assert claim.config_snapshot == {"chunk_size": 448, "overlap": 64}


def test_run_claim_configuration_is_read_only(claim_data: dict) -> None:
    claim = RunClaim(**claim_data)

    with pytest.raises(TypeError):
        claim.config_snapshot["chunk_size"] = 512  # type: ignore[index]


def test_run_claim_copies_configuration_mapping(claim_data: dict) -> None:
    original_config = claim_data["config_snapshot"]
    claim = RunClaim(**claim_data)

    original_config["chunk_size"] = 512

    assert claim.config_snapshot["chunk_size"] == 448


def test_run_claim_attributes_are_immutable(claim_data: dict) -> None:
    claim = RunClaim(**claim_data)

    with pytest.raises(FrozenInstanceError):
        claim.worker_id = "worker-02"  # type: ignore[misc]


def test_run_claim_rejects_empty_worker_id(claim_data: dict) -> None:
    claim_data["worker_id"] = "   "

    with pytest.raises(ValueError, match="worker_id must not be empty"):
        RunClaim(**claim_data)


@pytest.mark.parametrize("pipeline_version", ["", "   ", "a" * 65])
def test_run_claim_rejects_invalid_pipeline_version(
    claim_data: dict,
    pipeline_version: str,
) -> None:
    claim_data["pipeline_version"] = pipeline_version

    with pytest.raises(ValueError, match="pipeline_version"):
        RunClaim(**claim_data)
