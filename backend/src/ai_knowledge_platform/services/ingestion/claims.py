
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RunClaim:
    """Represent an ingestion run claimed by a worker."""

    run_id: UUID
    document_id: UUID
    lease_token: UUID
    worker_id: str
    pipeline_version: str
    config_snapshot: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate claim metadata and protect the configuration mapping."""

        if not self.worker_id.strip():
            raise ValueError("worker_id must not be empty.")

        if (
            not self.pipeline_version.strip()
            or len(self.pipeline_version) > 64
        ):
            raise ValueError(
                "pipeline_version must contain 1-64 characters."
            )

        object.__setattr__(
            self,
            "config_snapshot",
            MappingProxyType(dict(self.config_snapshot)),
        )
