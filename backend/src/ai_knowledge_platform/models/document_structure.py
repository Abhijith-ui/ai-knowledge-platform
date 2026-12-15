
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ai_knowledge_platform.db.base import Base

if TYPE_CHECKING:
    from ai_knowledge_platform.models.ingestion_run import IngestionRun


class DocumentStructure(Base):
    """Store the structural analysis artifact for an ingestion run."""

    __tablename__ = "document_structures"

    __table_args__ = (
        UniqueConstraint(
            "ingestion_run_id",
            name="uq_document_structures_ingestion_run_id",
        ),
        CheckConstraint(
            "analysis_status IN ('analyzed', 'unsupported')",
            name="ck_document_structures_valid_analysis_status",
        ),
        CheckConstraint(
            "schema_version > 0",
            name="ck_document_structures_positive_schema_version",
        ),
        CheckConstraint(
            "section_count >= 0",
            name="ck_document_structures_nonnegative_section_count",
        ),
        CheckConstraint(
            "jsonb_typeof(sections) = 'array'",
            name="ck_document_structures_sections_array",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    ingestion_run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("ingestion_runs.id", ondelete="CASCADE"),
        nullable=False,
    )

    analysis_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    analyzer_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    analyzer_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    schema_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        server_default=text("1"),
    )

    source_text_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    sections: Mapped[list[dict]] = mapped_column(
        JSONB,
        nullable=False,
    )

    section_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    ingestion_run: Mapped["IngestionRun"] = relationship(
        back_populates="structure",
    )
