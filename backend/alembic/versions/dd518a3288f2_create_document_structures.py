"""create document structures

Revision ID: dd518a3288f2
Revises: 0fdb2edae4d6
Create Date: 2026-12-08 08:19:58.619518

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "dd518a3288f2"
down_revision: Union[str, Sequence[str], None] = "0fdb2edae4d6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the document structures table."""

    op.create_table(
        "document_structures",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "ingestion_run_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "analysis_status",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "analyzer_name",
            sa.String(length=100),
            nullable=False,
        ),
        sa.Column(
            "analyzer_version",
            sa.String(length=50),
            nullable=False,
        ),
        sa.Column(
            "schema_version",
            sa.Integer(),
            server_default=sa.text("1"),
            nullable=False,
        ),
        sa.Column(
            "source_text_sha256",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "sections",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "section_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.CheckConstraint(
            "analysis_status IN ('analyzed', 'unsupported')",
            name="ck_document_structures_valid_analysis_status",
        ),
        sa.CheckConstraint(
            "schema_version > 0",
            name="ck_document_structures_positive_schema_version",
        ),
        sa.CheckConstraint(
            "section_count >= 0",
            name="ck_document_structures_nonnegative_section_count",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(sections) = 'array'",
            name="ck_document_structures_sections_array",
        ),
        sa.ForeignKeyConstraint(
            ["ingestion_run_id"],
            ["ingestion_runs.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "ingestion_run_id",
            name="uq_document_structures_ingestion_run_id",
        ),
    )


def downgrade() -> None:
    """Drop the document structures table."""

    op.drop_table("document_structures")
