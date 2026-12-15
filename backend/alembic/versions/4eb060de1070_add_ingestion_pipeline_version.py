"""add ingestion pipeline version

Revision ID: 4eb060de1070
Revises: dd518a3288f2
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "4eb060de1070"
down_revision: Union[str, Sequence[str], None] = "dd518a3288f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add pipeline version to existing ingestion runs."""

    op.add_column(
        "ingestion_runs",
        sa.Column(
            "pipeline_version",
            sa.String(length=64),
            nullable=False,
            server_default="v1",
        ),
    )


def downgrade() -> None:
    """Remove pipeline version."""

    op.drop_column("ingestion_runs", "pipeline_version")