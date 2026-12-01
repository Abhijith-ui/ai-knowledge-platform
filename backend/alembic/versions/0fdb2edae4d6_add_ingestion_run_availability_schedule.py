"""add ingestion run availability schedule

Revision ID: 0fdb2edae4d6
Revises: a70e25b764b9
Create Date: 2026-11-26 09:20:51.547896

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0fdb2edae4d6"
down_revision: Union[str, Sequence[str], None] = "a70e25b764b9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add database-managed ingestion run scheduling."""

    # 1. Add the column as nullable to support existing records.
    op.add_column(
        "ingestion_runs",
        sa.Column(
            "available_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    # 2. Backfill existing records using the database clock.
    op.execute(sa.text("""
            UPDATE ingestion_runs
            SET available_at = clock_timestamp()
            WHERE available_at IS NULL
        """))

    # 3. Enforce non-nullability.
    op.alter_column(
        "ingestion_runs",
        "available_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=False,
    )

    # 4. Set the database default for future records.
    op.alter_column(
        "ingestion_runs",
        "available_at",
        existing_type=sa.DateTime(timezone=True),
        server_default=sa.text("clock_timestamp()"),
    )


def downgrade() -> None:
    """Remove ingestion run scheduling."""

    op.drop_column("ingestion_runs", "available_at")
