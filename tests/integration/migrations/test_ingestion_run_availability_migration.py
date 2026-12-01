from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import Connection

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_CONFIG_PATH = PROJECT_ROOT / "backend" / "alembic.ini"

LATEST_REVISION = "0fdb2edae4d6"
MIGRATION_MARKER = "400442b8b4c3"

INVALID_DATABASE_URL = (
    "postgresql+psycopg://invalid:invalid@127.0.0.1:1/should_not_connect"
)


def _upgrade_to_head(connection: Connection) -> None:
    """Upgrade using the externally supplied migration-test connection."""
    config = Config(str(ALEMBIC_CONFIG_PATH))
    config.set_main_option(
        "sqlalchemy.url",
        INVALID_DATABASE_URL.replace("%", "%%"),
    )
    config.attributes["connection"] = connection

    command.upgrade(config, "head")

    revision = connection.execute(
        text("SELECT version_num FROM alembic_version")
    ).scalar_one()

    assert revision == LATEST_REVISION


def test_existing_runs_receive_available_at(
    migration_connection: Connection,
) -> None:
    """Verify existing ingestion runs receive a timestamp during migration."""
    connection = migration_connection

    _upgrade_to_head(connection)

    result = connection.execute(
        text("""
            SELECT available_at
            FROM ingestion_runs
            WHERE config_snapshot->>'migration_revision' = :marker
        """),
        {"marker": MIGRATION_MARKER},
    )

    available_at_values = result.scalars().all()

    assert len(available_at_values) == 1
    assert available_at_values[0] is not None


def test_available_at_is_not_nullable(
    migration_connection: Connection,
) -> None:
    """Verify PostgreSQL enforces NOT NULL on available_at."""
    connection = migration_connection

    _upgrade_to_head(connection)

    is_nullable = connection.execute(text("""
            SELECT is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'ingestion_runs'
              AND column_name = 'available_at'
        """)).scalar_one()

    assert is_nullable == "NO"


def test_available_at_has_database_default(
    migration_connection: Connection,
) -> None:
    """Verify available_at uses a database-generated timestamp by default."""
    connection = migration_connection

    _upgrade_to_head(connection)

    column_default = connection.execute(text("""
            SELECT column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'ingestion_runs'
              AND column_name = 'available_at'
        """)).scalar_one()

    assert column_default is not None
    assert "clock_timestamp()" in column_default


def test_new_run_receives_database_generated_available_at(
    migration_connection: Connection,
) -> None:
    """Verify new ingestion runs receive available_at without application input."""
    connection = migration_connection

    _upgrade_to_head(connection)

    new_run_id = uuid4()

    available_at = connection.execute(
        text("""
            INSERT INTO ingestion_runs (
                id,
                document_id,
                run_number,
                status,
                trigger_type,
                config_snapshot,
                started_at,
                completed_at,
                created_at,
                updated_at
            )
            SELECT
                :new_run_id,
                original.document_id,
                (
                    SELECT MAX(existing.run_number) + 1
                    FROM ingestion_runs AS existing
                    WHERE existing.document_id = original.document_id
                ),
                original.status,
                original.trigger_type,
                original.config_snapshot,
                original.started_at,
                original.completed_at,
                original.created_at,
                original.updated_at
            FROM ingestion_runs AS original
            WHERE original.config_snapshot->>'migration_revision' = :marker
            LIMIT 1
            RETURNING available_at
        """),
        {
            "new_run_id": new_run_id,
            "marker": MIGRATION_MARKER,
        },
    ).scalar_one()

    assert available_at is not None

    database_now = connection.execute(text("SELECT clock_timestamp()")).scalar_one()

    assert available_at <= database_now
