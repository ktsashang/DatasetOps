"""Create the tables for agent sessions."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

CHILD_TABLES = ("agent_steps", "agent_proposals", "agent_llm_requests")


def _belongs_to_a_session(table: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        ["session_id"], ["agent_sessions.id"], name=f"fk_{table}_session_id_agent_sessions"
    )


def upgrade() -> None:
    op.create_table(
        "agent_sessions",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("dataset_id", sa.String(32), nullable=False),
        sa.Column("dataset_name", sa.Text(), nullable=False),
        sa.Column("target_column", sa.Text(), nullable=False),
        sa.Column("requested_task_type", sa.String(20)),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("use_llm", sa.Boolean(), nullable=False),
        sa.Column("method", sa.String(10), nullable=False),
        sa.Column("method_reason", sa.Text()),
        sa.Column("llm_model", sa.Text()),
        sa.Column("training_dataset_id", sa.String(32)),
        sa.Column("run_id", sa.String(32)),
        sa.Column("explanation", sa.Text()),
        sa.Column("explanation_source", sa.String(10)),
        sa.Column("error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_agent_sessions"),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["datasets.id"], name="fk_agent_sessions_dataset_id_datasets"
        ),
        sa.ForeignKeyConstraint(
            ["training_dataset_id"], ["datasets.id"],
            name="fk_agent_sessions_training_dataset_id_datasets",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["training_runs.id"], name="fk_agent_sessions_run_id_training_runs"
        ),
    )
    op.create_index("ix_agent_sessions_dataset_id", "agent_sessions", ["dataset_id"])
    op.create_index("ix_agent_sessions_status", "agent_sessions", ["status"])
    op.create_table(
        "agent_steps",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(32), nullable=False),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("details", sa.JSON()),
        sa.Column("result", sa.JSON()),
        sa.Column("error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_agent_steps"),
        _belongs_to_a_session("agent_steps"),
    )
    op.create_table(
        "agent_proposals",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("session_id", sa.String(32), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("action", sa.String(30), nullable=False),
        sa.Column("column_name", sa.Text()),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("reason_source", sa.String(10), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("decision", sa.String(10)),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_agent_proposals"),
        _belongs_to_a_session("agent_proposals"),
    )
    op.create_table(
        "agent_llm_requests",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(32), nullable=False),
        sa.Column("purpose", sa.String(20), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("sent_to", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("response", sa.Text()),
        sa.Column("error", sa.Text()),
        sa.Column("duration_ms", sa.Integer()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_agent_llm_requests"),
        _belongs_to_a_session("agent_llm_requests"),
    )
    for table in CHILD_TABLES:
        op.create_index(f"ix_{table}_session_id", table, ["session_id"])


def downgrade() -> None:
    for table in CHILD_TABLES:
        op.drop_index(f"ix_{table}_session_id", table)
        op.drop_table(table)
    op.drop_index("ix_agent_sessions_status", "agent_sessions")
    op.drop_index("ix_agent_sessions_dataset_id", "agent_sessions")
    op.drop_table("agent_sessions")
