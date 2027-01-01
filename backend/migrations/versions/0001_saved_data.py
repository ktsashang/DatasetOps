"""Create the tables for datasets, training runs and models."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("column_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_datasets"),
    )
    op.create_table(
        "training_runs",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("dataset_id", sa.String(32)),
        sa.Column("dataset_name", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("target_column", sa.Text(), nullable=False),
        sa.Column("requested_task_type", sa.String(20)),
        sa.Column("task_type", sa.String(20)),
        sa.Column("include_columns", sa.JSON()),
        sa.Column("exclude_columns", sa.JSON()),
        sa.Column("features_used", sa.JSON()),
        sa.Column("date_formats", sa.JSON()),
        sa.Column("excluded_columns", sa.JSON()),
        sa.Column("settings", sa.JSON()),
        sa.Column("leaderboard", sa.JSON()),
        sa.Column("best_model", sa.String(50)),
        sa.Column("metrics", sa.JSON()),
        sa.Column("simple_guess_metrics", sa.JSON()),
        sa.Column("warnings", sa.JSON()),
        sa.Column("error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_training_runs"),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["datasets.id"], name="fk_training_runs_dataset_id_datasets"
        ),
    )
    op.create_index("ix_training_runs_dataset_id", "training_runs", ["dataset_id"])
    op.create_table(
        "models",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("run_id", sa.String(32), nullable=False),
        sa.Column("model_type", sa.String(50), nullable=False),
        sa.Column("score_name", sa.String(50), nullable=False),
        sa.Column("score", sa.Double()),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_models"),
        sa.ForeignKeyConstraint(
            ["run_id"], ["training_runs.id"], name="fk_models_run_id_training_runs"
        ),
        sa.UniqueConstraint("run_id", name="uq_models_run_id"),
    )


def downgrade() -> None:
    op.drop_table("models")
    op.drop_index("ix_training_runs_dataset_id", "training_runs")
    op.drop_table("training_runs")
    op.drop_table("datasets")
