"""Remember which dataset another one was made from."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_parents",
        sa.Column("dataset_id", sa.String(32), nullable=False),
        sa.Column("parent_id", sa.String(32), nullable=False),
        sa.Column("removed_rows", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("dataset_id", name="pk_dataset_parents"),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["datasets.id"], name="fk_dataset_parents_dataset_id_datasets"
        ),
        sa.ForeignKeyConstraint(
            ["parent_id"], ["datasets.id"], name="fk_dataset_parents_parent_id_datasets"
        ),
    )
    op.create_index("ix_dataset_parents_parent_id", "dataset_parents", ["parent_id"])


def downgrade() -> None:
    op.drop_index("ix_dataset_parents_parent_id", "dataset_parents")
    op.drop_table("dataset_parents")
