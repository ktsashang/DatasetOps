"""Add the step that a running training run has reached."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("training_runs", sa.Column("current_step", sa.Text()))


def downgrade() -> None:
    op.drop_column("training_runs", "current_step")
