"""Remember whether the LLM, the rules or both found a proposal."""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_proposals", sa.Column("found_by", sa.String(10)))


def downgrade() -> None:
    op.drop_column("agent_proposals", "found_by")
