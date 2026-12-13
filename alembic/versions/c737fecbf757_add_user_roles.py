"""add user roles

Revision ID: c737fecbf757
Revises: 7e637cd95fe1
Create Date: 2026-12-13 16:57:27.244142

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c737fecbf757"
down_revision: str | Sequence[str] | None = "7e637cd95fe1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add user roles."""
    op.add_column(
        "users",
        sa.Column(
            "role",
            sa.String(length=16),
            server_default=sa.text("'user'"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_users_role",
        "users",
        "role IN ('user', 'admin')",
    )


def downgrade() -> None:
    """Remove user roles."""
    op.drop_constraint(
        "ck_users_role",
        "users",
        type_="check",
    )
    op.drop_column("users", "role")
