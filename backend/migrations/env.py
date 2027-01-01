"""Alembic runs this file for every migration command."""

from alembic import context

from services.database import Base, database_url, get_engine


def migrate(**options) -> None:
    """Run the migrations in one transaction, also in SQLite."""
    context.configure(target_metadata=Base.metadata, transactional_ddl=True, **options)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    # Only prints the SQL, for example: alembic upgrade head --sql
    migrate(dialect_name=database_url().get_backend_name(), literal_binds=True)
elif connection := context.config.attributes.get("connection"):
    # The app passes its own connection and ends the transaction itself.
    migrate(connection=connection)
else:
    with get_engine().execution_options(writes=True).connect() as connection:
        migrate(connection=connection)
