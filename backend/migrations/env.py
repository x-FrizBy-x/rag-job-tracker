"""Alembic environment. Migrations are plain SQL via `op.execute`; no ORM metadata."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from jobcopilot.config import get_settings, sqlalchemy_url

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name, disable_existing_loggers=False)


def run_migrations_offline() -> None:
    context.configure(url=sqlalchemy_url(get_settings().database_url), literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(sqlalchemy_url(get_settings().database_url), poolclass=pool.NullPool)
    with engine.connect() as connection:
        # Keep the version table in the schema the tables are created in (the first one
        # on the search_path). Otherwise Alembic finds public.alembic_version through the
        # search_path, a test schema looks migrated, and the tests write to public.
        schema = connection.exec_driver_sql("SELECT current_schema()").scalar()
        connection.commit()  # end the autobegun transaction; Alembic opens its own
        context.configure(connection=connection, version_table_schema=schema)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
