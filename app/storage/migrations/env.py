from alembic import context

from app.storage.tables import metadata

# The caller supplies a contained database connection; no cwd/config URL lookup.
connection = context.config.attributes["connection"]
context.configure(connection=connection, target_metadata=metadata, render_as_batch=True)
with context.begin_transaction():
    context.run_migrations()
