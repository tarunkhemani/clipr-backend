"""Local worker launcher: python backend/worker.py from root or backend."""
import argparse


def main():
    parser = argparse.ArgumentParser(description="Run the separate local Clipr processing worker")
    parser.add_argument("--once", action="store_true", help="Execute at most one ready stage, then exit")
    parser.add_argument("--retention-only", action="store_true", help="Run one bounded retention sweep, then exit")
    args = parser.parse_args()
    from app.core.settings import get_settings, initialize_storage
    from app.core.observability import configure_logging, log_event
    from app.storage.database import Database
    from app.storage.repository import Repository
    from app.worker.runtime import Worker

    configure_logging()
    settings = get_settings()
    initialize_storage(settings)
    database = Database(settings.data_dir)
    try:
        database.upgrade()
        worker = Worker(Repository(database), settings=settings)
        log_event("worker_ready", worker_id=worker.worker_id)
        try:
            if args.retention_only:
                result = worker.retention.sweep(worker.worker_id)
                log_event("retention_sweep_finished", outcome="completed", expired_objects=result.expired_objects)
            elif args.once:
                worker.run_once()
                worker.queue.forget_worker(worker.worker_id)
            else:
                worker.run()
        except KeyboardInterrupt:
            log_event("worker_stopped", worker_id=worker.worker_id)
    finally:
        database.close()


if __name__ == "__main__":
    main()
