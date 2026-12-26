"""Offline publisher launcher. There are no real upload adapters in this build."""
import argparse
import os
from pathlib import Path

from app.domain.base import utc_now


def main(*, clock=utc_now):
    parser = argparse.ArgumentParser(description="Run a separate Clipr publisher with simulated services")
    parser.add_argument("--simulation-dir", type=Path, required=True, help="Empty or previously initialized test directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run one maintenance and delivery pass")
    mode.add_argument("--pause", action="store_true", help="Persist a global stop on new sends")
    mode.add_argument("--resume", action="store_true", help="Allow new sends again")
    args = parser.parse_args()

    os.environ["CLIPR_ENV_FILE"] = ""
    from app.core.observability import configure_logging, log_event
    from app.media.assets import AssetStore
    from app.publisher.runtime import Publisher
    from app.publisher.simulation import MARKER, SIMULATION_BYTES, SimulatedServices
    from app.storage.database import Database
    from app.storage.repository import Repository

    root = args.simulation_dir.absolute()
    store = AssetStore(root)
    root.mkdir(parents=True, exist_ok=True)
    marker = store.check(root / MARKER)
    if not marker.is_file():
        if any(root.iterdir()):
            parser.error("Choose an empty simulation directory. Existing workspaces cannot run simulated sends.")
        marker.touch()
    os.environ["CLIPR_DATA_DIR"] = str(root)
    configure_logging()
    database = Database(root)
    try:
        database.upgrade()
        services = SimulatedServices(root, clock=clock)
        publisher = Publisher(Repository(database), services, {"youtube": services, "instagram": services},
                              max_bytes=SIMULATION_BYTES, clock=clock)
        if args.pause or args.resume:
            publisher.dispatch.set_paused(args.pause)
            return
        log_event("simulated_publisher_ready", worker_id=publisher.worker_id)
        if args.once:
            publisher.run_once()
        else:
            publisher.run()
    except KeyboardInterrupt:
        log_event("simulated_publisher_stopped")
    finally:
        database.close()


if __name__ == "__main__":
    main()
