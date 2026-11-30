"""Print redacted local diagnostics. No provider or download requests."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.capabilities import inspect_capabilities
from app.core.settings import get_settings, initialize_storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true", help="Create configured storage directories")
    args = parser.parse_args()
    settings = get_settings()
    if args.initialize:
        initialize_storage(settings)
    capabilities = inspect_capabilities(settings)
    print(json.dumps(capabilities, indent=2))
    return 0 if capabilities["local_media_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
