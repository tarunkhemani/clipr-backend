"""Local launcher: python backend/run.py [--dev] from either working directory."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run the local Clipr API")
    parser.add_argument("--dev", action="store_true", help="Enable development-only reload")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=args.port, reload=args.dev,
                reload_dirs=[str(Path(__file__).resolve().parent)] if args.dev else None)


if __name__ == "__main__":
    main()
