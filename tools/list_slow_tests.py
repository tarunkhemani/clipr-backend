"""Write tests/slow_tests.txt from pytest's saved results.

    python -m tools.list_slow_tests results/*.xml [--seconds 3]

The newest time of each test counts. Tests that are not in the given results keep their place in the list,
unless they no longer exist in their file.
"""
import argparse
import glob
from pathlib import Path
import re
import xml.etree.ElementTree as ET

TESTS = Path(__file__).resolve().parents[1] / "tests"
LIST = TESTS / "slow_tests.txt"
HEADER = "# Tests that take over three seconds. Written by tools/list_slow_tests.py, skipped by: pytest -m \"not slow\"\n"


def times(paths):
    found = {}
    for path in paths:
        for suite in ET.parse(path).getroot().iter("testsuite"):
            for case in suite.iter("testcase"):
                if case.find("skipped") is not None:
                    continue
                module, name = case.get("classname", "").rsplit(".", 1)[-1], re.sub(r"\[.*", "", case.get("name", ""), flags=re.S)
                found.setdefault((suite.get("timestamp") or "", f"{module}.py::{name}"), []).append(float(case.get("time", 0)))
    newest = {}
    for (_, test), seconds in sorted(found.items()):
        newest[test] = max(seconds)  # The slowest variant of a test decides.
    return newest


def exists(test):
    module, name = test.split("::", 1)
    path = TESTS / module
    return path.is_file() and re.search(rf"^(?:async )?def {re.escape(name)}\(", path.read_text("utf8"), re.M) is not None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    measured = times(path for pattern in args.results for path in glob.glob(pattern))
    before = {line for line in LIST.read_text("utf8").splitlines() if line and not line.startswith("#")} if LIST.exists() else set()
    slow = {test for test, seconds in measured.items() if seconds >= args.seconds} | (before - measured.keys())
    slow = sorted(test for test in slow if exists(test))
    LIST.write_text(HEADER + "\n".join(slow) + "\n", encoding="utf8", newline="\n")
    print(f"{len(slow)} slow tests listed")


if __name__ == "__main__":
    main()
