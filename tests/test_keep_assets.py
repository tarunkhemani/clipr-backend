"""A release keeps the page files that tabs opened before it still need."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "owner" / "keep_assets.sh"
bash = shutil.which("bash")


@pytest.mark.skipif(not bash, reason="needs bash")
def test_each_release_carries_only_the_files_of_the_one_before(tmp_path):
    sites = tmp_path / "sites"
    shutil.copyfile(SCRIPT, tmp_path / "keep_assets.sh")  # Relative paths work in every bash, also on Windows.

    def release(name, day, *files):
        folder = sites / name
        (folder / "assets").mkdir(parents=True)
        for file in ("index.html", *(f"assets/{file}" for file in files)):
            (folder / file).write_text(f"{name} {file}")
        os.utime(folder, (day * 86400, day * 86400))

    def keep(name):
        subprocess.run([bash, "keep_assets.sh", "sites", name], cwd=tmp_path, check=True, timeout=60)
        return sorted(path.name for path in (sites / name / "assets").iterdir())

    release("one", 1, "index-1.js", "Clip-1.js", "same.css")
    assert keep("one") == ["Clip-1.js", "index-1.js", "same.css"]
    (sites / "one.files").unlink()  # Releases made before this script have no list.
    release("two", 2, "index-2.js", "same.css")
    release("stage-three", 9, "half.js")
    assert keep("two") == ["Clip-1.js", "index-1.js", "index-2.js", "same.css"]
    assert (sites / "two/assets/same.css").read_text() == "two assets/same.css"
    release("three", 3, "index-3.js")
    for _ in range(2):  # Running the installer again changes nothing.
        assert keep("three") == ["index-2.js", "index-3.js", "same.css"]
    assert (sites / "three/index.html").read_text() == "three index.html"
