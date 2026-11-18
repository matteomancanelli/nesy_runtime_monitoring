"""Build the pinned DSHARP dependency locally; the existing environment is reused.

Install requirements-nesya.txt in a venv with --system-site-packages first.
This script does not modify the NeSyA submodule or system binaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DSHARP_COMMIT = "dacd791f11071d0e8fd02103c84a45c455aced9f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Reuse a checkout at the pinned commit"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nesya-dsharp-") as temp:
        source = args.source or Path(temp) / "source"
        if args.source is None:
            subprocess.run(
                ["git", "clone", "https://github.com/QuMuLab/dsharp.git", str(source)],
                check=True,
            )
            subprocess.run(
                ["git", "checkout", "--detach", DSHARP_COMMIT], cwd=source, check=True
            )
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True
        ).strip()
        if commit != DSHARP_COMMIT:
            raise RuntimeError("DSHARP checkout differs from the pinned commit")
        shutil.copyfile(source / "Makefile_nogmp", source / "Makefile")
        subprocess.run(["make", "-j2"], cwd=source, check=True)
        output = ROOT / "third_party/bin"
        output.mkdir(exist_ok=True)
        shutil.copy2(source / "dsharp", output / "dsharp")
        record = {
            "repository": "https://github.com/QuMuLab/dsharp",
            "commit": commit,
            "build": "Makefile_nogmp; make -j2",
            "gxx": subprocess.check_output(
                ["g++", "--version"], text=True
            ).splitlines()[0],
            "binary_sha256": hashlib.sha256(
                (output / "dsharp").read_bytes()
            ).hexdigest(),
        }
        (output / "dsharp_build.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
