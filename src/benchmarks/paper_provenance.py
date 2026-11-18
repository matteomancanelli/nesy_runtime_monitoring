"""Small, recoverable source bundle and environment record for paper runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def snapshot(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(
        {
            p
            for folder in ("src", "experiments", "scripts")
            for p in (ROOT / folder).rglob("*")
            if p.is_file() and p.suffix in {".py", ".json"}
        }
        | {ROOT / "pyproject.toml", ROOT / "environment.yml"}
        | {ROOT / "results/rq1/rq1_characterization.json"}
    )
    hashes = {}
    archive = output / "source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            data = path.read_bytes()
            name = path.relative_to(ROOT).as_posix()
            hashes[name] = hashlib.sha256(data).hexdigest()
            bundle.writestr(name, data)
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unavailable",
    )
    versions = {}
    for name in ("numpy", "torch", "ltlf2dfa"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    record = {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_model": cpu,
        "packages": versions,
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "source_archive": archive.name,
        "source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "source_files_sha256": hashes,
    }
    (output / "source_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
