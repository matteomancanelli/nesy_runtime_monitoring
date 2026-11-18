"""Archive the current analysis/monitor code alongside the CPU validation audit."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from src.benchmarks.paper_provenance import snapshot

    record = snapshot(ROOT / "results/paper_cpu")
    print(f"Saved analysis source bundle: {record['source_archive_sha256']}")
