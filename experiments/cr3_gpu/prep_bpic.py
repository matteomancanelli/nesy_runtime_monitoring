"""Prepare data/crisp/bpic2017_codes.npz on a fresh machine (Colab).

    python experiments/cr3_gpu/prep_bpic.py [--cache DIR]

The frozen pipeline, unchanged: download "BPI Challenge 2017.xes.gz" from
4TU.ResearchData (article 12696884, MD5 checked, as
experiments/winkler_pm/fetch_logs.py), then experiments/winkler_pm/slim_xes.py,
then experiments/crisp/reallog_prep.py. The result must match the frozen
arrays (sha256 of codes and lengths, as used by WS-A and CR1); otherwise the
script fails. With --cache DIR the verified npz is copied there and reused on
the next session (verified again).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data/crisp/bpic2017_codes.npz"
RAW = REPO / "data/winkler_pm/raw/bpic2017_loan/BPI Challenge 2017.xes.gz"
SLIM = REPO / "data/winkler_pm/slim/bpic2017_loan.xes.gz"
ARTICLE = "12696884"
MD5 = "10b37a2f78e870d78406198403ff13d2"
CODES_SHA = "53223f73d1ff005b2a038af585e3ff28317c7f7728d9446c72f21870e4667ef3"
LENGTHS_SHA = "efd7b5561a1cecdbc51a7652cd0d13036b4fe323e075b895bd3b20f3e4409fc3"
UA = {"User-Agent": "nesy-monitoring-data-fetch/1.0"}


def verified(path: Path) -> bool:
    if not path.exists():
        return False
    z = np.load(path)
    return (hashlib.sha256(z["codes"].tobytes()).hexdigest() == CODES_SHA
            and hashlib.sha256(z["lengths"].tobytes()).hexdigest() == LENGTHS_SHA)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download():
    if RAW.exists() and md5(RAW) == MD5:
        return
    with urllib.request.urlopen(urllib.request.Request(
            f"https://data.4tu.nl/v2/articles/{ARTICLE}/files", headers=UA), timeout=120) as r:
        files = json.load(r)
    f = next(f for f in files if (f.get("computed_md5") or f.get("supplied_md5")) == MD5)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(f["download_url"], headers=UA), timeout=600) as r, \
            open(RAW, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    if md5(RAW) != MD5:
        sys.exit(f"MD5 mismatch for {RAW}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    args = ap.parse_args()
    cache = Path(args.cache) / OUT.name if args.cache else None
    if verified(OUT):
        print(f"{OUT} present and verified")
    elif cache and verified(cache):
        OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache, OUT)
        print(f"copied verified {cache} -> {OUT}")
    else:
        download()
        SLIM.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-I", str(REPO / "experiments/winkler_pm/slim_xes.py"), str(RAW), str(SLIM)],
                       check=True)
        subprocess.run([sys.executable, str(REPO / "experiments/crisp/reallog_prep.py"),
                        str(REPO / "data/crisp/bpic2017_prep_stats.json")], check=True, cwd=str(REPO))
        if not verified(OUT):
            sys.exit("BPIC 2017 codes differ from the frozen arrays: stop")
        print(f"rebuilt and verified {OUT}")
    if cache and not verified(cache):
        cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT, cache)
        print(f"cached {cache}")


if __name__ == "__main__":
    main()
