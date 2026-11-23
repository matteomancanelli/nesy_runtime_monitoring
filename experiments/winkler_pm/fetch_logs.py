"""Download the real-life IEEE Task Force event logs used to rebuild Winkler's PM set.

    python experiments/winkler_pm/fetch_logs.py data/winkler_pm/raw [--dry-run]

Source list: https://www.tf-pm.org/resources/logs (read 2026-11-21). We take every
real-life log there (BPIC 2011-2020, Sepsis, Road Traffic Fines) and skip the
Process Discovery Contest collections (synthetic; hundreds of logs). Files are
fetched through the 4TU.ResearchData API and checked against its MD5s. Each log
gets its own directory. manifest.json records DOI, article id, file names, sizes
and MD5s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

LOGS = {
    "bpic2011_hospital": "uuid:d9769f3d-0ab0-4fb8-803b-0d1120ffcf54",
    "bpic2012_loan": "uuid:3926db30-f712-4394-aebc-75976070e91f",
    "bpic2013_incidents": "uuid:500573e6-accc-4b0c-9576-aa5468b10cee",
    "bpic2013_open_problems": "uuid:3537c19d-6c64-4b1d-815d-915ab0e479da",
    "bpic2013_closed_problems": "uuid:c2c3b154-ab26-4b31-a0e8-8f2350ddac11",
    "bpic2014_change": "uuid:d5ccb355-ca67-480f-8739-289b9b593aaf",
    "bpic2014_incident": "uuid:3cfa2260-f5c5-44be-afe1-b70d35288d6d",
    "bpic2014_interaction": "uuid:3d5ae0ce-198c-4b5c-b0f9-60d3035d07bf",
    "bpic2014_incident_activity": "uuid:86977bac-f874-49cf-8337-80f26bf5d2ef",
    "bpic2015_m1": "uuid:a0addfda-2044-4541-a450-fdcc9fe16d17",
    "bpic2015_m2": "uuid:63a8435a-077d-4ece-97cd-2c76d394d99c",
    "bpic2015_m3": "uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe",
    "bpic2015_m4": "uuid:679b11cf-47cd-459e-a6de-9ca614e25985",
    "bpic2015_m5": "uuid:b32c6fe5-f212-4286-9774-58dd53511cf8",
    "bpic2016_clicks_not_logged_in": "uuid:9b99a146-51b5-48df-aa70-288a76c82ec4",
    "bpic2016_clicks_logged_in": "uuid:01345ac4-7d1d-426e-92b8-24933a079412",
    "bpic2016_questions": "uuid:2b02709f-9a84-4538-a76a-eb002eacf8d1",
    "bpic2016_messages": "uuid:c3f3ba2d-e81e-4274-87c7-882fa1dbab0d",
    "bpic2016_complaints": "uuid:e30ba0c8-0039-4835-a493-6e3aa2301d3f",
    "bpic2017_loan": "uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b",
    "bpic2018_cap": "uuid:3301445f-95e8-4ff0-98a4-901f1f204972",
    "bpic2019_purchase": "uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
    "bpic2020": "uuid:52fb97d4-4588-43c9-9d04-3604d4613b51",
    "road_traffic_fines": "uuid:270fd440-1057-4fb9-89a9-b699b47990f5",
    "sepsis": "uuid:915d2bfb-7e84-49ad-a286-dc35f063a460",
}
LOG_FILE = re.compile(r"\.(xes|xes\.gz)$", re.I)
# Declare4Py mines XES. These entries are published only as CSV; turning them
# into logs needs case/activity choices Winkler et al. do not state, so we skip them.
CSV_ONLY = {k for k in LOGS if k.startswith(("bpic2014_", "bpic2016_"))}
UA = {"User-Agent": "nesy-monitoring-replication/0.1"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


def articles(name, doi):
    """(name, article id) pairs; a 4TU collection expands into its articles."""
    with get(f"https://doi.org/10.4121/{doi}") as r:
        url = r.geturl()
    if m := re.search(r"/articles/_/(\d+)", url):
        return [(name, m.group(1))]
    if m := re.search(r"/collections/_/(\d+)", url):
        with get(f"https://data.4tu.nl/v2/collections/{m.group(1)}/articles") as r:
            items = json.load(r)
        return [
            (
                f"{name}_{re.sub(r'[^a-z0-9]+', '_', a['title'].split(':')[-1].lower()).strip('_')}",
                str(a["id"]),
            )
            for a in items
        ]
    raise RuntimeError(f"cannot resolve {doi}: {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, total = {}, 0
    for entry, doi in LOGS.items():
        if entry in CSV_ONLY:
            manifest[entry] = {
                "doi": f"10.4121/{doi}",
                "skipped": "published only as CSV",
            }
            continue
        for name, aid in articles(entry, doi):
            with get(f"https://data.4tu.nl/v2/articles/{aid}/files") as r:
                files = json.load(r)
            chosen = [
                f
                for f in files
                if LOG_FILE.search(f["name"]) and not f.get("is_link_only")
            ]
            manifest[name] = {"doi": f"10.4121/{doi}", "article": aid, "files": []}
            for f in chosen:
                total += f["size"]
                print(f"{name:32s} {f['size'] / 1e6:9.1f} MB  {f['name']}", flush=True)
                rec = {
                    "name": f["name"],
                    "size": f["size"],
                    "md5": f.get("computed_md5") or f.get("supplied_md5"),
                }
                manifest[name]["files"].append(rec)
                if args.dry_run:
                    continue
                target = out / name / f["name"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if (
                    target.exists()
                    and hashlib.md5(target.read_bytes()).hexdigest() == rec["md5"]
                ):
                    continue
                with get(f["download_url"]) as r, open(target, "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
                got = hashlib.md5(target.read_bytes()).hexdigest()
                if got != rec["md5"]:
                    sys.exit(f"MD5 mismatch for {target}: {got} != {rec['md5']}")
    print(f"total {total / 1e6:.1f} MB")
    if not args.dry_run:
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
