# -*- coding: utf-8 -*-
"""Download the Google Borg cluster-usage traces v2 (ClusterData2011) from GCS.

Bucket  : gs://clusterdata-2011-2   (public HTTPS access, CC-BY license)
Docs    : https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md
Tables  : machine_events, machine_attributes, job_events, task_events,
          task_constraints, task_usage  (+ schema.csv / README / SHA256SUM)

Sizes (approx): machine_events ~10 MB, machine_attributes ~1 MB,
job_events ~45 MB, task_events ~3 GB, task_constraints ~1 GB,
task_usage ~40 GB (500 parts). Download only what you need:

  python download_google_borg_2011.py --dry-run
  python download_google_borg_2011.py --table machine_events --table job_events
  python download_google_borg_2011.py --table task_usage --max-files 20
  python download_google_borg_2011.py --all

Features: resumable (Range requests + .part files), size-verified skip,
parallel workers, Windows-safe paths, no third-party packages.
"""
import argparse
import json
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "clusterdata-2011-2"
BASE_HTTP = f"https://storage.googleapis.com/{BUCKET}"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
TABLES = ["machine_events", "machine_attributes", "job_events",
          "task_events", "task_constraints", "task_usage"]
ROOT_FILES = ["schema.csv", "README", "SHA256SUM", "MD5SUM", "SHA1SUM"]


def gcs_list(prefix):
    """List objects under a prefix (handles pagination). Returns [(name, size)]."""
    items, token = [], None
    while True:
        url = f"{LIST_API}?prefix={prefix}&maxResults=1000"
        if token:
            url += f"&pageToken={token}"
        req = urllib.request.Request(url, headers={"User-Agent": "trace-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode("utf-8"))
        items += [(it["name"], int(it["size"])) for it in d.get("items", [])]
        token = d.get("nextPageToken")
        if not token:
            return items


def human(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0


def download_one(name, size, out_dir, retries=5):
    dest = out_dir / Path(name).name  # flatten: parts are unique per table
    tmp = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == size:
        return (name, "skip", size)
    url = f"{BASE_HTTP}/{name}"
    headers = {"User-Agent": "trace-downloader/1.0"}
    done = 0
    last_err = None
    for attempt in range(retries):
        try:
            if tmp.exists():
                done = tmp.stat().st_size
                if done > size:
                    tmp.unlink(); done = 0          # corrupt -> restart
                elif done:
                    # probe: server must honor Range with HTTP 206, else restart
                    probe = urllib.request.Request(url, headers={"Range": f"bytes={done}-",
                                                                 "User-Agent": "trace-downloader/1.0"})
                    with urllib.request.urlopen(probe, timeout=60) as pr:
                        if getattr(pr, "status", 206) != 206:
                            tmp.unlink(); done = 0
            if done:
                headers["Range"] = f"bytes={done}-"
            else:
                headers.pop("Range", None)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if done else "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
            if done == size or size == 0:
                tmp.replace(dest)
                return (name, "ok", size)
            last_err = f"size mismatch {done}/{size}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            last_err = type(e).__name__
            time.sleep(min(2 ** attempt, 30))
    return (name, f"FAILED ({last_err})", size)


def main():
    ap = argparse.ArgumentParser(description="Download Google Borg 2011 trace (clusterdata-2011-2)")
    ap.add_argument("--out-dir", default="data/google_borg_2011")
    ap.add_argument("--table", action="append", choices=TABLES, help="repeatable")
    ap.add_argument("--all", action="store_true", help="download every table (~45 GB)")
    ap.add_argument("--max-files", type=int, default=0, help="cap files per table (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="list files + sizes only")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    wanted = TABLES if (a.all or not a.table) else a.table
    plans = []
    for f in ROOT_FILES:
        try:
            sz = gcs_list(f)[0][1] if f == "schema.csv" else None
        except Exception:
            sz = None
        if sz:
            plans.append((f, sz))
    for t in wanted:
        try:
            items = gcs_list(t + "/")
        except urllib.error.HTTPError as e:
            print(f"[warn] listing {t}: HTTP {e.code}")
            continue
        if a.max_files:
            items = sorted(items)[: a.max_files]
        plans += items
    total = sum(s for _, s in plans)
    print(f"{len(plans)} files, total {human(total)} -> {out_dir}")
    if a.dry_run:
        for n, s in sorted(plans):
            print(f"  {human(s):>10}  {n}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = fail = skip = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(download_one, n, s, out_dir): (n, s) for n, s in plans}
        for i, fu in enumerate(as_completed(futs), 1):
            name, st, sz = fu.result()
            ok += st == "ok"; skip += st == "skip"; fail += st == "FAILED"
            print(f"  [{i}/{len(plans)}] {st:>5} {human(sz):>9} {Path(name).name}")
    print(f"done in {(time.time()-t0)/60:.1f} min | ok {ok} skip {skip} FAILED {fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
