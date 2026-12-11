# -*- coding: utf-8 -*-
"""Download Alibaba cluster traces (verified Aliyun OSS URLs).

Traces:
  microservices-v2021 : 20000+ microservices, 12h (AliCloud production).
        Workload layer for your architecture: per-service QPS/RT + call
        graph + per-machine CPU/mem (perfect STGNN inputs; NO power data).
        Base: http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces
        Parts: node/Node_0.tar.gz (1.1 GiB), MSRTQps_{0..24} (~19 GiB),
               MSCallGraph_{0..144} (~25 GiB), MSResource_{0..11} (~16 GiB)
        Docs : https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021
  gpu-v2020           : ~1800 machines / 6500+ GPUs, 2 months.
        Base: https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces
        7 archives, ~1.4 GiB total (pai_* tables). NO power fields.
  v2018               : survey-gated (no public URL) - see --info.

Usage:
  python download_alibaba_trace.py microservices-v2021 --dry-run
  python download_alibaba_trace.py microservices-v2021 --component node --component resource
  python download_alibaba_trace.py microservices-v2021 --component callgraph --parts 0:10
  python download_alibaba_trace.py gpu-v2020 --all
  python download_alibaba_trace.py gpu-v2020 --only pai_machine_spec
  python download_alibaba_trace.py v2018 --info

Features: resumable (Range probe: honors 206, restarts on 200), parallel,
size-verified skip, Windows-safe paths, stdlib only.
"""
import argparse
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OSS_V2021 = "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces"
OSS_GPU = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces"

# (remote_rel_path) per component - numbering from the official fetchData.sh
V2021_COMPONENTS = {
    "node": [f"node/Node_{i}.tar.gz" for i in range(1)],
    "rtqps": [f"MSRTQps/MSRTQps_{i}.tar.gz" for i in range(0, 25)],
    "callgraph": [f"MSCallGraph/MSCallGraph_{i}.tar.gz" for i in range(0, 145)],
    "resource": [f"MSResource/MSResource_{i}.tar.gz" for i in range(0, 12)],
}
GPU_V2020_FILES = [
    "pai_job_table.tar.gz", "pai_task_table.tar.gz", "pai_instance_table.tar.gz",
    "pai_sensor_table.tar.gz", "pai_group_tag_table.tar.gz",
    "pai_machine_spec.tar.gz", "pai_machine_metric.tar.gz",
]

V2018_NOTE = """
[v2018] Alibaba cluster-trace-v2018 (4000 machines, 8 days) has NO public URL:
the download link is issued after a short survey form:
    http://alibabadeveloper.mikecrm.com/BdJtacN
Docs: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018
(The microservices flavor 'cluster-trace-v2018_ms' uses the same form.)
"""


def head_size(url):
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "trace-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            cl = r.headers.get("Content-Length")
            return int(cl) if cl else None, r.status
    except urllib.error.HTTPError as e:
        return None, e.code


def human(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0


def part_no(name):
    """Part index of files like MSRTQps_7.tar.gz -> 7; None if not numbered."""
    stem = name.rsplit("/", 1)[-1]
    stem = stem[:-7] if stem.endswith(".tar.gz") else stem.rsplit(".", 1)[0]
    tail = stem.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def download_one(url, size, dest, retries=5):
    tmp = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return (dest.name, "skip", size or dest.stat().st_size)
    headers = {"User-Agent": "trace-downloader/1.0"}
    done = 0
    last_err = None
    for attempt in range(retries):
        try:
            if tmp.exists():
                done = tmp.stat().st_size
                if size and done > size:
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
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "ab" if done else "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
            if size is None or done == size:
                tmp.replace(dest)
                return (dest.name, "ok", size if size else done)
            last_err = f"size mismatch {done}/{size}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            last_err = type(e).__name__
            time.sleep(min(2 ** attempt, 30))
    return (dest.name, f"FAILED ({last_err})", size or 0)


def main():
    ap = argparse.ArgumentParser(description="Download Alibaba cluster traces")
    sub = ap.add_subparsers(dest="trace", required=True)

    p1 = sub.add_parser("microservices-v2021")
    p1.add_argument("--out-dir", default="data/alibaba_v2021_microservices")
    p1.add_argument("--component", action="append",
                    choices=list(V2021_COMPONENTS))
    p1.add_argument("--parts", type=str, default=None,
                    help="part index range 'lo:hi' for multi-part components")
    p1.add_argument("--workers", type=int, default=4)
    p1.add_argument("--dry-run", action="store_true")
    p1.add_argument("--no-verify", action="store_true", help="skip HEAD size check")
    p1.add_argument("--only", default=None, help="substring filter on file name")
    p1.add_argument("--all", action="store_true",
                    help="download every component (same as omitting --component)")

    p2 = sub.add_parser("gpu-v2020")
    p2.add_argument("--out-dir", default="data/alibaba_gpu_v2020")
    p2.add_argument("--workers", type=int, default=4)
    p2.add_argument("--dry-run", action="store_true")
    p2.add_argument("--no-verify", action="store_true")
    p2.add_argument("--only", default=None, help="substring filter on file name")
    p2.add_argument("--all", action="store_true",
                    help="download all 7 archives (this is the default behavior)")

    p3 = sub.add_parser("v2018")
    p3.add_argument("--info", action="store_true")

    a = ap.parse_args()

    if a.trace == "v2018":
        print(V2018_NOTE)
        return 0

    if a.trace == "gpu-v2020":
        base, out_dir = OSS_GPU, Path(a.out_dir)
        specs = [(f, ".") for f in GPU_V2020_FILES]
    else:
        base, out_dir = OSS_V2021, Path(a.out_dir)
        comps = a.component or list(V2021_COMPONENTS)
        specs = [(rel, rel.split("/")[0]) for c in comps for rel in V2021_COMPONENTS[c]]
        if a.parts:
            p = a.parts.split(":")
            lo = int(p[0]) if p[0] else 0
            hi = int(p[1]) if len(p) > 1 and p[1] else 10**9
            specs = [(rel, sub) for rel, sub in specs
                     if part_no(rel) is None or lo <= part_no(rel) < hi]
    if a.only:
        specs = [(rel, sub) for rel, sub in specs if a.only in rel]

    # HEAD-verify sizes (detects 404 / numbering drift), build plan
    plan, missing = [], []
    for rel, subd in specs:
        url = f"{base}/{rel}"
        if a.no_verify:
            plan.append((url, None, out_dir / subd / Path(rel).name))
            continue
        size, code = head_size(url)
        if size is None:
            missing.append((rel, code))
        else:
            plan.append((url, size, out_dir / subd / Path(rel).name))
    total = sum(s for _, s, _ in plan if s)
    print(f"{len(plan)} files verified, total {human(total)}"
          + (f" | {len(missing)} not found (404): {[m[0] for m in missing[:5]]}" if missing else ""))
    for m in missing:
        print(f"  [warn] HTTP {m[1]}: {m[0]}")
    if a.dry_run:
        for u, s, d in plan:
            print(f"  {(human(s) if s else '?'):>10}  {d}")
        return 0

    for d in {p[2].parent for p in plan}:
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = skip = fail = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(download_one, u, s, d): d for u, s, d in plan}
        for i, fu in enumerate(as_completed(futs), 1):
            name, st, sz = fu.result()
            ok += st == "ok"; skip += st == "skip"; fail += st.startswith("FAILED")
            print(f"  [{i}/{len(plan)}] {st:>18} {human(sz):>9} {name}")
    print(f"done in {(time.time()-t0)/60:.1f} min | ok {ok} skip {skip} FAILED {fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
