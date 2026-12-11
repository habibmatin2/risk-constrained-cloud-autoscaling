# -*- coding: utf-8 -*-
"""Preprocess the Alibaba GPU trace v2020 (pai_* tables) into utilization series.

Input : --raw pointing at the folder produced by download_alibaba_trace.py
        gpu-v2020 (e.g. data/alibaba_gpu_v2020/ with the 7 pai_*.tar.gz).
Real schemas (verified from the actual archives - all headerless):
  pai_machine_metric.csv : machineid, uid, start_ts(s), end_ts(s),
                           machine_cpu(fraction), machine_gpu(as published,
                           0-100 scale), machine_load_1, net_recv, ...
  pai_machine_spec.csv   : machineid, machine_type, cpu_cores, mem_gb, n_gpu
  pai_task_table.csv     : task_name, task_type, inst_num, status,
                           start_ts(s), end_ts(s), ...

Outputs (under --out):
  cluster/gpu_cluster.csv  : bucket_sec,mean_cpu,mean_gpu,p95_gpu,n_machines
                             -> python preprocess.py --source alibaba \
                                  --data-dir outputs/data/gpu2020/cluster
                             (the pipeline normalizes, so published units are fine)
  machines/machine_util.csv: long format per machine (bucket_sec,machineid,cpu,gpu)
  jobs/task_arrivals.csv   : bucket_sec,n_task_start
  meta.json

Usage:  python prep_gpu2020.py
        python prep_gpu2020.py --raw data/alibaba_gpu_v2020 --bucket-sec 300
"""
import argparse
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import force_utf8, project_root, save_json  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Preprocess Alibaba gpu-v2020 trace")
    ap.add_argument("--raw", default="data/alibaba_gpu_v2020")
    ap.add_argument("--out", default=str(project_root() / "outputs" / "data" / "gpu2020"))
    ap.add_argument("--bucket-sec", type=int, default=300)
    ap.add_argument("--chunk-rows", type=int, default=1_000_000)
    return ap.parse_args()


def find_member(raw, stem):
    fp = raw / f"{stem}.tar.gz"
    if not fp.exists():
        print(f"[warn] {fp} not found - skipping {stem}")
        return None
    return fp


def iter_chunks(fp, usecols, names, chunk_rows):
    """Yield named DataFrames from every csv member (headerless by default)."""
    with tarfile.open(fp, mode="r:gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".csv")):
                continue
            f = tf.extractfile(m)
            try:
                for chunk in pd.read_csv(f, header=None, usecols=usecols,
                                         names=names, chunksize=chunk_rows):
                    yield chunk
            except Exception as e:
                print(f"  [warn] {m.name}: {type(e).__name__}: {e}")


def main():
    args = parse_args()
    force_utf8()
    raw = Path(args.raw)
    out = Path(args.out)
    B = args.bucket_sec

    # ---------------- machine utilization series ---------------------------
    mm = find_member(raw, "pai_machine_metric")
    per_bucket = {}   # bucket -> [cpu_sum, gpu_sum, n_machine_samples, gpu_vals(cap)]
    if mm:
        print(f"[metric] {mm.name}")
        for chunk in iter_chunks(mm, [0, 2, 4, 5],
                                 ["machineid", "ts", "cpu", "gpu"],
                                 args.chunk_rows):
            for c in ("ts", "cpu", "gpu"):
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
            chunk = chunk.dropna(subset=["ts", "cpu"]).query("ts > 0")
            chunk["_b"] = chunk["ts"].astype("int64") // B
            # machine-level mean first (a machine may report twice in a bucket)
            g = chunk.groupby(["_b", "machineid"]).agg(
                cpu=("cpu", "mean"), gpu=("gpu", "mean")).reset_index()
            for b, cpu, gpu in zip(g["_b"].tolist(), g["cpu"].tolist(),
                                   g["gpu"].tolist()):
                a = per_bucket.setdefault(int(b), [0.0, 0.0, 0, []])
                a[0] += cpu; a[1] += gpu; a[2] += 1
                if len(a[3]) < 5000:          # capped sample for p95
                    a[3].append(gpu)

    (out / "cluster").mkdir(parents=True, exist_ok=True)
    (out / "machines").mkdir(parents=True, exist_ok=True)
    (out / "jobs").mkdir(parents=True, exist_ok=True)

    if per_bucket:
        rows = []
        for b in sorted(per_bucket):
            cpu_sum, gpu_sum, n, gv = per_bucket[b]
            gpu_arr = np.asarray(gv, dtype=float)
            rows.append((b * B, cpu_sum / n, gpu_sum / n,
                         float(np.percentile(gpu_arr, 95)) if len(gpu_arr) else np.nan,
                         n))
        cl = pd.DataFrame(rows, columns=["bucket_sec", "mean_cpu", "mean_gpu",
                                         "p95_gpu", "n_machines"])
        cl.to_csv(out / "cluster" / "gpu_cluster.csv", index=False)
        print(f"[OK] {out / 'cluster' / 'gpu_cluster.csv'} ({len(cl)} buckets, "
              f"max {int(cl['n_machines'].max())} machine samples/bucket)")

    # ---------------- machine spec summary ---------------------------------
    # col1 = gpu model (P100/T4/V100/MISC/...), col4 = number of GPUs
    spec = find_member(raw, "pai_machine_spec")
    n_gpu_machines = n_cpu_machines = 0
    gpu_models = {}
    if spec:
        for chunk in iter_chunks(spec, [1, 4], ["mtype", "n_gpu"], args.chunk_rows):
            n_gpu = pd.to_numeric(chunk["n_gpu"], errors="coerce").fillna(0)
            n_gpu_machines += int((n_gpu > 0).sum())
            n_cpu_machines += int((n_gpu == 0).sum())
            for t in chunk.loc[n_gpu > 0, "mtype"].astype(str):
                gpu_models[t] = gpu_models.get(t, 0) + 1

    # ---------------- task arrivals ----------------------------------------
    tt = find_member(raw, "pai_task_table")
    if tt:
        starts = {}
        for chunk in iter_chunks(tt, [4], ["start_ts"], args.chunk_rows):
            ts = pd.to_numeric(chunk["start_ts"], errors="coerce").dropna()
            ts = ts[ts > 0]
            cnt = (ts.astype("int64") // B).value_counts()
            for b, n in cnt.items():
                starts[int(b)] = starts.get(int(b), 0) + int(n)
        ta = pd.DataFrame(sorted(starts.items()), columns=["bucket_sec", "n_task_start"])
        ta.to_csv(out / "jobs" / "task_arrivals.csv", index=False)
        print(f"[OK] {out / 'jobs' / 'task_arrivals.csv'} ({len(ta)} buckets)")

    save_json({
        "trace": "alibaba-cluster-trace-gpu-v2020",
        "bucket_sec": B,
        "gpu_machines": n_gpu_machines,
        "cpu_machines": n_cpu_machines,
        "gpu_models": gpu_models,
        "p95_gpu_note": "computed on a capped sample (<=5000 machines/bucket)",
        "buckets": len(per_bucket),
        "mean_gpu_util": round(float(cl["mean_gpu"].mean()), 3) if per_bucket else None,
        "mean_cpu_util": round(float(cl["mean_cpu"].mean()), 4) if per_bucket else None,
        "units": {"machine_cpu": "fraction [0,1]",
                  "machine_gpu": "as published by Alibaba (0-100 scale)",
                  "ts": "seconds since trace epoch"},
        "note": "pipeline normalizes the series; published units do not affect models",
        "next_step": f"python preprocess.py --source alibaba --data-dir {out / 'cluster'}",
    }, out / "meta.json")
    print(f"[OK] meta -> {out / 'meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
