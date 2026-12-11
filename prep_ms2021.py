# -*- coding: utf-8 -*-
"""Preprocess the Alibaba microservices trace v2021 into workload series.

Input : --raw pointing at the folder produced by download_alibaba_trace.py
        microservices-v2021, e.g. data/alibaba_v2021_microservices/ with
        node/Node_0.tar.gz, MSResource/MSResource_*.tar.gz (any subset works).
Real schemas (verified from the actual archives):
  Node_*.csv       : ,timestamp,nodeid,node_cpu_usage,node_memory_usage   (ts ms, usage [0,1])
  MSResource_*.csv : ,msname,msinstanceid,nodeid,instance_cpu_usage,
                     instance_memory_usage,timestamp                      (ts ms)

Outputs (under --out):
  cluster/node_cluster.csv : bucket_sec,mean_cpu,p95_cpu,max_cpu,n_nodes
                             -> feed to the existing pipeline:
                                python preprocess.py --source alibaba \
                                     --data-dir outputs/data/ms2021/cluster
  services/service_cpu.csv : long format per service (bucket_sec,msname,cpu_sum,mem_sum,n_inst)
  services/top_services.csv: pivot of the --top-services busiest services (STGNN-ready)
  meta.json                : window, buckets, totals, unit notes

Memory-bounded: tar.gz members are streamed and CSVs read in chunks.
Usage:  python prep_ms2021.py                       # defaults below
        python prep_ms2021.py --raw data/alibaba_v2021_microservices --top-services 30
"""
import argparse
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import force_utf8, project_root, save_json  # noqa: E402

NODE_COLS = ["timestamp", "nodeid", "node_cpu_usage", "node_memory_usage"]
MS_COLS = ["msname", "msinstanceid", "nodeid", "instance_cpu_usage",
           "instance_memory_usage", "timestamp"]


def parse_args():
    ap = argparse.ArgumentParser(description="Preprocess Alibaba ms2021 trace")
    ap.add_argument("--raw", default="data/alibaba_v2021_microservices")
    ap.add_argument("--out", default=str(project_root() / "outputs" / "data" / "ms2021"))
    ap.add_argument("--bucket-sec", type=int, default=300, help="aggregation window (s)")
    ap.add_argument("--top-services", type=int, default=20)
    ap.add_argument("--chunk-rows", type=int, default=1_000_000)
    return ap.parse_args()


def read_header(fp):
    """First CSV line of a tar member -> column list (or None)."""
    with tarfile.open(fp, mode="r:gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".csv"):
                f = tf.extractfile(m)
                line = f.readline().decode("utf-8", "replace").strip()
                cols = [c.strip() for c in line.split(",")]
                return [c for c in cols if c]  # drop the unnamed index col
    return None


def iter_csv_chunks(fp, usecols, chunk_rows):
    """Yield DataFrames for every csv member of a tar.gz archive."""
    with tarfile.open(fp, mode="r:gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".csv")):
                continue
            f = tf.extractfile(m)
            reader = pd.read_csv(f, usecols=usecols, chunksize=chunk_rows)
            try:
                for chunk in reader:
                    yield chunk
            except Exception as e:
                print(f"  [warn] {m.name}: {type(e).__name__}: {e}")


def bucketize(df, bucket_sec):
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.assign(_b=(ts // 1000 // bucket_sec).astype("Int64"))
    return df.dropna(subset=["_b"])


def main():
    args = parse_args()
    force_utf8()
    raw = Path(args.raw)
    out = Path(args.out)
    B = args.bucket_sec

    node_archs = sorted(raw.rglob("Node_*.tar.gz"))
    ms_archs = sorted(raw.rglob("MSResource_*.tar.gz"))
    print(f"[info] archives: {len(node_archs)} node, {len(ms_archs)} MSResource")

    # ---------------- pass 1: per-node cluster utilization ----------------
    node_means = {}   # bucket -> dict(nodeid -> last mean cpu)
    for fp in node_archs:
        print(f"[node ] {fp.name}")
        for chunk in iter_csv_chunks(fp, ["timestamp", "nodeid", "node_cpu_usage"],
                                     args.chunk_rows):
            chunk = bucketize(chunk, B)
            cpu = pd.to_numeric(chunk["node_cpu_usage"], errors="coerce")
            g = chunk.assign(cpu=cpu).dropna(subset=["cpu"]) \
                     .groupby(["_b", "nodeid"])["cpu"].mean()
            for (b, nid), v in g.items():
                node_means.setdefault(int(b), {}).setdefault(str(nid), float(v))

    # ---------------- pass 2: per-service resource usage ------------------
    svc_acc = {}      # bucket -> dict(msname -> [cpu_sum, mem_sum, n_inst])
    for fp in ms_archs:
        print(f"[ms   ] {fp.name}")
        for chunk in iter_csv_chunks(fp, ["timestamp", "msname", "msinstanceid",
                                          "instance_cpu_usage",
                                          "instance_memory_usage"], args.chunk_rows):
            chunk = bucketize(chunk, B)
            for col in ("instance_cpu_usage", "instance_memory_usage"):
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            chunk = chunk.dropna(subset=["instance_cpu_usage"])
            g = chunk.groupby(["_b", "msname"]).agg(
                cpu=("instance_cpu_usage", "sum"),
                mem=("instance_memory_usage", "sum"),
                n=("msinstanceid", "nunique"))
            for (b, ms), row in g.iterrows():
                acc = svc_acc.setdefault(int(b), {}).setdefault(str(ms), [0.0, 0.0, 0])
                acc[0] += float(row["cpu"]); acc[1] += float(row["mem"])
                acc[2] = max(acc[2], int(row["n"]))

    if not node_means:
        raise SystemExit("no usable Node_*.tar.gz found under --raw")

    # ---------------- write cluster series --------------------------------
    (out / "cluster").mkdir(parents=True, exist_ok=True)
    (out / "services").mkdir(parents=True, exist_ok=True)
    rows = []
    for b in sorted(node_means):
        vals = np.asarray(list(node_means[b].values()), dtype=float)
        rows.append((b * B, float(vals.mean()), float(np.percentile(vals, 95)),
                     float(vals.max()), len(vals)))
    cl = pd.DataFrame(rows, columns=["bucket_sec", "mean_cpu", "p95_cpu",
                                     "max_cpu", "n_nodes"])
    cl.to_csv(out / "cluster" / "node_cluster.csv", index=False)

    # ---------------- write service series --------------------------------
    svc_rows = []
    for b, d in svc_acc.items():
        for ms, (cpu, mem, n) in d.items():
            svc_rows.append((b * B, ms, cpu, mem, n))
    sv = pd.DataFrame(svc_rows, columns=["bucket_sec", "msname", "cpu_sum",
                                         "mem_sum", "n_inst"]).sort_values(
        ["msname", "bucket_sec"])
    sv.to_csv(out / "services" / "service_cpu.csv", index=False)

    totals = sv.groupby("msname")["cpu_sum"].sum().sort_values(ascending=False)
    top = list(totals.head(args.top_services).index)
    pivot = sv[sv["msname"].isin(top)].pivot_table(
        index="bucket_sec", columns="msname", values="cpu_sum").reset_index()
    pivot.to_csv(out / "services" / "top_services.csv", index=False)

    t0, t1 = int(cl["bucket_sec"].iloc[0]), int(cl["bucket_sec"].iloc[-1])
    save_json({
        "trace": "alibaba-cluster-trace-microservices-v2021",
        "bucket_sec": B,
        "buckets": len(cl),
        "window_sec": [t0, t1],
        "hours_covered": round((t1 - t0) / 3600.0, 2),
        "mean_cluster_cpu_util": round(float(cl["mean_cpu"].mean()), 4),
        "n_node_archives": len(node_archs),
        "n_ms_archives": len(ms_archs),
        "n_services": int(sv["msname"].nunique()) if len(sv) else 0,
        "top_services": top,
        "units": {"node_cpu_usage": "fraction [0,1] per node",
                  "instance_cpu_usage": "as published by Alibaba (sum per service)",
                  "timestamp": "milliseconds since trace start"},
        "next_step": "python preprocess.py --source alibaba --data-dir "
                     f"{out / 'cluster'}",
    }, out / "meta.json")

    print(f"[OK] cluster series -> {out / 'cluster' / 'node_cluster.csv'} "
          f"({len(cl)} buckets, {cl['n_nodes'].max()} nodes max)")
    print(f"[OK] services -> {out / 'services'} "
          f"({sv['msname'].nunique() if len(sv) else 0} services, top {len(top)} pivoted)")
    print(f"[OK] meta -> {out / 'meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
