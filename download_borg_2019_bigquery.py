# -*- coding: utf-8 -*-
"""Helper for the Google Borg 2019 traces (workload + power) in BigQuery.

VERIFIED references (from official google/cluster-data docs + Colabs):
  Project : google.com:google-cluster-data        (public datasets, CC-BY)
  Workload: clusterdata_2019_{a..h}  tables: machine_events, collection_events,
            instance_events, instance_usage          (~2.4 TiB compressed, 8 cells, May 2019)
  Power   : powerdata_2019  tables: cell{a..h}_pdu{1..N} (57 power domains incl. 2
            MVPP domains), machine_to_pdu_mapping     (May 2019, same month)

Access: query from BigQuery console (console.cloud.google.com/BigQuery),
the official Colab, or the `bq` CLI after `gcloud auth login`. Join the
googleclusterdata-discuss mailing list (fill the "reason" field).

This script prints/runs ready-made SQL presets and saves CSV extracts
(download the FULL 2.4 TiB is not practical - query selectively):

  python download_borg_2019_bigquery.py                      # info + SQL
  python download_borg_2019_bigquery.py --preset power_mapping --out mapping.csv
  python download_borg_2019_bigquery.py --preset machine_meta --cell a --out machines_a.csv
  python download_borg_2019_bigquery.py --preset instance_usage --cell a --out usage_a.csv
  python download_borg_2019_bigquery.py --list-power-domains

Requirements (only for --run): Google Cloud SDK (`bq` on PATH) and `gcloud auth login`.
"""
import argparse
import shutil
import subprocess
import sys

PROJECT = "google.com:google-cluster-data"


def sql(preset, cell="a", limit=10000):
    cd = f"{PROJECT}.clusterdata_2019_{cell}"
    pd = f"{PROJECT}.powerdata_2019"
    p = {
        "machine_meta": f"""
-- Machine metadata of cell {cell} (static + joining attributes)
SELECT * FROM `{cd}.machine_events` LIMIT {limit}""",
        "instance_usage": f"""
-- CPU/mem usage of cell {cell}, sampled every 5 min (selective: one week)
SELECT * FROM `{cd}.instance_usage`
WHERE start_time BETWEEN 1555224000 AND 1555828800   -- 2019-04-15 .. 2019-04-22 UTC
LIMIT {limit}""",
        "power_mapping": f"""
-- Map machines (cell) to their power domain - THE join key for energy work
SELECT * FROM `{pd}.machine_to_pdu_mapping` LIMIT {limit}""",
        "power_cell": f"""
-- One power-domain table (5-min power utilization); list domains: --list-power-domains
SELECT * FROM `{pd}.cell{cell}_pdu1` LIMIT {limit}""",
        "power_join": f"""
-- EXAMPLE join: workload (CPU) of cell {cell} machines vs their power domain utilization
-- (adjust the pdu table + time window for your cell)
SELECT u.machine_id, u.start_time, u.cpu_rate,
       p.avg_measured_power_util
FROM `{cd}.instance_usage` u
JOIN `{pd}.machine_to_pdu_mapping` m USING (machine_id)
JOIN `{pd}.cell{cell}_pdu1` p
  ON p.power_domain = m.pdu
WHERE u.start_time BETWEEN 1555224000 AND 1555828800
LIMIT {limit}""",
    }
    return p[preset]


LIST_POWER_SQL = """
-- All power-domain tables (57 expected):
SELECT table_name
FROM `{PROJECT}.powerdata_2019.INFORMATION_SCHEMA.TABLES`
ORDER BY table_name
""".replace("{PROJECT}", PROJECT)


def main():
    ap = argparse.ArgumentParser(description="Borg 2019 (workload+power) BigQuery helper")
    ap.add_argument("--preset", choices=["machine_meta", "instance_usage",
                                         "power_mapping", "power_cell", "power_join"])
    ap.add_argument("--cell", default="a", choices=list("abcdefgh"))
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--out", default=None, help="CSV output path")
    ap.add_argument("--list-power-domains", action="store_true")
    a = ap.parse_args()

    bq = shutil.which("bq")
    if a.list_power_domains:
        print(LIST_POWER_SQL)
        if bq:
            subprocess.run([bq, "query", "--use_legacy_sql=false", "--format=csv",
                            LIST_POWER_SQL], check=False)
        else:
            print("(install Google Cloud SDK and run `gcloud auth login` to execute)")
        return 0

    if not a.preset:
        print(__doc__)
        return 0

    query = sql(a.preset, a.cell, a.limit)
    print(query)
    if not bq:
        print("\n[bq CLI not found] paste the SQL above into the BigQuery console or "
              "the official Colab:\n"
              "  https://github.com/google/cluster-data/blob/master/clusterdata_analysis_colab.ipynb\n"
              "  https://github.com/google/cluster-data/blob/master/power_trace_analysis_colab.ipynb")
        return 0
    cmd = [bq, "query", "--use_legacy_sql=false", "--format=csv", query]
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            subprocess.run(cmd, stdout=f, check=False)
        print(f"[OK] saved -> {a.out}")
    else:
        subprocess.run(cmd, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
