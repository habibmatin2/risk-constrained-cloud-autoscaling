# -*- coding: utf-8 -*-
"""
run_seeds.py — پروتکل چند-seed مقاله (Rev.4) با بودجه آموزشی برابر

برای هر seed:
  ۱) حذف outputs_seed{S} قدیمی (جلوگیری از آلودگی چک‌پوینت)
  ۲) اجرای کامل run_all.py با بودجه برابر:
       --seed S --epochs 300 --bench-epochs 300 --patience 10
  ۳) جمع‌آوری همه اسکالرهای *.json در outputs_seed*/  →  seeds_summary.csv
     (ستون‌ها: metric, seed42, seed123, seed777, mean, std)

اجرا:
  python run_seeds.py --seeds 42 123 777
  python run_seeds.py --seeds 42 123 777 --source bitbrains --data-dir data/Bitbrains-fastStorage
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def flatten_scalars(prefix: str, obj):
    """همه مقادیر عددی درختی یک JSON را به (کلید, مقدار) برمی‌گرداند."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten_scalars(f"{prefix}.{k}" if prefix else str(k), v)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += flatten_scalars(f"{prefix}[{i}]", v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        if isinstance(obj, float) and math.isnan(obj):
            return out
        out.append((prefix, float(obj)))
    return out


def main():
    p = argparse.ArgumentParser(description="Rev.4 multi-seed protocol (equal budget)")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    p.add_argument("--epochs", type=int, default=300, help="upper bound for main model + ablation")
    p.add_argument("--bench-epochs", type=int, default=300, help="upper bound for baselines (equal budget)")
    p.add_argument("--patience", type=int, default=10, help="unified early-stopping patience")
    p.add_argument("--source", default="demo", choices=["demo", "bitbrains", "alibaba", "google"])
    p.add_argument("--data-dir", default=None, help="raw dataset dir for non-demo sources")
    args = p.parse_args()

    # ---- ۱+۲) یک اجرای کامل و مستقل برای هر seed
    for seed in args.seeds:
        out_root = os.path.join(HERE, f"outputs_seed{seed}")
        if os.path.isdir(out_root):
            print(f"[seed {seed}] حذف خروجی قدیمی: {out_root}")
            shutil.rmtree(out_root)
        cmd = [sys.executable, os.path.join(HERE, "run_all.py"),
               "--seed", str(seed),
               "--out-root", out_root,
               "--epochs", str(args.epochs),
               "--bench-epochs", str(args.bench_epochs),
               "--patience", str(args.patience),
               "--source", args.source]
        if args.data_dir:
            cmd += ["--data-dir", args.data_dir]
        print(f"\n{'#'*70}\n# [seed {seed}] >>> {' '.join(cmd)}\n{'#'*70}")
        t0 = time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", SEED=str(seed))
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            raise SystemExit(f"[خطا] seed {seed} شکست خورد (کد {r.returncode}) — ابتدا لاگ بالا را بررسی کنید")
        print(f"[seed {seed}] تمام شد ({round(time.time() - t0, 1)}s)")

    # ---- ۳) جمع‌آوری همه اسکالرهای خروجی
    rows = {}
    for seed in args.seeds:
        root = os.path.join(HERE, f"outputs_seed{seed}")
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if not fn.endswith(".json"):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, root).replace("\\", "/")
                if rel.endswith(".json"):
                    rel = rel[:-len(".json")]
                try:
                    with open(path, encoding="utf-8") as f:
                        obj = json.load(f)
                except Exception as e:
                    print(f"[warn] رد شد {path}: {e}")
                    continue
                for key, val in flatten_scalars(rel, obj):
                    rows.setdefault(key, {})[seed] = val

    out_csv = os.path.join(HERE, "seeds_summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + [f"seed{s}" for s in args.seeds] + ["mean", "std"])
        for key in sorted(rows):
            present = [rows[key][s] for s in args.seeds if s in rows[key]]
            if not present:
                continue
            mean = sum(present) / len(present)
            std = math.sqrt(sum((x - mean) ** 2 for x in present) / (len(present) - 1)) \
                if len(present) > 1 else 0.0
            vals = [rows[key].get(s, "") for s in args.seeds]
            w.writerow([key] + [round(v, 6) if isinstance(v, float) else v for v in vals]
                       + [round(mean, 6), round(std, 6)])
    print(f"\n[done] seeds_summary.csv نوشته شد: {out_csv}")
    print("       ستون‌ها: metric, seed42, seed123, seed777, mean, std (std نمونه‌ای، n-1)")


if __name__ == "__main__":
    main()
