# -*- coding: utf-8 -*-
"""
run_all.py — اجرای سرتاسری کل پایپ‌لاین با یک فرمان (بازتولید کامل نتایج)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

مراحل (به‌ترتیب):
  ۱. preprocess     — داده demo یا واقعی → پنجره‌های آموزش (outputs/data)
  ۲. train          — WGAN-GP Transformer اصلی (outputs/train/best.pt)
  ۳. ablation       — همان معماری «بدون WGAN» (فقط NLL) → outputs/ablation/best.pt
  ۴. benchmarks     — LSTM / BiLSTM / LSTM-Quantile / Ablation / Ours → جدول مقاله
  ۵. autoscale      — مقایسه کنترلر پیش‌بین با HPA واکنشی (گزارش k=1.5)
  ۶. figures        — ۴ نمودار مقاله + k-sweep پارتو (outputs/figures)
  ۷. summary        — جمع‌بندی اعداد کلیدی در outputs/summary.json + چاپ

اجرا:
  python run_all.py --quick                       # صحت‌سنجی سریع CPU (~۱۰-۱۵ دقیقه)
  python run_all.py                               # demo، ۳۰ اپوک
  python run_all.py --epochs 300                  # آموزش کامل (توصیه برای مقاله)
  python run_all.py --source bitbrains --data-dir data/Bitbrains-fastStorage --epochs 300
  python run_all.py --from-stage 4                # ادامه از مرحله ۴ (بدون آموزش مجدد)
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

PY = sys.executable
STAGES = ["preprocess", "train", "ablation", "benchmarks", "autoscale", "figures", "summary", "revision", "latency"]


def run(cmd: list, log_name: str, manifest: dict):
    print(f"\n{'='*70}\n>>> {' '.join(cmd)}\n{'='*70}")
    t0 = time.time()
    # Windows: child processes write to a pipe with the locale codepage (cp1252) and
    # crash on Persian text - force UTF-8 on the child side as well
    proc = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace",
                          env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    dur = round(time.time() - t0, 1)
    # چاپ خروجی زنده‌گونه (stdout را خط‌به‌خط نشان بده)
    if proc.stdout:
        print(proc.stdout[-6000:])
    if proc.returncode != 0:
        print(proc.stderr[-4000:])
        manifest[log_name] = {"status": "FAILED", "sec": dur, "cmd": cmd}
        raise SystemExit(f"[خطا] مرحله {log_name} شکست خورد (کد {proc.returncode}) — لاگ بالا را ببینید")
    manifest[log_name] = {"status": "ok", "sec": dur, "cmd": cmd}
    print(f"<<< {log_name} تمام شد ({dur}s)")
    return proc.stdout or ""


def main():
    p = argparse.ArgumentParser(description="اجرای سرتاسری پروژه")
    p.add_argument("--source", default="demo", choices=["demo", "bitbrains", "alibaba", "google"])
    p.add_argument("--data-dir", default=None,
                   help="مسیر دیتاست خام (برای demo بی‌اثر)؛ مثلا data/Bitbrains-fastStorage")
    p.add_argument("--out-root", default="outputs")
    p.add_argument("--epochs", type=int, default=30, help="اپوک مدل اصلی و ablation")
    p.add_argument("--patience", type=int, default=30,
                   help="early stopping برای train/ablation؛ ۰ = خاموش")
    p.add_argument("--bench-epochs", type=int, default=20, help="اپوک پایه‌ها در benchmarks")
    p.add_argument("--quick", action="store_true", help="حالت صحت‌سنجی سریع CPU (۳ اپوک، k کمتر)")
    p.add_argument("--k", type=float, default=1.5)
    p.add_argument("--service-rate", type=float, default=8.0,
                   help="ظرفیت سرویس هر رپلیکا — تقریباً میانه بار/8 تا /3 بگذارید تا اختلاف کنترلرها دیده شود")
    p.add_argument("--rho-slo", type=float, default=0.85)
    p.add_argument("--from-stage", type=int, default=1, help="شروع از مرحله n (۱ تا ۹)")
    p.add_argument("--device", default="auto")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=8, choices=[4, 8])
    p.add_argument("--seed", type=int, default=42,
                   help="seed آموزش train/ablation (+offset برای پایه‌ها) — هر out-root متفاوت بدهید")
    args = p.parse_args()

    print(f"[run_all] seed = {args.seed} → train/ablation/benchmarks")

    # Windows: force UTF-8 on stdout/stderr so Persian text survives pipe/redirect
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if args.quick:
        args.epochs, args.bench_epochs = 3, 3
    data_dir = os.path.join(args.out_root, "data")
    train_dir = os.path.join(args.out_root, "train")
    abl_dir = os.path.join(args.out_root, "ablation")
    bench_dir = os.path.join(args.out_root, "benchmarks")
    fig_dir = os.path.join(args.out_root, "figures")

    manifest = {}
    t_all = time.time()
    stage_no = {s: i + 1 for i, s in enumerate(STAGES)}

    # ---------------------------------------------------------------- ۱) preprocess
    if args.from_stage <= stage_no["preprocess"]:
        cmd = [PY, "preprocess.py", "--source", args.source, "--out-dir", data_dir]
        if args.source != "demo":
            if not args.data_dir:
                raise SystemExit("برای دیتاست واقعی --data-dir را بدهید (به download_data.py ببینید)")
            cmd += ["--data-dir", args.data_dir]
        run(cmd, "preprocess", manifest)

    # ---------------------------------------------------------------- ۲) train
    if args.from_stage <= stage_no["train"]:
        run([PY, "train_wgangp.py", "--data-dir", data_dir, "--out-dir", train_dir,
             "--epochs", str(args.epochs), "--patience", str(args.patience),
             "--device", args.device, "--seed", str(args.seed),
             "--d-model", str(args.d_model), "--nhead", str(args.nhead)], "train", manifest)

    # ---------------------------------------------------------------- ۳) ablation (بدون WGAN)
    if args.from_stage <= stage_no["ablation"]:
        run([PY, "train_wgangp.py", "--data-dir", data_dir, "--out-dir", abl_dir,
             "--epochs", str(args.epochs), "--patience", str(args.patience),
             "--device", args.device, "--seed", str(args.seed),
             "--d-model", str(args.d_model), "--nhead", str(args.nhead),
             "--adv-weight", "0"], "ablation", manifest)

    # ---------------------------------------------------------------- ۴) benchmarks
    if args.from_stage <= stage_no["benchmarks"]:
        run([PY, "benchmarks.py", "--data-dir", data_dir, "--out-dir", bench_dir,
             "--epochs", str(args.bench_epochs), "--device", args.device,
             "--seed", str(args.seed),
             "--checkpoint", os.path.join(train_dir, "best.pt"),
             "--ablation-checkpoint", os.path.join(abl_dir, "best.pt")], "benchmarks", manifest)

    # ---------------------------------------------------------------- ۵) autoscale
    autoscale_out = os.path.join(args.out_root, "autoscale_report.json")
    if args.from_stage <= stage_no["autoscale"]:
        proc = run([PY, "autoscale.py", "--checkpoint", os.path.join(train_dir, "best.pt"),
                    "--data-dir", data_dir, "--k", str(args.k),
                    "--service-rate", str(args.service_rate),
                    "--rho-slo", str(args.rho_slo), "--device", args.device], "autoscale", manifest)
        try:                                   # اولین JSON کامل موجود در stdout را استخراج کن
            start = proc.find("{")
            obj, _ = json.JSONDecoder().raw_decode(proc[start:])
            with open(autoscale_out, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)
        except (ValueError, json.JSONDecodeError):
            print("[warn] JSON autoscale استخراج نشد")

    # ---------------------------------------------------------------- ۶) figures
    if args.from_stage <= stage_no["figures"]:
        run([PY, "make_figures.py", "--checkpoint", os.path.join(train_dir, "best.pt"),
             "--data-dir", data_dir, "--train-dir", train_dir, "--bench-dir", bench_dir,
             "--out-dir", fig_dir, "--service-rate", str(args.service_rate),
             "--rho-slo", str(args.rho_slo), "--device", args.device], "figures", manifest)

    # ---------------------------------------------------------------- ۶.۵) آزمایش‌های بازنگری (کالیبراسیون + حلقه‌بستهٔ عامل کامل)
    rev_out = os.path.join(args.out_root, "revision")
    if args.from_stage <= stage_no["revision"]:
        run([PY, "revision_experiments.py", "--data-dir", data_dir,
             "--checkpoint", os.path.join(train_dir, "best.pt"),
             "--ablation-checkpoint", os.path.join(abl_dir, "best.pt"),
             "--bench-dir", bench_dir, "--out-dir", rev_out,
             "--service-rate", str(args.service_rate),
             "--rho-slo", str(args.rho_slo), "--device", args.device], "revision", manifest)

    # ---------------------------------------------------------------- ۶.۶) بودجهٔ کامل تأخیر/حافظه
    if args.from_stage <= stage_no["latency"]:
        run([PY, "revision_latency.py", "--train-dir", train_dir,
             "--out", os.path.join(rev_out, "latency_full.json")], "latency", manifest)

    # ---------------------------------------------------------------- ۷) summary
    if args.from_stage <= stage_no["summary"]:
        summary = {"quick": args.quick, "source": args.source, "k": args.k}
        bpath = os.path.join(bench_dir, "benchmark_results.json")
        if os.path.exists(bpath):
            with open(bpath, encoding="utf-8") as f:
                bench = json.load(f)
            summary["benchmark"] = [{"model": r["Model"], "RMSE": round(r["RMSE"], 3),
                                     "MAPE_%": round(r["MAPE_%"], 2),
                                     "P90_coverage_%": round(r["P90_coverage_%"], 1)}
                                    for r in bench["rows"]]
        ppath = os.path.join(fig_dir, "pareto_data.json")
        if os.path.exists(ppath):
            with open(ppath, encoding="utf-8") as f:
                pareto = json.load(f)
            summary["pareto_k_sweep"] = {
                "k": pareto["proactive"]["k"],
                "SLO_violation_%": pareto["proactive"]["viol"],
                "total_cost": pareto["proactive"]["cost"],
                "reactive_hpa": pareto["reactive_hpa"]}
        # مقایسه سرخط از گزارش autoscale
        if os.path.exists(autoscale_out):
            with open(autoscale_out, encoding="utf-8") as f:
                rep = json.load(f)
            for name, res in rep["results"].items():
                if "reactive" in name:
                    summary["reactive_hpa"] = res
                else:
                    summary[f"proactive_k={args.k}"] = res
            if "reactive_hpa" in summary:
                pro_key = next((x for x in summary if x.startswith("proactive")), None)
                if pro_key and summary["reactive_hpa"]["total_cost"] > 0:
                    drop = 100.0 * (1 - summary[pro_key]["total_cost"]
                                    / summary["reactive_hpa"]["total_cost"])
                    summary["cost_change_vs_hpa_%"] = round(drop, 1)
                    summary["slo_violations_proactive_%"] = summary[pro_key]["SLO_violation_%"]
        summary["wall_sec"] = round(time.time() - t_all, 1)
        summary["stages"] = manifest
        with open(os.path.join(args.out_root, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n{'='*70}\nجمع‌بندی (outputs/summary.json):")
        print(json.dumps({k: v for k, v in summary.items()
                          if k not in ("stages", "benchmark")}, indent=2, ensure_ascii=False))
        for b in summary.get("benchmark", []):
            print(f"  {b['model']:45s} RMSE={b['RMSE']:8.3f} MAPE={b['MAPE_%']:6.2f}% "
                  f"P90cov={b['P90_coverage_%']:5.1f}%")
        print(f"\nنمودارها: {fig_dir} | جدول بنچمارک: {bench_dir}/benchmark_table.md")


if __name__ == "__main__":
    main()
