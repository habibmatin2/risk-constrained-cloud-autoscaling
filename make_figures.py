# -*- coding: utf-8 -*-
"""
make_figures.py — تولید نمودارهای مقاله از خروجی‌های واقعی آموزش (بازتولید‌پذیر)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

نمودارها (outputs/figures/):
  fig_forecast.png   : پیش‌بینی μ با باند عدم‌قطعیت P10–P90 در برابر واقعیت — بدترین پنجره آزمون
  fig_training.png   : منحنی‌های آموزش (D_loss، GP، فاصله Wasserstein، RMSE/MAPE اعتبارسنجی)
  fig_pareto.png     : مرز پارتو «هزینه ⟷ نقض SLO» نسبت به k + خط مرجع HPA واکنشی
                       + کران نظری k ≥ z_ε/ρ_slo
  fig_benchmark.png  : ستونی RMSE / MAPE مدل‌های بنچمارک (خروجی benchmarks.py)

نکته: برچسب نمودارها انگلیسی است تا مستقیم در مقاله (LaTeX) قابل استفاده باشد.

اجرا:
  python make_figures.py                          # همه نمودارها
  python make_figures.py --only forecast pareto   # زیرمجمچه‌ای
"""

import argparse
import csv
import json
import math
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocess import load_windows, invert_scale
from wgan_transformer import GeneratorTransformer
from autoscale import run_experiment, ReactiveHPAController, UncertaintyAwareController, CloudEnv

C_MAIN, C_BAND, C_TRUE, C_HPA = "#0E7490", "#22D3EE", "#0F172A", "#F59E0B"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200,
})


# ------------------------------------------------------------------- کمکی‌ها

def load_generator(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    gen = GeneratorTransformer(
        n_features=cfg["n_features"], t_out=cfg["t_out"], d_model=cfg["d_model"],
        nhead=cfg["nhead"], num_encoder_layers=cfg["layers"],
        num_decoder_layers=max(2, cfg["layers"] - 1), dropout=0.0).to(device).eval()
    gen.load_state_dict(ckpt["generator"])
    return gen, cfg


def real_scale_arrays(gen, data_dir, device):
    """μ و σ روی کل پنجره‌های آزمون، وارون‌شده به مقیاس واقعی بار (ویژگی صفر = cpu_util)."""
    with open(os.path.join(data_dir, "data_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    stats = {i: s for i, s in enumerate(summary["scale_stats"].values())}
    with torch.no_grad():
        x, y = load_windows(data_dir, "test")
        mu, sigma = gen(x.to(device))
        x_r = invert_scale(x[:, :, 0:1].numpy(), stats)[:, :, 0]      # ورودی برای تشخیص شروع انفجار
        mu_r = invert_scale(mu[:, :, 0:1].cpu().numpy(), stats)[:, :, 0]
        y_r = invert_scale(y[:, :, 0:1].numpy(), stats)[:, :, 0]
        sg_r = (sigma[:, :, 0:1].cpu().numpy() * np.array([stats[0]["scale"]]))[:, :, 0]
    return x_r, y_r, mu_r, sg_r


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path}")


# ------------------------------------------------------------------- ۱) پیش‌بینی + باند

def fig_forecast(x_r, y, mu, sg, out_dir):
    """دو پنجره آزمون: (الف) بدترین پنجره از نظر بار واقعی، (ب) پنجره با شدیدترین
    شروع انفجار (رشد نسبت به انتهای تاریخچه) — هر دو انتخاب معیارِ داده‌ای‌اند، نه سلیقه‌ای."""
    worst = int(np.argmax(y.mean(axis=1)))
    onset_score = y.max(axis=1) - x_r[:, -6:].mean(axis=1)   # x_r: [N, T_in] (ویژگی cpu)
    onset_score[worst] = -np.inf                      # همان پنجره (الف) تکرار نشود
    onset = int(np.argmax(onset_score))
    t = np.arange(y.shape[1]) * 5                     # دقیقه
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), constrained_layout=True)
    for ax, i, title in [(axes[0], worst, "Worst-load test window"),
                         (axes[1], onset, "Burst-onset test window")]:
        ax.fill_between(t, mu[i] - 1.2816 * sg[i], mu[i] + 1.2816 * sg[i],
                        color=C_BAND, alpha=0.35, label="P10–P90 band")
        ax.plot(t, y[i], color=C_TRUE, lw=1.8, label="Actual load")
        ax.plot(t, mu[i], color=C_MAIN, lw=1.8, ls="--", label=r"Predicted $\mu$")
        ax.set_xlabel("Horizon step (min)")
        ax.set_ylabel("CPU load (real scale)")
        ax.set_title(title, fontsize=10.5)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.02, 1.0), frameon=False, fontsize=8)
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, out_dir, "fig_forecast.png")


# ------------------------------------------------------------------- ۲) منحنی آموزش

def fig_training(train_dir, out_dir):
    log_path, hist_path = os.path.join(train_dir, "train_log.csv"), os.path.join(train_dir, "train_history.json")
    if not os.path.exists(log_path) or not os.path.exists(hist_path):
        print(f"[skip] لاگ آموزش در {train_dir} نیست — fig_training حذف شد")
        return
    with open(hist_path, encoding="utf-8") as f:
        hist = json.load(f)
    ep = [h["epoch"] for h in hist]
    rmse = [h["val"]["RMSE"] for h in hist]
    mape = [h["val"]["MAPE_%"] for h in hist]
    cov = [h["val"]["P90_coverage_%"] for h in hist]
    with open(log_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    d_loss = [float(r["D_loss"]) for r in rows]
    gp = [float(r["GP"]) for r in rows]
    wd = [float(r["W_dist"]) for r in rows]
    e2 = [int(r["epoch"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True)
    axes[0].plot(e2, d_loss, color=C_MAIN, lw=1.4, label="Critic loss")
    axes[0].plot(e2, gp, color=C_HPA, lw=1.2, label="Gradient penalty")
    axes[0].set_title("Adversarial losses"); axes[0].set_xlabel("Epoch")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(e2, wd, color=C_MAIN, lw=1.4)
    axes[1].set_title("Wasserstein distance estimate"); axes[1].set_xlabel("Epoch")
    axes[2].plot(ep, rmse, color=C_MAIN, lw=1.5, label="RMSE")
    axes[2].plot(ep, mape, color=C_HPA, lw=1.3, label="MAPE %")
    axes[2].set_title("Validation accuracy"); axes[2].set_xlabel("Epoch")
    ax2 = axes[2].twinx()
    ax2.plot(ep, cov, color="#10B981", lw=1.2, ls=":", label="P90 coverage %")
    ax2.set_ylabel("P90 coverage (%)", color="#10B981"); ax2.grid(False)
    axes[2].set_ylabel("RMSE (real scale)")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left",
                   bbox_to_anchor=(1.08, 1.0))
    save(fig, out_dir, "fig_training.png")


# ------------------------------------------------------------------- ۳) پارتو هزینه-نقض SLO

def fig_pareto(checkpoint, data_dir, service_rate, rho_slo, device, out_dir):
    ks = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    pts = {"k": [], "viol": [], "cost": []}
    for k in ks:
        res = run_experiment(checkpoint, data_dir, k, service_rate, rho_slo,
                             device, verbose=False)
        pro = res["results"][f"proactive_mu_plus_{k}sigma"]
        pts["k"].append(k); pts["viol"].append(pro["SLO_violation_%"])
        pts["cost"].append(pro["total_cost"])
        print(f"  k={k:<3} → SLO_viol={pro['SLO_violation_%']:5.1f}%  cost={pro['total_cost']:.0f}")
    hpa = run_experiment(checkpoint, data_dir, 0.0, service_rate, rho_slo,
                         device, verbose=False)["results"]["reactive_hpa"]

    with open(os.path.join(out_dir, "pareto_data.json"), "w", encoding="utf-8") as f:
        json.dump({"proactive": pts, "reactive_hpa": hpa,
                   "service_rate": service_rate, "rho_slo": rho_slo}, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    ax.plot(pts["viol"], pts["cost"], "-o", color=C_MAIN, lw=1.6, ms=5, label="Proactive  R = μ + k·σ")
    for k, v, c in zip(pts["k"], pts["viol"], pts["cost"]):
        ax.annotate(f"k={k:g}", (v, c), textcoords="offset points", xytext=(6, 5), fontsize=8)
    ax.scatter([hpa["SLO_violation_%"]], [hpa["total_cost"]], marker="s", s=70,
               color=C_HPA, zorder=5, label="Reactive HPA (K8s-like)")
    k_min = 1.2816 / rho_slo          # کران نظری: k ≥ z_ε/ρ_slo با ε=0.10
    ax.axvline(k_min if 0 < k_min < 3 else 1.5, color="#EF4444", lw=1.0, ls=":",
               label=r"theoretical bound  $k \geq z_\varepsilon/\rho_{SLO}$")
    ax.set_xlabel("SLO violation (%)")
    ax.set_ylabel("Total provisioning cost")
    ax.set_title("Cost–reliability trade-off (risk parameter k)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out_dir, "fig_pareto.png")


# ------------------------------------------------------------------- ۴) ستونی بنچمارک

def fig_benchmark(bench_dir, out_dir):
    path = os.path.join(bench_dir, "benchmark_results.json")
    if not os.path.exists(path):
        print(f"[skip] {path} نیست — اول benchmarks.py را اجرا کنید")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = data["rows"]
    short_map = {
        "wgan-gp transformer (ours)": "Ours\nWGAN-GP",
        "transformer nll-only (ours w/o wgan)": "w/o WGAN\n(ablation)",
        "lstm-quantile (q10/q50/q90)": "LSTM-\nQuantile",
        "bilstm": "BiLSTM", "lstm": "LSTM",
    }
    short = [short_map.get(r["Model"].lower(), r["Model"]) for r in rows]
    rmse = [r["RMSE"] for r in rows]
    mape = [r["MAPE_%"] for r in rows]
    xpos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), constrained_layout=True)
    for ax, vals, title in [(axes[0], rmse, "RMSE (real scale) ↓"),
                            (axes[1], mape, "MAPE (%) ↓")]:
        colors = [C_MAIN if ("ours" in r["Model"].lower() and "w/o" not in r["Model"].lower())
                  else "#94A3B8" for r in rows]
        ax.bar(xpos, vals, color=colors, width=0.62)
        ax.set_xticks(xpos); ax.set_xticklabels(short, fontsize=8)
        ax.set_title(title, fontsize=10.5)
        for xi, v in zip(xpos, vals):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    save(fig, out_dir, "fig_benchmark.png")


# ------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="تولید نمودارهای مقاله")
    p.add_argument("--checkpoint", default="outputs/train/best.pt")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--train-dir", default="outputs/train")
    p.add_argument("--bench-dir", default="outputs/benchmarks")
    p.add_argument("--out-dir", default="outputs/figures")
    p.add_argument("--service-rate", type=float, default=8.0)
    p.add_argument("--rho-slo", type=float, default=0.85)
    p.add_argument("--device", default="auto")
    p.add_argument("--only", nargs="*", default=["forecast", "training", "pareto", "benchmark"])
    args = p.parse_args()

    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out_dir, exist_ok=True)

    if "forecast" in args.only:
        if os.path.exists(args.checkpoint):
            gen, _ = load_generator(args.checkpoint, device)
            x_r, y, mu, sg = real_scale_arrays(gen, args.data_dir, device)
            fig_forecast(x_r, y, mu, sg, args.out_dir)
        else:
            print(f"[skip] چک‌پوینت {args.checkpoint} نیست")
    if "training" in args.only:
        fig_training(args.train_dir, args.out_dir)
    if "pareto" in args.only:
        if os.path.exists(args.checkpoint):
            fig_pareto(args.checkpoint, args.data_dir, args.service_rate,
                       args.rho_slo, args.device, args.out_dir)
        else:
            print(f"[skip] چک‌پوینت {args.checkpoint} نیست")
    if "benchmark" in args.only:
        fig_benchmark(args.bench_dir, args.out_dir)
    print("[done] نمودارها در", args.out_dir)


if __name__ == "__main__":
    main()
