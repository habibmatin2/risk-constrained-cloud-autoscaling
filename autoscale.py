# -*- coding: utf-8 -*-
"""
autoscale.py — فاز ۴: اتصال پیش‌بینی به کنترل و مقیاس‌پذیری خودکار (Autoscaling Integration)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

ایده اصلی: پیش‌بینی به‌تنهایی فایده عملیاتی ندارد؛ باید ۱۵ دقیقه تا ۱ ساعت قبل از ترافیک
انفجاری، پاد/VM روشن شود (Zero Reactive Delay — شروع گرم از ۱۵ ثانیه تا ۵ دقیقه).

  * تخصیص بر اساس عدم‌قطعیت:  R_allocated(t) = μ_t + k·σ_t
      − k پارامتر ریسک‌پذیری است: k بزرگ‌تر → SLO امن‌تر ولی هزینه بالاتر
  * شبیه‌ساز ابر (رابط سازگار با Gym): اگر بار > ظرفیت فعال → تأخیر/نقض SLO؛
    اگر منابع اضافه → هزینه بیهوده (Cost Overhead)
  * مقایسه دو کنترلر روی یک افق آزمون:
      − Reactive (شبیه Kubernetes HPA واکنشی با میانگین پنجره گذشته)
      − Proactive Uncertainty-Aware (μ + k·σ از مدل این پروژه، یک گام افق=۱۲×۵دقیقه جلوتر)

اجرا (بعد از آموزش):
  python autoscale.py --checkpoint outputs/train/best.pt --data-dir outputs/data --k 1.5
"""

import argparse
import json
import math
import os

import numpy as np
import torch

from preprocess import load_windows, invert_scale
from wgan_transformer import GeneratorTransformer


# ------------------------------------------------------------------- کنترلرها


class ReactiveHPAController:
    """شبیه‌سازی Kubernetes HPA: مقیاس بر اساس میانگین بار «گذشته» و آستانه ثابت (واکنشی)."""

    def __init__(self, threshold: float = 0.7, per_replica: float = 1.0,
                 r_min: int = 1, r_max: int = 2000):
        self.threshold, self.per_replica = threshold, per_replica
        self.r_min, self.r_max = r_min, r_max
        self.history = []

    def __call__(self, mu, sigma, t):
        self.history.append(float(mu[t]))                      # واکنشی: فقط اکنون و گذشته را دیده است
        recent = np.mean(self.history[-6:]) if self.history else 0.0   # میانگین ۳۰ دقیقه قبل
        return int(np.clip(math.ceil(recent / self.threshold / self.per_replica),
                           self.r_min, self.r_max))


class UncertaintyAwareController:
    """کنترلر پیش‌بین پروژه (فرمول اصلاح‌شدهٔ bound):
    R(t) = ⌈(μ_t + k·σ_t) / (c_rep · ρ_SLO)⌉ با شرط کافی k ≥ z_ε
    (ρ_SLO داخل تخصیص می‌آید تا جملهٔ μ در اثبات حذف شود — گزارهٔ ۱ مقاله).
    خواندن «آینده» از افق پیش‌بینی مدل."""

    def __init__(self, k: float = 1.5, per_replica: float = 1.0, rho_slo: float = 0.85,
                 r_min: int = 1, r_max: int = 2000):
        self.k, self.per_replica, self.rho_slo = k, per_replica, rho_slo
        self.r_min, self.r_max = r_min, r_max

    def __call__(self, mu, sigma, t):
        need = mu[0] + self.k * sigma[0]                       # نقطه افق پیش‌بینی
        return int(np.clip(math.ceil(float(need) /
                                       (self.per_replica * self.rho_slo)),
                           self.r_min, self.r_max))


# ------------------------------------------------------------------- شبیه‌ساز ابر (Gym-style)


class CloudEnv:
    """محیط شبیه‌ساز ابر — سازگار با API گیم: reset() و step(replicas) → (obs, reward, done, info).

    مدل سرویس: هر رپلیکا ظرفیت service_rate واحد بار را با تأخیر مطلوب سرویس می‌کند.
    ρ = load / (R × service_rate):
        ρ ≤ ρ_slo (پیش‌فرض 0.85) → تأخیر در حد SLO
        ρ > ρ_slo → SLO Violation (تأخیر انفجاری ≈ ρ/(ρ_slo)²)
    هزینه: هر رپلیکا در هر گام cost_per_step (هزینه بیهوده رزرو اضافه).
    """

    def __init__(self, load_series: np.ndarray, service_rate: float = 1.0,
                 rho_slo: float = 0.85, cost_per_step: float = 1.0):
        self.loads, self.service_rate = load_series, service_rate
        self.rho_slo, self.cost_per_step = rho_slo, cost_per_step
        self.t, self.R = 0, 1

    def reset(self, r0: int = 1):
        self.t, self.R = 0, r0
        return self.t

    def step(self, replicas: int):
        load = float(self.loads[self.t])
        self.R = max(1, int(replicas))
        rho = load / max(self.R * self.service_rate, 1e-9)
        violation = float(rho > self.rho_slo)
        latency = 1.0 if rho <= self.rho_slo else float((rho / self.rho_slo) ** 2)
        cost = self.R * self.cost_per_step                     # هزینه منابع رزرو شده
        obs, reward = {"rho": rho, "load": load}, -(violation * 100.0 + 0.01 * cost)
        done = self.t >= len(self.loads) - 1
        info = {"t": self.t, "replicas": self.R, "slo_violation": violation,
                "latency_x": latency, "cost": cost}
        self.t += 1
        return obs, reward, done, info


# ------------------------------------------------------------------- آزمایش مقایسه


def run_experiment(checkpoint: str, data_dir: str, k: float, service_rate: float,
                   rho_slo: float, device: str, split: str = "test",
                   verbose: bool = True) -> dict:
    device = torch.device(device if device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    gen = GeneratorTransformer(n_features=cfg["n_features"], t_out=cfg["t_out"],
                               d_model=cfg["d_model"], nhead=cfg["nhead"],
                               num_encoder_layers=cfg["layers"],
                               num_decoder_layers=max(2, cfg["layers"] - 1),
                               dropout=0.0).to(device).eval()
    gen.load_state_dict(ckpt["generator"])

    with torch.no_grad():
        x, y = load_windows(data_dir, split)
        mu, sigma = gen(x.to(device))
        # بازگرداندن به مقیاس واقعی بار (برای شبیه‌سازی هزینه/SLO روی داده خام)
        with open(os.path.join(data_dir, "data_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        stats = {i: s for i, s in enumerate(summary["scale_stats"].values())}
        # سری بار هدف = ویژگی صفر (cpu_util) در مقیاس واقعی
        horizon_load = invert_scale(mu[:, :, 0:1].cpu().numpy(), stats)[:, :, 0]
        sigma_real = (sigma[:, :, 0:1].cpu().numpy()
                      * np.array([stats[0]["scale"]]))[:, :, 0]     # σ در مقیاس اصلی

    # یک مسیر هم‌پیوسته افق آزمون: پنجره‌ای با بیشترین میانگین بار (بدترین سناریوی ترافیکی)
    w_idx = int(np.argmax(horizon_load.mean(axis=1)))
    loads = horizon_load[w_idx]                # سری بار افق آزمون (یک مسیر منسجم)
    sig = sigma_real[w_idx]
    T = len(loads)

    results = {}
    for name, ctrl in [("reactive_hpa", ReactiveHPAController(per_replica=service_rate)),
                       (f"proactive_mu_plus_{k}sigma", UncertaintyAwareController(
                           k=k, per_replica=service_rate, rho_slo=rho_slo))]:
        env = CloudEnv(loads, service_rate=service_rate, rho_slo=rho_slo)
        env.reset(r0=1)
        viol, cost, lat, reps = [], [], [], []
        for t in range(T):
            _, _, _, info = env.step(ctrl(loads, sig, t))
            viol.append(info["slo_violation"]); cost.append(info["cost"])
            lat.append(info["latency_x"]); reps.append(info["replicas"])
        results[name] = {
            "SLO_violation_%": 100.0 * np.mean(viol),
            "avg_cost_per_step": float(np.mean(cost)),
            "total_cost": float(np.sum(cost)),
            "avg_latency_x": float(np.mean(lat)),
            "avg_replicas": float(np.mean(reps)),
            "max_replicas": int(np.max(reps)),
        }

    out = {"k": k, "service_rate": service_rate, "rho_slo": rho_slo,
           "horizon_steps": T, "step_minutes": 5, "results": results}
    if verbose:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="فاز ۴ — مقیاس‌پذیری خودکار آگاه از عدم‌قطعیت")
    p.add_argument("--checkpoint", default="outputs/train/best.pt")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--k", type=float, default=1.645, help="پارامتر ریسک‌پذیری در R=(μ+k·σ)/(c·ρ_SLO)؛ کف نظری z_ε")
    p.add_argument("--service-rate", type=float, default=8.0,
                   help="واحد بار قابل سرویس هر رپلیکا — تقریباً میانه بار/8 تا /3 تا اختلاف کنترلرها دیده شود")
    p.add_argument("--rho-slo", type=float, default=0.85, help="آستانه بهره‌برداری مجاز SLO")
    p.add_argument("--device", default="auto")
    p.add_argument("--split", default="test")
    args = p.parse_args()
    run_experiment(args.checkpoint, args.data_dir, args.k,
                   args.service_rate, args.rho_slo, args.device, args.split)