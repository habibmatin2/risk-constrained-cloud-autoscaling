# -*- coding: utf-8 -*-
"""
revision_latency.py — سنجش کامل بودجهٔ زمانی/حافظهٔ تصمیم‌گیری روی CPU (نسخهٔ بازنگری)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

نسبت به measure_latency.py اضافه می‌شود (درخواست داوری: گزارش کامل سربار):
  * p50/p95/p99 برای forward-pass خالص
  * زمان preprocessing (برش پنجره + مقیاس‌بندی robust) و postprocessing
    (وارون‌سازی مقیاس + محاسبهٔ تخصیص R=⌈(μ+kσ)/(c·ρ)⌉)
  * مسیر تصمیم کامل (pre + forward + post) با p50/p95/p99
  * حافظهٔ مصرفی (اوج RSS فرآیند)، حجم دیسک مدل، تعداد پارامتر
  * زمان آموزش (از train_log.csv — ستون sec هر اپوک)

اجرا:
  python revision_latency.py [--train-dir outputs/train]
خروجی: outputs/revision/latency_full.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

try:
    import resource
except ImportError:                      # ویندوز: ماژول resource وجود ندارد
    resource = None

from wgan_transformer import GeneratorTransformer, count_parameters

DEV = torch.device("cpu")
N_ITERS, WARMUP = 200, 30


def pct(ts, q):
    return round(float(np.percentile(ts, q)), 3)


def peak_rss_mb():
    """اوج حافظهٔ مصرفی فرآیند (MB) — لینوکس/مک با resource، ویندوز با Win32 API."""
    if resource is not None:            # لینوکس: ru_maxrss بر حسب کیلوبایت
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    try:                                # ویندوز: PeakWorkingSetSize از psapi
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    try:                                # گزینهٔ دوم: psutil (اگر نصب باشد)
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def bench_callable(fn, n=N_ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {"mean_ms": round(float(np.mean(ts)), 3),
            "p50_ms": pct(ts, 50), "p95_ms": pct(ts, 95), "p99_ms": pct(ts, 99),
            "max_ms": round(float(np.max(ts)), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", default="outputs/train")
    p.add_argument("--out", default="outputs/revision/latency_full.json")
    p.add_argument("--k", type=float, default=2.0)
    p.add_argument("--c-rep", type=float, default=8.0)
    p.add_argument("--rho-slo", type=float, default=0.85)
    args = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)

    res = {"device": "cpu", "threads": torch.get_num_threads(),
           "n_iters": N_ITERS, "warmup": WARMUP}

    # ------------------------------------------------ مدل‌ها
    ckpt = torch.load(os.path.join(args.train_dir, "best.pt"),
                      map_location=DEV, weights_only=True)
    cfg = ckpt["config"]
    gen = GeneratorTransformer(n_features=cfg["n_features"], t_out=cfg["t_out"],
                               d_model=cfg["d_model"], nhead=cfg["nhead"],
                               num_encoder_layers=cfg["layers"],
                               num_decoder_layers=max(2, cfg["layers"] - 1),
                               dropout=0.0).to(DEV).eval()
    gen.load_state_dict(ckpt["generator"])
    res["gen128_params"] = count_parameters(gen)
    res["gen128_disk_kb"] = round(os.path.getsize(
        os.path.join(args.train_dir, "best.pt")) / 1024, 1)

    gen64 = GeneratorTransformer(n_features=cfg["n_features"], t_out=cfg["t_out"],
                                 d_model=64, nhead=4, num_encoder_layers=3,
                                 num_decoder_layers=2, dropout=0.0).to(DEV).eval()
    res["gen64_params"] = count_parameters(gen64)

    # LSTM پایه (۲ لایه، hidden=128، سر μ/σ) برای مقایسه
    class _LSTM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(cfg["n_features"], 128, num_layers=2, batch_first=True)
            self.head = torch.nn.Linear(128, 2 * cfg["t_out"])

        def forward(self, xx):
            h, _ = self.lstm(xx)
            o = self.head(h[:, -1, :])
            return o[:, :cfg["t_out"]], torch.nn.functional.softplus(o[:, cfg["t_out"]:])
    lstm = _LSTM().to(DEV).eval()
    res["lstm_params"] = sum(pp.numel() for pp in lstm.parameters())

    x_raw = torch.randn(1, 60, cfg["n_features"])          # پنجرهٔ خام (مقیاس‌نشده)
    x = torch.randn(1, 60, cfg["n_features"])
    center = np.zeros(cfg["n_features"])
    scale = np.ones(cfg["n_features"])

    # ------------------------------------------------ بودجهٔ زمانی
    res["forward_gen128"] = bench_callable(lambda: gen(x))
    res["forward_gen64"] = bench_callable(lambda: gen64(x))
    res["forward_lstm"] = bench_callable(lambda: lstm(x))

    def pre():                                            # برش + مقیاس‌بندی robust (numpy)
        w = x_raw.numpy()[0] * scale + center
        return torch.tensor(w[None, ...], dtype=torch.float32)
    res["preprocess"] = bench_callable(pre)

    with torch.no_grad():
        mu, sg = gen(x)
    k, c, rho = args.k, args.c_rep, args.rho_slo

    def post():                                           # وارون‌سازی + تخصیص ۱۲ گامی
        mu_r = mu.numpy() * scale + center
        sg_r = sg.numpy() * scale
        env = mu_r[0, :, 0] + k * sg_r[0, :, 0]
        return int(np.ceil(env[0] / (c * rho)))
    res["postprocess"] = bench_callable(post)

    def full():
        xt = pre()
        with torch.no_grad():
            m, s = gen(xt)
        mu_r = m.numpy() * scale + center
        sg_r = s.numpy() * scale
        return int(np.ceil((mu_r[0, :, 0] + k * sg_r[0, :, 0])[0] / (c * rho)))
    res["end_to_end_decision"] = bench_callable(full, n=100, warmup=15)

    # ------------------------------------------------ حافظه
    for _ in range(50):
        gen(x)
    res["peak_rss_mb"] = peak_rss_mb()

    # ------------------------------------------------ زمان آموزش (از لاگ آموزش)
    log = os.path.join(args.train_dir, "train_log.csv")
    if os.path.exists(log):
        import csv
        secs = []
        with open(log, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                secs.append(float(row["sec"]))
        res["training"] = {"epochs": len(secs),
                           "total_min": round(sum(secs) / 60.0, 1),
                           "mean_sec_per_epoch": round(float(np.mean(secs)), 1)}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
