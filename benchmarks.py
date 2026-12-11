# -*- coding: utf-8 -*-
"""
benchmarks.py — فاز ۵: بنچمارک رقبا + Ablation روی «همان پنجره‌ها» و «همان متریک‌ها»
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

مدل‌های مقایسه (همگی با پنجره T_in=60 → T_out=12 آموزش می‌بینند و با همان
تابع evaluate() فاز ۳ روی مقیاس واقعی بار سنجیده می‌شوند):
  * lstm            : LSTM دو لایه، نقطه‌ای (MSE) — بدون عدم‌قطعیت (σ نمادین)
  * bilstm          : BiLSTM دو لایه، نقطه‌ای (MSE)
  * lstm_quantile   : LSTM با Pinball Loss روی کوانتیل‌های 10/50/90 → σ از عرض بازه IQR
  * dlinear         : DLinear (Zeng et al. 2023) — تجزیه میانگین‌متغیر + خطی کانال‌به‌کانال
  * deepar          : DeepAR (Salinas et al. 2020) — کدگذار LSTM + رمزگشای خودبازگشتی با NLL گاوسی
  * transformer_nll : همان معماری مولد ما ولی «بدون WGAN-GP» (فقط NLL) — Ablation کلیدی
  * ours            : چک‌پوینت WGAN-GP Transformer همین پروژه (--checkpoint)

خروجی‌ها (outputs/benchmarks/):
  benchmark_table.csv / benchmark_table.md  ← جدول مقاله
  benchmark_results.json                    ← اعداد کامل برای بازتولید
  <model>.pt                                ← چک‌پوینت هر پایه (برای استفاده مجدد)

اجرا:
  python benchmarks.py --data-dir outputs/data --checkpoint outputs/train/best.pt --epochs 20
  python benchmarks.py --models lstm transformer_nll --epochs 30        # فقط این دو
  python benchmarks.py --retrain                                        # آموزش از نو
"""

import argparse
import csv
import json
import math
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from preprocess import load_windows
from train_wgangp import WindowDataset, load_scale_stats, evaluate, Z90
from wgan_transformer import GeneratorTransformer, count_parameters

# ------------------------------------------------------------------- مدل‌های پایه


class LSTMForecaster(nn.Module):
    """LSTM/BiLSTM استاندارد: آخرین حالت پنهان → سرِ خطی.
    quantile=False → خروجی μ و σ ثابتِ ناچیز (مدل نقطه‌ای؛ P90 فاقد معنا).
    quantile=True  → سرِ سه‌گانه (q10, q50, q90) و σ = (q90−q10)/(2·z_90)."""

    def __init__(self, n_features: int, t_out: int, hidden: int = 128,
                 layers: int = 2, bidirectional: bool = False, quantile: bool = False):
        super().__init__()
        self.t_out, self.n_features, self.quantile = t_out, n_features, quantile
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            bidirectional=bidirectional,
                            dropout=0.1 if layers > 1 else 0.0)
        d = hidden * (2 if bidirectional else 1)
        self.head = nn.Linear(d, t_out * n_features * (3 if quantile else 1))

    def forward(self, x: torch.Tensor):
        out, _ = self.lstm(x)                          # [B, T_in, H(·2)]
        y = self.head(out[:, -1]).view(x.size(0), self.t_out, self.n_features, 3 if self.quantile else 1)
        if not self.quantile:
            mu = y.squeeze(-1)
            return mu, torch.full_like(mu, 1e-3)       # σ نمادین برای سازگاری رابط
        q10, q50, q90 = y[..., 0], y[..., 1], y[..., 2]
        q10, q90 = torch.minimum(q10, q50), torch.maximum(q90, q50)   # نظم کوانتیلی
        self.last_q = torch.stack([q10, q50, q90], dim=-1)            # برای Pinball در آموزش
        sigma = ((q90 - q10) / (2.0 * Z90)).clamp_min(1e-3)
        return q50, sigma


class DLinearPerChannel(nn.Module):
    """DLinear (Zeng et al., AAAI 2023): تجزیه میانگین‌متغیر + دو سر خطی
    (روند + فصلی) به‌ازای هر کانال؛ پیش‌بینی نقطه‌ای — σ نمادین برای سازگاری رابط."""

    def __init__(self, t_in: int, t_out: int, n_features: int, kernel: int = 25):
        super().__init__()
        self.t_out, self.n_features = t_out, n_features
        pad = kernel // 2
        self.avg = nn.AvgPool1d(kernel, stride=1, padding=pad,
                                count_include_pad=False)      # میانگین متغیر هم‌طول
        self.lin_trend = nn.Linear(t_in, t_out)
        self.lin_seas = nn.Linear(t_in, t_out)

    def forward(self, x: torch.Tensor):
        xf = x.permute(0, 2, 1)                                # [B, F, T_in]
        trend = self.avg(xf)
        seas = xf - trend
        y = self.lin_trend(trend) + self.lin_seas(seas)        # [B, F, T_out]
        mu = y.permute(0, 2, 1)                                # [B, T_out, F]
        return mu, torch.full_like(mu, 1e-3)                   # σ نمادین


def gaussian_nll(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """NLL گاوسی میانگین‌کشی‌شده — σ مستقیماً از head می‌آید (برای DeepAR)."""
    sg = sigma.clamp_min(1e-3)
    return ((y - mu) ** 2 / (2 * sg ** 2) + torch.log(sg)).mean()


class DeepAR(nn.Module):
    """DeepAR (Salinas et al., Int. J. Forecasting 2020): کدگذار LSTM + رمزگشای خودبازگشتی
    با likelihood گاوسی. آموزش: teacher-forcing (ورودی رمزگشا = مقدار واقعی گام قبل)؛
    استنتاج: rollout با میانگین پیش‌بینی خود مدل. σ نمادین نیست — از likelihood می‌آید."""

    loss_kind = "gauss_nll"

    def __init__(self, n_features: int, t_out: int, hidden: int = 128):
        super().__init__()
        self.t_out, self.n_features = t_out, n_features
        self.enc = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True,
                           dropout=0.1)
        self.dec = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 2 * n_features)          # μ و log σ هر کانال

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None):
        _, (h, c) = self.enc(x)
        h, c = h[-1:], c[-1:]                  # حالت آخرین لایهٔ کدگذار → رمزگشای تک‌لایه
        prev = x[:, -1, :]                                     # آخرین مشاهده = شروع رمزگشا
        mus, sgs = [], []
        for _ in range(self.t_out):
            out, (h, c) = self.dec(prev.unsqueeze(1), (h, c))
            mu_sg = self.head(out[:, 0])
            mu = mu_sg[:, :self.n_features]
            sigma = nn.functional.softplus(mu_sg[:, self.n_features:]) + 1e-3
            mus.append(mu); sgs.append(sigma)
            # teacher-forcing فقط در آموزش وقتی y داده شده؛ در استنتاج rollout با μ خود مدل
            prev = y[:, len(mus) - 1, :] if (self.training and y is not None) else mu
        return torch.stack(mus, dim=1), torch.stack(sgs, dim=1)   # [B, T_out, F]


def pinball_loss(q_pred: torch.Tensor, target: torch.Tensor,
                 taus=(0.1, 0.5, 0.9)) -> torch.Tensor:
    """Pinball (Quantile) Loss — q_pred: [B, T, F, 3]."""
    loss = 0.0
    for i, tau in enumerate(taus):
        err = target - q_pred[..., i]
        loss = loss + torch.maximum(tau * err, (tau - 1.0) * err).mean()
    return loss / len(taus)


def build_model(name: str, n_features: int, t_out: int, ref_config: Optional[dict],
                t_in: Optional[int] = None) -> nn.Module:
    """ساخت مدل پایه؛ transformer_nll همان ابرپارامترهای مدل ما را می‌گیرد (مقایسه منصفانه)."""
    if name == "lstm":
        return LSTMForecaster(n_features, t_out, bidirectional=False)
    if name == "bilstm":
        return LSTMForecaster(n_features, t_out, bidirectional=True)
    if name == "lstm_quantile":
        return LSTMForecaster(n_features, t_out, bidirectional=False, quantile=True)
    if name == "dlinear":
        if t_in is None:
            raise ValueError("dlinear به t_in نیاز دارد")
        return DLinearPerChannel(t_in, t_out, n_features)
    if name == "deepar":
        return DeepAR(n_features, t_out)
    if name == "transformer_nll":
        cfg = ref_config or {}
        return GeneratorTransformer(
            n_features=n_features, t_out=t_out,
            d_model=cfg.get("d_model", 128), nhead=cfg.get("nhead", 8),
            num_encoder_layers=cfg.get("layers", 3),
            num_decoder_layers=max(2, cfg.get("layers", 3) - 1),
            dropout=cfg.get("dropout", 0.1))
    raise ValueError(f"مدل ناشناخته: {name}")


# ------------------------------------------------------------------- آموزش پایه‌ها

MODEL_SEEDS = {"lstm": 42, "bilstm": 43, "lstm_quantile": 44, "transformer_nll": 45,
               "dlinear": 46, "deepar": 47}


def train_baseline(model: nn.Module, name: str, args, device: torch.device,
                   center: np.ndarray, scale: np.ndarray) -> dict:
    """آموزش یک مدل پایه: Adam(1e-3)، انتخاب بهترین epoch بر اساس RMSE اعتبارسنجی.
    خروجی: متریک‌های آزمون + زمان آموزش + تعداد پارامتر."""
    torch.manual_seed(MODEL_SEEDS.get(name, 42) + args.seed)
    model = model.to(device)
    train_ds = WindowDataset(args.data_dir, "train")
    val_loader = torch.utils.data.DataLoader(
        WindowDataset(args.data_dir, "val"), batch_size=args.batch_size)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size,
                                         shuffle=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ckpt_path = os.path.join(args.out_dir, f"{name}.pt")
    if os.path.exists(ckpt_path) and not args.retrain:
        print(f"[{name}] چک‌پوینت موجود بارگذاری شد ({ckpt_path}) — برای آموزش مجدد: --retrain")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    else:
        t0 = time.time()
        best_rmse, best_state = float("inf"), None
        for epoch in range(1, args.epochs + 1):
            model.train()
            tot, nb = 0.0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                if getattr(model, "loss_kind", None) == "gauss_nll":
                    mu, sigma = model(x, y)              # DeepAR: teacher-forcing با y واقعی
                    loss = gaussian_nll(mu, sigma, y)
                else:
                    mu, sigma = model(x)
                    raw_q = getattr(model, "last_q", None)   # کوانتیل‌های خام (فقط lstm_quantile)
                    loss = pinball_loss(raw_q, y) if raw_q is not None \
                        else nn.functional.mse_loss(mu, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += loss.item(); nb += 1
            val = evaluate(model, val_loader, device, center, scale)
            mark = ""
            if val["RMSE"] < best_rmse:
                best_rmse, best_state = val["RMSE"], {k: v.detach().cpu().clone()
                                                      for k, v in model.state_dict().items()}
                mark = " ★"
            print(f"  [{name} epoch {epoch:3d}] loss={tot/max(nb,1):8.5f} | "
                  f"val RMSE={val['RMSE']:8.4f} MAPE={val['MAPE_%']:6.2f}%{mark}")
        if best_state is not None:
            model.load_state_dict(best_state)
            torch.save(best_state, ckpt_path)
        train_sec = round(time.time() - t0, 1)
        print(f"  [{name}] بهترین val RMSE={best_rmse:.4f} — {ckpt_path} ({train_sec}s)")
    test_loader = torch.utils.data.DataLoader(
        WindowDataset(args.data_dir, "test"), batch_size=args.batch_size)
    test = evaluate(model, test_loader, device, center, scale)
    test["Params"] = count_parameters(model)
    return test


# ------------------------------------------------------------------- ارزیابی مدل ما

def load_generator_from_checkpoint(checkpoint: str, device: torch.device):
    """بارگذاری هر چک‌پوینت مولد (مدل ما یا ablation) با پیکربندی ذخیره‌شده."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    gen = GeneratorTransformer(
        n_features=cfg["n_features"], t_out=cfg["t_out"], d_model=cfg["d_model"],
        nhead=cfg["nhead"], num_encoder_layers=cfg["layers"],
        num_decoder_layers=max(2, cfg["layers"] - 1), dropout=0.0).to(device).eval()
    gen.load_state_dict(ckpt["generator"])
    return gen, cfg


def evaluate_generator_checkpoint(checkpoint: str, data_dir: str, device: torch.device,
                                  center: np.ndarray, scale: np.ndarray) -> tuple[dict, dict]:
    """ارزیابی چک‌پوینت با همان evaluate() و همان داده آزمون (مقایسه کاملاً برابر)."""
    gen, cfg = load_generator_from_checkpoint(checkpoint, device)
    test_loader = torch.utils.data.DataLoader(
        WindowDataset(data_dir, "test"), batch_size=512)
    test = evaluate(gen, test_loader, device, center, scale)
    test["Params"] = count_parameters(gen)
    return test, cfg


# ------------------------------------------------------------------- جدول‌سازی

def write_table(rows: list[dict], out_dir: str):
    """جدول مقاله: CSV + Markdown + JSON (نام مدل‌ها انگلیسی — برای درج مستقیم در LaTeX)."""
    cols = ["Model", "RMSE", "MAPE_%", "WAPE_%", "P90_coverage_%", "Params", "train_sec"]
    with open(os.path.join(out_dir, "benchmark_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    lines = ["| Model | RMSE | MAPE % | WAPE % | P90 Coverage % | Params |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        params = r.get("Params", "—")
        params = f"{params:,}" if isinstance(params, int) else str(params)
        lines.append(f"| {r['Model']} | {r['RMSE']:.3f} | {r['MAPE_%']:.2f} | "
                     f"{r['WAPE_%']:.2f} | {r['P90_coverage_%']:.1f} | {params} |")
    with open(os.path.join(out_dir, "benchmark_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


# ------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="فاز ۵ — بنچمارک رقبا و Ablation")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--checkpoint", default="outputs/train/best.pt",
                   help="چک‌پوینت مدل خودمان؛ اگر نباشد فقط پایه‌ها سنجیده می‌شوند")
    p.add_argument("--ablation-checkpoint", default="outputs/ablation/best.pt",
                   help="چک‌پوینت ablation (train_wgangp.py --adv-weight 0) — اگر باشد "
                        "به‌جای آموزش داخلی transformer_nll ارزیابی می‌شود")
    p.add_argument("--out-dir", default="outputs/benchmarks")
    p.add_argument("--models", nargs="*",
                   default=["lstm", "bilstm", "lstm_quantile", "dlinear", "deepar",
                            "transformer_nll"],
                   choices=["lstm", "bilstm", "lstm_quantile", "transformer_nll",
                            "dlinear", "deepar"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="نرخ یادگیری پایه‌ها (مدل ما 1e-4 است)")
    p.add_argument("--seed", type=int, default=42,
                   help="seed پایهٔ مدل‌ها (offset هر مدل از MODEL_SEEDS اضافه می‌شود)")
    p.add_argument("--retrain", action="store_true", help="حتی اگر چک‌پوینت پایه باشد از نو آموزش بده")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out_dir, exist_ok=True)
    center, scale = load_scale_stats(args.data_dir)
    win_train = load_windows(args.data_dir, "train")
    n_features = win_train[0].shape[2]
    t_in, t_out = win_train[0].shape[1], win_train[1].shape[1]
    print(f"[bench] F={n_features} T_out={t_out} | device={device} | epochs={args.epochs}")

    rows, results = [], {}
    # ---- مدل ما (WGAN-GP Transformer) + ablation از چک‌پوینت‌ها (همان دستور آموزش)
    if os.path.exists(args.checkpoint):
        ours, ref_cfg = evaluate_generator_checkpoint(args.checkpoint, args.data_dir,
                                                      device, center, scale)
        rows.append({"Model": "WGAN-GP Transformer (ours)", "train_sec": "", **ours})
        results["ours"] = ours
        print(f"[ours] RMSE={ours['RMSE']:.4f} MAPE={ours['MAPE_%']:.2f}% "
              f"P90cov={ours['P90_coverage_%']:.1f}%")
    else:
        ref_cfg = None
        print(f"[warn] چک‌پوینت {args.checkpoint} پیدا نشد — فقط پایه‌ها آموزش/ارزیابی می‌شوند")

    # ---- ablation «بدون WGAN»: از چک‌پوینت اختصاصی یا آموزش داخلی
    abl_label = "Transformer NLL-only (ours w/o WGAN)"
    if os.path.exists(args.ablation_checkpoint):
        abl, _ = evaluate_generator_checkpoint(args.ablation_checkpoint, args.data_dir,
                                               device, center, scale)
        rows.append({"Model": abl_label, "train_sec": "", **abl})
        results["ablation_no_wgan"] = abl
        print(f"[ablation] RMSE={abl['RMSE']:.4f} MAPE={abl['MAPE_%']:.2f}% "
              f"P90cov={abl['P90_coverage_%']:.1f}%")
        models_to_train = [m for m in args.models if m != "transformer_nll"]
    else:
        models_to_train = args.models
        print("[info] چک‌پوینت ablation نیست → transformer_nll به‌صورت داخلی آموزش می‌بیند")

    # ---- پایه‌ها
    for name in models_to_train:
        print(f"\n=== baseline: {name} ===")
        t0 = time.time()
        model = build_model(name, n_features, t_out, ref_cfg, t_in=t_in)
        test = train_baseline(model, name, args, device, center, scale)
        sec = round(time.time() - t0, 1)
        label = {"lstm": "LSTM", "bilstm": "BiLSTM",
                 "lstm_quantile": "LSTM-Quantile (q10/q50/q90)",
                 "dlinear": "DLinear (retrained)",
                 "deepar": "DeepAR (Gaussian likelihood)",
                 "transformer_nll": abl_label}[name]
        rows.append({"Model": label, "train_sec": sec, **test})
        results[name] = test
        print(f"[{name}] test RMSE={test['RMSE']:.4f} MAPE={test['MAPE_%']:.2f}% "
              f"P90cov={test['P90_coverage_%']:.1f}%")

    # ---- مرتب‌سازی: مدل ما اول، بعد بقیه بر اساس RMSE
    is_ours = lambda r: "ours" in r["Model"].lower() and "w/o" not in r["Model"].lower()
    rows_sorted = [r for r in rows if is_ours(r)] + \
                  sorted([r for r in rows if not is_ours(r)],
                         key=lambda r: r["RMSE"])
    write_table(rows_sorted, args.out_dir)
    results["meta"] = {"data_dir": args.data_dir, "epochs": args.epochs,
                       "device": str(device), "t_out": t_out, "n_features": n_features}
    with open(os.path.join(args.out_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows_sorted, **results}, f, ensure_ascii=False, indent=2)
    print(f"\n[done] جدول‌ها در {args.out_dir}/benchmark_table.{{csv,md}} و benchmark_results.json")


if __name__ == "__main__":
    main()
