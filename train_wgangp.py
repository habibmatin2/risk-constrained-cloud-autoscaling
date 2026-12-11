# -*- coding: utf-8 -*-
"""
train_wgangp.py — فاز ۳: پایپ‌لاین آموزش و یادگیری متخاصم (WGAN-GP Training Loop)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

ساختار هر تکرار (طبق طرح):
  * گام منتقد (× n_critic=5):  L_D = E[D(X_fake)] − E[D(X_real)] + λ·L_GP
      − X_real = پنجره آینده واقعی از دیتاست، X_fake = خروجی مولد (μ یا μ+σ·ε)
      − Gradient Penalty روی نقاط میانی X̂ = εX_real + (1−ε)X_fake
      − بهینه‌ساز Adam یا MADGRAD با lr = 1e-4
  * گام مولد (× 1):  L_G = −E[D(X_fake)] + α·Loss_Prediction
      − Loss_Prediction = NLL گوسی (پیش‌فرض) یا Quantile/Pinball
      − همان بهینه‌ساز برای مولد

بعد از هر epoch روی validation ارزیابی می‌شود: MAPE، RMSE و پوشش آماری P90
(کسر نقاطی که y ≤ μ + 1.2816·σ — پوشش اوج‌های ترافیک توسط بازه عدم‌قطعیت).

Early stopping: با --patience N (پیش‌فرض ۳۰؛ ۰ = خاموش) اگر N اپوک متوالی بدون بهبود
val RMSE بگذرد، آموزش زودتر متوقف می‌شود؛ best_epoch در train_summary.json ثبت می‌شود.

اجرا:
  python train_wgangp.py --data-dir outputs/data --epochs 20
  python train_wgangp.py --optimizer madgrad --pred-loss quantile --alpha 5
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

from preprocess import load_windows
from wgan_transformer import (GeneratorTransformer, WGANCritic, critic_loss,
                              generator_loss, count_parameters)

Z90 = 1.2816   # کوانتیل ۹۰٪ گوسی برای P90 Coverage


# ------------------------------------------------------------------- داده و ابزار


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, split: str):
        x, y = load_windows(data_dir, split)
        self.x, self.y = x, y

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def build_optimizer(params, name: str, lr: float):
    """Adam (پیش‌فرض، β=(0.5, 0.9) مطابق WGAN-GP) یا MADGRAD (اگر نصب بود)."""
    if name == "madgrad":
        try:
            from madgrad import MADGRAD
            return MADGRAD(params, lr=lr)
        except ImportError:
            print("[warn] madgrad نصب نیست → Adam استفاده شد (pip install madgrad)")
    return torch.optim.Adam(params, lr=lr, betas=(0.5, 0.9))


# ------------------------------------------------------------------- متریک‌ها


def load_scale_stats(data_dir: str):
    """آماره‌های نرمال‌سازی برای بازگرداندن متریک‌ها به مقیاس واقعی بار (برای جدول مقاله)."""
    with open(os.path.join(data_dir, "data_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    stats = list(summary["scale_stats"].values())
    center = np.array([s["center"] for s in stats], dtype=np.float64)
    scale = np.array([s["scale"] for s in stats], dtype=np.float64)
    return center, scale


@torch.no_grad()
def evaluate(generator, loader, device, center, scale) -> dict:
    """متریک‌های فاز ۵ روی مقیاس واقعی:
      RMSE (واحد اصلی)، MAPE فقط روی نقاط غیربیکار (y > 1% ماکزیممِ «کل» پارتیشن —
      مستقل از batch تا اعداد بازتولیدپذیر و مقایسه‌پذیر بمانند)،
      WAPE (خطای درصد وزنی، مقاوم به صفر)، P90 Coverage (پوشش اوج‌های ترافیک با بازه عدم‌قطعیت)."""
    generator.eval()
    se, abs_e, y_sum, cov, n_all = 0.0, 0.0, 0.0, 0, 0
    err_parts, y_parts = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mu, sigma = generator(x)
        # وارون‌سازی نرمال‌سازی → واحد اصلی
        mu_r = mu.cpu().numpy() * scale + center
        y_r = y.cpu().numpy() * scale + center
        sg_r = sigma.cpu().numpy() * scale
        err = np.abs(mu_r - y_r)
        se += (err ** 2).sum(); abs_e += err.sum(); y_sum += y_r.sum()
        cov += (y_r <= mu_r + Z90 * sg_r).sum(); n_all += y_r.size
        err_parts.append(err.ravel()); y_parts.append(y_r.ravel())
    generator.train()
    err_cat = np.concatenate(err_parts); y_cat = np.concatenate(y_parts)
    mask = y_cat > 0.01 * y_cat.max()          # ماسک سراسری غیربیکار (مستقل از batch)
    return {
        "RMSE": float(math.sqrt(se / n_all)),
        "MAPE_%": float(np.mean(err_cat[mask] / y_cat[mask]) * 100.0),
        "WAPE_%": float(abs_e / max(y_sum, 1e-9) * 100.0),
        "P90_coverage_%": float(100.0 * cov / n_all),
    }


# ------------------------------------------------------------------- حلقه اصلی


def train(args):
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)

    train_ds = WindowDataset(args.data_dir, "train")
    center, scale = load_scale_stats(args.data_dir)
    val_loader = torch.utils.data.DataLoader(
        WindowDataset(args.data_dir, "val"), batch_size=args.batch_size)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size,
                                         shuffle=True, drop_last=True)
    n_features = train_ds.x.shape[2]
    t_in, t_out = train_ds.x.shape[1], train_ds.y.shape[1]
    print(f"[data] train={len(train_ds)} پنجره | T_in={t_in} T_out={t_out} F={n_features} | device={device}")

    generator = GeneratorTransformer(
        n_features=n_features, t_out=t_out, d_model=args.d_model, nhead=args.nhead,
        num_encoder_layers=args.layers, num_decoder_layers=max(2, args.layers - 1),
        dropout=args.dropout).to(device)
    critic = WGANCritic(n_features=n_features, window_len=t_out).to(device)
    print(f"[model] generator={count_parameters(generator):,} params | critic={count_parameters(critic):,} params")

    opt_g = build_optimizer(generator.parameters(), args.optimizer, args.lr)
    opt_d = build_optimizer(critic.parameters(), args.optimizer, args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.csv")
    last_path = os.path.join(args.out_dir, "last.pt")
    hist_path = os.path.join(args.out_dir, "train_history.json")

    start_epoch, best_rmse, best_epoch, step_global, history = 1, float("inf"), 0, 0, []
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        generator.load_state_dict(ck["generator"])
        critic.load_state_dict(ck["critic"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        start_epoch = ck["epoch"] + 1
        best_rmse = ck.get("best_rmse", float("inf"))
        best_epoch = ck.get("best_epoch", 0)
        step_global = ck.get("step_global", 0)
        history = ck.get("history", [])
        print(f"[resume] از epoch {start_epoch} ادامه (best RMSE={best_rmse:.4f} در epoch {best_epoch})")
    elif args.resume:
        print("[resume] last.pt پیدا نشد — از صفر شروع می‌شود")

    if start_epoch == 1:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["epoch", "step", "D_loss", "GP", "W_dist", "G_adv", "G_pred", "sec"])
    t_start = time.time()

    def write_summary() -> dict:
        """خلاصهٔ آموزش — شامل best_epoch برای گزارش مقاله/بازتولید."""
        last_ep = history[-1]["epoch"] if history else 0
        info = {"best_epoch": best_epoch,
                "best_val_RMSE": None if best_rmse == float("inf") else best_rmse,
                "epochs_run": last_ep, "epochs_planned": args.epochs,
                "patience": args.patience,
                "early_stopped": bool(args.patience > 0 and last_ep < args.epochs
                                      and last_ep - best_epoch >= args.patience)}
        with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        return info

    for epoch in range(start_epoch, args.epochs + 1):
        t0, ep = time.time(), {"d": 0.0, "gp": 0.0, "wd": 0.0, "ga": 0.0, "gpred": 0.0, "n": 0}

        for x, y in loader:
            x, y = x.to(device), y.to(device)

            # ---------------------------------------------------------- گام منتقد (n_critic بار)
            if args.adv_weight <= 0:      # ablation «بدون WGAN»: منتقد لازم نیست
                ep["d"] = ep["gp"] = ep["wd"] = ep["ga"] = ep["gpred"] = 0.0
                ep["n"] = 1
            else:
                with torch.no_grad():                   # X_fake از گراف مولد جدا می‌شود
                    mu_f, sigma_f = generator(x)
                for _ in range(args.n_critic):
                    fake = (mu_f + sigma_f * torch.randn_like(mu_f)
                            if args.stochastic_fake else mu_f.clone())
                    with torch.no_grad():               # اجزای لاگ (بدون گراف)
                        d_real = critic(y).mean().item()
                        d_fake = critic(fake).mean().item()
                    ld = critic_loss(critic, y, fake, lambda_gp=args.lambda_gp)
                    opt_d.zero_grad(set_to_none=True)
                    ld.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                    opt_d.step()
                    gp_val = (ld.item() - (d_fake - d_real)) / args.lambda_gp
                    ep["gp"] += gp_val
                    ep["wd"] += d_real - d_fake         # برآورد فاصله Wasserstein
                ep["d"] += ld.item()
                ep["n"] += 1

            # ---------------------------------------------------------- گام مولد (۱ بار)
            mu, sigma = generator(x)
            fake = generator.sample(mu, sigma, stochastic=args.stochastic_fake and args.adv_weight > 0)
            lg, adv, prd = generator_loss(critic, fake, mu, sigma, y,
                                          alpha=args.alpha, pred_loss=args.pred_loss,
                                          adv_weight=args.adv_weight)
            opt_g.zero_grad(set_to_none=True)
            lg.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
            opt_g.step()
            ep["ga"], ep["gpred"] = ep["ga"] + adv.item(), ep["gpred"] + prd.item()
            step_global += 1

        # ---------------------------------------------------------------- ارزیابی epoch
        val = evaluate(generator, val_loader, device, center, scale)
        n_iter = max(ep["n"], 1)
        row = [epoch, step_global,
               ep["d"] / n_iter, ep["gp"] / n_iter, ep["wd"] / n_iter,
               ep["ga"] / n_iter, ep["gpred"] / n_iter, round(time.time() - t0, 1)]
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        history.append({"epoch": epoch, "val": val, "D_loss": row[2],
                        "W_dist": row[4], "G_pred": row[6]})
        print(f"[epoch {epoch:3d}] D={row[2]:8.4f} GP={row[3]:7.4f} W_dist={row[4]:8.4f} "
              f"G_pred={row[6]:7.4f} | val RMSE={val['RMSE']:.4f} "
              f"MAPE={val['MAPE_%']:6.2f}% P90cov={val['P90_coverage_%']:5.1f}% "
              f"({row[7]}s)")

        # ذخیره بهترین مدل بر اساس RMSE اعتبارسنجی (برای فاز ۴ و ۵)
        if val["RMSE"] < best_rmse:
            best_rmse = val["RMSE"]
            best_epoch = epoch
            torch.save({"generator": generator.state_dict(),
                        "critic": critic.state_dict(),
                        "config": {"n_features": n_features, "t_in": t_in, "t_out": t_out,
                                   "d_model": args.d_model, "nhead": args.nhead,
                                   "layers": args.layers, "dropout": args.dropout,
                                   "adv_weight": args.adv_weight},
                        "val": val, "epoch": epoch},
                       os.path.join(args.out_dir, "best.pt"))

        # ذخیره نقطه ادامه (اتمیک — برای اجرای تکه‌ای)
        _tmp = last_path + ".tmp"
        torch.save({"epoch": epoch, "generator": generator.state_dict(),
                    "critic": critic.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "best_rmse": best_rmse, "best_epoch": best_epoch,
                    "step_global": step_global, "history": history}, _tmp)
        os.replace(_tmp, last_path)
        with open(hist_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        os.replace(hist_path + ".tmp", hist_path)

        # Early stopping: N اپوک متوالی بدون بهبود val RMSE → توقف (۰ = خاموش)
        if args.patience > 0 and epoch - best_epoch >= args.patience:
            print(f"[early-stop] {args.patience} اپوک بدون بهبود val RMSE — توقف در epoch {epoch} "
                  f"(بهترین: epoch {best_epoch} با RMSE={best_rmse:.4f})")
            break

        if (args.time_budget and epoch < args.epochs
                and time.time() - t_start >= args.time_budget):
            write_summary()
            print(f"[pause] بودجه زمانی ({args.time_budget}s) تمام شد در epoch {epoch} — "
                  "دوباره با --resume اجرا کنید")
            return

    info = write_summary()
    print(f"[done] بهترین val RMSE={best_rmse:.4f} در epoch {best_epoch} — مدل در {args.out_dir}/best.pt")
    print(f"[done] خلاصهٔ آموزش: {info}")


def parse_args():
    p = argparse.ArgumentParser(description="فاز ۳ — آموزش WGAN-GP Transformer")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--out-dir", default="outputs/train")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=30,
                   help="early stopping: توقف پس از N اپوک بدون بهبود val RMSE؛ ۰ = خاموش")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--optimizer", choices=["adam", "madgrad"], default="adam")
    p.add_argument("--n-critic", type=int, default=5, help="به ازای هر ۱ بار آموزش مولد، منتقد ۵ بار")
    p.add_argument("--lambda-gp", type=float, default=10.0)
    p.add_argument("--alpha", type=float, default=10.0, help="وزن Loss_Prediction در ضرر مولد")
    p.add_argument("--adv-weight", type=float, default=1.0,
                   help="وزن جمله متخاصم β در L_G — با 0 عملاً WGAN حذف می‌شود (ablation: فقط NLL)")
    p.add_argument("--pred-loss", choices=["nll", "quantile"], default="nll")
    p.add_argument("--stochastic-fake", action="store_true",
                   help="X_fake = μ + σ·ε به‌جای μ قطعی برای منتقد")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=8, choices=[4, 8])
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true",
                   help="ادامه از last.pt (برای اجرای تکه‌ای روی CPU)")
    p.add_argument("--time-budget", type=int, default=0,
                   help="حداکثر ثانیه اجرا؛ صفر = نامحدود (بعد از هر epoch بررسی می‌شود)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
