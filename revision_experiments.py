# -*- coding: utf-8 -*-
"""
revision_experiments.py — آزمایش‌های تجدیدنظر (Major-Revision Experiments)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

این اسکریپت سه آزمایشِ درخواست داوری IEEE TCC را روی «کل» بخش آزمون (نه فقط یک پنجره)
اجرا می‌کند و خروجی‌های JSON/شکل برای مقاله تولید می‌کند:

  ۱) کالیبراسیون σ (بخش Calibration):
     PICP دومنظوره در سطوح P50/P80/P90/P95، عرض بازه (مطلق و نسبی)،
     ECE بازه‌ای، همبستگی اسپیرمن σ با |خطا|، پوشش تک‌سو P90 (کانال تخصیص).

  ۲) حلقه‌بستهٔ عامل کامل × تخصیص کامل (Closed-Loop Factorial):
     • محور پیش‌بین (تخصیص یکسان): LSTM / BiLSTM / LSTM-Quantile / Ablation / پیشنهادی
       با قانون تخصیص یکسان  R(s)=⌈(μ+k*σ)/(c·ρ_SLO)⌉  ← تفکیک سهم پیش‌بینی از کنترلر
     • محور تخصیص (پیش‌بین یکسان): HPA واکنشی (آستانه 0.7 و 0.85)، mean-only (k=0)،
       حاشیه ثابت (k=1)، پیشنهادی (k*)، پیش‌بین ۱ گامی و ۱۲ گامی، اوراکل (حد پایین هزینه)
     • همه روی سری آزمون پیوسته؛ تعداد مطلق اسلات‌های نقض هم گزارش می‌شود.

  ۳) k-sweep روی val و test برای نقطهٔ کار k* (کوچک‌ترین k با نقض صفر روی val)
     و صحت‌سنجیِ روندِ ریسکِ نظری (k ≥ z_ε).

تخصیص جدید (اصلاح ریاضیِ bound):
  R(s) = ⌈(μ_s + k·σ_s) / (c_rep · ρ_SLO)⌉ ،  k ≥ z_ε  ← شرط کافیِ دقیق
  (ρ_SLO داخل تخصیص می‌آید تا جملهٔ μ در اثبات حذف شود — متن مقاله، گزاره ۱)

اجرا:
  python revision_experiments.py --data-dir outputs/data \
      --checkpoint outputs/train/best.pt --ablation-checkpoint outputs/ablation/best.pt \
      --bench-dir outputs/benchmarks --out-dir outputs/revision
خروجی‌ها: outputs/revision/{calibration.json, closedloop.json, fig_calibration.*, fig_pareto.*}
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import norm, spearmanr

from preprocess import load_windows
from train_wgangp import load_scale_stats
from wgan_transformer import GeneratorTransformer
from benchmarks import build_model

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.25,
    "axes.linewidth": 0.7, "lines.linewidth": 1.4,
    "figure.dpi": 150, "savefig.dpi": 300, "axes.unicode_minus": False,
})
C_OURS, C_RED, C_BLUE, C_GRAY = "#0077BB", "#CC3311", "#33BBEE", "#9AA3AE"

ALPHAS = [0.50, 0.80, 0.90, 0.95]          # سطوح PICP دومنظوره
KS = [0.0, 0.5, 1.0, 1.25, 1.5, 1.645, 1.75, 2.0, 2.25, 2.5, 3.0]


# ---------------------------------------------------------------- بارگذاری مدل‌ها


@torch.no_grad()
def predict_all_models(args, device, x: torch.Tensor) -> dict:
    """μ و σ (و q90 برای مدل کوانتیل) همه مدل‌ها روی تنسور پنجره‌ها [N,T_in,F]."""
    out = {}
    bs = 512
    # --- مدل پیشنهادی و ablation از چک‌پوینت‌های WGAN-GP
    for key, ckpt_path, label in [("ours", args.checkpoint, "proposed"),
                                  ("ablation", args.ablation_checkpoint, "ablation")]:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        cfg = ckpt["config"]
        gen = GeneratorTransformer(
            n_features=cfg["n_features"], t_out=cfg["t_out"], d_model=cfg["d_model"],
            nhead=cfg["nhead"], num_encoder_layers=cfg["layers"],
            num_decoder_layers=max(2, cfg["layers"] - 1), dropout=0.0).to(device).eval()
        gen.load_state_dict(ckpt["generator"])
        mus, sgs = [], []
        for i in range(0, len(x), bs):
            mu, sg = gen(x[i:i + bs].to(device))
            mus.append(mu.cpu()); sgs.append(sg.cpu())
        out[key] = {"mu": torch.cat(mus).numpy(), "sigma": torch.cat(sgs).numpy()}
    # --- مدل‌های پایه (state_dict ساده)
    for name in ["lstm", "bilstm", "lstm_quantile"]:
        model = build_model(name, x.shape[2], out["ours"]["mu"].shape[1], None)
        sd = torch.load(os.path.join(args.bench_dir, f"{name}.pt"),
                        map_location=device, weights_only=True)
        model.load_state_dict(sd)
        model = model.to(device).eval()
        mus, sgs, q90s = [], [], []
        with torch.no_grad():
            for i in range(0, len(x), bs):
                mu, sg = model(x[i:i + bs].to(device))
                mus.append(mu.cpu()); sgs.append(sg.cpu())
                if name == "lstm_quantile":
                    q90s.append(model.last_q[..., 2].cpu())
        out[name] = {"mu": torch.cat(mus).numpy(), "sigma": torch.cat(sgs).numpy()}
        if q90s:
            out[name]["q90"] = torch.cat(q90s).numpy()
    return out


# ---------------------------------------------------------------- کالیبراسیون


def _py(o):
    """تبدیل انواع numpy به انواع پایتون برای JSON."""
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serializable: {type(o)}")


def calibration_suite(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> dict:
    """کالیبراسیون σ روی «کانال تخصیص» (ویژگی صفر = cpu_util) در مقیاس واقعی.
    mu/sigma/y: [N, T_out] پس از وارون‌سازی نرمال‌سازی."""
    err = np.abs(mu - y)
    picp, widths, zeds = {}, {}, {}
    for a in ALPHAS:
        z = norm.ppf(1 - (1 - a) / 2)               # دومنظوره: [μ∓zσ]
        inside = (y >= mu - z * sigma) & (y <= mu + z * sigma)
        picp[a] = float(100.0 * inside.mean())
        widths[a] = float((2 * z * sigma).mean())
        zeds[a] = float(z)
    one_sided_90 = float(100.0 * (y <= mu + norm.ppf(0.90) * sigma).mean())
    ece = float(np.mean([abs(picp[a] / 100.0 - a) for a in ALPHAS]))
    rho, p = spearmanr(sigma.reshape(-1), err.reshape(-1))
    return {
        "PICP_two_sided_%": {f"P{int(a*100)}": picp[a] for a in ALPHAS},
        "interval_width_mean": {f"P{int(a*100)}": widths[a] for a in ALPHAS},
        "interval_width_relative_%": {f"P{int(a*100)}": 100.0 * widths[a] / y.mean()
                                      for a in ALPHAS},
        "one_sided_P90_%": one_sided_90,
        "interval_ECE_%": 100.0 * ece,
        "spearman_sigma_abserr": float(rho), "spearman_p": float(p),
        "n_points": int(y.size), "mean_load": float(y.mean()),
    }


# ---------------------------------------------------------------- conformal (fit روی val، ارزیابی روی test)


def conformal_val_fit(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> dict:
    """کمّی‌های split-conformal از residualهای «val» (جدا از آزمون).
    امتیاز: r_i = |y−μ|/σ ؛ کمّی دومنظورهٔ سطح a: q_a = kاُمین کوچک‌ترین با k=⌈(n+1)(1−a)⌉.
    بازهٔ آزمون: μ∓q_a·σ — پوشش تضمینی بدون فرض توزیع و بدون هیچ تماسی با آزمون."""
    r = np.abs(mu - y) / np.maximum(sigma, 1e-9)
    rs = np.sort(r.reshape(-1))
    n = rs.size
    out = {}
    for a in ALPHAS:                                   # a = سطح پوشش (P50/P80/...)
        k = min(max(int(np.ceil((n + 1) * a)), 1), n)
        out[f"P{int(a*100)}"] = float(rs[k - 1])
    return out


def conformal_test_eval(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray,
                        q_fit: dict) -> dict:
    """پوشش آزمون با بازه‌های μ∓q_a·σ که q_a فقط روی val fit شده است."""
    err = np.abs(mu - y)
    picp, widths = {}, {}
    for a in ALPHAS:
        q = q_fit[f"P{int(a*100)}"]
        picp[f"P{int(a*100)}"] = float(100.0 * (err <= q * sigma).mean())
        widths[f"P{int(a*100)}"] = float((2 * q * sigma).mean())
    ece = float(np.mean([abs(picp[f"P{int(a*100)}"] / 100.0 - a) for a in ALPHAS]))
    return {"PICP_test_conformal_%": picp,
            "width_test_conformal_mean": widths,
            "width_test_conformal_relative_%": {kk: 100.0 * v / float(y.mean())
                                                for kk, v in widths.items()},
            "interval_ECE_test_conformal_%": 100.0 * ece}


# ---------------------------------------------------------------- حلقه‌بستهٔ عامل کامل


def rebuild_series(x: np.ndarray, y: np.ndarray, center0: float, scale0: float) -> np.ndarray:
    """سری آزمون پیوسته (کانال ۰، مقیاس واقعی): x[0] (۶۰ اسلات) + y[:,0,0]."""
    s = np.concatenate([x[0, :, 0], y[:, 0, 0]])
    return s * scale0 + center0


def closed_loop(series: np.ndarray, r_of_slot, c: float, rho: float, s_start: int,
                boot_slots: int = 0) -> dict:
    """حلقه‌بسته روی سری آزمون: r_of_slot(s) → تعداد رپلیکا برای اسلات s
    (تصمیم فقط با اطلاعات مجاز هر کنترلر؛ نقض: load > R·c·ρ).
    churn = تعداد تغییر مقیاس (R متفاوت از اسلات قبل) و کل تغییرات Σ|ΔR|.
    boot_slots > 0 → تغییر مقیاس تا boot_slots اسلات بعد اعمال می‌شود
    (آخرین تصمیم بر تصمیم‌های در راه مقدم است؛ شروعِ گرم در s_start حفظ می‌شود؛
    boot_slots=0 همان فرض warm-start مقاله است)."""
    viol, cost, reps, vslots = 0, 0, [], []
    R_avail, R_last, pending = None, None, []
    for s in range(s_start, len(series)):
        R_dec = max(1, int(r_of_slot(s)))
        if R_avail is None:
            R_avail = R_dec                       # شروع گرم: تصمیم نخست بی‌درنگ
        elif boot_slots == 0:
            R_avail = R_dec
        else:
            if R_dec != R_last:                   # تصمیم جدید → در راه اعمال
                pending = [(s + boot_slots, R_dec)]
            while pending and pending[0][0] <= s:
                R_avail = pending.pop(0)[1]
        R_last = R_dec
        R = R_avail
        v = series[s] > R * c * rho
        viol += int(v); cost += R; reps.append(R)
        if v:
            vslots.append(s)
    n = len(series) - s_start
    reps = np.array(reps)
    actions = int((np.diff(reps) != 0).sum())
    hours = n * 5.0 / 60.0
    return {"SLO_violation_%": round(100.0 * viol / n, 2), "violations": viol,
            "n_slots": n, "total_cost": int(cost),
            "avg_cost_per_slot": round(cost / n, 2),
            "avg_replicas": round(float(np.mean(reps)), 2),
            "max_replicas": int(np.max(reps)),
            "scale_actions": actions,
            "actions_per_hour": round(actions / hours, 2),
            "replica_churn_total": int(np.abs(np.diff(reps)).sum())}


def make_controllers(pred: dict, key: str, series: np.ndarray, c: float, rho: float,
                     center0: float, scale0: float, s_start: int):
    """سازندهٔ توابع تخصیص R(s) برای مدل key — هر دو حالت ۱ گامی و ۱۲ گامی."""
    mu = pred[key]["mu"][:, :, 0] * scale0 + center0        # [N,12] مقیاس واقعی
    sg = pred[key]["sigma"][:, :, 0] * scale0
    q90 = pred[key].get("q90")
    q90 = None if q90 is None else q90[:, :, 0] * scale0 + center0

    def proactive(k, j):
        # پنجره w برای اسلات s: y[w, j] = اسلات w+60+j → w = s-60-j
        # قانون تخصیص برای «همه» مدل‌ها یکسان است: env = μ + k·σ
        # (مدل کوانتیل: μ=q50 و σ=(q90−q10)/2z₉₀ — همان تعریف benchmarks.py)
        def r(s):
            w = s - 60 - j
            env = mu[w, j] + k * sg[w, j]
            return int(np.ceil(env / (c * rho)))
        return r

    def hpa(theta):
        hist = []
        def r(s):
            hist.append(float(series[s - 1]))          # واکنشی: فقط گذشته (۱ اسلات تأخیر)
            recent = np.mean(hist[-6:])                # میانگین ۳۰ دقیقهٔ گذشته
            return int(np.ceil(recent / (theta * c)))
        return r

    def oracle():
        return lambda s: int(np.ceil(series[s] / (c * rho)))
    return proactive, hpa, oracle


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description="آزمایش‌های تجدیدنظر: کالیبراسیون + حلقه‌بستهٔ عامل کامل")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--checkpoint", default="outputs/train/best.pt")
    p.add_argument("--ablation-checkpoint", default="outputs/ablation/best.pt")
    p.add_argument("--bench-dir", default="outputs/benchmarks")
    p.add_argument("--out-dir", default="outputs/revision")
    p.add_argument("--service-rate", type=float, default=8.0)
    p.add_argument("--rho-slo", type=float, default=0.85)
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out_dir, exist_ok=True)

    c, rho, eps = args.service_rate, args.rho_slo, args.epsilon
    z_floor = float(norm.ppf(1 - eps))                   # کف نظری k ≥ z_ε
    center, scale = load_scale_stats(args.data_dir)
    center0, scale0 = float(center[0]), float(scale[0])

    x_val, y_val = load_windows(args.data_dir, "val")
    x_test, y_test = load_windows(args.data_dir, "test")
    x_val, y_val = x_val.float(), y_val.float()
    x_test, y_test = x_test.float(), y_test.float()

    # ------------------------------------------------ ۱) کالیبراسیون σ (بخش آزمون)
    pred_val = predict_all_models(args, device, x_val)
    pred_test = predict_all_models(args, device, x_test)
    y0_val = y_val[:, :, 0].numpy() * scale0 + center0
    y0_test = y_test[:, :, 0].numpy() * scale0 + center0

    # خروجی پیش‌بینی (واحد واقعی) برای کنترلر انرژی — همان پوشهٔ μ+kσ مقاله
    np.savez(os.path.join(args.out_dir, "preds_test.npz"),
             mu=np.asarray(pred_test["ours"]["mu"])[:, :, 0] * scale0 + center0,
             sigma=np.asarray(pred_test["ours"]["sigma"])[:, :, 0] * scale0,
             mu_abl=np.asarray(pred_test["ablation"]["mu"])[:, :, 0] * scale0 + center0,
             sigma_abl=np.asarray(pred_test["ablation"]["sigma"])[:, :, 0] * scale0,
             mu_lsq=np.asarray(pred_test["lstm_quantile"]["mu"])[:, :, 0] * scale0 + center0,
             sigma_lsq=np.asarray(pred_test["lstm_quantile"]["sigma"])[:, :, 0] * scale0)

    calib = {}
    labels = {"ours": "proposed", "ablation": "ablation (no WGAN)",
              "lstm": "LSTM", "bilstm": "BiLSTM", "lstm_quantile": "LSTM-Quantile"}
    for key, lab in labels.items():
        if key in ("lstm", "bilstm"):                    # σ نمادین — فاقد معنای کالیبراسیون
            continue
        mu0 = pred_test[key]["mu"][:, :, 0] * scale0 + center0
        sg0 = pred_test[key]["sigma"][:, :, 0] * scale0
        calib[lab] = calibration_suite(mu0, sg0, y0_test)
        # conformal: کمّی فقط روی val fit می‌شود؛ ارزیابی روی کل آزمون دست‌نخورده
        mu_v = pred_val[key]["mu"][:, :, 0] * scale0 + center0
        sg_v = pred_val[key]["sigma"][:, :, 0] * scale0
        q_fit = conformal_val_fit(mu_v, sg_v, y0_val)
        calib[lab]["conformal_val_fit"] = q_fit
        calib[lab].update(conformal_test_eval(mu0, sg0, y0_test, q_fit))
    with open(os.path.join(args.out_dir, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "allocation channel (cpu_util); native rows = two-sided Gaussian "
                           "on test; conformal rows = split-conformal quantile fit on VAL, "
                           "evaluated on untouched TEST",
                   "epsilon": eps, "z_floor": z_floor, **calib}, f, indent=2, default=_py)
    print("[calibration]", json.dumps(calib, indent=2, default=_py))

    # ------------------------------------------------ ۲) انتخاب k* روی val
    series_val = rebuild_series(x_val.numpy(), y_val.numpy(), center0, scale0)
    series_test = rebuild_series(x_test.numpy(), y_test.numpy(), center0, scale0)
    s_start = 72                                          # همگرایی با پنجره ۱۲ گامی
    pro_v, hpa_v, oracle_v = make_controllers(pred_val, "ours", series_val, c, rho,
                                              center0, scale0, s_start)
    sweep_val = {}
    for k in KS:
        sweep_val[str(k)] = closed_loop(series_val, pro_v(k, 11), c, rho, s_start)
    k_star = z_floor          # نقطهٔ کار: کف نظری k ≥ z_ε (بدون انتخاب داده‌محور روی test)
    print(f"[k-sweep val] operating k=z_floor={k_star:.3f}; "
          f"val viol at k=3.0: {sweep_val['3.0']['SLO_violation_%']}% (residual floor)")

    # ------------------------------------------------ ۳) k-sweep روی test (روند ریسک)
    pro_t, hpa_t, oracle_t = make_controllers(pred_test, "ours", series_test, c, rho,
                                              center0, scale0, s_start)
    sweep_test = {}
    for k in KS:
        sweep_test[str(k)] = closed_loop(series_test, pro_t(k, 11), c, rho, s_start)

    # تنظیم θ برای HPA فقط روی اعتبارسنجی: کمینه‌ترین هزینه با نقض val ≤ 100·ε
    thetas = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60]
    hpa_val_stats = {t: closed_loop(series_val, hpa_v(t), c, rho, s_start)
                     for t in thetas}
    feas = [t for t in thetas
            if hpa_val_stats[t]["SLO_violation_%"] <= 100.0 * eps]
    theta_star = (min(feas, key=lambda t: (hpa_val_stats[t]["total_cost"], t))
                  if feas else
                  min(thetas, key=lambda t: (hpa_val_stats[t]["SLO_violation_%"], t)))
    hpa_key = f"HPA reactive (θ*={theta_star:.2f} tuned on val)"
    print(f"[hpa] θ* tuned on validation = {theta_star:.2f} "
          f"(val viol={hpa_val_stats[theta_star]['SLO_violation_%']}%, "
          f"val cost={hpa_val_stats[theta_star]['total_cost']})")

    # ------------------------------------------------ ۴) محور تخصیص (پیش‌بین یکسان = مدل ما)
    allocators = {
        "oracle (clairvoyant lower bound)": closed_loop(series_test, oracle_t(), c, rho, s_start),
        "HPA reactive (target 0.85)": closed_loop(series_test, hpa_t(rho), c, rho, s_start),
        hpa_key: closed_loop(series_test, hpa_t(theta_star), c, rho, s_start),
        "mean-only allocator (k=0)": sweep_test["0.0"],
        "fixed margin (k=1.0)": sweep_test["1.0"],
        f"proposed 1-step (k=z_eps)": closed_loop(series_test, pro_t(k_star, 0), c, rho, s_start),
        f"proposed 12-step (k=z_eps={z_floor:.2f})": sweep_test["1.645"],
    }

    # ------------------------------------------------ ۵) محور پیش‌بین (تخصیص یکسان، k*)
    forecaster_axis = {}
    for key, lab in labels.items():
        if key == "ours":
            forecaster_axis[lab] = sweep_test["1.645"]
            continue
        pro_m, _, _ = make_controllers(pred_test, key, series_test, c, rho,
                                       center0, scale0, s_start)
        forecaster_axis[lab] = closed_loop(series_test, pro_m(k_star, 11), c, rho, s_start)

    # ------------------------------------------------ ۵ب) حساسیت به تأخیر بوت — همان checkpoint عنوان (checkpoint-matched)
    boot_axis = {}
    for b in (0, 1, 2):
        boot_axis[f"boot={b}"] = {
            "proposed 1-step": closed_loop(series_test, pro_t(k_star, 0), c, rho, s_start,
                                           boot_slots=b),
            "proposed 12-step": closed_loop(series_test, pro_t(k_star, 11), c, rho, s_start,
                                            boot_slots=b),
            "HPA reactive (θ* val-tuned)": closed_loop(series_test, hpa_t(theta_star), c, rho,
                                                       s_start, boot_slots=b),
        }
    with open(os.path.join(args.out_dir, "boot_axis.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "boot-delay sensitivity on the SAME checkpoint as the headline "
                           "(checkpoint-matched); boot=b delays each scale decision by b slots",
                   "boot_axis": boot_axis}, f, indent=2, default=_py)

    # متریک‌های دقت — مستقیماً با همان evaluate() benchmarks (تک منبع حقیقت)
    from train_wgangp import evaluate as bench_evaluate
    accuracy = {}
    for key, lab in labels.items():
        if key in ("ours", "ablation"):
            ckpt = torch.load(args.checkpoint if key == "ours" else args.ablation_checkpoint,
                              map_location=device, weights_only=True)
            cfg = ckpt["config"]
            m = GeneratorTransformer(
                n_features=cfg["n_features"], t_out=cfg["t_out"], d_model=cfg["d_model"],
                nhead=cfg["nhead"], num_encoder_layers=cfg["layers"],
                num_decoder_layers=max(2, cfg["layers"] - 1), dropout=0.0)
            m.load_state_dict(ckpt["generator"])
        else:
            m = build_model(key, x_test.shape[2], y_test.shape[1], None)
            m.load_state_dict(torch.load(os.path.join(args.bench_dir, f"{key}.pt"),
                                         map_location=device, weights_only=True))
        m = m.to(device).eval()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_test, y_test), batch_size=512)
        accuracy[lab] = {k: round(v, 2) for k, v in
                         bench_evaluate(m, loader, device, center, scale).items()}

    # ------------------------------------------------ ۶) شکل پارتوی جدید (test)
    ks_arr = [k for k in KS if float(k) <= 3.0]
    viol_arr = [sweep_test[str(k)]["SLO_violation_%"] for k in ks_arr]
    cost_arr = [sweep_test[str(k)]["total_cost"] for k in ks_arr]
    hpa_tuned = allocators[hpa_key]["total_cost"]
    fig, ax1 = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    ax1.plot(ks_arr, viol_arr, "o-", color=C_RED, label="SLO violation rate")
    ax1.axvline(z_floor, color=C_GRAY, ls=":", lw=1.2)
    ax1.annotate(f"$z_{{0.05}}={z_floor:.2f}$", xy=(z_floor, max(viol_arr) * 0.85),
                 xytext=(z_floor + 0.12, max(viol_arr) * 0.85), fontsize=7.5, color="#555")
    ax1.set_xlabel("risk factor $k$"); ax1.set_ylabel("SLO violation (%)")
    ax1.set_ylim(-3, 105)
    ax2 = ax1.twinx(); ax2.grid(False); ax2.spines["top"].set_visible(False)
    ax2.plot(ks_arr, cost_arr, "s--", color=C_OURS, label="replica-slot cost")
    ax2.axhline(hpa_tuned, color=C_GRAY, ls="--", lw=1.0)
    ax2.annotate("HPA (tuned)", xy=(0.05, hpa_tuned), fontsize=7.5,
                 xytext=(0.05, hpa_tuned + 6), color="#555")
    ax2.set_ylabel("total replica-slot cost")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig_pareto.{ext}"))
    plt.close(fig)

    # ------------------------------------------------ ۷) شکل کالیبراسیون
    fig, ax = plt.subplots(figsize=(3.4, 2.7), constrained_layout=True)
    xs = [a * 100 for a in ALPHAS]
    ax.plot([0, 100], [0, 100], color="#999", lw=0.9, ls="--", label="perfect calibration")
    for lab, colr in [("proposed", C_OURS), ("ablation (no WGAN)", C_RED),
                      ("LSTM-Quantile", C_BLUE)]:
        ys = [calib[lab]["PICP_two_sided_%"][f"P{int(a*100)}"] for a in ALPHAS]
        ax.plot(xs, ys, "o-", color=colr, label=lab)
    ax.set_xlabel("nominal coverage (%)"); ax.set_ylabel("empirical PICP (%)")
    ax.set_xlim(45, 100); ax.set_ylim(45, 100)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig_calibration.{ext}"))
    plt.close(fig)

    # ------------------------------------------------ ۸) خروجی نهایی
    result = {
        "epsilon": eps, "z_floor": round(z_floor, 4), "k_star_val": k_star,
        "theta_star_val": theta_star,
        "c_rep": c, "rho_slo": rho, "s_start": s_start,
        "n_test_slots": len(series_test) - s_start,
        "n_val_slots": len(series_val) - s_start,
        "sweep_val": sweep_val, "sweep_test": sweep_test,
        "allocator_axis": allocators, "forecaster_axis": forecaster_axis,
        "boot_axis": boot_axis,
        "accuracy_all_features": accuracy, "calibration": calib,
    }
    with open(os.path.join(args.out_dir, "closedloop.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=_py)
    print(json.dumps({k: result[k] for k in
                      ("k_star_val", "allocator_axis", "forecaster_axis")}, indent=2))
    print(f"[done] خروجی‌ها در {args.out_dir}/")


if __name__ == "__main__":
    main()
