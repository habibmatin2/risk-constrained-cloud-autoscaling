# -*- coding: utf-8 -*-
"""
energy_controller.py — کنترلر سه‌سطحی انرژی‌آگاه (اسکلت مقاله؛ سازگار با قراردادهای run_all.py)

سه تصمیم هم‌زمان در هر اسلات (۵ دقیقه):
  L1) تعداد رپلیکا           — همان قاعدهٔ revision_experiments: R = ceil(L̂/(c·ρ))
  L2) ظرفیت CPU سرور فعال    — سقف فرکانس f ∈ [f_min, 1]؛ P_active = P_idle + (P_peak−P_idle)·f·w
      (تقریب خطیِ DVFS: توان دینامیک ∝ f²·u با u=w/f ⇒ ∝ f·w)
  L3) حالت توان سرور         — on / sleep / off؛ بیدارباش از off طولش wake_slots اسلات است
      پیش‌بین: wake دقیقاً wake_slots اسلات قبل از نیاز (بدون نقض)
      واکنشی: wake درجا هنگام نیاز → نقض تا بیدار شود

سری بار: پنجره‌های outputs/data با همان تبدیل مقاله (کانال ۰، مقیاس واقعی، اسلات ۵ دقیقه).
پیش‌بینی: foresight × نویز لگ‌نرمال ثابت (err[s] یک‌بار تولید می‌شود؛ همهٔ سیاست‌ها همان را می‌بینند).
اتصال به پیش‌بینی واقعی مدل (μ+kσ) در گام بعد اضافه می‌شود.

سیاست‌ها:
  always-on               — همهٔ سرورها روشن + f=1، رپلیکا واکنشی (HPA مقاله)
  always-on-proactive     — همهٔ سرورها روشن + f=1، رپلیکا پیش‌بین (اثر L1 تنها)
  reactive-consolidation  — رپلیکا پیش‌بین + خواب با timeout (6 اسلات) و off پس از ۳۰ + بیدارباش درجا
  proposed 3-level        — رپلیکا پیش‌بین + DVFS + خواب/خاموش برنامه‌ریزی‌شده با افق horizon

خروجی: outputs/energy/{controller_results.json, fig_energy.png}
توان واقعی سنسورها: --power-table CSV با ستون‌های server_id,p_idle_w,p_peak_w (میانگین ناوگان)
مدل توان: --power-model linear (P ∝ f·w) یا cubic (P ∝ f²·w = f³·u با u=w/f) برای حساسیت
سویپ بهره‌وری ناوگان: --servers 20 (≈۴.۵٪) | 4 (≈۲۲٪) | 3 (≈۳۰٪؛ سقف feasible با اوج بار ۱۰۰)

اجرا:
  python energy_controller.py                          # demo windows
  python energy_controller.py --servers 20 --p-idle 150 --p-peak 350
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocess import load_windows
from train_wgangp import load_scale_stats

SLOT_SEC = 300.0          # هر اسلات = ۵ دقیقه (مطابق RESAMPLE و closed_loop مقاله)


# ---------------------------------------------------------------- سری بار
def rebuild_series(x: np.ndarray, y: np.ndarray, center0: float, scale0: float) -> np.ndarray:
    """سری آزمون پیوسته (کانال ۰، مقیاس واقعی) — همان تعریف revision_experiments."""
    s = np.concatenate([x[0, :, 0], y[:, 0, 0]])
    return s * scale0 + center0


def load_power_table(path):
    """CSV توان سنسوری: server_id,p_idle_w,p_peak_w → میانگین ناوگان (اسکلت)."""
    ids, pids, ppks = [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids.append(row.get("server_id", row.get("machine_id", "")))
            pids.append(float(row["p_idle_w"]))
            ppks.append(float(row["p_peak_w"]))
    if not ids:
        raise SystemExit("[error] power table is empty")
    return float(np.mean(pids)), float(np.mean(ppks)), len(ids)


# ---------------------------------------------------------------- ناوگان
class Fleet:
    def __init__(self, n_servers, m_rep, p_idle, p_peak, p_sleep_frac,
                 wake_slots, e_trans_j, f_min, guard, power_model="linear"):
        self.F = n_servers          # تعداد سرورها
        self.M = m_rep              # حداکثر رپلیکا روی هر سرور
        self.C = m_rep * 8.0        # ظرفیت CPU هر سرور (واحد = واحد بار سری؛ ۸ واحد/رپلیکا)
        self.p_idle = p_idle
        self.p_peak = p_peak
        self.p_sleep = p_sleep_frac * p_idle
        self.wake = wake_slots      # اسلات‌های بیدارباش از off (از sleep = ۱)
        self.e_trans = e_trans_j    # انرژی هر بیدارباش (J)
        self.f_min = f_min
        self.guard = guard
        self.power_model = power_model

    def p_active(self, w, f):
        """توان سرور فعال با سهم کاری w (0..1 ظرفیت کامل) و سقف فرکانس f.
        linear: P ∝ f·w (تقریب مرتبهٔ اول DVFS: توان دینامیک ∝ f²·u، u=w/f)
        cubic : P ∝ f²·w = f³·u (حساسیت کوبي DVFS — برای تحلیل حساسیت مقاله)."""
        w = min(w, 1.0)
        dyn = f * w if self.power_model == "linear" else (f ** 2) * w
        return self.p_idle + (self.p_peak - self.p_idle) * dyn


# ---------------------------------------------------------------- سطح L1: رپلیکا
def r_hpa(series, c, rho):
    """HPA واکنشی مقاله: میانگین ۶ اسلات گذشته با یک اسلات تأخیر."""
    def r(s):
        recent = float(np.mean(series[max(0, s - 6):s])) if s > 0 else float(series[0])
        return max(1, int(np.ceil(recent / (rho * c))))
    return r


def r_proactive(series, c, rho, err, margin):
    """پیش‌بین: foresight × خطای لگ‌نرمال ثابت err[s] + حاشیهٔ امنیت margin
    (جایگزین پوشهٔ μ+kσ وقتی فایل پیش‌بینی واقعی موجود نیست)."""
    def r(s):
        return max(1, int(np.ceil(series[s] * err[s] * (1.0 + margin) / (c * rho))))
    return r


def r_envelope(mu, sg, k, c, rho):
    """پوشهٔ واقعی μ+kσ مدل — کاملاً علّی (فقط پنجرهٔ موجود در لحظهٔ تصمیم):
       r(s):       پنجرهٔ w=s-60 با افق j=0 (یک‌گامی)
       r_fut(s,d): همان پنجرهٔ w=s-60 با افق j=d — برنامهٔ L3 از پیش‌بینی‌های همین پنجره"""
    def r(s):
        w = s - 60
        if w < 0 or w >= mu.shape[0]:
            return 1
        return max(1, int(np.ceil((mu[w, 0] + k * sg[w, 0]) / (c * rho))))

    def r_fut(s, d):
        w = s - 60
        if w < 0:
            return 1
        j = max(min(d, mu.shape[1] - 1, mu.shape[0] - 1 - w), 0)
        return max(1, int(np.ceil((mu[w, j] + k * sg[w, j]) / (c * rho))))
    return r, r_fut


# ---------------------------------------------------------------- شبیه‌سازی یک سیاست
def simulate_full(series, r_of, fleet, mode, c, rho, s_start, h_plan, r_fut=None):
    """mode: always-on | reactive | proactive
    ماشین حالت واقعی هر سرور: off(0)/sleep(1)/on(2) + شمارندهٔ بیدارباش."""
    F, M, C = fleet.F, fleet.M, fleet.C
    T = len(series)
    actual = np.full(F, 2, dtype=int)        # 0 off، 1 sleep، 2 on — ناوگان از حالت روشن شروع می‌شود
    wake_left = np.zeros(F, dtype=int)
    idle_cnt = np.zeros(F, dtype=int)

    energy_j, viol, wake_ev, ceiling = 0.0, 0, 0, 0
    p_tl, viol_tl = [], []
    f_list, a_list, r_list = [], [], []

    for s in range(s_start, T):
        L = float(series[s])
        r_raw = int(r_of(s))
        R_need = min(r_raw, F * M)
        if r_raw > F * M:
            ceiling += 1
        a_need = int(np.ceil(R_need / M))

        # --- تصمیم هدف هر سرور (سطح L3)
        target = np.zeros(F, dtype=int)
        if mode == "always-on":
            target[:] = 2
        elif mode == "reactive":
            for j in range(F):
                if j < a_need:
                    target[j] = 2
                    idle_cnt[j] = 0
                else:
                    idle_cnt[j] += 1
                    target[j] = 0 if idle_cnt[j] > 30 else (1 if idle_cnt[j] > 6 else 2)
        else:  # proactive: برنامه از نیاز آینده در افق h_plan
            if r_fut is not None:            # پیش‌بینی واقعی: افق d از پنجرهٔ جاری (علّی)
                fut = [min(int(r_fut(s, d)), F * M) for d in range(h_plan + 1)]
            else:                            # foresight: قاعدهٔ L1 روی اسلات آینده
                fut = [min(int(r_of(min(s + d, T - 1))), F * M) for d in range(h_plan + 1)]
            a_fut = np.ceil(np.array(fut) / M).astype(int)
            for j in range(F):
                if j < a_need:
                    target[j] = 2
                else:
                    nxt = np.nonzero(a_fut > j)[0]
                    if len(nxt) == 0:
                        target[j] = 0
                    elif nxt[0] <= fleet.wake:
                        target[j] = 2          # بیدارباش پیش‌بین (lead)
                    elif nxt[0] <= h_plan:
                        target[j] = 1
                    else:
                        target[j] = 0

        # --- شروع بیدارباش (سطح L3)
        for j in range(F):
            if target[j] == 2 and actual[j] != 2 and wake_left[j] == 0:
                wake_left[j] = 1 if actual[j] == 1 else fleet.wake
                energy_j += fleet.e_trans
                wake_ev += 1

        # --- آمادگی و ظرفیت مؤثر
        ready = actual == 2                      # فقط سرور on آماده است
        n_ready = int(ready.sum())
        R_ready = min(R_need, n_ready * M)
        if L > R_ready * c * rho:                # همان تعریف نقض مقاله
            viol += 1
            viol_tl.append(True)
        else:
            viol_tl.append(False)

        # --- سطح L2: سقف فرکانس (فقط در حالت‌های consolidation/proposed)
        w = L / (max(1, n_ready) * C)
        if mode == "always-on":
            f = 1.0
        else:
            f = float(np.clip(w * (1.0 + fleet.guard), fleet.f_min, 1.0)) if w > 0 else fleet.f_min

        # --- توان همین اسلات (بر اساس حالت واقعی قبل از به‌روزرسانی)
        p_tot = 0.0
        for j in range(F):
            if actual[j] == 2:
                p_tot += fleet.p_active(w, f)
            elif wake_left[j] > 0:
                p_tot += fleet.p_idle            # در حال بیدارباش ≈ idle
            elif actual[j] == 1:
                p_tot += fleet.p_sleep
        energy_j += p_tot * SLOT_SEC
        p_tl.append(p_tot)

        # --- به‌روزرسانی حالت برای اسلات بعد
        # (نکته: بازنشانی idle_cnt فقط در حلقهٔ تصمیمِ j < a_need انجام می‌شود؛
        #  اینجا نباید بازنشانی کرد چون سرورِ در دورهٔ مهلت هم target=2 دارد)
        for j in range(F):
            if wake_left[j] > 0:
                wake_left[j] -= 1
                if wake_left[j] == 0:
                    actual[j] = 2
            else:
                actual[j] = target[j]            # خواب/خاموشی از اسلات بعد

        f_list.append(f); a_list.append(n_ready); r_list.append(R_ready)

    n = T - s_start
    hours = n * SLOT_SEC / 3600.0
    res = {
        "policy": mode,
        "energy_kwh": round(energy_j / 3.6e6, 3),
        "avg_power_w": round(energy_j / (n * SLOT_SEC), 1),
        "SLO_violation_%": round(100.0 * viol / n, 2),
        "violations": viol,
        "wake_transitions": wake_ev,
        "avg_active_servers": round(float(np.mean(a_list)), 2),
        "avg_replicas": round(float(np.mean(r_list)), 2),
        "avg_freq_cap": round(float(np.mean(f_list)), 3),
        "fleet_ceiling_slots": ceiling,
        "hours": round(hours, 2),
    }
    return res, {"power_w": np.array(p_tl), "viol": np.array(viol_tl)}


# ---------------------------------------------------------------- شکل خروجی
def make_figure(aux_by_mode, fleet, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    for name, aux in aux_by_mode.items():
        t = np.arange(len(aux["power_w"])) * (SLOT_SEC / 60.0)
        axes[0].plot(t, aux["power_w"], lw=1.0, label=name)
    # نشانگر اسلات‌های نقض روی «همان محور توان» برای واکنشی در برابر پیشنهادی
    # تا اختلاف ~۰٫۳ واحد نقض مستقیم دیده شود، نه فقط افت توان.
    ymax = axes[0].get_ylim()[1]
    for name, (mk, colr) in {"reactive-power-machine": ("o", "tab:red"),
                             "reactive-consolidation": ("v", "tab:orange"),
                             "proactive": ("^", "tab:green")}.items():
        if name in aux_by_mode:
            aux = aux_by_mode[name]
            t = np.arange(len(aux["viol"])) * (SLOT_SEC / 60.0)
            vs = t[aux["viol"].astype(bool)]
            axes[0].scatter(vs, np.full(vs.shape, -0.03 * ymax), marker=mk, s=16,
                            color=colr, zorder=5,
                            label=f"{name} violations (n={vs.size})")
    axes[0].set_ylim(-0.08 * ymax, ymax)
    axes[0].set_ylabel("fleet power (W)")
    axes[0].legend(fontsize=7, loc="upper right", ncol=2)
    axes[0].grid(alpha=0.3)

    aux = aux_by_mode["proactive"]
    t = np.arange(len(aux["viol"]))
    axes[1].fill_between(t, 0, aux["viol"].astype(float), step="mid",
                         alpha=0.5, color="tab:red")
    axes[1].set_ylabel("SLO violation")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["ok", "viol"])
    axes[1].set_xlabel("time (min)")
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"Three-level energy-aware controller (fleet={fleet.F}, "
                 f"P_idle={fleet.p_idle:.0f}W, P_peak={fleet.p_peak:.0f}W)")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Three-level energy-aware controller (skeleton)")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--out-dir", default="outputs/energy")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--s-start", type=int, default=60)
    p.add_argument("--horizon", type=int, default=12, help="planning horizon (slots)")
    p.add_argument("--servers", type=int, default=20)
    p.add_argument("--replicas-per-server", type=int, default=4)
    p.add_argument("--p-idle", type=float, default=150.0)
    p.add_argument("--p-peak", type=float, default=350.0)
    p.add_argument("--sleep-frac", type=float, default=0.35)
    p.add_argument("--wake-slots", type=int, default=2)
    p.add_argument("--e-trans-j", type=float, default=25000.0)
    p.add_argument("--f-min", type=float, default=0.35)
    p.add_argument("--guard", type=float, default=0.10)
    p.add_argument("--c", type=float, default=8.0, help="service rate per replica")
    p.add_argument("--rho-slo", type=float, default=0.85)
    p.add_argument("--forecast-noise", type=float, default=0.15)
    p.add_argument("--margin", type=float, default=0.30,
                   help="safety margin on forecast (mirror of mu+k*sigma envelope)")
    p.add_argument("--pred-file", default=None,
                   help="npz from revision stage (outputs/revision/preds_test.npz): "
                        "real model forecast mu/sigma -> envelope mu+k*sigma")
    p.add_argument("--k", type=float, default=1.645,
                   help="quantile multiplier on sigma when --pred-file is given")
    p.add_argument("--power-table", default=None,
                   help="CSV: server_id,p_idle_w,p_peak_w (real sensor power)")
    p.add_argument("--power-model", default="linear", choices=["linear", "cubic"],
                   help="linear: P ∝ f·w | cubic: P ∝ f²·w (DVFS cubic sensitivity)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    if args.power_table:
        pi, pk, nfleet = load_power_table(args.power_table)
        args.p_idle, args.p_peak = pi, pk
        print(f"[energy] power table: {nfleet} servers -> "
              f"P_idle={pi:.1f}W P_peak={pk:.1f}W (fleet mean)")

    x, y = load_windows(args.data_dir, args.split)
    center, scale = load_scale_stats(args.data_dir)
    series = rebuild_series(x.numpy(), y.numpy(), float(center[0]), float(scale[0]))
    print(f"[energy] series: n={len(series)} slots (5 min each), "
          f"mean={float(np.mean(series)):.1f} max={float(np.max(series)):.1f}")

    fleet = Fleet(args.servers, args.replicas_per_server, args.p_idle, args.p_peak,
                  args.sleep_frac, args.wake_slots, args.e_trans_j, args.f_min,
                  args.guard, power_model=args.power_model)
    h_plan = max(args.horizon, fleet.wake + 2)
    rng = np.random.default_rng(args.seed)
    err = rng.lognormal(mean=0.0, sigma=args.forecast_noise, size=len(series))

    r_fut_pro = None
    if args.pred_file:
        pf = np.load(args.pred_file)
        r_pro, r_fut_pro = r_envelope(pf["mu"], pf["sigma"], args.k, args.c, args.rho_slo)
        print(f"[energy] real model forecast: mu/sigma shape={pf['mu'].shape}, k={args.k}")
    else:
        r_pro = r_proactive(series, args.c, args.rho_slo, err, args.margin)
    r_hpa_f = r_hpa(series, args.c, args.rho_slo)

    jobs = [("always-on", r_hpa_f), ("reactive-power-machine", r_hpa_f),
            ("always-on-proactive", r_pro),
            ("reactive-consolidation", r_pro), ("proactive", r_pro)]
    results, aux_by = {}, {}
    for name, r_of in jobs:
        mode = "always-on" if name.startswith("always-on") else \
               ("reactive" if name.startswith("reactive") else "proactive")
        res, aux = simulate_full(series, r_of, fleet, mode, args.c, args.rho_slo,
                                 args.s_start, h_plan, r_fut_pro)
        res["policy"] = name
        results[name] = res
        aux_by[mode if name == "proactive" else name] = aux
        print(f"[energy] {name:24s} energy={res['energy_kwh']:8.2f} kWh  "
              f"avgP={res['avg_power_w']:7.1f} W  viol={res['SLO_violation_%']:5.2f}%  "
              f"wakes={res['wake_transitions']}")

    base = results["always-on"]["energy_kwh"]
    base_re = results["reactive-consolidation"]["energy_kwh"]
    viol_re = results["reactive-consolidation"]["SLO_violation_%"]
    # پایهٔ «ماشین برابر»: سیاست واکنشی (HPA) با همان ماشین on/sleep/off —
    # اختلاف proactive با این ردیف، اثر خالص پیش‌بینی است نه اثر ماشین توان.
    base_rpm = results["reactive-power-machine"]["energy_kwh"]
    viol_rpm = results["reactive-power-machine"]["SLO_violation_%"]
    for name, res in results.items():
        res["energy_saving_vs_alwayson_%"] = round(100.0 * (1.0 - res["energy_kwh"] / base), 1)
        res["energy_saving_vs_reactive_consolidation_%"] = round(
            100.0 * (1.0 - res["energy_kwh"] / base_re), 1)
        res["violation_gap_pp_vs_reactive_consolidation"] = round(
            res["SLO_violation_%"] - viol_re, 2)
        res["energy_ratio_vs_reactive_power_machine"] = round(
            res["energy_kwh"] / base_rpm, 3)
        res["violation_gap_pp_vs_reactive_power_machine"] = round(
            res["SLO_violation_%"] - viol_rpm, 2)
        print(f"[energy] saving vs always-on: {name:24s} "
              f"{res['energy_saving_vs_alwayson_%']:6.1f}%  | vs reactive-cons.: "
              f"{res['energy_saving_vs_reactive_consolidation_%']:7.1f}%  | "
              f"Δviol {res['violation_gap_pp_vs_reactive_consolidation']:+.2f}pp | "
              f"E/E_rpm={res['energy_ratio_vs_reactive_power_machine']:.3f} "
              f"Δviol_rpm {res['violation_gap_pp_vs_reactive_power_machine']:+.2f}pp")

    out = {
        "config": {
            "servers": fleet.F, "replicas_per_server": fleet.M, "server_cpu_units": fleet.C,
            "p_idle_w": fleet.p_idle, "p_peak_w": fleet.p_peak,
            "sleep_frac": args.sleep_frac, "wake_slots": fleet.wake,
            "e_trans_j": fleet.e_trans, "f_min": fleet.f_min, "guard": fleet.guard,
            "c": args.c, "rho_slo": args.rho_slo, "forecast_noise": args.forecast_noise,
            "margin": args.margin, "k": args.k, "pred_file": args.pred_file,
            "power_model": args.power_model,
            "h_plan": h_plan, "slot_sec": SLOT_SEC, "s_start": args.s_start,
            "seed": args.seed, "split": args.split, "power_table": args.power_table,
        },
        "series": {"n_slots": len(series), "mean": round(float(np.mean(series)), 2),
                   "max": round(float(np.max(series)), 2),
                   "min": round(float(np.min(series)), 2),
                   "fleet_utilization_mean_%": round(
                       100.0 * float(np.mean(series)) / (fleet.F * fleet.C), 1)},
        "policies": results,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "controller_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    make_figure(aux_by, fleet, os.path.join(args.out_dir, "fig_energy.png"))
    print(f"[done] outputs in {args.out_dir}/ (controller_results.json, fig_energy.png)")


if __name__ == "__main__":
    main()
