# -*- coding: utf-8 -*-
"""Stage 9 - energy-aware autoscaling with three-state server management.

Extends stage 5 (CPU-only proactive scaling) with a datacenter-level
controller that jointly decides, per 5-minute step:

  service level    : number of active pods (forecast-driven, +-k rate limit)
  datacenter level : which servers are ON / SLEEP / OFF, with drain-before-
                     sleep, proactive wake-up from the forecast horizon, a
                     reserve-capacity margin and a per-day transition budget
                     (anti-flapping).

Server power model (linear, literature defaults - CALIBRATE on real hardware):
  ON    : P = P_idle + (P_peak - P_idle) * u_server
  SLEEP : P = P_sleep            (fast wake, d_wake steps)
  OFF   : P = P_off              (slow boot,  d_boot steps)
  transition steps draw P_idle; a completed wake adds a lumped boot energy.

Response time is a queueing proxy RT = RT0 / (1 - u) (no RT traces in
Bitbrains); SLO violation = observed demand > effective hosted capacity.

Reward per step (user formulation):
  R = -alpha*E - beta*max(0, RT-RT_max) - gamma*max(0, U-U_max)
      - eta*N_transition - lambda*N_active_server - rho*1[SLO violation]

Policies compared on the SAME demand trace + forecast artifacts:
  static      : fixed pods sized at p99, all servers on
  hpa         : reactive HPA (delayed observation), all servers on
  proac       : proactive forecaster, all servers on
  energy      : proactive + 3-state energy controller (proposed)
  energy_slp  : proactive + sleep-only controller (ablation of OFF state)

Outputs: metrics/energy_comparison.csv, metrics/energy_summary.json,
         metrics/energy_traj.npz, figures/fig5_energy_states.png,
         figures/fig6_energy_tradeoff.png (labels in English; matplotlib
         cannot shape RTL Persian), and a merge into summary.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import force_utf8, project_root, ensure_dirs, load_json, save_json  # noqa: E402

force_utf8()

OFF, SLEEP, ON = 0, 1, 2
STATE_NAME = {OFF: "off", SLEEP: "sleep", ON: "on"}


# ---------------------------------------------------------------- fleet model
class Fleet:
    """S homogeneous servers, each hosting up to `server_pods` pods."""

    def __init__(self, S, server_pods):
        self.S = S
        self.server_pods = server_pods
        self.state = np.full(S, ON, dtype=np.int64)
        self.trans_to = np.full(S, ON, dtype=np.int64)   # target while transitioning
        self.trans_left = np.zeros(S, dtype=np.int64)
        self.hosted_pods = np.zeros(S, dtype=np.int64)
        self.idle_steps = np.zeros(S, dtype=np.int64)    # consecutive ON steps with 0 pods
        self.sleep_steps = np.zeros(S, dtype=np.int64)   # consecutive SLEEP steps
        self.trans_day = np.zeros(S, dtype=np.int64)     # transitions used today
        self.boot_wh_pending = np.zeros(S, dtype=np.float64)

    def n_in(self, st):
        return int((self.state == st).sum())

    def on_capacity_pods(self):
        return int(self.n_in(ON)) * self.server_pods

    def can_transition(self, i, day_len, max_trans_day):
        return self.trans_left[i] == 0 and self.trans_day[i] < max_trans_day

    def start_transition(self, i, target, steps, boot_wh=0.0):
        self.trans_to[i] = target
        self.trans_left[i] = steps
        self.trans_day[i] += 1
        self.boot_wh_pending[i] = boot_wh
        if target in (SLEEP, OFF):        # leaving the ON pool right away
            self.state[i] = ON            # still ON (draining) until finished
            self.idle_steps[i] = 0
        # waking: state stays SLEEP/OFF (no capacity) until finished

    def tick(self, e_trans_wh):
        """Advance one step; returns (n_trans_completed, lumped Wh)."""
        done = 0
        wh = 0.0
        for i in range(self.S):
            if self.trans_left[i] > 0:
                self.trans_left[i] -= 1
                if self.trans_left[i] == 0:
                    self.state[i] = self.trans_to[i]
                    done += 1
                    if self.state[i] == ON:
                        wh += self.boot_wh_pending[i]
                        self.boot_wh_pending[i] = 0.0
                        self.sleep_steps[i] = 0
                        self.idle_steps[i] = 0
                    elif self.state[i] == SLEEP:
                        self.sleep_steps[i] = 0
        return done, wh


def place_pods(fleet, rep, y, service_rate):
    """Pack `rep` pods onto ON servers (bin-packing); returns per-server pods,
    per-server utilization, demand per pod and effective hosted capacity."""
    pods_left = int(rep)
    hosted = np.zeros(fleet.S, dtype=np.int64)
    for i in range(fleet.S):  # deterministic: server index order (bin-packing)
        if fleet.state[i] != ON or fleet.trans_left[i] > 0:
            continue
        take = min(fleet.server_pods, pods_left)
        hosted[i] = take
        pods_left -= take
        if pods_left == 0:
            break
    fleet.hosted_pods[:] = hosted  # keep fleet view in sync (idle detection)
    d_pod = float(y) / max(rep, 1)  # demand per pod (kMHZ); overload shared evenly
    C = fleet.server_pods * service_rate
    u_srv = np.where(hosted > 0, hosted * d_pod / C, 0.0)
    cap_eff_pods = int(hosted.sum())
    return hosted, u_srv, d_pod, cap_eff_pods


# ---------------------------------------------------------------- controller
def energy_decide(fleet, need_pods, reserve, cfg, t):
    """Datacenter-level decisions for the proposed policy (call AFTER placement).
    need_pods: replica target implied by the forecast horizon maximum."""
    S, pods = fleet.S, fleet.server_pods
    n_on = fleet.n_in(ON)
    need_pods = int(need_pods)
    need_srv = int(np.ceil(need_pods / pods))
    required_reserve_pods = int(np.ceil(need_pods * (1 + reserve)))
    wake_in = int(((fleet.trans_left > 0) & (fleet.trans_to == ON)).sum())

    # 1) proactive WAKE: forecast says more servers needed within the horizon
    deficit = need_srv - n_on - wake_in
    if deficit > 0:
        cands = [i for i in range(S) if fleet.state[i] in (SLEEP, OFF)
                 and fleet.trans_left[i] == 0 and fleet.can_transition(i, cfg["day_len"], cfg["max_trans_day"])]
        cands.sort(key=lambda i: (fleet.state[i], i))  # SLEEP (fast) before OFF
        for i in cands[:min(deficit, cfg["max_wake_per_step"])]:
            steps = cfg["d_wake"] if fleet.state[i] == SLEEP else cfg["d_boot"]
            fleet.start_transition(i, ON, steps, boot_wh=cfg["e_trans_boot"] if fleet.state[i] == OFF
                                   else cfg["e_trans_sleep"])

    # 2) SLEEP: ON servers idle for a long window, surplus persists in forecast
    for i in range(S):
        if fleet.state[i] == ON and fleet.trans_left[i] == 0:
            if fleet.hosted_pods[i] > 0:
                fleet.idle_steps[i] = 0
                continue
            fleet.idle_steps[i] += 1
            if fleet.idle_steps[i] < cfg["t_sleep"] or n_on <= 1 or n_on - 1 < need_srv:
                continue
            if (n_on - 1) * pods < required_reserve_pods:
                continue
            if fleet.can_transition(i, cfg["day_len"], cfg["max_trans_day"]):
                fleet.start_transition(i, SLEEP, cfg["d_down"])
                n_on -= 1
        elif fleet.state[i] == SLEEP and fleet.trans_left[i] == 0:
            # 3) OFF: slept even longer, forecast low for the whole horizon
            fleet.sleep_steps[i] += 1
            if fleet.sleep_steps[i] < cfg["t_off"] or n_on < 1:
                continue
            # ON + remaining SLEEP capacity (without candidate i) must cover the
            # forecast horizon maximum plus the reserve margin
            avail_pods = n_on * pods + (fleet.n_in(SLEEP) - 1) * pods
            if avail_pods >= required_reserve_pods:
                if fleet.can_transition(i, cfg["day_len"], cfg["max_trans_day"]):
                    fleet.start_transition(i, OFF, cfg["d_down"])


# ---------------------------------------------------------------- policies
def run_policy(tag, name, y, yhat, pred_h, cfg, energy_mode=False, sleep_only=False):
    T = len(y)
    sr, rho, k = cfg["service_rate"], cfg["rho_slo"], cfg["k"]
    fleet = Fleet(cfg["n_servers"], cfg["server_pods"])
    n_max = cfg["n_servers"] * cfg["server_pods"]

    if tag == "static":
        rep_fixed = int(np.ceil(cfg["static_p99"] / (sr * rho)))
        cap_target = np.full(T, rep_fixed, dtype=np.float64)
    else:
        reactive = (tag == "hpa")
        if reactive:
            plan = yhat  # lagged demand (unused for the target itself)
        elif pred_h is not None:
            m = min(len(pred_h), T)
            plan = np.empty(T)
            plan[:m] = np.max(pred_h[:m], axis=1)
            plan[m:] = yhat[m:]
        else:
            plan = yhat
        cap_target = np.minimum(n_max, np.maximum(1, np.ceil(plan / (sr * rho))))
    H = cfg["H"]

    rep = np.zeros(T, dtype=np.int64)
    power = np.zeros(T)
    e_wh = np.zeros(T)
    n_on_arr = np.zeros(T, dtype=np.int64)
    n_sleep_arr = np.zeros(T, dtype=np.int64)
    n_off_arr = np.zeros(T, dtype=np.int64)
    n_trans = np.zeros(T, dtype=np.int64)
    util = np.zeros(T)
    rt = np.zeros(T)
    viol = np.zeros(T, dtype=bool)
    state_mat = np.zeros((cfg["n_servers"], T), dtype=np.int64)
    reward = np.zeros(T)

    n_prev = 1
    e_on = e_slp = e_off = e_tr = 0.0
    for t in range(T):
        if (t % cfg["day_len"]) == 0:
            fleet.trans_day[:] = 0

        if tag == "hpa":  # reactive: acts on stale information
            tgt = int(np.minimum(n_max, np.maximum(1, np.ceil(y[max(t - cfg["delay"], 0)] / (sr * rho)))))
        else:
            tgt = int(cap_target[t])
        n_prev = int(np.clip(n_prev + np.clip(tgt - n_prev, -k, k), 1, n_max))
        rep[t] = n_prev

        hosted, u_srv, d_pod, cap_pods = place_pods(fleet, n_prev, y[t], sr)

        if energy_mode:
            hmax_pods = int(np.max(cap_target[t:min(t + H, T)]))
            if not sleep_only:
                energy_decide(fleet, hmax_pods, cfg["reserve"], cfg, t)
            else:
                energy_decide_sleep_only(fleet, hmax_pods, cfg["reserve"], cfg, t)

        done, boot_wh = fleet.tick(cfg["e_trans_sleep"])
        n_trans[t] = done

        # ---- power & energy ----
        C = cfg["server_pods"] * sr
        p_step = 0.0
        for i in range(cfg["n_servers"]):
            st = fleet.state[i]
            if fleet.trans_left[i] > 0:
                p_step += cfg["p_idle"]                    # draining / booting
            elif st == ON:
                p_step += cfg["p_idle"] + (cfg["p_peak"] - cfg["p_idle"]) * min(1.0, u_srv[i])
            elif st == SLEEP:
                p_step += cfg["p_sleep"]
            else:
                p_step += cfg["p_off"]
        e_step = p_step * cfg["dt_h"] + boot_wh
        power[t] = p_step
        e_wh[t] = e_step
        e_tr += boot_wh
        e_on += sum((cfg["p_idle"] + (cfg["p_peak"] - cfg["p_idle"]) * min(1.0, u_srv[i])) * cfg["dt_h"]
                    for i in range(cfg["n_servers"])
                    if fleet.state[i] == ON and fleet.trans_left[i] == 0)
        e_slp += fleet.n_in(SLEEP) * cfg["p_sleep"] * cfg["dt_h"]
        e_off += fleet.n_in(OFF) * cfg["p_off"] * cfg["dt_h"]
        # ---- service quality ----
        cap_eff = max(cap_pods, 1) * sr
        u_c = y[t] / cap_eff
        util[t] = u_c
        viol[t] = y[t] > cap_eff
        if viol[t]:
            rt[t] = cfg["rt_max"] * 10.0   # saturation proxy
        else:
            rt[t] = cfg["rt0"] / max(1e-6, 1.0 - min(u_c, 0.999))

        # ---- reward (user formulation) ----
        r = (-(cfg["alpha"] * e_step)
             - cfg["beta"] * max(0.0, rt[t] - cfg["rt_max"])
             - cfg["gamma"] * max(0.0, u_c - rho)
             - cfg["eta"] * n_trans[t]
             - cfg["lam"] * fleet.n_in(ON)
             - cfg["rho_pen"] * float(viol[t]))
        reward[t] = r

        n_on_arr[t] = fleet.n_in(ON)
        n_sleep_arr[t] = fleet.n_in(SLEEP)
        n_off_arr[t] = fleet.n_in(OFF)
        state_mat[:, t] = fleet.state

    w = cfg["warmup"]
    sl = slice(min(w, T), T)
    e_total = float(e_wh.sum())
    y_sum = float(y.sum())
    m = {
        "policy": name,
        "energy_wh_total": e_total,
        "energy_wh_on": float(e_on), "energy_wh_sleep": float(e_slp), "energy_wh_off": float(e_off),
        "energy_wh_trans": float(e_tr),
        "avg_power_w": float(np.mean(power)),
        "energy_per_kstep_wh": e_total / max(y_sum, 1e-9),
        "slo_violation_rate": float(np.mean(viol[sl])),
        "viol_steps": int(viol[sl].sum()),
        "viol_minutes": float(viol[sl].sum() * 5),
        "avg_replicas": float(np.mean(rep[sl])),
        "avg_on_servers": float(np.mean(n_on_arr[sl])),
        "avg_sleep_servers": float(np.mean(n_sleep_arr[sl])),
        "avg_off_servers": float(np.mean(n_off_arr[sl])),
        "n_transitions_total": int(np.sum(n_trans)),
        "p95_utilization": float(np.percentile(util[sl], 95)),
        "p95_rt_ms": float(np.percentile(rt[sl], 95)),
        "reward_total": float(reward.sum()),
        "reward_mean": float(reward.mean()),
        "warmup_steps_excluded": w,
    }
    traj = {"power": power, "rep": rep, "n_on": n_on_arr,
            "state": state_mat if energy_mode else None}
    return m, traj, e_wh


def energy_decide_sleep_only(fleet, rep_target_hmax_pods, reserve, cfg, t):
    """Ablation: same controller but never powers servers OFF."""
    S, pods = fleet.S, fleet.server_pods
    n_on = fleet.n_in(ON)
    need_srv = int(np.ceil(rep_target_hmax_pods / pods))
    wake_in = int(((fleet.trans_left > 0) & (fleet.trans_to == ON)).sum())
    deficit = need_srv - n_on - wake_in
    if deficit > 0:
        cands = [i for i in range(S) if fleet.state[i] == SLEEP
                 and fleet.trans_left[i] == 0 and fleet.can_transition(i, cfg["day_len"], cfg["max_trans_day"])]
        for i in cands[:min(deficit, cfg["max_wake_per_step"])]:
            fleet.start_transition(i, ON, cfg["d_wake"], boot_wh=cfg["e_trans_sleep"])
    for i in range(S):
        if fleet.state[i] == ON and fleet.trans_left[i] == 0:
            if fleet.hosted_pods[i] > 0:
                fleet.idle_steps[i] = 0
                continue
            fleet.idle_steps[i] += 1
            if fleet.idle_steps[i] < cfg["t_sleep"] or n_on <= 1 or n_on - 1 < need_srv:
                continue
            if (n_on - 1) * pods < int(np.ceil(need_srv * (1 + reserve) * pods)):
                continue
            if fleet.can_transition(i, cfg["day_len"], cfg["max_trans_day"]):
                fleet.start_transition(i, SLEEP, cfg["d_down"])
                n_on -= 1


# ---------------------------------------------------------------- figures
def fig5(out_root, traj_map, cfg):
    T = len(traj_map["energy"]["power"])
    hours = np.arange(T) * 5 / 60.0
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 1.2]}, sharex=True)
    ax = axes[0]
    styles = {"static": ("#888888", ":"), "hpa": ("#e07b39", "--"),
              "proac": ("#3a7bd5", "-"), "energy": ("#1a9850", "-")}
    for tag, (c, ls) in styles.items():
        ax.plot(hours, traj_map[tag]["power"], color=c, ls=ls, lw=1.4,
                label={"static": "Static (all on)", "hpa": "Reactive HPA (all on)",
                       "proac": "Proactive (all on)", "energy": "Proactive + 3-state (proposed)"}[tag])
    ax.set_ylabel("Cluster power (W)")
    ax.set_title("Energy consumption and server states - Bitbrains test period (6 days)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    st = traj_map["energy"]["state"]
    cmap = ListedColormap(["#4a4a4a", "#f6c445", "#1a9850"])
    ax2.imshow(st, aspect="auto", interpolation="nearest", cmap=cmap,
               vmin=0, vmax=2, extent=[0, hours[-1], st.shape[0] - 0.5, -0.5])
    ax2.set_yticks(range(st.shape[0]))
    ax2.set_yticklabels([f"S{i+1}" for i in range(st.shape[0])])
    ax2.set_xlabel("Time (hours, 5-min steps)")
    ax2.set_title("Proposed controller - per-server state (OFF / SLEEP / ON)", fontsize=10)
    ax2.legend(handles=[Patch(color="#1a9850", label="ON"), Patch(color="#f6c445", label="SLEEP"),
                        Patch(color="#4a4a4a", label="OFF")], loc="upper right", fontsize=8, ncol=3)
    fig.savefig(out_root / "figures" / "fig5_energy_states.png", dpi=200)
    plt.close(fig)


def fig6(out_root, rows):
    df = pd.DataFrame(rows)
    base_e = df.loc[df.tag == "static", "energy_wh_total"].iloc[0]
    df["saving_pct"] = (base_e - df["energy_wh_total"]) / base_e * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    ax = axes[0]
    colors = ["#888888", "#e07b39", "#3a7bd5", "#1a9850", "#762a83"]
    ax.barh(np.arange(len(df)), df["energy_wh_total"] / 1000.0, color=colors[:len(df)])
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(["Static", "HPA", "Proactive", "Energy (proposed)", "Sleep-only"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Total energy (kWh)")
    ax.set_title("Energy over the test period", fontsize=10)
    ax.grid(alpha=0.3, axis="x")

    ax = axes[1]
    for i, r in df.iterrows():
        ax.scatter(r["slo_violation_rate"] * 100, r["saving_pct"],
                   s=40 + 12 * min(r["n_transitions_total"], 120),
                   color=colors[i], zorder=3)
        short = {"static": "Static", "hpa": "HPA", "proac": "Proactive",
                 "energy": "Proposed", "energy_slp": "Sleep-only"}[r["tag"]]
        ax.annotate(f"{short}\n({int(r['n_transitions_total'])} trans.)",
                    (r["slo_violation_rate"] * 100, r["saving_pct"]),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax.set_xlabel("SLO violation rate (%)")
    ax.set_ylabel("Energy saving vs static (%)")
    ax.set_title("Energy-SLO trade-off (marker size = transitions)", fontsize=10)
    ax.grid(alpha=0.3)
    fig.savefig(out_root / "figures" / "fig6_energy_tradeoff.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description="Stage 9: energy-aware scaling + server states")
    ap.add_argument("--data", default=str(project_root() / "outputs" / "data"))
    ap.add_argument("--out-root", default=str(project_root() / "outputs"))
    ap.add_argument("--service-rate", type=float, default=40.0)
    ap.add_argument("--rho-slo", type=float, default=0.85)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--reaction-delay", type=int, default=2)
    ap.add_argument("--n-servers", type=int, default=5)
    ap.add_argument("--server-pods", type=int, default=24)
    # power model (W) - literature defaults, CALIBRATE on real hardware
    ap.add_argument("--p-idle", type=float, default=150.0)
    ap.add_argument("--p-peak", type=float, default=300.0)
    ap.add_argument("--p-sleep", type=float, default=20.0)
    ap.add_argument("--p-off", type=float, default=2.0)
    # transition times (5-min steps) and lumped boot energy (Wh)
    ap.add_argument("--d-wake", type=int, default=2)
    ap.add_argument("--d-boot", type=int, default=6)
    ap.add_argument("--d-down", type=int, default=1)
    ap.add_argument("--e-trans-sleep", type=float, default=10.0)
    ap.add_argument("--e-trans-boot", type=float, default=40.0)
    # persistence windows + guardrails
    ap.add_argument("--t-sleep", type=int, default=36, help="consecutive idle steps before sleep (3h)")
    ap.add_argument("--t-off", type=int, default=72, help="consecutive sleep steps before off (6h)")
    ap.add_argument("--reserve", type=float, default=0.15)
    ap.add_argument("--max-trans-day", type=int, default=12)
    ap.add_argument("--max-wake-per-step", type=int, default=2)
    # reward weights
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--rho-pen", type=float, default=100.0)
    ap.add_argument("--rt0", type=float, default=50.0)
    ap.add_argument("--rt-max", type=float, default=333.3,
                    help="RT ceiling; default = RT0/(1-rho) so the penalty only bites beyond the target utilization")
    ap.add_argument("--warmup", type=int, default=12)
    return ap.parse_args()


def main():
    args = parse_args()
    out_root = ensure_dirs(Path(args.out_root))
    print("[مرحله 9] مقیاس‌دهی انرژی‌آگاه + مدیریت سه‌حالته‌ی سرورها (روشن/خواب/خاموش)")

    zm = np.load(out_root / "metrics" / "test_preds_main.npz")
    y = zm["truth"]
    yhat, pred_h = zm["pred"], zm["pred_h"]
    T = len(y)
    p99 = float(np.percentile(y, 99))
    cfg = {
        "service_rate": args.service_rate, "rho_slo": args.rho_slo, "k": args.k,
        "delay": args.reaction_delay, "n_servers": args.n_servers, "server_pods": args.server_pods,
        "p_idle": args.p_idle, "p_peak": args.p_peak, "p_sleep": args.p_sleep, "p_off": args.p_off,
        "d_wake": args.d_wake, "d_boot": args.d_boot, "d_down": args.d_down,
        "e_trans_sleep": args.e_trans_sleep, "e_trans_boot": args.e_trans_boot,
        "t_sleep": args.t_sleep, "t_off": args.t_off, "reserve": args.reserve,
        "max_trans_day": args.max_trans_day, "max_wake_per_step": args.max_wake_per_step,
        "alpha": args.alpha, "beta": args.beta, "gamma": args.gamma, "eta": args.eta,
        "lam": args.lam, "rho_pen": args.rho_pen, "rt0": args.rt0, "rt_max": args.rt_max,
        "warmup": args.warmup, "H": pred_h.shape[1] if pred_h.ndim == 2 else 1,
        "static_p99": p99, "day_len": 288, "dt_h": 5 / 60.0,
    }
    lagged = np.roll(y, cfg["delay"]); lagged[:cfg["delay"]] = y[:cfg["delay"]]

    print(f"  فلیت: {cfg['n_servers']} سرور × {cfg['server_pods']} pod (C_server={cfg['server_pods']*cfg['service_rate']:.0f} kMHZ) | "
          f"توان: idle {cfg['p_idle']:.0f}W / peak {cfg['p_peak']:.0f}W / sleep {cfg['p_sleep']:.0f}W / off {cfg['p_off']:.0f}W")
    print(f"  انتقال‌ها: wake {cfg['d_wake']} گام، boot {cfg['d_boot']} گام، down {cfg['d_down']} گام | "
          f"آستانه‌ها: sleep {cfg['t_sleep']}، off {cfg['t_off']} گام | رزرو {cfg['reserve']*100:.0f}%")

    specs = [
        ("static", "Static (p99 provision)", y, None, False, False),
        ("hpa", "Reactive HPA", lagged, None, False, False),
        ("proac", "Proactive forecaster", yhat, pred_h, False, False),
        ("energy", "Proactive + Energy (3-state)", yhat, pred_h, True, False),
        ("energy_slp", "Proactive + Energy (sleep-only)", yhat, pred_h, True, True),
    ]
    rows, traj_map = [], {}
    for tag, name, yhat_i, ph_i, em, so in specs:
        m, traj, _ = run_policy(tag, name, y, yhat_i, ph_i, cfg, energy_mode=em, sleep_only=so)
        m["tag"] = tag
        rows.append(m)
        traj_map[tag] = traj
        print(f"  {name}: E={m['energy_wh_total']/1000:.2f} kWh | SLO {m['slo_violation_rate']*100:.2f}% | "
              f"avg on/sleep/off = {m['avg_on_servers']:.1f}/{m['avg_sleep_servers']:.1f}/{m['avg_off_servers']:.1f} | "
              f"transitions {m['n_transitions_total']} | reward {m['reward_total']:.0f}")

    df = pd.DataFrame(rows).set_index("policy")
    cols = ["energy_wh_total", "energy_per_kstep_wh", "slo_violation_rate", "viol_minutes",
            "avg_replicas", "avg_on_servers", "avg_sleep_servers", "avg_off_servers",
            "n_transitions_total", "p95_utilization", "p95_rt_ms", "reward_total"]
    df = df.reindex(columns=cols)
    df.to_csv(out_root / "metrics" / "energy_comparison.csv", index=True)

    base_e = df.loc["Static (p99 provision)", "energy_wh_total"]
    df["energy_saving_vs_static_pct"] = (base_e - df["energy_wh_total"]) / base_e * 100
    df.to_csv(out_root / "metrics" / "energy_comparison.csv", index=True)

    np.savez(out_root / "metrics" / "energy_traj.npz", y=y, **{f"power_{k}": v["power"] for k, v in traj_map.items()},
             **{f"rep_{k}": v["rep"] for k, v in traj_map.items()},
             **{f"n_on_{k}": v["n_on"] for k, v in traj_map.items()},
             state_energy=traj_map["energy"]["state"])

    save_json({"params": {k: v for k, v in cfg.items()},
               "policies": {r["policy"]: {k: v for k, v in r.items() if k not in ("policy", "tag")} for r in rows}},
              out_root / "metrics" / "energy_summary.json")

    fig5(out_root, traj_map, cfg)
    fig6(out_root, rows)

    # merge into summary.json (stage 8 output) if present
    sp = out_root / "summary.json"
    if sp.exists():
        s = load_json(sp)
        s["energy"] = {r["policy"]: {k: v for k, v in r.items() if k not in ("policy", "tag")} for r in rows}
        s["figures"] = sorted(set(s.get("figures", [])) | {"fig5_energy_states.png", "fig6_energy_tradeoff.png"})
        save_json(s, sp)

    print("[OK] نتایج انرژی ذخیره شد -> metrics/energy_comparison.csv | figures/fig5, fig6")
    return 0


if __name__ == "__main__":
    sys.exit(main())
