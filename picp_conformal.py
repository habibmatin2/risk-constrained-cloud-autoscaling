# -*- coding: utf-8 -*-
r"""Split-conformal PICP suite (P50/P80/P90/P95) for the forecast models.

Run on the project machine, from the project root:

    python picp_conformal.py --preds outputs\metrics\test_preds_main.npz
    python picp_conformal.py --preds outputs\metrics\test_preds_LSTM-Quantile.npz

How it works
------------
* Loads the npz with test predictions and finds a (truth, prediction) key
  pair automatically; prints the keys it saw.
* Quantile stacks: if "pred" is (k, N) with odd k >= 3 and "truth" is (N,)
  (the LSTM-Quantile files), the middle row is taken as the point forecast
  for the conformal suite, and the native [first, last] row interval
  coverage is reported for cross-check against benchmarks.csv coverage_80.
* If the file also contains validation arrays (keys containing "val"),
  their absolute residuals calibrate the intervals (proper split-conformal).
* Otherwise the first --split fraction of the test rows calibrates and the
  rest is evaluated (prequential split — state this in the paper text).
* Finite-sample corrected quantile: q = the ceil((n+1)*alpha)-th smallest
  calibration absolute residual, alpha = nominal coverage.
* Reports PICP and mean interval width (2*q) per nominal level, plus
  per-horizon-step PICP at P80 and the MAE of the evaluation part.

If the npz stores a scalar "std" and the arrays are normalized, widths and
MAE are also reported x std; if the arrays are already in physical units
(truth range in the hundreds/thousands), IGNORE the x std columns.
"""
import argparse
import sys
import numpy as np

KEY_PAIRS = [
    ("truth", "pred"), ("truth", "pred_h"),
    ("y_true", "y_pred"), ("y_true", "y_hat"), ("true", "pred"),
    ("actual", "pred"), ("actual", "predicted"), ("target", "pred"),
    ("target", "forecast"), ("y", "yhat"), ("y", "pred"),
    ("labels", "preds"), ("gt", "pred"), ("obs", "pred"),
]

NOMINALS = (0.5, 0.8, 0.9, 0.95)


def to_2d(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"expected 1D or 2D array, got shape {a.shape}")
    return a


def scalar(x):
    a = np.asarray(x, dtype=np.float64).ravel()
    return float(a[0]) if a.size == 1 else None


def find_test_pairs(keys):
    lower = {k.lower(): k for k in keys}
    out = []
    for a, b in KEY_PAIRS:
        if a in lower and b in lower and "val" not in lower[a] and "val" not in lower[b]:
            pair = (lower[a], lower[b])
            if pair not in out:
                out.append(pair)
    return out


def find_val_pair(keys):
    """Match e.g. val_true/val_pred by stripping common val prefixes/suffixes."""
    stripped = {}
    for k in keys:
        kl = k.lower()
        if "val" not in kl:
            continue
        for pre in ("val_", "val.", "val-"):
            if kl.startswith(pre):
                stripped[kl[len(pre):]] = k
                break
        else:
            if kl.endswith("val_"):
                stripped[kl[:-4]] = k
            elif kl.endswith("_val"):
                stripped[kl[:-4]] = k
    for a, b in KEY_PAIRS:
        if a in stripped and b in stripped:
            return stripped[a], stripped[b]
    return None


def detect_quantile(d):
    """Quantile stack: truth (N,) + pred (k, N) with odd k >= 3."""
    if "truth" not in d or "pred" not in d:
        return None
    t = np.asarray(d["truth"])
    p = np.asarray(d["pred"])
    if t.ndim == 1 and p.ndim == 2 and p.shape[1] == t.size \
            and p.shape[0] >= 3 and p.shape[0] % 2 == 1:
        return t.astype(np.float64), p.astype(np.float64)
    return None


def conformal_q(cal_abs, nominal):
    n = len(cal_abs)
    if n == 0:
        raise ValueError("empty calibration set")
    rank = int(np.ceil((n + 1) * nominal))
    rank = min(max(rank, 1), n)  # clip to [1, n]
    return float(np.sort(cal_abs)[rank - 1])


def picp(true, pred, q):
    return float(np.mean(np.abs(true - pred) <= q))


def print_suite(cal_abs, ev_true, ev_pred, std_u, nominals):
    ev_abs = np.abs(ev_true - ev_pred)
    print(f"[info] evaluation residuals: {ev_abs.size}")

    mae = float(np.mean(ev_abs))
    print(f"\n  eval-part MAE: {mae:.4f} (npz units)")
    if std_u:
        print(f"  -> physical: MAE ~= {mae * std_u:.1f} | widths below x {std_u:.1f}")
    print()

    hdr = f"  {'nominal':>8s} | {'PICP %':>7s} | {'width npz':>10s}"
    if std_u:
        hdr += f" | {'width phys':>10s}"
    hdr += f" | {'gap pp':>7s}"
    print(hdr)
    q80 = None
    for nom in nominals:
        q = conformal_q(cal_abs, nom)
        cov = picp(ev_true, ev_pred, q) * 100.0
        if abs(nom - 0.8) < 1e-9:
            q80 = q
        row = f"  {nom * 100:7.0f}% | {cov:7.2f} | {2 * q:10.4f}"
        if std_u:
            row += f" | {2 * q * std_u:10.1f}"
        row += f" | {cov - nom * 100:+7.2f}"
        print(row)

    if q80 is not None and ev_true.ndim == 2 and ev_true.shape[1] > 1:
        steps = ev_true.shape[1]
        per_step = [picp(ev_true[:, j], ev_pred[:, j], q80) * 100.0
                    for j in range(steps)]
        print("\n  per-step PICP at P80 (%):")
        print("  " + " ".join(f"S{j + 1}:{v:5.1f}" for j, v in enumerate(per_step)))

    print("\n[done] PICP is unit-free. 'width npz' is in stored units; "
          "'width phys' = npz width x std (only meaningful if arrays are normalized).")


def main():
    ap = argparse.ArgumentParser(description="Split-conformal PICP suite")
    ap.add_argument("--preds", default=r"outputs\metrics\test_preds_main.npz")
    ap.add_argument("--nominals", type=float, nargs="+", default=list(NOMINALS))
    ap.add_argument("--split", type=float, default=0.5,
                    help="calibration fraction of test rows when no val arrays exist")
    args = ap.parse_args()

    d = np.load(args.preds, allow_pickle=False)
    keys = list(d.keys())
    print(f"[info] file: {args.preds}")
    print(f"[info] keys: {keys}")
    std_u = scalar(d["std"]) if "std" in keys else None
    if std_u:
        print(f"[info] physical std from npz: {std_u:.1f} (MAE/widths also reported x std)")

    # ---- quantile-stack branch (LSTM-Quantile npz: pred is (3, N)) ----
    qstack = detect_quantile(d)
    if qstack is not None:
        t, p = qstack
        k = p.shape[0]
        med = p[k // 2]       # middle row assumed = q50
        lo, hi = p[0], p[-1]  # outer rows assumed = [q10, q90]
        n = t.size
        cut = int(round(args.split * n))
        cut = min(max(cut, 1), n - 1)
        cov_full = float(np.mean((t >= lo) & (t <= hi))) * 100.0
        cov_eval = float(np.mean((t[cut:] >= lo[cut:]) & (t[cut:] <= hi[cut:]))) * 100.0
        w_native = float(np.mean((hi - lo)[cut:]))
        print(f"[info] quantile stack pred {p.shape}: assuming rows [q10, q50, q90]")
        print(f"[info] native [q10,q90] coverage: full-test {cov_full:.2f}% | "
              f"eval-half {cov_eval:.2f}% (nominal 80%)")
        print(f"[info] native width mean (eval half): {w_native:.1f}")
        print("[info] cross-check full-test coverage vs benchmarks.csv coverage_80 "
              "(seed 2026: 73.55% | seed 7: 72.97%)")
        print(f"[info] calibration mode: prequential split: first {cut}/{n} test rows "
              f"calibrate, remaining {n - cut} evaluate (on the q50 median row)")
        print_suite(np.abs(t[:cut] - med[:cut]), t[cut:], med[cut:], std_u, args.nominals)
        return

    # ---- generic pair branch ----
    cands = find_test_pairs(keys)
    if not cands:
        print("[!] could not recognize a (truth, prediction) key pair.")
        print("    expected e.g. truth/pred, y_true/y_pred, true/pred ...")
        print("    send the key list printed above and the pair will be added.")
        sys.exit(1)

    chosen = None
    for ka, kb in cands:
        ta, pb = to_2d(d[ka]), to_2d(d[kb])
        if ta.shape == pb.shape:
            chosen = (ta, pb, ka, kb)
            break
        print(f"[info] {ka}/{kb}: shape mismatch {ta.shape} vs {pb.shape} — trying next pair")
    if chosen is None:
        print("[!] no candidate pair with matching shapes. Array shapes:")
        for k in keys:
            print(f"    {k}: {np.asarray(d[k]).shape}")
        sys.exit(1)
    y_true, y_pred, ka, kb = chosen
    print(f"[info] using pair: {ka}/{kb}")
    val_pair = find_val_pair(keys)

    n = y_true.shape[0]
    if val_pair is not None:
        cal_true = to_2d(d[val_pair[0]])
        cal_pred = to_2d(d[val_pair[1]])
        if cal_true.shape != cal_pred.shape:
            print(f"[!] val shape mismatch: {val_pair}")
            sys.exit(1)
        cal_abs = np.abs(cal_true - cal_pred).ravel()
        ev_true, ev_pred = y_true, y_pred
        mode = f"split-conformal, calibration on {len(cal_abs)} val residuals"
    else:
        k = int(round(args.split * n))
        k = min(max(k, 1), n - 1)
        cal_abs = np.abs(y_true[:k] - y_pred[:k]).ravel()
        ev_true, ev_pred = y_true[k:], y_pred[k:]
        mode = (f"prequential split: first {k}/{n} test rows calibrate, "
                f"remaining {n - k} evaluate")

    print(f"[info] horizon steps per row: {y_true.shape[1]}")
    print(f"[info] calibration mode: {mode}")
    print_suite(cal_abs, ev_true, ev_pred, std_u, args.nominals)


if __name__ == "__main__":
    main()
