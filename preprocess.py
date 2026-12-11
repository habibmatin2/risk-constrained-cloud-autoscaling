# -*- coding: utf-8 -*-
"""
preprocess.py — فاز ۱: انتخاب، دریافت و پیش‌پردازش دیتاست (Data Pipeline)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

دیتاست‌های پشتیبانی‌شده:
  * bitbrains : GWA-T-12 (Bitbrains Delft) — CSV هر VM با بازه ۵ دقیقه‌ای،
                ستون‌های CPU[%]، Memory[%]، Disk read/write، Network in/out
                (دانلود: http://gwa.ewi.tudelft.nl/datasets/gwa-t-12-bitbrains)
  * alibaba  : Alibaba Cluster Trace 2018/2021 (machine_usage.csv) — ساختار کانتینری واقعی
                (دانلود: https://github.com/alibaba/clusterdata)
  * google   : Google Cluster Trace 2019 (Borg) — جدول instance_usage
                (gs://clusterdata_2019_a — با gsutil فیلتر و به CSV/Parquet تبدیل کنید)
  * demo     : داده سنتزی با الگوی شبانه‌روزی + هفتگی + پیک‌های انفجاری (برای تست بدون دیتاست)

خط لوله (هر پنج مرحله روی یک DataFrame با ایندکس زمانی اجرا می‌شود):
  ۱. تمیزکاری و Imputation: درون‌یابی خطی زمانی + میانگین پنجره متحرک برای گپ‌های بلند
  ۲. تجمیع زمانی به اسلات استاندارد ۵ دقیقه‌ای (resample → mean)
  ۳. نرمال‌سازی Robust (IQR) یا Min-Max [0,1] — آماره‌ها فقط از بخش train (بدون نشتی)
  ۴. پنجره لغزان: T_in=60 گام گذشته (۵ ساعت) → T_out=12 گام آینده (۱ ساعت)
  ۵. ذخیره تنسورهای پایتورچ [N_samples, T_in, F] و [N_samples, T_out, F] + آماره‌ها برای وارون‌سازی

اجرا (نمونه):
  python preprocess.py --source demo            --out-dir outputs/data
  python preprocess.py --source bitbrains --data-dir data/BitbrainsVMs
  python preprocess.py --source alibaba   --data-dir data/clusterdata_2011-2018 \
                       --time-col 0 --feature-cols 6 7 8 --header none --group-col 1
  python preprocess.py --source google    --data-dir data/borg_csv \
                       --time-col start_time --feature-cols average_usage.cpus average_usage.memory
"""

import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------- ثابت‌های پیش‌فرض پروژه
RESAMPLE = "5min"          # اسلات استاندارد زمانی
T_IN = 60                  # تاریخچه ورودی: ۶۰ گام × ۵ دقیقه = ۵ ساعت گذشته
T_OUT = 12                 # افق پیش‌بینی:   ۱۲ گام × ۵ دقیقه = ۱ ساعت بعد
SEED = 42

# ---------------------------------------------------------------- ۱) بارگیری دیتاست‌ها

BITBRAIN_COLS = {                      # نگاشت ستون‌های GWA-T-12 به نام‌های استاندارد پروژه
    "CPU usage [%]":                    "cpu_util",
    "Memory usage [%]":                 "mem_util",
    "Disk read throughput [KB/s]":      "disk_read",
    "Disk write throughput [KB/s]":     "disk_write",
    "Network received throughput [KB/s]": "net_in",
    "Network transmitted throughput [KB/s]": "net_out",
}

BITBRAIN_POS11 = [                     # چینش مستند ۱۱ ستونه در صفحه رسمی GWA-T-12
    "Timestamp", "CPU cores", "CPU capacity [MHZ]", "CPU usage [MHZ]", "CPU usage [%]",
    "Memory capacity [KB]", "Memory usage [KB]",
    "Disk read throughput [KB/s]", "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]", "Network transmitted throughput [KB/s]"]
BITBRAIN_POS12 = BITBRAIN_POS11[:7] + ["Memory usage [%]"] + BITBRAIN_POS11[7:]

_BITBRAIN_LOOKUP = {k.replace(" ", "").lower(): k for k in BITBRAIN_COLS}


def _parse_ts(raw: pd.Series) -> pd.Series:
    """تبدیل ستون زمان: ISO یا epoch (s/ms/us/ns — تشخیص خودکار از بزرگی عدد).
    نکته: pandas رشته‌های عددی خالص را به‌عنوان nanوثانیه تفسیر می‌کند؛ پس اول
    واحد را از بزرگی عدد درمی‌آوریم و بعد با بازه معقول سال (۱۹۹۰-۲۰۴۰) اعتبارسنجی می‌کنیم."""
    def plausible(ts: pd.Series) -> bool:
        yrs = ts.dt.year.dropna()
        return len(yrs) > 0 and bool(yrs.between(1990, 2040).mean() > 0.8)

    cands = []
    num = pd.to_numeric(raw, errors="coerce")
    if num.notna().mean() > 0.8:
        med = num.dropna().abs().median()
        if med >= 1e8:                                    # عدد خالص — epoch است
            unit = ("ns" if med >= 1e17 else "us" if med >= 1e14
                    else "ms" if med >= 1e11 else "s")
            cands.append(pd.to_datetime(num, unit=unit, errors="coerce"))
    try:                                                  # مسیر رشته‌ای ISO
        iso = pd.to_datetime(raw, errors="coerce", format="ISO8601")
    except (TypeError, ValueError):
        iso = pd.to_datetime(raw, errors="coerce")
    if iso.notna().mean() > 0.8:
        cands.append(iso)
    good = [c for c in cands if plausible(c)]
    if good:
        return max(good, key=lambda c: c.notna().mean())
    if cands:
        return max(cands, key=lambda c: c.notna().mean())
    raise ValueError("ستون زمان قابل تشخیص نبود")


def _read_vm_csv(path: str):
    """خواندن یک CSV بیت‌برینز با ۳ استراتژی:
    ۱) هدر واقعی CSV؛ ۲) نام‌گیری ستون‌ها از خط توضیح '#'; ۳) چینش مستند ۱۱/۱۲ ستونه."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        raw_lines = f.read().splitlines()
    data_lines = [ln for ln in raw_lines
                  if ln.strip() and not ln.lstrip().startswith("#")]
    if not data_lines:
        return None
    n_col = len(data_lines[0].split(";"))
    if n_col < 2:                      # جداکننده ';' نبود — ساختار ناشناخته
        return None

    # ۱) اگر فایل هدر واقعی دارد
    if not raw_lines[0].lstrip().startswith("#"):
        df = pd.read_csv(path, sep=None, engine="python")
        df.columns = [str(c).strip() for c in df.columns]
        if any(_BITBRAIN_LOOKUP.get(c.replace(" ", "").lower()) for c in df.columns):
            return df

    # ۲) نام ستون‌ها از خط توضیح '#' (مثل «# Columns: Timestamp; CPU usage [%]; ...»)
    names = None
    for ln in raw_lines[:6]:
        if ln.lstrip().startswith("#") and "imestamp" in ln:
            segs = [s.split("(")[0].strip() for s in ln.lstrip("# \t").split(";") if s.strip()]
            segs = [s.split(":")[-1].strip() for s in segs]
            if len(segs) == n_col and any("CPU usage" in s for s in segs):
                names = segs
                break

    # ۳) fallback: چینش مستند ۱۱ ستونه (یا ۱۲ ستونه با Memory usage [%])
    if names is None:
        base = BITBRAIN_POS12 if n_col >= 12 else BITBRAIN_POS11
        names = base[:n_col]
    names = (names + [f"col_{i}" for i in range(n_col)])[:n_col]
    return pd.read_csv(path, sep=";", engine="python", comment="#",
                       header=None, names=names)


ALIBABA_COLS = {                       # trace 2018 (machine_usage.csv، بدون هدر)
    "cpu_util_percent": "cpu_util",
    "mem_util_percent": "mem_util",
    "net_in":           "net_in",
    "net_out":          "net_out",
    "disk_io_perc":     "disk_io",
}
def _read_vm_csv(path):
    """Raw GWA-T-12 Bitbrains VM CSV: columns separated by ';' + tab, two header rows,
    Timestamp as day-first text (28/08/2013 09:00) or epoch milliseconds."""
    try:
        df = pd.read_csv(path, sep=r";\s*", engine="python", skipinitialspace=True)
    except Exception:
        df = pd.read_csv(path, sep=None, engine="python", skipinitialspace=True)
    if df.shape[1] < 5:  # delimiter guess failed -> sniff
        df = pd.read_csv(path, sep=None, engine="python", skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns
                    if str(c) and not str(c).startswith("Unnamed")]]
    # drop the duplicated (canonical) header row if it was parsed as data
    if len(df):
        c0 = str(df.iloc[0, 0]).strip().lower()
        if c0 in ("timestamp", "timestamp (date time)") or "cpu" in c0:
            df = df.iloc[1:].reset_index(drop=True)
    # normalize + parse the time column
    cand = [c for c in df.columns
            if "timestamp" in str(c).lower() or str(c).lower().startswith("date")]
    if not cand:
        raise ValueError(f"no timestamp column in {path}")
    df = df.rename(columns={cand[0]: "Timestamp"})
    if pd.api.types.is_numeric_dtype(df["Timestamp"]):
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms", errors="coerce")
    else:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    return df

def load_bitbrains(data_dir: str, max_vms=None) -> pd.DataFrame:
    """همه CSVهای GWA-T-12 را می‌خواند و میانگین VMها در هر اسلات را برمی‌گرداند.
    max_vms: فقط N فایل اول خوانده شود (تست سریع روی سیستم‌های ضعیف)."""
    vm_files = sorted(
        os.path.join(root, fn)
        for root, _, files in os.walk(data_dir)
        for fn in files if fn.lower().endswith(".csv"))
    if max_vms:
        vm_files = vm_files[:max_vms]
    if not vm_files:
        raise FileNotFoundError(f"هیچ CSVای در {data_dir} پیدا نشد")
    frames, skipped = [], 0
    for path in vm_files:
        try:
            df = _read_vm_csv(path)
        except Exception as e:
            print(f"[warn] رد شد {os.path.basename(path)}: {e}")
            skipped += 1
            continue
        if df is None or df.empty:
            skipped += 1
            continue
        df.columns = [str(c).strip() for c in df.columns]
        tcol = next((c for c in df.columns
                     if "date" in c.lower() or "time" in c.lower()), df.columns[0])
        try:
            ts = _parse_ts(df[tcol])
        except ValueError:
            print(f"[warn] رد شد {os.path.basename(path)}: ستون زمان قابل تشخیص نبود")
            skipped += 1
            continue
        # اگر درصد حافظه در فایل نبود، از نسبت استفاده/ظرفیت می‌سازیم
        if ("Memory usage [%]" not in df.columns
                and {"Memory usage [KB]", "Memory capacity [KB]"} <= set(df.columns)):
            cap = pd.to_numeric(df["Memory capacity [KB]"], errors="coerce").clip(lower=1)
            use = pd.to_numeric(df["Memory usage [KB]"], errors="coerce")
            df["Memory usage [%]"] = use / cap * 100.0
        cols = [c for c in df.columns if c in BITBRAIN_COLS]
        if not cols:
            print(f"[warn] رد شد {os.path.basename(path)}: هیچ ستون شناخته‌شده‌ای نداشت")
            skipped += 1
            continue
        part = df[cols].rename(columns=BITBRAIN_COLS).apply(pd.to_numeric, errors="coerce")
        part["_ts"] = ts
        part = part.dropna(subset=["_ts"]).set_index("_ts")
        frames.append(part)
    if not frames:
        raise FileNotFoundError(
            f"هیچ CSV معتبری از {data_dir} خوانده نشد ({skipped} فایل رد شد) — "
            "ساختار GWA-T-12 را بررسی کنید")
    merged = pd.concat(frames).groupby(level=0).mean()   # میانگین کل VMها در هر لحظه
    print(f"[bitbrains] {len(frames)} فایل VM بارگذاری شد (ردشده: {skipped})؛ "
          f"ستون‌ها: {list(merged.columns)}")
    return merged


def load_alibaba(data_dir: str, args) -> pd.DataFrame:
    """machine_usage.csv علی‌بابا (هدر ندارد): زمان(ثانیه) | machine_id | cpu% | mem% | ..."""
    path = os.path.join(data_dir, "machine_usage.csv")
    header = None if args.header == "none" else "infer"
    time_col = args.time_col if args.time_col else 0
    feat_cols = args.feature_cols if args.feature_cols else [6, 7]   # پیش‌فرض: net_in, net_out؟
    # پیش‌فرضِ درست برای trace 2018: cpu=5, mem=6 — کاربر می‌تواند override کند
    df = pd.read_csv(path, header=header)
    df.columns = [f"c{i}" if str(c).startswith("Unnamed") else str(c) for i, c in enumerate(df.columns)]
    tkey, fkeys = str(time_col), [str(c) for c in feat_cols]
    ts = pd.to_datetime(pd.to_numeric(df[tkey], errors="coerce"), unit="s", errors="coerce")
    out = df[fkeys].apply(pd.to_numeric, errors="coerce")
    out.index = ts
    out = out.dropna()
    if args.group_col is None:                            # سطح کلاستر: میانگین همه ماشین‌ها
        out = out.groupby(level=0).mean()
    else:                                                 # سطح هر ماشین/کانتینر
        out = out.join(df[str(args.group_col)]).groupby(
            [df.loc[out.index, str(args.group_col)], out.index]).mean()
    out.columns = [ALIBABA_COLS.get(c, c) for c in out.columns]
    print(f"[alibaba] {len(out)} رکورد؛ ستون‌ها: {list(out.columns)}")
    return out


def load_google(data_dir: str, args) -> pd.DataFrame:
    """Google Borg 2019 (clusterdata_2019_a): جدول instance_usage.
    ورودی‌های پشتیبانی‌شده: CSV خروجی BigQuery یا شاردهای parquet(.gz) مستقیم از GCS
    (دانلود با download_data.py). ستون‌های struct مثل average_usage.cpus در هر دو حالت
    پشتیبانی می‌شوند (در صورت نیاز flatten می‌شوند)."""
    files = sorted(set(
        glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
        + glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True)
        + glob.glob(os.path.join(data_dir, "**", "*.parquet.gz"), recursive=True)))
    frames = []
    for p in files:
        df = pd.read_csv(p) if p.endswith(".csv") else pd.read_parquet(p)
        # flatten ستون‌های struct پارکت (average_usage/major_usage/... → average_usage.cpus)
        for col in list(df.columns):
            if (col in ("average_usage", "maximum_usage", "random_sample_usage")
                    and df[col].notna().any()
                    and not any(str(c).startswith(col + ".") for c in df.columns)):
                sub = pd.json_normalize(df[col].dropna())
                sub.index = df[col].dropna().index
                sub.columns = [f"{col}.{c}" for c in sub.columns]
                df = pd.concat([df.drop(columns=[col]), sub], axis=1)
        tkey = args.time_col if args.time_col else "start_time"
        fkeys = args.feature_cols if args.feature_cols else ["average_usage.cpus", "average_usage.memory"]
        ts = pd.to_datetime(pd.to_numeric(df[tkey], errors="coerce"), unit="us", errors="coerce")
        out = df[fkeys].apply(pd.to_numeric, errors="coerce") * 100.0   # کسری از ظرفیت → درصد
        out.index = ts
        frames.append(out.dropna().groupby(level=0).mean())
    if not frames:
        raise FileNotFoundError(f"هیچ فایل csv/parquet از {data_dir} خوانده نشد")
    merged = pd.concat(frames).groupby(level=0).mean()
    merged.columns = ["cpu_util", "mem_util"][: len(merged.columns)]
    print(f"[google] {len(files)} فایل، {len(merged)} اسلات؛ ستون‌ها: {list(merged.columns)}")
    return merged


def make_demo_data(n_days: int = 28, seed: int = SEED) -> pd.DataFrame:
    """داده سنتزی بار کاری ابر: سینوس شبانه‌روزی + مدولاسیون هفتگی + نویز AR(1) + پیک انفجاری.
    عمداً پیک‌های تیز (Burstiness) دارد تا رفتار WGAN-GP روی توزیع واقعی‌گونه سنجیده شود."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days * 288, freq=RESAMPLE)
    t = np.arange(len(idx))
    daily = 0.35 + 0.30 * np.sin(2 * np.pi * (t % 288) / 288 - np.pi / 2)      # چرخه شبانه‌روزی
    weekly = 1.0 - 0.25 * (idx.dayofweek >= 5).astype(float)                    # تعطیلات آخر هفته
    noise = np.zeros(len(t))
    for i in range(1, len(t)):                                                  # نویز AR(1)
        noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 0.02)
    bursts = np.ones(len(t))
    for b0 in rng.integers(288, len(t) - 288, size=10):                         # ۱۰ بحران ترافیکی
        width = rng.integers(6, 18)
        amp = rng.uniform(1.5, 3.0)
        bursts[b0:b0 + width] *= amp
    cpu = np.clip((daily * weekly + noise) * bursts, 0.01, 1.0) * 100
    mem = np.clip((daily * weekly * 0.9 + noise * 0.5 + 0.15) * np.sqrt(bursts), 0.01, 1.0) * 100
    net_in  = np.clip((daily * weekly + noise * 1.3) * bursts ** 1.4, 0.01, 1.2) * 1000
    net_out = np.clip((daily * weekly + noise) * bursts ** 1.1, 0.01, 1.0) * 800
    df = pd.DataFrame({"cpu_util": cpu, "mem_util": mem,
                       "net_in": net_in, "net_out": net_out}, index=idx)
    print(f"[demo] {df.shape[0]} اسلات ۵ دقیقه‌ای سنتزی ({n_days} روز) تولید شد")
    return df


# ---------------------------------------------------------------- ۲) گام‌های پایپ‌لاین

def impute(df: pd.DataFrame, roll_window: int = 12) -> pd.DataFrame:
    """گپ‌های زمانی: درون‌یابی خطی (برای گپ‌های کوتاه) + میانگین پنجره متحرک (گپ‌های بلند) + ffill/bfill."""
    before_nan = df.isna().mean().mean()
    df = df.interpolate(method="time", limit_direction="both")
    still = df.isna()
    if still.any().any():
        smooth = df.rolling(roll_window, min_periods=1).mean()
        df = df.where(~still, smooth).ffill().bfill()
    print(f"[impute] نسبت NaN: {before_nan:.3%} → {df.isna().mean().mean():.3%}")
    return df


def aggregate(df: pd.DataFrame, resample: str) -> pd.DataFrame:
    """تجمیع رکوردهای با تفکیک بالا به اسلات استاندارد (مثلاً ۵ دقیقه‌ای) برای ثبات زمانی."""
    out = df.resample(resample).mean()
    print(f"[aggregate] {df.shape[0]} رکورد خام → {out.shape[0]} اسلات {resample}")
    return out.dropna(how="all")


def fit_scale(series: np.ndarray, method: str) -> dict:
    """محاسبه آماره‌های نرمال‌سازی فقط روی train (جلوگیری از نشتی داده)."""
    stats = {}
    for j in range(series.shape[1]):
        col = series[:, j]
        col = col[~np.isnan(col)]
        if method == "robust":
            q1, med, q3 = np.percentile(col, [25, 50, 75])
            iqr = q3 - q1
            if iqr < 1e-8:
                iqr = np.std(col) or 1.0          # ستون تقریباً ثابت
            stats[j] = {"center": float(med), "scale": float(iqr)}
        else:                                     # minmax
            lo, hi = float(np.min(col)), float(np.max(col))
            if hi - lo < 1e-8:
                hi = lo + 1.0
            stats[j] = {"center": lo, "scale": hi - lo}
    return stats


def apply_scale(arr: np.ndarray, stats: dict, clip01: bool = False) -> np.ndarray:
    """نرمال‌سازی روی آخرین محور (ویژگی‌ها).
    clip01=True فقط برای minmax (بازه [0,1]) — در robust هیچ برشی نمی‌شود تا نیمه
    پایین داده (زیر میانه) از بین نرود؛ فقط مقیاس IQR نویز/وایرشویک را مهار می‌کند."""
    n_f = arr.shape[-1]
    c = np.array([stats[j]["center"] for j in range(n_f)])
    s = np.array([stats[j]["scale"] for j in range(n_f)])
    z = (arr - c) / s
    return np.clip(z, 0.0, 1.0) if clip01 else z


def invert_scale(arr: np.ndarray, stats: dict) -> np.ndarray:
    """وارون‌سازی نرمال‌سازی روی آخرین محور (ویژگی‌ها) — خروجی در واحد اصلی داده."""
    n_f = arr.shape[-1]
    c = np.array([stats[j]["center"] for j in range(n_f)])
    s = np.array([stats[j]["scale"] for j in range(n_f)])
    return arr * s + c


def make_windows(arr: np.ndarray, t_in: int, t_out: int, stride: int = 1):
    """پنجره لغزان: X=[..., t_in, F] و Y=[..., t_out, F]."""
    n_win = (arr.shape[0] - t_in - t_out) // stride + 1
    xs = np.stack([arr[i * stride: i * stride + t_in] for i in range(n_win)])
    ys = np.stack([arr[i * stride + t_in: i * stride + t_in + t_out] for i in range(n_win)])
    return xs.astype(np.float32), ys.astype(np.float32)


def run_pipeline(df: pd.DataFrame, args) -> dict:
    """تمیزکاری → تجمیع → شکست زمانی → نرمال‌سازی (فقط با آماره train) → پنجره لغزان → ذخیره .pt"""
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = impute(df)
    df = aggregate(df, args.resample)
    df = impute(df)                                  # گپ‌های حاصل از resample هم پر شود
    values = df.to_numpy(dtype=np.float64)

    # شکست زمانی ۸۰/۱۰/۱۰ (بدون بُر زدن — سری زمانی است!)
    n = values.shape[0]
    i_tr, i_va = int(n * args.train_ratio), int(n * (args.train_ratio + args.val_ratio))
    segments = {"train": values[:i_tr], "val": values[i_tr:i_va], "test": values[i_va:]}

    stats = fit_scale(segments["train"], args.scale)
    print(f"[scale:{args.scale}] آماره‌ها روی train محاسبه شد؛ "
          f"مثال cpu_util → center={stats[0]['center']:.2f}, scale={stats[0]['scale']:.2f}")

    out = {}
    for name, seg in segments.items():
        if seg.shape[0] < args.t_in + args.t_out + 2:
            raise ValueError(
                f"بخش {name} فقط {seg.shape[0]} اسلات دارد؛ برای پنجره {args.t_in}→{args.t_out} "
                f"حداقل {args.t_in + args.t_out + 2} اسلات لازم است — داده بیشتری بدهید "
                "یا با --t-in/--t-out پنجره را کوچک کنید")
        scaled = apply_scale(seg, stats, clip01=(args.scale == "minmax"))
        x, y = make_windows(scaled, args.t_in, args.t_out, args.stride)
        out[name] = (torch.tensor(x), torch.tensor(y))
        print(f"[window] {name:5s}: X{tuple(x.shape)}  Y{tuple(y.shape)}")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({"x": out["train"][0], "y": out["train"][1]}, os.path.join(args.out_dir, "windows_train.pt"))
    torch.save({"x": out["val"][0],   "y": out["val"][1]},   os.path.join(args.out_dir, "windows_val.pt"))
    torch.save({"x": out["test"][0],  "y": out["test"][1]},  os.path.join(args.out_dir, "windows_test.pt"))
    summary = {
        "source": args.source, "resample": args.resample, "scale": args.scale,
        "features": list(df.columns), "n_features": len(df.columns),
        "t_in": args.t_in, "t_out": args.t_out, "stride": args.stride,
        "n_slots_total": n, "n_windows": {k: int(v[0].shape[0]) for k, v in out.items()},
        "scale_stats": {df.columns[j]: stats[j] for j in range(len(df.columns))},
    }
    with open(os.path.join(args.out_dir, "data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[save] تنسورها و data_summary.json در {args.out_dir} ذخیره شد")
    return summary


def load_windows(data_dir: str, split: str):
    """دسترسی استاندارد برای train_wgangp.py و autoscale.py."""
    d = torch.load(os.path.join(data_dir, f"windows_{split}.pt"), weights_only=True)
    return d["x"], d["y"]


# ---------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description="فاز ۱ — پایپ‌لاین پیش‌پردازش بار کاری ابر")
    p.add_argument("--source", choices=["demo", "bitbrains", "alibaba", "google"], default="demo")
    p.add_argument("--data-dir", default="data", help="مسیر دیتاست خام (برای demo بی‌اثر)")
    p.add_argument("--out-dir", default="outputs/data")
    p.add_argument("--resample", default=RESAMPLE)
    p.add_argument("--scale", choices=["robust", "minmax"], default="robust",
                   help="robust=(x−میانه)/IQR بدون برش (پیش‌فرض، مقاوم به پیک)؛ minmax=[0,1]")
    p.add_argument("--t-in", type=int, default=T_IN, help="تاریخچه: ۶۰ گام = ۵ ساعت")
    p.add_argument("--t-out", type=int, default=T_OUT, help="افق: ۱۲ گام = ۱ ساعت")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--time-col", default=None, help="نام یا ایندکس ستون زمان")
    p.add_argument("--feature-cols", nargs="*", default=None, help="ایندکس/نام ستون‌های ویژگی")
    p.add_argument("--group-col", default=None, help="ستون گروه‌بندی (machine_id) — خالی = سطح کلاستر")
    p.add_argument("--header", choices=["infer", "none"], default="infer")
    p.add_argument("--max-vms", type=int, default=None,
                   help="بیت‌برینز: فقط N فایل VM اول خوانده شود (تست سریع روی سیستم ضعیف)")
    p.add_argument("--n-days", type=int, default=28, help="طول داده سنتزی demo (روز)")
    args = p.parse_args()

    if args.source == "demo":
        df = make_demo_data(n_days=args.n_days)
    elif args.source == "bitbrains":
        df = load_bitbrains(args.data_dir, max_vms=args.max_vms)
    elif args.source == "alibaba":
        df = load_alibaba(args.data_dir, args)
    else:
        df = load_google(args.data_dir, args)

    run_pipeline(df, args)


if __name__ == "__main__":
    main()
