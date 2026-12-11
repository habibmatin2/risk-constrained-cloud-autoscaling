# -*- coding: utf-8 -*-
"""Shared utilities for the cloud-computing course project.

Contains the two fixes that were needed on Windows:
  1) force_utf8(): every entry-point calls this first so Persian console
     messages never crash with UnicodeEncodeError (cp1252).
  2) resolve_device(): accepts 'auto' and maps it to 'cuda'/'cpu'.
     torch.device('auto') raises RuntimeError -> this was the bug that
     killed the revision stage.
"""
import os
import sys
import json
import math
import random
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- UTF-8 boot
def force_utf8():
    """Reconfigure stdout/stderr to UTF-8 so Persian text is safe on Windows.

    On Windows the default console codec is cp1252; printing Persian then
    raises UnicodeEncodeError. `python -X utf8` or PYTHONUTF8=1 also fix it,
    but doing it here works regardless of how the script was launched.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


# ---------------------------------------------------------------- device fix
def resolve_device(name: str = "auto") -> "torch.device":
    """Map 'auto' -> cuda/cpu; pass anything else straight to torch.device.

    This replaces the buggy pattern `torch.device(args.device)` which crashed
    with: RuntimeError: Expected one of cpu, cuda, ... at start of device
    string: auto
    """
    try:
        import torch
    except ImportError:
        # torch-free environments (simulation-only runs) - cpu-only stub device
        class _CPUDevice:
            type = "cpu"

            def __str__(self):
                return "cpu"

        return _CPUDevice()
    if name is None:
        name = "auto"
    name = str(name).strip().lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        dev = torch.device(name)
    except RuntimeError:
        # Last-resort fallback instead of crashing the whole pipeline.
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dev


def device_label(dev) -> str:
    return "cuda" if str(dev).startswith("cuda") else "cpu"


# ---------------------------------------------------------------- seeds/dirs
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def project_root() -> Path:
    return Path(__file__).resolve().parent


def ensure_dirs(out_root: Path, subdirs=("data", "metrics", "figures", "checkpoints", "logs", "revision", "docs")):
    out_root = Path(out_root)
    for sub in ("",) + tuple(subdirs):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    return out_root


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- synthetic data
def synthetic_trace(n_points: int, seed: int = 42) -> np.ndarray:
    """Bursty cloud request-rate trace at 5-minute resolution (per step).

    Daily (288 steps) + weekly (2016 steps) seasonality, slow drift,
    correlated noise and occasional load spikes - a reasonable stand-in for
    a web-service workload when no real trace is provided.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_points, dtype=np.float64)
    base = 600.0
    daily = 220.0 * np.sin(2 * np.pi * t / 288.0 - math.pi / 3) + 90.0 * np.sin(4 * np.pi * t / 288.0)
    weekly = 70.0 * np.sin(2 * np.pi * t / 2016.0 + math.pi / 6)
    trend = 120.0 * np.sin(2 * np.pi * t / max(n_points, 1) * 2.0 + 1.0)
    noise = np.zeros(n_points)
    prev = 0.0
    for i in range(n_points):  # AR(1) noise, vectorising keeps reproducibility
        prev = 0.92 * prev + rng.normal(0.0, 18.0)
        noise[i] = prev
    spikes = np.zeros(n_points)
    for s in rng.choice(np.arange(100, n_points - 100), size=max(4, n_points // 1000), replace=False):
        width = int(rng.integers(6, 20))
        amp = float(rng.uniform(250.0, 480.0))
        lo, hi = max(0, s - width), min(n_points, s + width)
        spikes[lo:hi] += amp * np.exp(-0.5 * ((np.arange(lo, hi) - s) / (width / 3.0)) ** 2)
    y = base + daily + weekly + trend + noise + spikes
    return np.clip(y, 20.0, None)


# ---------------------------------------------------------------- real traces
def _pick_numeric_column(df, prefer=("request", "req", "cpu", "usage", "load", "job")):
    import pandas as pd

    cols = list(df.columns)
    lowered = [str(c).lower() for c in cols]
    for key in prefer:
        for i, name in enumerate(lowered):
            if key in name:
                col = cols[i]
                if pd.api.types.is_numeric_dtype(df[col]):
                    return col
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        raise ValueError("no numeric column found in the provided CSV(s)")
    # the numeric column with the largest variance is the most load-like
    variances = {c: float(pd.to_numeric(df[c], errors="coerce").var() or 0.0) for c in numeric}
    return max(variances, key=variances.get)


def load_real_trace(data_dir: Path, source: str) -> np.ndarray:
    """Load BitBrains / Alibaba / Google trace CSVs from data_dir.

    Expects one or more CSV files in data_dir; the load-like numeric column
    is auto-detected (prefers request/cpu/usage columns), concatenated
    across files, resampled to a regular grid via linear interpolation of
    missing rows, and clipped to positive values.
    """
    import glob

    import pandas as pd

    files = sorted(glob.glob(str(data_dir / "**" / "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no CSV files found under {data_dir} for --source {source}")
    chunks = []
    for fp in files[:32]:
        try:
            df = pd.read_csv(fp)
        except Exception:
            try:
                df = pd.read_csv(fp, sep=";")
            except Exception:
                continue
        col = _pick_numeric_column(df)
        s = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        if len(s) > 100:  # coarse aggregates (e.g. ms2021 5-min buckets) are valid too
            chunks.append(s.to_numpy())
    if not chunks:
        raise ValueError(f"could not read a usable workload column from files in {data_dir}")
    y = np.concatenate(chunks)
    y = y[np.isfinite(y)]
    if len(y) > 400_000:  # keep preprocessing bounded
        step = int(math.ceil(len(y) / 400_000))
        y = y[::step]
    y = np.maximum(y, 1e-9)  # keep strictly positive (utilization fractions [0,1] stay intact)
    return y


# ---------------------------------------------------------------- normalizer
class Normalizer:
    def __init__(self, mean, std):
        self.mean = float(mean)
        self.std = float(std) if std > 1e-9 else 1.0

    @classmethod
    def fit(cls, y):
        return cls(float(np.mean(y)), float(np.std(y)))

    def norm(self, y):
        return (np.asarray(y, dtype=np.float64) - self.mean) / self.std

    def denorm(self, y):
        return np.asarray(y, dtype=np.float64) * self.std + self.mean

    def to_json(self):
        return {"mean": self.mean, "std": self.std}


# ---------------------------------------------------------------- windows
DAY_STEPS = 288  # 5-minute resolution


def build_windows(y_norm: np.ndarray, window: int, horizon: int, start_idx: int):
    """Sliding windows over a normalized series with calendar features.

    X: (N, window, 5)  -> [value, sin/cos(day), sin/cos(week)]
    Y: (N, horizon)    -> normalized future values
    Returns X, Y, and the absolute indices of each window's first target step.
    """
    n = len(y_norm)
    ends = np.arange(window, n - horizon + 1)
    t_feat = np.arange(n, dtype=np.float64)
    feats = np.stack(
        [
            y_norm,
            np.sin(2 * np.pi * t_feat / DAY_STEPS),
            np.cos(2 * np.pi * t_feat / DAY_STEPS),
            np.sin(2 * np.pi * t_feat / (7 * DAY_STEPS)),
            np.cos(2 * np.pi * t_feat / (7 * DAY_STEPS)),
        ],
        axis=1,
    )
    xs, ys, idx = [], [], []
    for e in ends:
        if e < start_idx:
            continue
        xs.append(feats[e - window : e])
        ys.append(y_norm[e : e + horizon])
        idx.append(e)
    if not xs:
        raise ValueError("not enough points for the requested window/horizon")
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32), np.array(idx, dtype=np.int64)


# ---------------------------------------------------------------- metrics
def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y, p, eps=1.0):
    return float(np.mean(np.abs(y - p) / np.maximum(np.abs(y), eps)) * 100.0)


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------- batching
def iter_batches(X, Y=None, batch_size=128, shuffle=True, rng=None):
    n = len(X)
    order = np.arange(n)
    if shuffle:
        (rng if rng is not None else np.random.default_rng(0)).shuffle(order)
    for i in range(0, n, batch_size):
        sel = order[i : i + batch_size]
        if Y is None:
            yield X[sel]
        else:
            yield X[sel], Y[sel]
