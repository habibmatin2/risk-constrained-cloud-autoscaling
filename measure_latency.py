# -*- coding: utf-8 -*-
"""measure_latency.py — سنجش تأخیر تصمیم‌گیری (استنتاج) روی CPU
خروجی: outputs/latency.json — میانگین/p50/p95 زمان forward-pass به ازای هر تصمیم"""
import json
import os
import time

import torch

from wgan_transformer import GeneratorTransformer, count_parameters

DEV = torch.device("cpu")
N_ITERS, WARMUP = 150, 20


def bench(model, x):
    model.eval()
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)
        ts = []
        for _ in range(N_ITERS):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"mean_ms": round(sum(ts) / len(ts), 3),
            "p50_ms": round(ts[len(ts) // 2], 3),
            "p95_ms": round(ts[int(len(ts) * 0.95)], 3)}


class LSTMForecaster(torch.nn.Module):
    """LSTM قابل‌مقایسه با baseline های benchmarks.py (۲ لایه، hidden=128، سر μ/σ)."""

    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(4, 128, num_layers=2, batch_first=True)
        self.head = torch.nn.Linear(128, 24)

    def forward(self, x):
        h, _ = self.lstm(x)
        o = self.head(h[:, -1, :])
        return o[:, :12], torch.nn.functional.softplus(o[:, 12:])


def main():
    torch.manual_seed(0)
    x = torch.randn(1, 60, 4)
    res = {}
    for d_model, nhead, key in [(128, 8, "gen128"), (64, 4, "gen64")]:
        m = GeneratorTransformer(n_features=4, t_out=12, d_model=d_model, nhead=nhead,
                                 num_encoder_layers=3, num_decoder_layers=2, dropout=0.1)
        res[key] = bench(m, x)
        res[key]["params"] = count_parameters(m)
    lm = LSTMForecaster()
    res["lstm"] = bench(lm, x)
    res["lstm"]["params"] = sum(p.numel() for p in lm.parameters())
    res["note"] = "batch=1, CPU, threads=2, 150 iterations after 20 warmup"
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/latency.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
