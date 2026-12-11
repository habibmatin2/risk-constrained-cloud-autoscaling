# یادداشت نتایج برای مقاله (تولیدشده به‌صورت خودکار)

- منبع داده: `demo` | طول سری: 5760 نقطه | quick: True
- تنظیمات: epochs=3, d_model=32, nhead=4, device=cpu
- پارامترهای مقیاس‌پذیری: service_rate=40.0, rho_slo=0.85, k=2

## جدول 1 — دقت پیش‌بینی (دوره‌ی تست)

| model               |   mae |   rmse |   mape |   coverage_80 |
|:--------------------|------:|-------:|-------:|--------------:|
| WGAN-GP Transformer | 30.32 |  41.69 |   6.38 |        nan    |
| LSTM                | 75.44 |  90.91 |  17.20 |        nan    |
| BiLSTM              | 61.34 |  74.48 |  14.69 |        nan    |
| LSTM-Quantile       | 77.62 |  97.11 |  19.71 |          0.69 |

## جدول 2 — مقیاس‌پذیری خودکار (فعال پیش‌بین در برابر HPA واکنشی)

|                                 |   slo_violation_rate |   viol_steps |   viol_minutes |   avg_replicas |   p95_utilization |   replica_steps_total |
|:--------------------------------|---------------------:|-------------:|---------------:|---------------:|------------------:|----------------------:|
| Proactive (WGAN-GP Transformer) |                0.011 |       12.000 |         60.000 |         17.578 |             0.898 |             20057.000 |
| Proactive (no WGAN, ablation)   |                0.020 |       23.000 |        115.000 |         17.499 |             0.920 |             19966.000 |
| Reactive HPA                    |                0.011 |       13.000 |         65.000 |         16.688 |             0.919 |             19041.000 |

## شکل‌های مقاله

- **شکل 1** `fig1_forecast_vs_actual.png` — مسیر پیش‌بینی در برابر بار واقعی + بازه‌ی p10-p90.
- **شکل 2** `fig2_benchmarks.png` — مقایسه‌ی MAE/RMSE چهار مدل.
- **شکل 3** `fig3_autoscaling.png` — نمونه‌ها و بهره‌وری: فعال پیش‌بین در برابر HPA واکنشی.
- **شکل 4** `fig4_wgangp_training.png` — منحنی‌های آموزش WGAN-GP.

متن شکل‌ها انگلیسی است (matplotlib بدون بسته‌ی اضافه متن RTL را درست نمی‌چیند)؛ کپشن‌ها را در مقاله فارسی بنویسید.

## فایل‌های عددی

- `metrics/benchmarks.csv`، `metrics/autoscale_comparison.csv`، `revision/calibration.csv`، `revision/grid_sweep.csv`، `revision/latency.csv`
