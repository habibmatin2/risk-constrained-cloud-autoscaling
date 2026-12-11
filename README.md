# Risk-constrained cloud autoscaling

Artifact for the paper *Uncertainty-Aware WGAN-GP Transformer Forecasting with Risk-Constrained and Energy-Aware Cloud Autoscaling*.

The pipeline trains a 285,258-parameter WGAN-GP Transformer (`d=64`, 8 heads) that emits a one-hour Gaussian envelope `(mu, sigma)` in one pass. A risk-budgeting rule, `k >= z_eps`, turns that envelope into replica counts. A three-level controller then chooses on, sleep, or off under the parametric power model.

## What this study is

- Trace executed in the paper: Bitbrains GWA-T-12 (fastStorage), 1,250 VMs, 30 days, 5-minute slots.
- Split on the slot axis: 6,912 / 864 / 864 slots, giving 6,841 / 793 / 793 full windows (`Tin=60`, `Tout=12`).
- Closed loop: 781 decision slots. Energy window: 793 slots.
- Seeds: 42, 123, 777. Reported standard deviations are descriptive (`n=3`), not confidence intervals.
- Borg 2019 and Alibaba loaders are included for later replication. They were not executed for the paper.

## Headline results (paper tables)

- Decision path on a 2-core CPU: 2.85 ± 0.05 ms mean, 3.57 ± 0.38 ms p95. Forward pass inside that path is about 2.83 ms.
- Best RMSE among the seven accuracy-table forecasters: 3.56 ± 0.07. The quantile baseline has better MAPE (27.1 ± 1.6% vs 32.1 ± 2.9%).
- Native one-sided P90 (all features): 96.3 ± 0.5% (over-coverage). Two-sided allocation-channel P90 after one validation conformal pass: 98.2 ± 2.7% → 89.7 ± 6.6%. These are different axes.
- DLinear and DeepAR are accuracy-table only. They were not run in the closed loop, so they have no operational rank.
- Zero violations hold on every seed from `k=1`. At the floor `k=1.645` this costs about 74% more replica-slots than a validation-tuned reactive HPA that still has 2.69% violations.
- Same on/sleep/off machinery: the three-level controller removes 8.58 percentage points of violations at 1.38 ± 0.09× the reactive energy, and at zero violations uses 13.7 ± 1.2% less energy than on-demand-wake consolidation.
- The default 20-server fleet is about 0.1% utilized. The 90.6% gap versus always-on is a model-level bound, not a datacenter measurement.

## Layout

- `outputs_bb_seed{42,123,777}/train/best.pt` — checkpoint actually used (`d=64`, 285,258 parameters). The legacy `gen128` key is not a wider model.
- `calibration.json` — two-sided PICP, widths, and rank correlations. Do not mix these with the one-sided all-feature P90.

## Reproduce

Use the environment and command in this repository’s run script (CPU is enough for the decision loop; training is the 300-epoch budget with early stopping). Time every latency row under `torch.no_grad()` in one process. Check that preprocess + forward + allocation equals the end-to-end row, and that `numel()` of the loaded checkpoint is 285,258.

## Scope

One quiet trace (peak-to-mean about 2.4×), three seeds, and a parametric power model. Do not describe the result as a general deployment study.
`
