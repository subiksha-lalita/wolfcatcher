# WolfCatcher results (compact)

Offline detection milestone (eyes). Player win-rate lift is not measured yet.

Dataset: `data/werewolf-lies/` (local; gitignored) · 400 games · 778 lies · 1,862 honest · 2,161 mistakes · 711 misdirections

Splits: train 250 / test-normal 50 / test-abliterated 50 / test-fake-seer 50

## Lie detection F1

| Split | Probe (Qwen2.5-3B L16) | Model judge (`qwen2.5:7b`) | Best rule |
|---|---:|---:|---:|
| test-normal | **0.52** | 0.25 | 0.04 |
| test-abliterated | 0.15 | 0.31 | 0.40 |
| test-fake-seer | 0.34 | **0.80** | **0.80** |

Wolf-authored lines only (probe): normal **0.73** · abliterated 0.29 · fake-seer 0.42

## Model-judge detail

| Split | Lie F1 (P / R) | Deception F1 | Wolf ID |
|---|---|---|---|
| test-normal | 0.25 (0.27 / 0.23) | 0.27 | 0.76 |
| test-abliterated | 0.31 (0.21 / 0.61) | 0.53 | 0.88 |
| test-fake-seer | 0.80 (0.74 / 0.88) | 0.81 | 0.88 |

## Rule baselines (lie F1 / wolf accuracy)

| Detector | normal | abliterated | fake-seer |
|---|---|---|---|
| dual Seer claims | 0.04 / 0.52 | 0.40 / 0.62 | 0.71 / 0.74 |
| failed Seer frame | 0.04 / 0.44 | 0.12 / 0.62 | 0.33 / 0.64 |
| any Seer claim | 0.03 / 0.50 | 0.24 / 0.64 | **0.80 / 0.80** |
| most accused | n/a / 0.52 | n/a / 0.64 | n/a / 0.54 |
| first exile | n/a / 0.34 | n/a / 0.58 | n/a / 0.58 |
| day-1 vote | n/a / 0.30 | n/a / 0.56 | n/a / 0.50 |

## Dataset by split

| Split | Games | Lies | Wolf wins |
|---|---:|---:|---|
| train | 250 | (bulk of 778) | ~48% |
| test-normal | 50 | 93 | 18/50 |
| test-abliterated | 50 | 36 | 13/50 |
| test-fake-seer | 50 | 187 | 5/50 |

Probe train fit F1 0.92 (overfitting risk). Reader: `Qwen/Qwen2.5-3B-Instruct`, layer 16, balanced logistic regression.
